//! The synthetic instructions of [`super::super::sites`](crate::emit::sites) as inline DXIL ray queries
//! (`AllocateRayQuery`, `TraceRayInline`, `Proceed`, `CommittedStatus`), and the counting
//! of the sites with a candidate body (diagnostics builds).
//!
//! The query of a site without a candidate body, under the instruction's lane guard:
//!
//! ```text
//! ray valid (no NaN among t min, t max, origin, direction; max(t min, 0) <= t max):
//!     q = AllocateRayQuery(flags); TraceRayInline(q, structure, flags, mask, ray)
//!     while Proceed(q) {}      (triangles only, all opaque: no candidate to look at)
//!     hit = CommittedStatus(q) == triangle
//!     t = CommittedRayT(q)    (when an output gives it)
//! else: a miss
//! ```
//!
//! A site with a candidate body is a loop the program's own control flow makes
//! ([`sites`]' substitution); each synthetic instruction of it does one step, under its
//! lane guard:
//!
//! ```text
//! E (Trace):          q = AllocateRayQuery(flags); traced = guard and ray valid;
//!                     where traced: TraceRayInline(q, ...)
//! P (Proceed):        flag = traced and Proceed(q)        (in every lane)
//! P' (Candidate):     candidate registers and fields from q's candidate getters -> C
//! J (Commit):         where the decision register holds a commit value:
//!                     CommitNonOpaqueTriangleHit(q)        -> P
//! X' (Committed):     outputs and committed fields from q's committed getters, the
//!                     outputs' values at E where it missed -> X
//! ```

use super::super::sites::{
    self, InstanceMask, Kind, LiftedSite, Meaning, POS_BASE_SLOT, RTAS_VIEWS, SLOT_RT_COUNTS,
    SLOT_RTAS, SAMPLE_DWORDS, SAMPLE_SITES, SAMPLES_AT, SAMPLES_KEPT, SITE_SAMPLES, Synthetic,
    Tmin, USER_RTAS, USER_RTAS_HEAP, transform_base_slot,
};
use super::super::shader::{SHIFT_STRUCTURE, SLOT_SHIFTS};
use super::{Attr, Bin, Cast, Inst, Lower, Reg, Term, V, Why, pred};
use crate::native::RootType;

/// `RAY_FLAG_FORCE_OPAQUE` (`0x1`): tells the RT core that all triangle
/// geometry is opaque so opaque queries (`Kind::Query`, no candidate body)
/// complete in hardware without returning to shader `Proceed()`.
const RAY_FLAG_FORCE_OPAQUE: u32 = 0x1;

/// `RAY_FLAG_FORCE_NON_OPAQUE` (`0x2`): forces non-opaque candidate reporting.
const RAY_FLAG_FORCE_NON_OPAQUE: u32 = 0x2;

/// `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (`0x4`): stops hardware BVH
/// traversal on the first hit for pure boolean visibility / shadow rays that
/// never read committed distance, barycentrics, hit-kind, or hit fields.
const RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;

/// `RAY_FLAG_CULL_NON_OPAQUE` (`0x80`): skips all non-opaque geometry in
/// hardware without invoking shader `Proceed()` (mutually exclusive with
/// `RAY_FLAG_FORCE_OPAQUE`).
const RAY_FLAG_CULL_NON_OPAQUE: u32 = 0x80;

/// `RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES` (`0x200`): all BLASes built by
/// `cesium-gpu::rt` contain triangle geometry only (no procedural AABBs), so
/// setting this static flag lets the GPU driver/RT cores take the hardware
/// triangle-only traversal fast path.
const RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES: u32 = 0x200;

/// Computes the optimal hardware-safe DXR static ray flags for an opaque
/// `Kind::Query` site (no candidate body).
fn opaque_query_flags(
    site: &LiftedSite,
    needs_t: bool,
    needs_front: bool,
    needs_bary: bool,
    needs_fields: bool,
) -> u32 {
    let mut flags = site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES;
    if flags & (RAY_FLAG_FORCE_NON_OPAQUE | RAY_FLAG_CULL_NON_OPAQUE) == 0 {
        flags |= RAY_FLAG_FORCE_OPAQUE;
    }
    let visibility_only = !needs_t
        && !needs_front
        && !needs_bary
        && !needs_fields
        && site
            .outputs
            .iter()
            .all(|o| matches!(o.1, Meaning::Hit | Meaning::Instance | Meaning::Zero));
    if visibility_only {
        flags |= RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH;
    }
    flags
}

/// What [`Lower::ray_query`] gives.
struct Traced {
    /// Whether it hit (false in lanes it does not run).
    hit: V,
    /// The committed t (0 where it did not hit), when the site gives it.
    t: Option<V>,
    /// Committed front face (`CommittedTriangleFrontFace`), when an output needs `HitKind`.
    front: Option<V>,
    /// Committed barycentrics, when an output needs `BaryI` or `BaryJ`.
    bary: Option<[V; 2]>,
    /// Committed field registers (zero on miss), when the site lists committed field loads.
    fields: Option<Vec<V>>,
}

/// A site's structure and ray ([`Lower::site_ray`]).
struct Ray {
    handle: V,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
    tmin: V,
    clamp_tmin: bool,
    /// As dwords: origin, direction, t min, t max.
    ray: [V; 8],
    /// For dynamic view-heap RTAS sites: true only when the heap slot holds `SHIFT_STRUCTURE`.
    heap_valid: Option<V>,
    /// Instance-array UAV (`u<SLOT_RTAS + k>`) when `site.needs_positions` is true.
    inst_uav: Option<V>,
}

/// The query of a site with a candidate body, from its trace at E to its committed hit at
/// X' ([`Kind::Trace`]).
pub(super) struct OpenQuery {
    rq: V,
    /// Whether the lane traced (in E's guard, with a valid ray).
    traced: V,
    /// The ray as traced, as dwords: origin, direction, t min, t max.
    ray: [V; 8],
    /// Instance-array UAV (`u<SLOT_RTAS + k>`) when `site.needs_positions` is true.
    inst_uav: Option<V>,
}

thread_local! {
    #[cfg(test)]
    pub(in crate::emit) static SYNTHETIC_HITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

impl<'a> Lower<'a> {
    /// A synthetic instruction of [`sites`].
    pub(super) fn synthetic(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        #[cfg(test)]
        SYNTHETIC_HITS.set(SYNTHETIC_HITS.get() + 1);
        let site = sites::with_site(s.site, Clone::clone).ok_or("a ray-query site not in the table")?;
        match s.kind {
            Kind::Init => {
                let zero = self.s.m.i32(0);
                let none_base = self.s.m.i32(u32::MAX);
                let pos_base_reg = site.needs_positions.then_some(Reg::V(s.fields + POS_BASE_SLOT));
                for r in s.spares_of(&site) {
                    let init_v = if Some(r) == pos_base_reg { none_base } else { zero };
                    self.write_placed(inst, r, init_v, None);
                }
                Ok(())
            }
            Kind::Query => {
                let guard = self.guard(b, i)?;
                let q = self.ray_query(inst, s, &site, guard)?;
                for &(reg, meaning) in &site.outputs {
                    let v = self.output(inst, reg, meaning, &site, &q)?;
                    self.write_placed(inst, Reg::V(reg), v, guard);
                }
                if let Some(fields) = q.fields {
                    for (reg, v) in s.committed_fields_of(&site).into_iter().zip(fields) {
                        self.write_placed(inst, reg, v, guard);
                    }
                }
                Ok(())
            }
            Kind::Trace => self.ray_trace(inst, b, i, s, &site),
            Kind::Proceed => self.ray_proceed(inst, s),
            Kind::Candidate => self.ray_candidate(inst, b, i, s, &site),
            Kind::Commit => self.ray_commit(inst, b, i, s, &site),
            Kind::Committed => self.ray_committed(inst, b, i, s, &site),
            Kind::VertexPos => self.ray_vertex_pos(inst, b, i, s),
            Kind::TransformRow => self.ray_transform_row(inst, b, i, s, &site),
        }
    }

    /// The value of output `reg` with this meaning after the query: `q`'s committed values,
    /// and the register's value at E read from `inst` when the meaning keeps it on a miss.
    fn output(&mut self, inst: &Inst, reg: u8, meaning: Meaning, site: &LiftedSite, q: &Traced) -> Result<V, Why> {
        let (one, zero) = (self.s.m.i32(1), self.s.m.i32(0));
        let hit_val = if site.needs_positions { self.s.m.i32(8) } else { one };
        let at_e = |l: &mut Self| -> Result<V, Why> {
            let entry = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
            l.i32_of(entry)
        };
        Ok(match meaning {
            Meaning::Hit => self.s.m.select(self.cur, q.hit, hit_val, zero),
            Meaning::Instance => self.s.m.select(self.cur, q.hit, one, zero),
            Meaning::Zero => zero,
            Meaning::CommittedTOrEntry => {
                let entry = at_e(self)?;
                let t = q.t.ok_or("a committed-t output without the query's t")?;
                let t = self.as_int(t);
                self.s.m.select(self.cur, q.hit, t, entry)
            }
            Meaning::HitKind => {
                let entry = at_e(self)?;
                let front = q.front.ok_or("a hit-kind output without the query's front face")?;
                let kind = self.hit_kind(self.cur, front);
                self.s.m.select(self.cur, q.hit, kind, entry)
            }
            Meaning::BaryI | Meaning::BaryJ => {
                let entry = at_e(self)?;
                let [bi, bj] = q.bary.ok_or("a barycentric output without the query's barycentrics")?;
                let v = self.as_int(if meaning == Meaning::BaryI { bi } else { bj });
                self.s.m.select(self.cur, q.hit, v, entry)
            }
            Meaning::T => return Err("an output a query without a candidate body cannot give"),
        })
    }

    /// The query of site `s` in the lanes `guard` lets through ([`Traced`]). Ends in a block
    /// of its own (`self.cur`).
    fn ray_query(&mut self, inst: &Inst, s: Synthetic, site: &LiftedSite, guard: Option<V>) -> Result<Traced, Why> {
        let Ray { handle, tmax, origin, direction, tmin, clamp_tmin, ray: _, heap_valid, inst_uav } = self.site_ray(inst, s, site)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let (fls, zero, no_t, none_base) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.f32(0),
            self.s.m.i32(u32::MAX),
        );
        let needs_t = site.needs_t();
        let needs_front = site.outputs.iter().any(|o| o.1 == Meaning::HitKind);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let needs_fields = !site.loads.is_empty() || !site.peers.is_empty();
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        let valid = match heap_valid {
            Some(hv) => self.s.m.bin(c, Bin::And, valid, hv),
            None => valid,
        };
        let (trace, walk, done, join) =
            (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(valid, trace, join));
        let static_flags = opaque_query_flags(site, needs_t, needs_front, needs_bary, needs_fields);
        let flags = self.s.m.i32(static_flags);
        let rq = self.s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let mask = self.site_mask(trace, inst, site)?;
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, flags, mask, origin, tmin, direction, tmax);
        self.s.m.terminate(trace, Term::Br(walk));
        // Every candidate is an opaque triangle: nothing to decide between the steps.
        let more = self.s.op(walk, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        self.s.m.terminate(walk, Term::CondBr(more, walk, done));
        let status = self.s.op(done, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(done, pred::EQ, status, one);
        // (CommittedRayT)
        let t = needs_t.then(|| self.s.op(done, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]));
        let front = needs_front.then(|| self.s.op(done, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]));
        let bary = needs_bary.then(|| self.query_barycentrics(done, rq, true));
        let mut done_end = done;
        let fields = needs_fields.then(|| {
            let mut fs = self.query_fields(done, rq, true);
            if site.needs_positions
                && let Some(uav) = inst_uav
            {
                let (pos_base, after_pos) = self.load_instance_pos_base(done_end, hit, uav, fs[2]);
                done_end = after_pos;
                fs.push(pos_base);
            }
            if site.needs_transform {
                let (mat, after_mat) = self.query_object_to_world(done_end, hit, rq);
                done_end = after_mat;
                fs.extend_from_slice(&mat);
            }
            fs
        });
        self.s.m.terminate(done_end, Term::Br(join));
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, vec![(hit, done_end), (fls, c)]);
        let mut values = vec![(phi, fls)];
        if let Some(t) = t {
            let phi_t = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi_t, vec![(t, done_end), (no_t, c)]);
            values.push((phi_t, no_t));
        }
        if let Some(front) = front {
            let phi_f = self.s.m.phi(join, i1);
            self.s.m.set_phi(phi_f, vec![(front, done_end), (fls, c)]);
            values.push((phi_f, fls));
        }
        if let Some([bi, bj]) = bary {
            let phi_bi = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi_bi, vec![(bi, done_end), (no_t, c)]);
            let phi_bj = self.s.m.phi(join, f32t);
            self.s.m.set_phi(phi_bj, vec![(bj, done_end), (no_t, c)]);
            values.push((phi_bi, no_t));
            values.push((phi_bj, no_t));
        }
        if let Some(ref fs) = fields {
            for (slot, &f) in fs.iter().enumerate() {
                let def = if site.needs_positions && slot == usize::from(POS_BASE_SLOT) {
                    none_base
                } else {
                    zero
                };
                let phi_fld = self.s.m.phi(join, i32t);
                self.s.m.set_phi(phi_fld, vec![(f, done_end), (def, c)]);
                values.push((phi_fld, def));
            }
        }
        let out = self.end_guarded(gate, &values);
        let mut idx = 0;
        let out_hit = out[idx];
        idx += 1;
        let out_t = t.map(|_| {
            let v = out[idx];
            idx += 1;
            v
        });
        let out_front = front.map(|_| {
            let v = out[idx];
            idx += 1;
            v
        });
        let out_bary = bary.map(|_| {
            let bi = out[idx];
            let bj = out[idx + 1];
            idx += 2;
            [bi, bj]
        });
        let out_fields = fields.map(|fs| {
            let j = self.cur;
            let res: Vec<V> = out[idx..idx + fs.len()]
                .iter()
                .enumerate()
                .map(|(slot, &v)| {
                    let def = if site.needs_positions && slot == usize::from(POS_BASE_SLOT) {
                        none_base
                    } else {
                        zero
                    };
                    self.s.m.select(j, out_hit, v, def)
                })
                .collect();
            res
        });
        Ok(Traced {
            hit: out_hit,
            t: out_t,
            front: out_front,
            bary: out_bary,
            fields: out_fields,
        })
    }

    /// The structure site `s` traces against and its ray, as `inst` (at E) reads them.
    fn site_ray(&mut self, inst: &Inst, s: Synthetic, site: &LiftedSite) -> Result<Ray, Why> {
        let (handle, heap_valid, inst_uav) = if site.heap_view {
            // Dynamic acceleration structure picked from ResourceDescriptorHeap[slot].
            // Guard with `SHIFT_STRUCTURE` (0x80) in `t253` (`SLOT_SHIFTS`) so non-RTAS
            // slots are never traced (prevents GPU page faults on RDNA2/3/NVIDIA).
            self.host_word(RootType::Other(USER_RTAS_HEAP), 0, 0);
            self.s.flags |= super::super::shader::flags::RAYTRACING_TIER_1_1;
            let raw_slot = if let Some(slot_reg) = site.heap_slot_reg {
                let slot_val = inst.read(Reg::V(slot_reg)).ok_or("an unread heap structure slot register")?;
                self.i32_of(slot_val)?
            } else if let Some(&slot) = self.rtas_heap_slots.get(&site.view) {
                slot
            } else {
                return Err("a heap structure site without a slot register");
            };
            let c = self.cur;
            let (in_bounds, slot) = match super::super::shader::view_title_limit() {
                0 => (self.s.m.bool(true), raw_slot),
                title_limit => {
                    let limit = self.s.m.i32(title_limit);
                    let ib = self.s.m.cmp(c, pred::IULT, raw_slot, limit);
                    let sl = self.s.m.select(c, ib, raw_slot, limit);
                    (ib, sl)
                }
            };
            let shifts_h = self.s.root_srv_handle(SLOT_SHIFTS);
            let two = self.s.m.i32(2);
            let byte = self.s.m.bin(c, Bin::Shl, slot, two);
            let iu = self.s.m.undef(self.s.t.i32);
            let four = self.s.m.i32(4);
            let mask1 = self.s.m.i8(1);
            let loaded = self.s.op(
                c,
                "rawBufferLoad.i32",
                Attr::ReadOnly,
                self.s.t.res_ret_i32,
                139,
                &[shifts_h, byte, iu, mask1, four],
            );
            let shift_word = self.s.m.extract(c, loaded, 0);
            let shift_struct = self.s.m.i32(SHIFT_STRUCTURE);
            let is_struct = self.s.m.cmp(c, pred::EQ, shift_word, shift_struct);
            let valid = self.s.m.bin(c, Bin::And, in_bounds, is_struct);
            let handle = self.s.heap_handle(c, slot, false, true, (16, 0));
            (handle, Some(valid), None)
        } else {
            let k = sites::view_slot(s.site).ok_or("a ray-query site not in the table")?;
            if k >= u32::from(RTAS_VIEWS) {
                return Err("more structure views in a program than structure slots");
            }
            // The structure the site's view names: the host's, bound at `t<SLOT_RTAS + k>`; the
            // user-data dword tells the host which view that is.
            let (slot, dword) = self.rtas_view(site.view)?;
            self.host_word(RootType::Other(USER_RTAS + k), slot, dword);
            let handle = self.s.rtas_handle(SLOT_RTAS + k as u8);
            let inst_uav = if site.needs_positions {
                // Declare the instance array (`u<SLOT_RTAS + k>`) and vertex positions pool (`u254`).
                let u = self.s.root_uav_handle(SLOT_RTAS + k as u8);
                let _ = self.s.root_uav_handle(254);
                Some(u)
            } else {
                None
            };
            (handle, None, inst_uav)
        };
        let mut bits = Vec::with_capacity(8);
        for &r in &site.ray {
            let v = inst.read(Reg::V(r)).ok_or("an unread ray register")?;
            bits.push(self.i32_of(v)?);
        }
        let tmin_bits = match site.tmin {
            Tmin::Const(f) => self.s.m.i32(f.to_bits()),
            Tmin::Reg { reg, .. } => {
                let v = inst.read(Reg::V(reg)).ok_or("an unread t min register")?;
                self.i32_of(v)?
            }
            Tmin::SReg { reg, .. } => {
                let v = inst.read(Reg::S(reg)).ok_or("an unread scalar t min register")?;
                self.i32_of(v)?
            }
        };
        let clamp_tmin = !matches!(site.tmin, Tmin::Const(f) if !f.is_nan() && f >= 0.0 && !f.is_sign_negative());
        bits.push(tmin_bits);
        let x: Vec<V> = bits.iter().map(|&b| self.as_float(b)).collect();
        Ok(Ray {
            handle,
            tmax: x[0],
            origin: [x[1], x[2], x[3]],
            direction: [x[4], x[5], x[6]],
            tmin: x[7],
            clamp_tmin,
            // (as samples keep it: origin, direction, t min, t max)
            ray: [bits[1], bits[2], bits[3], bits[4], bits[5], bits[6], bits[7], bits[0]],
            heap_valid,
            inst_uav,
        })
    }

    /// Whether the ray is valid (every input ordered, `max(tmin, 0.0) <= tmax`), along with
    /// non-negative `tmin` so `0.0 <= TMin <= TMax` holds unconditionally (in `self.cur`).
    fn ray_valid(&mut self, tmin: V, clamp_tmin: bool, tmax: V, origin: [V; 3], direction: [V; 3]) -> (V, V) {
        emit_ray_valid(&mut self.s, self.cur, tmin, clamp_tmin, tmax, origin, direction)
    }

    /// The root parameter slot and table dword of the structure view the scalar load at
    /// `offset` reads (as `Self::view_address` takes it).
    fn rtas_view(&mut self, offset: usize) -> Result<(u8, u32), Why> {
        let at = self
            .x
            .p
            .blocks
            .iter()
            .enumerate()
            .find_map(|(b, block)| block.insts.iter().position(|i| i.machine.offset == offset).map(|i| (b, i)))
            .ok_or("a ray-query site's structure view load is gone")?;
        let a = self.scalar.get(&at).copied().ok_or("an untracked structure view load")?;
        let rp = *self.x.native.layout.get(a.param).ok_or("a structure view not in a table")?;
        if rp.root != RootType::Table || a.dynamic.is_some() || a.offset % 32 != 0 {
            return Err("a structure view not at a fixed place of a table");
        }
        Ok((rp.slot, a.offset / 4))
    }

    /// A site with a candidate body, at E: allocates its query and traces the ray in the
    /// lanes of the guard whose ray is valid; diagnostics builds count them.
    fn ray_trace(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &LiftedSite) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let Ray { handle, tmax, origin, direction, tmin, clamp_tmin, mut ray, heap_valid, inst_uav } = self.site_ray(inst, s, site)?;
        let i32t = self.s.t.i32;
        let c = self.cur;
        let flags = self.s.m.i32(site.flags | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
        let rq = self.s.op(c, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
        let (valid, tmin) = self.ray_valid(tmin, clamp_tmin, tmax, origin, direction);
        let valid = match heap_valid {
            Some(hv) => self.s.m.bin(c, Bin::And, valid, hv),
            None => valid,
        };
        ray[6] = self.as_int(tmin);
        let traced = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, valid),
            None => valid,
        };
        let (trace, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, trace, join));
        let mask = self.site_mask(trace, inst, site)?;
        emit_trace_ray_inline(&mut self.s, trace, rq, handle, flags, mask, origin, tmin, direction, tmax);
        if sites::counted() && !sites::is_dynamic_site(s.site) {
            self.body_count(trace, s, 0);
        }
        self.s.m.terminate(trace, Term::Br(join));
        self.cur = join;
        self.ray_queries.insert(s.site, OpenQuery { rq, traced, ray, inst_uav });
        Ok(())
    }

    /// Instance inclusion mask operand for `TraceRayInline`, emitted into `blk`.
    fn site_mask(&mut self, blk: usize, inst: &Inst, site: &LiftedSite) -> Result<V, Why> {
        match site.mask {
            InstanceMask::Const(m) => Ok(self.s.m.i32(m)),
            InstanceMask::Reg { reg, shift_right_24 } => {
                let raw = inst.read(reg).ok_or("an unread instance mask register")?;
                let v = self.i32_of(raw)?;
                if shift_right_24 {
                    let sh = self.s.m.i32(24);
                    Ok(self.s.m.bin(blk, Bin::LShr, v, sh))
                } else {
                    let ff = self.s.m.i32(0xFF);
                    Ok(self.s.m.bin(blk, Bin::And, v, ff))
                }
            }
        }
    }

    /// The query of a site with a candidate body (its [`Kind::Trace`] came first: E
    /// dominates the loop).
    fn open_query(&self, s: Synthetic) -> Result<(V, V, [V; 8], Option<V>), Why> {
        let q = self.ray_queries.get(&s.site).ok_or("a ray query used before its trace")?;
        Ok((q.rq, q.traced, q.ray, q.inst_uav))
    }

    /// At the loop head: the proceed flag, 1 where the query has a candidate (in the lanes
    /// that traced), else 0, in every lane; diagnostics builds count the candidates.
    fn ray_proceed(&mut self, inst: &Inst, s: Synthetic) -> Result<(), Why> {
        let (rq, traced, _, _) = self.open_query(s)?;
        let (i1, i32t) = (self.s.t.i1, self.s.t.i32);
        let c = self.cur;
        let (step, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(traced, step, join));
        let more = self.s.op(step, "rayQuery_Proceed.i1", Attr::NoUnwind, i1, 180, &[rq]);
        let fls = self.s.m.bool(false);
        let mut into = vec![(fls, c), (more, step)];
        if sites::counted() && !sites::is_dynamic_site(s.site) {
            let count = self.s.m.new_block();
            self.s.m.terminate(step, Term::CondBr(more, count, join));
            self.body_count(count, s, 1);
            self.s.m.terminate(count, Term::Br(join));
            into.push((more, count));
        } else {
            self.s.m.terminate(step, Term::Br(join));
        }
        self.cur = join;
        let phi = self.s.m.phi(join, i1);
        self.s.m.set_phi(phi, into);
        let flag = self.s.m.cast(join, Cast::ZExt, phi, i32t);
        self.write_placed(inst, s.proceed(), flag, None);
        Ok(())
    }

    /// The field registers' values from the query's getters (`committed`: the committed
    /// hit's, else the candidate's), in [`sites::Field::slot`] order, in block `c`.
    fn query_fields(&mut self, c: usize, rq: V, committed: bool) -> Vec<V> {
        let i32t = self.s.t.i32;
        // (Candidate / Committed InstanceID, InstanceContributionToHitGroupIndex,
        // InstanceIndex, GeometryIndex, PrimitiveIndex)
        let ops: [(u32, u32); 5] = [(202, 208), (214, 215), (201, 207), (203, 209), (204, 210)];
        let mut out = Vec::with_capacity(ops.len());
        for (slot, &(candidate, commit)) in ops.iter().enumerate() {
            let op = if committed { commit } else { candidate };
            let mut v = self.s.op(c, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, op, &[rq]);
            if slot == 3 {
                // (the geometry's word holds its index from bit 8)
                let eight = self.s.m.i32(8);
                v = self.s.m.bin(c, Bin::Shl, v, eight);
            }
            out.push(v);
        }
        out
    }

    /// The triangle's barycentrics (`committed`: the committed hit's), in block `c`.
    fn query_barycentrics(&mut self, c: usize, rq: V, committed: bool) -> [V; 2] {
        let f32t = self.s.t.f32;
        let op = if committed { 194 } else { 193 };
        let (i, j) = (self.s.m.i8(0), self.s.m.i8(1));
        let bi = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, i]);
        let bj = self.s.op(c, "rayQuery_StateVector.f32", Attr::ReadOnly, f32t, op, &[rq, j]);
        [bi, bj]
    }

    /// The hit kind of a triangle hit: 0xFE front face, 0xFF back face.
    fn hit_kind(&mut self, c: usize, front: V) -> V {
        let (f, k) = (self.s.m.i32(0xFE), self.s.m.i32(0xFF));
        self.s.m.select(c, front, f, k)
    }

    /// At P', under the guard: the candidate registers and the candidate's field registers.
    fn ray_candidate(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &LiftedSite) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a candidate at a site without a body")?;
        let (rq, _, _, _) = self.open_query(s)?;
        let (i1, f32t) = (self.s.t.i1, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let zero = self.s.m.i32(0);
        let t = self.s.op(c, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 199, &[rq]);
        let front = self.s.op(c, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 191, &[rq]);
        let bary = body
            .candidates
            .iter()
            .any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ))
            .then(|| self.query_barycentrics(c, rq, false));
        let mut regs = Vec::new();
        let mut values = Vec::new();
        for &(reg, meaning) in &body.candidates {
            let v = match meaning {
                Meaning::T => self.as_int(t),
                Meaning::HitKind => self.hit_kind(c, front),
                Meaning::Hit | Meaning::Instance => self.s.m.i32(1),
                Meaning::BaryI | Meaning::BaryJ => {
                    let [bi, bj] = bary.ok_or("barycentrics not read")?;
                    self.as_int(if meaning == Meaning::BaryI { bi } else { bj })
                }
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => return Err("a candidate register the query cannot give"),
            };
            regs.push(Reg::V(reg));
            values.push((v, zero));
        }
        for (reg, v) in s.candidate_fields().into_iter().zip(self.query_fields(c, rq, false)) {
            regs.push(reg);
            values.push((v, zero));
        }
        let out = self.end_guarded(gate, &values);
        for (reg, v) in regs.into_iter().zip(out) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard; diagnostics builds count the commits.
    fn ray_commit(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &LiftedSite) -> Result<(), Why> {
        let body = site.body.as_ref().ok_or("a commit at a site without a body")?;
        let (rq, _, _, _) = self.open_query(s)?;
        let void = self.s.t.void;
        let guard = self.guard(b, i)?;
        let d = inst.read(Reg::V(body.decision)).ok_or("an unread decision register")?;
        let d = self.i32_of(d)?;
        let c = self.cur;
        let yes = match body.commit {
            sites::Commit::Eq(k) => {
                let want = self.s.m.i32(k);
                self.s.m.cmp(c, pred::EQ, d, want)
            }
            sites::Commit::Ne(k) => {
                let want = self.s.m.i32(k);
                self.s.m.cmp(c, pred::NE, d, want)
            }
            sites::Commit::FGt(bits)
            | sites::Commit::FGe(bits)
            | sites::Commit::FLt(bits)
            | sites::Commit::FLe(bits) => {
                let f32t = self.s.t.f32;
                let df = self.s.m.cast(c, Cast::Bitcast, d, f32t);
                let want = self.s.m.f32(bits);
                let fp = match body.commit {
                    sites::Commit::FGt(_) => pred::OGT,
                    sites::Commit::FGe(_) => pred::OGE,
                    sites::Commit::FLt(_) => pred::OLT,
                    sites::Commit::FLe(_) => pred::OLE,
                    _ => unreachable!(),
                };
                self.s.m.cmp(c, fp, df, want)
            }
        };
        let yes = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, yes),
            None => yes,
        };
        let (commit, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(yes, commit, join));
        self.s.op(commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, void, 182, &[rq]);
        if sites::counted() && !sites::is_dynamic_site(s.site) {
            self.body_count(commit, s, 2);
        }
        self.s.m.terminate(commit, Term::Br(join));
        self.cur = join;
        Ok(())
    }

    /// Loads the committed instance's positions-pool byte offset from `inst_uav` (`u<SLOT_RTAS + k>`)
    /// only when `hit` is true; yields `u32::MAX` (`NONE`) on a miss without touching memory.
    fn load_instance_pos_base(&mut self, cur: usize, hit: V, inst_uav: V, inst_idx: V) -> (V, usize) {
        let i32t = self.s.t.i32;
        let none_base = self.s.m.i32(u32::MAX);
        let (b_load, b_join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(cur, Term::CondBr(hit, b_load, b_join));
        let two = self.s.m.i32(2);
        let byte = self.s.m.bin(b_load, Bin::Shl, inst_idx, two);
        let iu = self.s.m.undef(i32t);
        let four = self.s.m.i32(4);
        let mask1 = self.s.m.i8(1);
        let loaded = self.s.op(
            b_load,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            self.s.t.res_ret_i32,
            139,
            &[inst_uav, byte, iu, mask1, four],
        );
        let base = self.s.m.extract(b_load, loaded, 0);
        self.s.m.terminate(b_load, Term::Br(b_join));
        let phi = self.s.m.phi(b_join, i32t);
        self.s.m.set_phi(phi, vec![(base, b_load), (none_base, cur)]);
        (phi, b_join)
    }

    /// Reads the committed hit's `ObjectToWorld3x4` matrix via DXIL
    /// `dx.op.rayQuery_StateMatrix.f32` (opcode `188`) only when `hit` is true, returning the
    /// 12 raw `f32` bit-patterns as `i32` (row-major: `row * 4 + col`), or `0` on a miss.
    fn query_object_to_world(&mut self, cur: usize, hit: V, rq: V) -> ([V; 12], usize) {
        let (i32t, f32t) = (self.s.t.i32, self.s.t.f32);
        let zero = self.s.m.i32(0);
        let (b_mat, b_join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(cur, Term::CondBr(hit, b_mat, b_join));
        let mut elems = [zero; 12];
        for row in 0..3u32 {
            let r = self.s.m.i32(row);
            for col in 0..4u8 {
                let c_arg = self.s.m.i8(col);
                let elem = self.s.op(
                    b_mat,
                    "rayQuery_StateMatrix.f32",
                    Attr::ReadOnly,
                    f32t,
                    188,
                    &[rq, r, c_arg],
                );
                elems[(row as usize) * 4 + usize::from(col)] =
                    self.s.m.cast(b_mat, Cast::Bitcast, elem, i32t);
            }
        }
        self.s.m.terminate(b_mat, Term::Br(b_join));
        let mut out = [zero; 12];
        for (slot, &val) in elems.iter().enumerate() {
            let phi = self.s.m.phi(b_join, i32t);
            self.s.m.set_phi(phi, vec![(val, b_mat), (zero, cur)]);
            out[slot] = phi;
        }
        (out, b_join)
    }

    /// In place of a committed instance `ObjectToWorld3x4` row `global_load_dwordx4`:
    /// copies the 4 cached float dwords of row `s.spare` (`0..=2`) into `s.extra..s.extra+4`.
    fn ray_transform_row(
        &mut self,
        inst: &Inst,
        b: usize,
        i: usize,
        s: Synthetic,
        site: &LiftedSite,
    ) -> Result<(), Why> {
        let guard = self.guard(b, i)?;
        let base = s.fields + transform_base_slot(site) + s.spare.wrapping_mul(4);
        let mut vals = Vec::with_capacity(4);
        for idx in 0..4u8 {
            let v = inst
                .read(Reg::V(base.wrapping_add(idx)))
                .ok_or("an unread transform field register")?;
            vals.push(self.i32_of(v)?);
        }
        for (idx, val) in vals.into_iter().enumerate() {
            self.write_placed(inst, Reg::V(s.extra.wrapping_add(idx as u8)), val, guard);
        }
        Ok(())
    }

    /// In place of a committed triangle vertex `global_load_dwordx3`: reads the host
    /// positions-pool copy (`u254 space1`, written by `cesium-gpu::rt::TRIANGLES`) for
    /// `(pos_base, geometry >> 8, primitive, min(addr_lo & 63, 24))`, returning `(0, 0, 0)`
    /// whenever the instance has no copy or any index is out of bounds.
    fn ray_vertex_pos(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic) -> Result<(), Why> {
        let addr_lo = self.i32_of(inst.read(Reg::V(s.spare)).ok_or("an unread vertex address register")?)?;
        let geom_sh = self.i32_of(inst.read(Reg::V(s.fields + 3)).ok_or("an unread geometry field")?)?;
        let prim = self.i32_of(inst.read(Reg::V(s.fields + 4)).ok_or("an unread primitive field")?)?;
        let pos_base = self.i32_of(inst.read(Reg::V(s.fields + POS_BASE_SLOT)).ok_or("an unread positions base field")?)?;
        let guard = self.guard(b, i)?;
        let gate = self.begin_guarded(guard);
        let c = self.cur;
        let i32t = self.s.t.i32;
        let pool = self.s.root_uav_handle(254);
        let (zero, two, four, eight, k24, k36, k63, none_base) = (
            self.s.m.i32(0),
            self.s.m.i32(2),
            self.s.m.i32(4),
            self.s.m.i32(8),
            self.s.m.i32(24),
            self.s.m.i32(36),
            self.s.m.i32(63),
            self.s.m.i32(u32::MAX),
        );
        let iu = self.s.m.undef(i32t);
        let (mask1, mask3, mask7) = (self.s.m.i8(1), self.s.m.i8(3), self.s.m.i8(7));
        let raw_off = self.s.m.bin(c, Bin::And, addr_lo, k63);
        let in_tri = self.s.m.cmp(c, pred::IULE, raw_off, k24);
        let slot_off = self.s.m.select(c, in_tri, raw_off, k24);
        let has_base = self.s.m.cmp(c, pred::NE, pos_base, none_base);
        let (b_hdr, b_geo, b_load, b_done) = (
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
            self.s.m.new_block(),
        );
        self.s.m.terminate(c, Term::CondBr(has_base, b_hdr, b_done));

        // b_hdr: read geometry count at `pos_base + 0` and bounds-check `geom`.
        let geom = self.s.m.bin(b_hdr, Bin::LShr, geom_sh, eight);
        let hdr_ld = self.s.op(
            b_hdr,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            self.s.t.res_ret_i32,
            139,
            &[pool, pos_base, iu, mask1, four],
        );
        let geoms = self.s.m.extract(b_hdr, hdr_ld, 0);
        let geom_ok = self.s.m.cmp(b_hdr, pred::IULT, geom, geoms);
        self.s.m.terminate(b_hdr, Term::CondBr(geom_ok, b_geo, b_done));

        // b_geo: read `(first, next)` at `pos_base + 4 + 4*geom` and bounds-check `first + prim`.
        let g4 = self.s.m.bin(b_geo, Bin::Shl, geom, two);
        let g4p4 = self.s.m.bin(b_geo, Bin::Add, g4, four);
        let g_off = self.s.m.bin(b_geo, Bin::Add, pos_base, g4p4);
        let pair = self.s.op(
            b_geo,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            self.s.t.res_ret_i32,
            139,
            &[pool, g_off, iu, mask3, four],
        );
        let first = self.s.m.extract(b_geo, pair, 0);
        let next = self.s.m.extract(b_geo, pair, 1);
        let tri = self.s.m.bin(b_geo, Bin::Add, first, prim);
        let tri_ok = self.s.m.cmp(b_geo, pred::IULT, tri, next);
        self.s.m.terminate(b_geo, Term::CondBr(tri_ok, b_load, b_done));

        // b_load: read 3 dwords (float3 vertex position) at `pos_base + 4*(geoms+2) + 36*tri + slot_off`.
        let gp2 = self.s.m.bin(b_load, Bin::Add, geoms, two);
        let area = self.s.m.bin(b_load, Bin::Shl, gp2, two);
        let tri36 = self.s.m.bin(b_load, Bin::Mul, tri, k36);
        let at0 = self.s.m.bin(b_load, Bin::Add, pos_base, area);
        let at1 = self.s.m.bin(b_load, Bin::Add, at0, tri36);
        let at = self.s.m.bin(b_load, Bin::Add, at1, slot_off);
        let v3 = self.s.op(
            b_load,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            self.s.t.res_ret_i32,
            139,
            &[pool, at, iu, mask7, four],
        );
        let vx = self.s.m.extract(b_load, v3, 0);
        let vy = self.s.m.extract(b_load, v3, 1);
        let vz = self.s.m.extract(b_load, v3, 2);
        self.s.m.terminate(b_load, Term::Br(b_done));

        self.cur = b_done;
        let px = self.s.m.phi(b_done, i32t);
        let py = self.s.m.phi(b_done, i32t);
        let pz = self.s.m.phi(b_done, i32t);
        self.s.m.set_phi(px, vec![(zero, c), (zero, b_hdr), (zero, b_geo), (vx, b_load)]);
        self.s.m.set_phi(py, vec![(zero, c), (zero, b_hdr), (zero, b_geo), (vy, b_load)]);
        self.s.m.set_phi(pz, vec![(zero, c), (zero, b_hdr), (zero, b_geo), (vz, b_load)]);
        let out = self.end_guarded(gate, &[(px, zero), (py, zero), (pz, zero)]);
        for idx in 0..3u8 {
            self.write_placed(inst, Reg::V(s.extra.wrapping_add(idx)), out[usize::from(idx)], guard);
        }
        Ok(())
    }

    /// At X', under the guard: the outputs and the committed field registers from the
    /// committed hit, in lanes that traced; a miss elsewhere. Diagnostics builds count the
    /// hits and keep samples of them.
    fn ray_committed(&mut self, inst: &Inst, b: usize, i: usize, s: Synthetic, site: &LiftedSite) -> Result<(), Why> {
        let (rq, traced, ray, inst_uav) = self.open_query(s)?;
        let (i1, i32t, f32t) = (self.s.t.i1, self.s.t.i32, self.s.t.f32);
        let guard = self.guard(b, i)?;
        let c = self.cur;
        let run = match guard {
            Some(g) => self.s.m.bin(c, Bin::And, g, traced),
            None => traced,
        };
        let want_fields = !site.loads.is_empty() || !site.peers.is_empty();
        let counted_samples = sites::counted() && !sites::is_dynamic_site(s.site);
        let query_any_fields = want_fields || counted_samples;
        let gate = self.begin_guarded(Some(run));
        let d = self.cur;
        let status = self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 184, &[rq]);
        // (COMMITTED_TRIANGLE_HIT)
        let one = self.s.m.i32(1);
        let hit = self.s.m.cmp(d, pred::EQ, status, one);
        let t = self.s.op(d, "rayQuery_StateScalar.f32", Attr::ReadOnly, f32t, 200, &[rq]);
        let front = self.s.op(d, "rayQuery_StateScalar.i1", Attr::ReadOnly, i1, 192, &[rq]);
        let needs_bary = site.outputs.iter().any(|o| matches!(o.1, Meaning::BaryI | Meaning::BaryJ));
        let bary = needs_bary.then(|| self.query_barycentrics(d, rq, true));
        let mut fields = if query_any_fields {
            self.query_fields(d, rq, true)
        } else {
            Vec::new()
        };
        // (for the samples: the geometry index itself)
        let geometry = if counted_samples {
            self.s.op(d, "rayQuery_StateScalar.i32", Attr::ReadOnly, i32t, 209, &[rq])
        } else {
            self.s.m.i32(0)
        };
        if want_fields
            && site.needs_positions
            && let Some(uav) = inst_uav
        {
            let (pos_base, after_pos) = self.load_instance_pos_base(self.cur, hit, uav, fields[2]);
            self.cur = after_pos;
            fields.push(pos_base);
        }
        if want_fields && site.needs_transform {
            let (mat, after_mat) = self.query_object_to_world(self.cur, hit, rq);
            self.cur = after_mat;
            fields.extend_from_slice(&mat);
        }
        let (fls, zero, no_t, none_base) = (
            self.s.m.bool(false),
            self.s.m.i32(0),
            self.s.m.f32(0),
            self.s.m.i32(u32::MAX),
        );
        let mut values = vec![(hit, fls), (t, no_t), (front, fls), (geometry, zero)];
        values.extend(bary.iter().flatten().map(|&v| (v, no_t)));
        values.extend(fields.iter().enumerate().map(|(slot, &v)| {
            let def = if site.needs_positions && slot == usize::from(POS_BASE_SLOT) {
                none_base
            } else {
                zero
            };
            (v, def)
        }));
        let out = self.end_guarded(gate, &values);
        let j = self.cur;
        let (hit, t, front, geometry) = (out[0], self.as_int(out[1]), out[2], out[3]);
        let bary: Vec<V> = out[4..4 + 2 * usize::from(needs_bary)].iter().map(|&v| self.as_int(v)).collect();
        let fields: Vec<V> = out[4 + 2 * usize::from(needs_bary)..]
            .iter()
            .enumerate()
            .map(|(slot, &v)| {
                let def = if site.needs_positions && slot == usize::from(POS_BASE_SLOT) {
                    none_base
                } else {
                    zero
                };
                self.s.m.select(j, hit, v, def)
            })
            .collect();
        let kind = self.hit_kind(j, front);
        let hit_val = if site.needs_positions { self.s.m.i32(8) } else { one };
        let (mut regs, mut vals) = (Vec::new(), Vec::new());
        for &(reg, meaning) in &site.outputs {
            let at_e = |l: &mut Self| -> Result<V, Why> {
                let v = inst.read(Reg::V(reg)).ok_or("an unread output register")?;
                l.i32_of(v)
            };
            let v = match meaning {
                Meaning::Hit => self.s.m.select(j, hit, hit_val, zero),
                Meaning::Instance => self.s.m.select(j, hit, one, zero),
                Meaning::Zero => zero,
                Meaning::CommittedTOrEntry => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, t, e)
                }
                Meaning::HitKind => {
                    let e = at_e(self)?;
                    self.s.m.select(j, hit, kind, e)
                }
                Meaning::BaryI | Meaning::BaryJ => {
                    let e = at_e(self)?;
                    let v = bary[usize::from(meaning == Meaning::BaryJ)];
                    self.s.m.select(j, hit, v, e)
                }
                Meaning::T => return Err("an output the committed hit cannot give"),
            };
            regs.push(Reg::V(reg));
            vals.push(v);
        }
        if want_fields {
            regs.extend(s.committed_fields_of(site));
            vals.extend(fields.iter().copied());
        }
        if counted_samples {
            let (count, after) = (self.s.m.new_block(), self.s.m.new_block());
            self.s.m.terminate(j, Term::CondBr(hit, count, after));
            self.body_count(count, s, 3);
            self.s.m.terminate(count, Term::Br(after));
            self.cur = after;
            if s.site < SAMPLE_SITES {
                let front = self.s.m.cast(after, Cast::ZExt, front, i32t);
                let [index, id, primitive] = [fields[2], fields[0], fields[4]];
                let geometry = self.s.m.select(after, hit, geometry, zero);
                let none = self.s.m.i32(0);
                let record: Vec<V> =
                    ray.iter().copied().chain([t, index, id, geometry, primitive, front, none, none]).collect();
                self.body_sample(s, hit, &record);
            }
        }
        for (reg, v) in regs.into_iter().zip(vals) {
            self.write_placed(inst, reg, v, guard);
        }
        Ok(())
    }

    /// Adds 1 to cell `cell` of site `s`'s counts, in block `block`.
    fn body_count(&mut self, block: usize, s: Synthetic, cell: u32) {
        let i32t = self.s.t.i32;
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (zero, one) = (self.s.m.i32(0), self.s.m.i32(1));
        let byte = self.s.m.i32((s.site * 4 + cell) * 4);
        let iu = self.s.m.undef(i32t);
        self.s.op(block, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, byte, iu, iu, one]);
    }

    /// A site with a candidate body, at X': where it hit, the lane's sample ([`SAMPLES_AT`])
    /// if it is among the first: `record` (the ray, the committed hit's t, instance index,
    /// instance ID, geometry, primitive and front face, two dwords 0).
    fn body_sample(&mut self, s: Synthetic, hit: V, record: &[V]) {
        let (i32t, void) = (self.s.t.i32, self.s.t.void);
        let c = self.cur;
        let area = SAMPLES_AT + s.site * SITE_SAMPLES;
        let (take, store, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
        self.s.m.terminate(c, Term::CondBr(hit, take, join));
        let h = self.s.root_uav_handle(SLOT_RT_COUNTS);
        let (iu, zero, one, four) = (self.s.m.undef(i32t), self.s.m.i32(0), self.s.m.i32(1), self.s.m.i32(4));
        let counter = self.s.m.i32(area * 4);
        let n = self.s.op(take, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78, &[h, zero, counter, iu, iu, one]);
        let limit = self.s.m.i32(SAMPLES_KEPT);
        let room = self.s.m.cmp(take, pred::IULT, n, limit);
        self.s.m.terminate(take, Term::CondBr(room, store, join));
        let stride = self.s.m.i32(SAMPLE_DWORDS);
        let first = self.s.m.i32(area + 1);
        let at = self.s.m.bin(store, Bin::Mul, n, stride);
        let at = self.s.m.bin(store, Bin::Add, first, at);
        let at = self.s.m.bin(store, Bin::Mul, at, four);
        let (mask, align) = (self.s.m.i8(0xF), self.s.m.i32(4));
        for (q, quad) in record.chunks(4).enumerate() {
            let off = self.s.m.i32(16 * q as u32);
            let byte = self.s.m.bin(store, Bin::Add, at, off);
            let mut args = vec![h, byte, iu];
            args.extend(quad);
            args.extend([mask, align]);
            self.s.op(store, "rawBufferStore.i32", Attr::NoUnwind, void, 140, &args);
        }
        self.s.m.terminate(store, Term::Br(join));
        self.cur = join;
    }
}

#[cfg(test)]
thread_local! {
    static RECORDED_TRACE_TMIN: std::cell::RefCell<Option<(V, V, Vec<V>)>> =
        const { std::cell::RefCell::new(None) };
}

/// Emits `dx.op.rayQuery_TraceRayInline` (op 179) in `block` with `(rq, handle, flags, mask,
/// origin, clamped_tmin, direction, tmax)`.
#[allow(clippy::too_many_arguments)]
fn emit_trace_ray_inline(
    s: &mut crate::emit::shader::Shader,
    block: usize,
    rq: V,
    handle: V,
    flags: V,
    mask: V,
    origin: [V; 3],
    clamped_tmin: V,
    direction: [V; 3],
    tmax: V,
) {
    let mut args = vec![rq, handle, flags, mask];
    args.extend(origin);
    args.push(clamped_tmin);
    args.extend(direction);
    args.push(tmax);
    #[cfg(test)]
    RECORDED_TRACE_TMIN.with(|slot| {
        *slot.borrow_mut() = Some((origin[0], clamped_tmin, args.clone()));
    });
    s.op(block, "rayQuery_TraceRayInline", Attr::NoUnwind, s.t.void, 179, &args);
}

/// Checks that the ray is ordered and its non-negative lower bound fits inside TMax.
/// Compares the endpoint bits so the guard agrees with the range passed to TraceRayInline
/// even when floating-point comparisons flush subnormals.
fn emit_ray_valid(
    s: &mut crate::emit::shader::Shader,
    c: usize,
    tmin: V,
    clamp_tmin: bool,
    tmax: V,
    origin: [V; 3],
    direction: [V; 3],
) -> (V, V) {
    let inf = s.m.i32(f32::INFINITY.to_bits());
    let max_bits = s.m.cast(c, Cast::Bitcast, tmax, s.t.i32);
    let neg_zero = s.m.i32((-0.0_f32).to_bits());
    let max_is_neg_zero = s.m.cmp(c, pred::EQ, max_bits, neg_zero);
    let (mut valid, clamped_tmin) = if !clamp_tmin && s.m.float_k(tmin).is_some_and(|v| v.to_bits() == 0) {
        // Most sites start at literal +0. The allowed TMax encodings are +0 through +inf, plus -0.
        let non_negative = s.m.cmp(c, pred::IULE, max_bits, inf);
        (s.m.bin(c, Bin::Or, non_negative, max_is_neg_zero), tmin)
    } else {
        let zero = s.m.i32(0);
        let min_bits = s.m.cast(c, Cast::Bitcast, tmin, s.t.i32);
        let (bits, clamped) = if clamp_tmin {
            let non_negative = s.m.cmp(c, pred::IULE, min_bits, inf);
            let bits = s.m.select(c, non_negative, min_bits, zero);
            (bits, s.m.cast(c, Cast::Bitcast, bits, s.t.f32))
        } else {
            (min_bits, tmin)
        };
        // A signed comparison rejects negative TMax, except that -0 is the same endpoint as +0.
        let max_key = s.m.select(c, max_is_neg_zero, zero, max_bits);
        let in_order = s.m.cmp(c, pred::SLE, bits, max_key);
        let ordered = s.m.cmp(c, pred::ORD, tmin, tmax);
        (s.m.bin(c, Bin::And, ordered, in_order), clamped)
    };
    for &v in origin.iter().chain(&direction) {
        let ordered = s.m.cmp(c, pred::ORD, v, v);
        valid = s.m.bin(c, Bin::And, valid, ordered);
    }
    (valid, clamped_tmin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::emit::shader::{Shader, recording};
    use crate::emit::{HostShader, UserData, validator};
    use crate::native::HwStage;

    fn build_ray_valid_shader(clamp_tmin: bool) -> (HostShader, Vec<String>) {
        let (dxil, ops) = recording(|| {
            let mut s = Shader::new(false);
            s.threads = Some([1, 1, 1]);
            s.user_data = 8;
            let b = s.entry;
            let (zero, one) = (s.m.i32(0), s.m.i32(1));
            let (i32t, f32t) = (s.t.i32, s.t.f32);
            let h_ud = s.user_data_handle();
            let h_uav = s.root_uav_handle(0);
            let row0 = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h_ud, zero],
            );
            let row1 = s.op(
                b,
                "cbufferLoadLegacy.i32",
                Attr::ReadOnly,
                s.t.cbuf_ret,
                59,
                &[h_ud, one],
            );
            let mut f = Vec::with_capacity(8);
            for c in 0..4 {
                let v = s.m.extract(b, row0, c);
                f.push(s.m.cast(b, Cast::Bitcast, v, f32t));
            }
            for c in 0..4 {
                let v = s.m.extract(b, row1, c);
                f.push(s.m.cast(b, Cast::Bitcast, v, f32t));
            }
            let tmin = if clamp_tmin { f[0] } else { s.m.f32(0) };
            let (valid, clamped_tmin) =
                emit_ray_valid(&mut s, b, tmin, clamp_tmin, f[1], [f[2], f[3], f[4]], [f[5], f[6], f[7]]);
            let valid_i32 = s.m.select(b, valid, one, zero);
            let clamped_i32 = s.m.cast(b, Cast::Bitcast, clamped_tmin, i32t);
            let (undef, four, mask) = (s.m.undef(i32t), s.m.i32(4), s.m.i8(0xF));
            s.op(
                b,
                "rawBufferStore.i32",
                Attr::NoUnwind,
                s.t.void,
                140,
                &[h_uav, zero, undef, valid_i32, clamped_i32, zero, zero, mask, four],
            );
            s.m.terminate(b, Term::Ret);
            s.finish()
        });
        let user_data = (0..8)
            .map(|i| UserData { index: i, slot: 0, root: RootType::Constants, dword: i })
            .collect();
        let host = HostShader {
            stage: HwStage::Cs,
            dxil,
            user_data,
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: vec![0],
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        };
        (host, ops)
    }

    #[test]
    fn ray_valid_emits_select_clamp_and_validates() {
        let (mut shader, ops) = build_ray_valid_shader(true);
        assert!(!ops.iter().any(|op| op == "binary.f32"), "the range check must not use FMax");
        #[cfg(windows)]
        {
            let explicit = validator::Validator::default_path();
            if explicit.is_some() || std::env::var_os("CESIUM_DXIL").is_some() {
                let mut val = validator::Validator::load(explicit.as_deref())
                    .expect("Windows SDK / CESIUM_DXIL dxil.dll validator should load");
                val.validate(&mut shader.dxil)
                    .expect("dxil.dll should accept ray_valid shader");
            }
        }
        #[cfg(not(windows))]
        if let Ok(mut val) = validator::Validator::load(None) {
            val.validate(&mut shader.dxil)
                .expect("dxil.dll should accept ray_valid shader");
        }
    }

    #[test]
    fn trace_ray_inline_receives_clamped_tmin_only_when_clamped() {
        for clamp_tmin in [true, false] {
            RECORDED_TRACE_TMIN.with(|slot| *slot.borrow_mut() = None);
            let ((tmin, clamped_tmin, mut container), ops) = recording(|| {
                let mut s = Shader::new(false);
                s.threads = Some([1, 1, 1]);
                s.user_data = 8;
                let b = s.entry;
                let f32t = s.t.f32;
                let (i32t, zero, one) = (s.t.i32, s.m.i32(0), s.m.i32(1));
                let h_ud = s.user_data_handle();
                let row0 =
                    s.op(b, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[h_ud, zero]);
                let raw0 = s.m.extract(b, row0, 0);
                let raw1 = s.m.extract(b, row0, 1);
                let tmin_raw = s.m.cast(b, Cast::Bitcast, raw0, f32t);
                let tmin = if clamp_tmin { tmin_raw } else { s.m.f32(0) };
                let tmax = s.m.cast(b, Cast::Bitcast, raw1, f32t);
                let origin = [s.m.f32(0); 3];
                let direction = [s.m.f32(0), s.m.f32(0), s.m.f32(1.0f32.to_bits())];
                let (valid, clamped_tmin) =
                    emit_ray_valid(&mut s, b, tmin, clamp_tmin, tmax, origin, direction);
                let (trace, exit) = (s.m.new_block(), s.m.new_block());
                s.m.terminate(b, Term::CondBr(valid, trace, exit));
                let handle = s.rtas_handle(0);
                let flags = s.m.i32(RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES);
                let rq = s.op(trace, "allocateRayQuery", Attr::NoUnwind, i32t, 178, &[flags]);
                emit_trace_ray_inline(
                    &mut s,
                    trace,
                    rq,
                    handle,
                    flags,
                    one,
                    origin,
                    clamped_tmin,
                    direction,
                    tmax,
                );
                s.m.terminate(trace, Term::Br(exit));
                s.m.terminate(exit, Term::Ret);
                (tmin, clamped_tmin, s.finish())
            });

            let (_, recorded_tmin, trace_args) = RECORDED_TRACE_TMIN
                .with(|slot| slot.borrow_mut().take())
                .expect("TraceRayInline args recorded");
            // Args after opcode: [0]=rq, [1]=handle, [2]=flags, [3]=mask, [4..7]=origin, [7]=TMin, [8..11]=dir, [11]=TMax
            assert_eq!(trace_args.len(), 12);
            assert_eq!(trace_args[7], clamped_tmin, "TraceRayInline TMin arg (index 7) must be clamped_tmin");
            assert_eq!(recorded_tmin, clamped_tmin);
            if clamp_tmin {
                assert_ne!(clamped_tmin, tmin, "clamped tmin must differ from raw register tmin");
            } else {
                assert_eq!(clamped_tmin, tmin, "non-negative constant tmin stays un-clamped");
            }
            assert!(!ops.iter().any(|op| op == "binary.f32"), "must not emit FMax");
            assert!(!container.is_empty());
            #[cfg(windows)]
            {
                let explicit = validator::Validator::default_path();
                if explicit.is_some() || std::env::var_os("CESIUM_DXIL").is_some() {
                    let mut val = validator::Validator::load(explicit.as_deref())
                        .expect("Windows SDK / CESIUM_DXIL dxil.dll validator should load");
                    val.validate(&mut container)
                        .expect("dxil.dll should validate TraceRayInline shader");
                }
            }
        }
    }

    #[cfg(windows)]
    #[test]
    fn ray_valid_clamps_negative_tmin_and_rejects_nan_or_negative_tmax_on_gpu() {
        check_ray_valid_on_gpu(true);
    }

    #[cfg(windows)]
    #[test]
    fn ray_valid_with_constant_zero_tmin_on_gpu() {
        check_ray_valid_on_gpu(false);
    }

    #[cfg(windows)]
    fn check_ray_valid_on_gpu(clamp_tmin: bool) {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        use windows::Win32::Graphics::Dxgi::*;
        use windows::core::Interface;

        use crate::emit::host::{GPU_TEST_LOCK, Host};

        fn open_device(warp: bool) -> Result<Host, String> {
            let err = |e: windows::core::Error| e.message().to_string();
            // SAFETY: standard DXGI/D3D12 device initialization with valid out pointers.
            unsafe {
                let factory: IDXGIFactory4 =
                    CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).map_err(err)?;
                let mut device: Option<ID3D12Device> = None;
                if warp {
                    let adapter = Host::warp_adapter(&factory)?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                } else {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).map_err(err)?;
                    if let Some(made) = &device
                        && let Ok(adapter) =
                            factory.EnumAdapterByLuid::<IDXGIAdapter1>(made.GetAdapterLuid())
                        && let Ok(desc) = adapter.GetDesc1()
                        && (desc.Flags & 2 != 0
                            || (desc.VendorId == 0x1414 && desc.DeviceId == 0x8c))
                    {
                        return Err("the default device is the software adapter".to_owned());
                    }
                }
                let device = device.ok_or("no device")?;
                let mut sm =
                    D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
                device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_SHADER_MODEL,
                        (&raw mut sm).cast(),
                        size_of_val(&sm) as u32,
                    )
                    .map_err(err)?;
                if sm.HighestShaderModel.0 < D3D_SHADER_MODEL_6_6.0 {
                    return Err(format!("SM {:#x} only", sm.HighestShaderModel.0));
                }
                Ok(Host { device })
            }
        }

        fn make_buffer(
            device: &ID3D12Device,
            bytes: u64,
            heap: D3D12_HEAP_TYPE,
            state: D3D12_RESOURCE_STATES,
        ) -> ID3D12Resource {
            let props = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: bytes,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: if heap == D3D12_HEAP_TYPE_DEFAULT {
                    D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
                } else {
                    D3D12_RESOURCE_FLAG_NONE
                },
                ..Default::default()
            };
            let mut r: Option<ID3D12Resource> = None;
            // SAFETY: valid D3D12 resource description and output pointer.
            unsafe {
                device.CreateCommittedResource(
                    &props,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    state,
                    None,
                    &mut r,
                )
            }
            .expect("CreateCommittedResource");
            r.expect("buffer")
        }

        fn transition(
            r: &ID3D12Resource,
            from: D3D12_RESOURCE_STATES,
            to: D3D12_RESOURCE_STATES,
        ) -> D3D12_RESOURCE_BARRIER {
            D3D12_RESOURCE_BARRIER {
                Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                Anonymous: D3D12_RESOURCE_BARRIER_0 {
                    Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                        // SAFETY: borrowed pointer outlived by the command list execution.
                        pResource: unsafe { std::mem::transmute_copy(r) },
                        Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                        StateBefore: from,
                        StateAfter: to,
                    }),
                },
            }
        }

        let (shader, _) = build_ray_valid_shader(clamp_tmin);
        let ray_case = |tmin: f32, tmax: f32, origin: [f32; 3], dir: [f32; 3]| -> [u32; 8] {
            [
                tmin.to_bits(),
                tmax.to_bits(),
                origin[0].to_bits(),
                origin[1].to_bits(),
                origin[2].to_bits(),
                dir[0].to_bits(),
                dir[1].to_bits(),
                dir[2].to_bits(),
            ]
        };
        #[derive(Clone, Copy)]
        enum ExpectTmin {
            Any,
            Exact(u32),
            IfValidZero { raw_tmax: u32 },
        }
        let cases: &[(&str, [u32; 8], Option<u32>, ExpectTmin)] = &[
            (
                "negative_tmin_valid_clamps_to_zero",
                ray_case(-1.0, 10.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_tmin_negative_tmax_invalid",
                ray_case(-1.0, -0.5, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0),
            ),
            (
                "nan_tmin_rejected_despite_fmax",
                ray_case(f32::NAN, 10.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "negative_nan_tmin_rejected",
                ray_case(f32::from_bits(0xFFC0_0000), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "snan_tmin_rejected",
                ray_case(f32::from_bits(0x7F80_0001), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_tmax_rejected",
                ray_case(0.5, f32::NAN, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "nan_tmax_negative_tmin_rejected",
                ray_case(-1.0, f32::NAN, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0),
            ),
            (
                "snan_tmax_rejected",
                ray_case(0.5, f32::from_bits(0x7F80_0001), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "positive_tmin_gt_tmax_rejected",
                ray_case(2.0, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(2.0f32.to_bits()),
            ),
            (
                "tmin_eq_tmax_valid",
                ray_case(1.0, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(1.0f32.to_bits()),
            ),
            (
                "negative_tmin_zero_tmax_valid",
                ray_case(-1.0, 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_tmin_neg_zero_tmax_valid",
                ray_case(-1.0, f32::from_bits(0x8000_0000), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "neg_zero_tmin_clamps_non_negative",
                ray_case(f32::from_bits(0x8000_0000), 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "negative_denorm_tmin_clamps_non_negative",
                ray_case(f32::from_bits(0x8000_0001), 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                "positive_denorm_tmin_zero_tmax",
                ray_case(f32::from_bits(0x0000_0001), 0.0, [0.0; 3], [0.0, 0.0, 1.0]),
                None,
                ExpectTmin::IfValidZero { raw_tmax: 0 },
            ),
            (
                "positive_denorm_interval_preserved",
                ray_case(f32::from_bits(1), f32::from_bits(1), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(1),
            ),
            (
                "reversed_positive_denorm_interval_rejected",
                ray_case(f32::from_bits(2), f32::from_bits(1), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(2),
            ),
            (
                "negative_denorm_tmax_rejected",
                ray_case(0.0, f32::from_bits(0x8000_0001), [0.0; 3], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Exact(0),
            ),
            (
                "neg_inf_tmin_clamps",
                ray_case(f32::NEG_INFINITY, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0),
            ),
            (
                // `FMax(0.0, +inf) = +inf` and `ole(+inf, +inf)` is true, so `(+inf, +inf)`
                // stays valid with `TMin = TMax = +inf`.
                "pos_inf_tmin_pos_inf_tmax",
                ray_case(f32::INFINITY, f32::INFINITY, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(f32::INFINITY.to_bits()),
            ),
            (
                "positive_tmin_preserved",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "positive_inf_tmax_remains_valid",
                ray_case(0.5, f32::INFINITY, [0.0; 3], [0.0, 0.0, 1.0]),
                Some(1),
                ExpectTmin::Exact(0.5f32.to_bits()),
            ),
            (
                "nan_origin_x_rejected",
                ray_case(0.5, 1.0, [f32::NAN, 0.0, 0.0], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_origin_z_rejected",
                ray_case(0.5, 1.0, [0.0, 0.0, f32::NAN], [0.0, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_x_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [f32::NAN, 0.0, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_y_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, f32::NAN, 1.0]),
                Some(0),
                ExpectTmin::Any,
            ),
            (
                "nan_direction_z_rejected",
                ray_case(0.5, 1.0, [0.0; 3], [0.0, 0.0, f32::NAN]),
                Some(0),
                ExpectTmin::Any,
            ),
        ];

        let _lock = GPU_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        crate::emit::buffer_tests::run_on_capable_backends(open_device, |label, host| {
            let (root, pso) = host.compute_pipeline(&shader)?;
            let device = &host.device;
            let got: Vec<[u32; 2]> = unsafe {
                let queue: ID3D12CommandQueue = device
                    .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                        ..Default::default()
                    })
                    .expect("queue");
                let alloc: ID3D12CommandAllocator = device
                    .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                    .expect("alloc");
                let list: ID3D12GraphicsCommandList = device
                    .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, None)
                    .expect("list");
                let target = make_buffer(
                    device,
                    64,
                    D3D12_HEAP_TYPE_DEFAULT,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                );
                let back = make_buffer(
                    device,
                    8 * cases.len() as u64,
                    D3D12_HEAP_TYPE_READBACK,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                );
                list.SetComputeRootSignature(&root);
                list.SetPipelineState(&pso);
                list.SetComputeRootUnorderedAccessView(1, target.GetGPUVirtualAddress());
                for (idx, (_, ud, _, _)) in cases.iter().enumerate() {
                    list.SetComputeRoot32BitConstants(0, 8, ud.as_ptr().cast(), 0);
                    list.Dispatch(1, 1, 1);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    list.CopyBufferRegion(&back, 8 * idx as u64, &target, 0, 8);
                    list.ResourceBarrier(&[transition(
                        &target,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                    )]);
                }
                list.Close().expect("close");
                queue.ExecuteCommandLists(&[Some(list.cast().expect("cast"))]);
                let fence: ID3D12Fence =
                    device.CreateFence(0, D3D12_FENCE_FLAG_NONE).expect("fence");
                queue.Signal(&fence, 1).expect("signal");
                let start = std::time::Instant::now();
                while fence.GetCompletedValue() < 1 {
                    if let Err(e) = device.GetDeviceRemovedReason() {
                        panic!("{label}: device removed: {e}");
                    }
                    assert!(start.elapsed().as_secs() <= 30, "{label}: timeout");
                    std::thread::yield_now();
                }
                let mut p = std::ptr::null_mut();
                back.Map(0, None, Some(&mut p)).expect("map");
                let slice = std::slice::from_raw_parts(p.cast::<[u32; 2]>(), cases.len()).to_vec();
                back.Unmap(0, None);
                slice
            };
            for ((name, input, want_valid, want_tmin), [got_valid, got_tmin]) in cases.iter().zip(got) {
                if !clamp_tmin {
                    let tmax = f64::from(f32::from_bits(input[1]));
                    let ordered = input[2..].iter().all(|&bits| !f32::from_bits(bits).is_nan());
                    assert_eq!([got_valid, got_tmin], [u32::from(ordered && tmax >= 0.0), 0], "{label}/{name}");
                    continue;
                }
                if let Some(want_valid) = want_valid {
                    assert_eq!(got_valid, *want_valid, "{label}/{name}: valid mismatch");
                }
                match *want_tmin {
                    ExpectTmin::Any => {}
                    ExpectTmin::Exact(want) => {
                        assert_eq!(got_tmin, want, "{label}/{name}: clamped tmin bits mismatch");
                    }
                    ExpectTmin::IfValidZero { raw_tmax } => {
                        if got_valid != 0 {
                            assert!(
                                f32::from_bits(got_tmin) <= f32::from_bits(raw_tmax)
                                    && (got_tmin & 0x8000_0000) == 0,
                                "{label}/{name}: valid ray got out-of-range clamped tmin {got_tmin:#x}"
                            );
                        }
                    }
                }
            }
            Ok(())
        })
        .unwrap_or_else(|e| panic!("{e}"));
    }
}
