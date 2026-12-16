//! Clean-room synthetic shader corpus, multi-lane differential correctness
//! verifier, and GPU cost estimator for `cesium-shader` DXIL optimization passes.
//!
//! 100% synthetic & title-neutral: models the 4 hottest shader archetypes
//! (Clustered Deferred Lighting PS, Wave64-on-Wave32 Compute Tile/Shadow CS,
//! Ray-Query / RT CS, and G-Buffer / Cutout PS), compares baseline `opt.rs`
//! (`optimise_baseline(ALL)`) against the extended pass pipeline (`optimise(ALL)`),
//! proves bit-exact multi-lane equivalence (including IEEE-754 NaN payloads,
//! `-0.0`, wrapping integer edges, LDS bounds, and 4B title root SRV alignment),
//! and estimates GPU frame-time savings.

use std::collections::HashMap;
use std::time::Instant;

use cesium_shader::emit::bitcode::opt::ALL;
use cesium_shader::emit::bitcode::{
    Attr, Bin, Cast, Const, Module, ModuleStats, Op, Rmw, Term, TypeDef, V, pred,
};
use cesium_shader::emit::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_TABLES};

// ---------------------------------------------------------------------------
// Helpers to construct clean-room synthetic DXIL modules
// ---------------------------------------------------------------------------

struct Builder {
    m: Module,
    entry: usize,
    t_void: cesium_shader::emit::bitcode::Ty,
    t_i1: cesium_shader::emit::bitcode::Ty,
    t_i16: cesium_shader::emit::bitcode::Ty,
    t_i32: cesium_shader::emit::bitcode::Ty,
    t_handle: cesium_shader::emit::bitcode::Ty,
    t_bind: cesium_shader::emit::bitcode::Ty,
    t_props: cesium_shader::emit::bitcode::Ty,
    t_res_i32: cesium_shader::emit::bitcode::Ty,
    t_res_f32: cesium_shader::emit::bitcode::Ty,
    t_cbuf_i32: cesium_shader::emit::bitcode::Ty,
    t_cbuf_f32: cesium_shader::emit::bitcode::Ty,
    lds: Option<V>,
}

impl Builder {
    fn new(threads: Option<[u32; 3]>, lds_dwords: u32) -> Self {
        let mut m = Module::default();
        let t_void = m.void();
        let t_i1 = m.int(1);
        let t_i8 = m.int(8);
        let t_i16 = m.int(16);
        let t_i32 = m.int(32);
        let t_f32 = m.float();
        let ptr_i8 = m.ptr(t_i8);
        let t_handle = m.named_struct("dx.types.Handle", vec![ptr_i8]);
        let t_bind = m.named_struct("dx.types.ResBind", vec![t_i32, t_i32, t_i32, t_i8]);
        let t_props = m.named_struct("dx.types.ResourceProperties", vec![t_i32, t_i32]);
        let t_res_i32 = m.named_struct("dx.types.ResRet.i32", vec![t_i32, t_i32, t_i32, t_i32, t_i32]);
        let t_res_f32 = m.named_struct("dx.types.ResRet.f32", vec![t_f32, t_f32, t_f32, t_f32, t_i32]);
        let t_cbuf_i32 = m.named_struct("dx.types.CBufRet.i32", vec![t_i32; 4]);
        let t_cbuf_f32 = m.named_struct("dx.types.CBufRet.f32", vec![t_f32; 4]);
        let main_ty = m.func_ty(t_void, vec![]);
        let _ = m.ptr(main_ty);
        let main_fn = m.function("main", main_ty, None, true);
        let entry = m.new_block();

        let lds = if lds_dwords > 0 {
            let arr = m.array(lds_dwords, t_i32);
            Some(m.global("lds", arr, 3))
        } else {
            None
        };

        // Attach `[numthreads]` metadata when compute shader.
        if let Some([x, y, z]) = threads {
            let k4 = m.i32(4);
            let kx = m.i32(x);
            let ky = m.i32(y);
            let kz = m.i32(z);
            let tag = m.md_value(k4);
            let mx = m.md_value(kx);
            let my = m.md_value(ky);
            let mz = m.md_value(kz);
            let dims = m.md_node(vec![Some(mx), Some(my), Some(mz)]);
            let props = m.md_node(vec![Some(tag), Some(dims)]);
            let m_fn = m.md_value(main_fn);
            let m_name = m.md_str("main");
            let ep = m.md_node(vec![Some(m_fn), Some(m_name), None, None, Some(props)]);
            m.named_md("dx.entryPoints", vec![ep]);
        }

        Self {
            m,
            entry,
            t_void,
            t_i1,
            t_i16,
            t_i32,
            t_handle,
            t_bind,
            t_props,
            t_res_i32,
            t_res_f32,
            t_cbuf_i32,
            t_cbuf_f32,
            lds,
        }
    }

    fn call_dx(
        &mut self,
        b: usize,
        name: &str,
        attr: Attr,
        ret: cesium_shader::emit::bitcode::Ty,
        opcode: u32,
        extra_args: &[V],
    ) -> V {
        let full = format!("dx.op.{name}");
        let op_v = self.m.i32(opcode);
        let mut args = Vec::with_capacity(extra_args.len() + 1);
        args.push(op_v);
        args.extend_from_slice(extra_args);
        let param_tys: Vec<_> = args.iter().map(|&a| self.m.type_of(a)).collect();
        let fty = self.m.func_ty(ret, param_tys);
        let f = self.m.function(&full, fty, Some(attr), false);
        self.m.call(b, f, args)
    }

    fn handle_binding(&mut self, b: usize, slot: u32, space: u32, class: u8, idx: V, nu: bool) -> V {
        let s = self.m.i32(slot);
        let sp = self.m.i32(space);
        let cl = self.m.i8(class);
        let bind = self.m.aggregate(self.t_bind, &[s, s, sp, cl]);
        let nu_v = self.m.bool(nu);
        let h = self.call_dx(
            b,
            "createHandleFromBinding",
            Attr::ReadNone,
            self.t_handle,
            217,
            &[bind, idx, nu_v],
        );
        let p0 = self.m.i32(if class == 1 { 11 | 0x1000 } else { 11 });
        let p1 = self.m.i32(0);
        let props = self.m.aggregate(self.t_props, &[p0, p1]);
        self.call_dx(b, "annotateHandle", Attr::ReadNone, self.t_handle, 216, &[h, props])
    }

    fn handle_heap(&mut self, b: usize, idx: V, uav: bool, nu: bool) -> V {
        let sampler = self.m.bool(false);
        let nu_v = self.m.bool(nu);
        let h = self.call_dx(
            b,
            "createHandleFromHeap",
            Attr::ReadNone,
            self.t_handle,
            218,
            &[idx, sampler, nu_v],
        );
        let p0 = self.m.i32(if uav { 11 | 0x1000 } else { 11 });
        let p1 = self.m.i32(0);
        let props = self.m.aggregate(self.t_props, &[p0, p1]);
        self.call_dx(b, "annotateHandle", Attr::ReadNone, self.t_handle, 216, &[h, props])
    }

    fn raw_load_i32(&mut self, b: usize, h: V, off: V, mask: u8, align: u32) -> V {
        let u = self.m.undef(self.t_i32);
        let m = self.m.i8(mask);
        let a = self.m.i32(align);
        self.call_dx(
            b,
            "rawBufferLoad.i32",
            Attr::ReadOnly,
            self.t_res_i32,
            139,
            &[h, off, u, m, a],
        )
    }

    fn raw_load_f32(&mut self, b: usize, h: V, off: V, mask: u8, align: u32) -> V {
        let u = self.m.undef(self.t_i32);
        let m = self.m.i8(mask);
        let a = self.m.i32(align);
        self.call_dx(
            b,
            "rawBufferLoad.f32",
            Attr::ReadOnly,
            self.t_res_f32,
            139,
            &[h, off, u, m, a],
        )
    }

    fn raw_store_i32(&mut self, b: usize, h: V, off: V, vals: [V; 4], mask: u8, align: u32) {
        let u = self.m.undef(self.t_i32);
        let m = self.m.i8(mask);
        let a = self.m.i32(align);
        self.call_dx(
            b,
            "rawBufferStore.i32",
            Attr::NoUnwind,
            self.t_void,
            140,
            &[h, off, u, vals[0], vals[1], vals[2], vals[3], m, a],
        );
    }

    fn cbuf_load_i32(&mut self, b: usize, h: V, row: V) -> V {
        self.call_dx(
            b,
            "cbufferLoadLegacy.i32",
            Attr::ReadOnly,
            self.t_cbuf_i32,
            59,
            &[h, row],
        )
    }

    fn cbuf_load_f32(&mut self, b: usize, h: V, row: V) -> V {
        self.call_dx(
            b,
            "cbufferLoadLegacy.f32",
            Attr::ReadOnly,
            self.t_cbuf_f32,
            59,
            &[h, row],
        )
    }

    fn barrier(&mut self, b: usize, mode: u32) {
        let m = self.m.i32(mode);
        self.call_dx(b, "barrier", Attr::NoDuplicate, self.t_void, 80, &[m]);
    }

    fn umin(&mut self, b: usize, x: V, y: V) -> V {
        self.call_dx(b, "binary.i32", Attr::ReadNone, self.t_i32, 40, &[x, y])
    }

    fn umax(&mut self, b: usize, x: V, y: V) -> V {
        self.call_dx(b, "binary.i32", Attr::ReadNone, self.t_i32, 39, &[x, y])
    }

    fn ubfe(&mut self, b: usize, w: u32, o: u32, x: V) -> V {
        let kw = self.m.i32(w);
        let ko = self.m.i32(o);
        self.call_dx(b, "tertiary.i32", Attr::ReadNone, self.t_i32, 52, &[kw, ko, x])
    }

    fn tid_flat(&mut self, b: usize) -> V {
        self.call_dx(
            b,
            "flattenedThreadIdInGroup.i32",
            Attr::ReadNone,
            self.t_i32,
            96,
            &[],
        )
    }

    fn tid(&mut self, b: usize, dim: u32) -> V {
        let d = self.m.i32(dim);
        self.call_dx(b, "threadId.i32", Attr::ReadNone, self.t_i32, 93, &[d])
    }

    fn gid(&mut self, b: usize, dim: u32) -> V {
        let d = self.m.i32(dim);
        self.call_dx(b, "groupId.i32", Attr::ReadNone, self.t_i32, 94, &[d])
    }

    fn wave_read_first(&mut self, b: usize, x: V) -> V {
        self.call_dx(
            b,
            "waveReadLaneFirst.i32",
            Attr::ReadOnly,
            self.t_i32,
            118,
            &[x],
        )
    }

    fn wave_all_equal(&mut self, b: usize, x: V) -> V {
        self.call_dx(
            b,
            "waveActiveAllEqual.i32",
            Attr::ReadOnly,
            self.t_i1,
            115,
            &[x],
        )
    }

    fn wave_all_true(&mut self, b: usize, c: V) -> V {
        self.call_dx(b, "waveActiveAllTrue", Attr::ReadOnly, self.t_i1, 114, &[c])
    }
}

// ---------------------------------------------------------------------------
// Concrete Multi-Lane SIMT Differential Evaluator (bit-exact IEEE-754 & int)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum Val {
    Scalar(u32),
    Agg([u32; 5]),
    Handle(HandleDesc),
    LdsPtr(u32),
    Void,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct HandleDesc {
    /// 0 = SRV, 1 = UAV, 2 = CBV, 10 = HeapSRV, 11 = HeapUAV
    kind: u8,
    slot: u32,
    space: u32,
    /// Simulated GPU virtual base address:
    /// - Title root SRV (`kind==0`, not system slot): `0x1004` (4B aligned ONLY!)
    /// - Heap / Root UAV / System SRV / CBV: `0x2000` (16B aligned!)
    base_addr: u32,
}

impl Val {
    fn as_u32(&self) -> u32 {
        match *self {
            Val::Scalar(x) => x,
            _ => panic!("expected scalar, got {self:?}"),
        }
    }
    fn as_bool(&self) -> bool {
        (self.as_u32() & 1) != 0
    }
    fn as_handle(&self) -> HandleDesc {
        match *self {
            Val::Handle(h) => h,
            _ => panic!("expected handle, got {self:?}"),
        }
    }
    fn as_lds(&self) -> u32 {
        match *self {
            Val::LdsPtr(i) => i,
            _ => panic!("expected lds ptr, got {self:?}"),
        }
    }
}

struct SimEnv {
    num_lanes: usize,
    group_id: [u32; 3],
    /// Buffer memory keyed by `(kind, slot, space)` -> dwords (4B each).
    buffers: HashMap<(u8, u32, u32), Vec<u32>>,
    /// Constant buffer rows keyed by `(slot, space)` -> `[u32; 4]` per row.
    cbufs: HashMap<(u32, u32), Vec<[u32; 4]>>,
}

impl SimEnv {
    fn seeded(seed: u64, num_lanes: usize) -> Self {
        let mut s = seed ^ 0x9e37_79b9_7f4a_7c15;
        let mut next_u32 = || -> u32 {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 32) as u32
        };

        // Mix edge-case float and integer patterns into buffers and cbufs!
        let edge_words: [u32; 16] = [
            0x0000_0000, // +0.0 / 0
            0x8000_0000, // -0.0 / i32::MIN
            0x3f80_0000, // 1.0
            0xbf80_0000, // -1.0
            0x7fc0_0001, // qNaN payload 1
            0x7f80_0001, // sNaN payload 1
            0x7f80_0000, // +Inf
            0xff80_0000, // -Inf
            0x0000_0001, // +subnormal / 1
            0x8000_0001, // -subnormal
            0xffff_ffff, // u32::MAX / -1
            0xffff_fff0, // u32::MAX - 15
            0x7fff_ffff, // i32::MAX
            0x0000_0010, // 16
            0x0000_003f, // 63
            0x0000_03ff, // 1023
        ];

        let mut make_buf = |len: usize| -> Vec<u32> {
            (0..len)
                .map(|i| {
                    if (seed as usize + i) % 7 == 0 {
                        edge_words[(seed as usize + i) % edge_words.len()]
                    } else {
                        next_u32()
                    }
                })
                .collect()
        };

        let mut buffers = HashMap::new();
        // Heap SRV slots 0..16, Title root SRV 0..4, System root SRVs t252/t253, Root UAVs 0..4
        for slot in 0..16u32 {
            buffers.insert((10, slot, 0), make_buf(512));
            buffers.insert((11, slot, 0), vec![0u32; 512]);
        }
        for slot in 0..4u32 {
            buffers.insert((0, slot, ROOT_CBV_SPACE), make_buf(512));
            buffers.insert((1, slot, ROOT_CBV_SPACE), vec![0u32; 512]);
            buffers.insert((0, slot, 0), make_buf(512));
            buffers.insert((1, slot, 0), vec![0u32; 512]);
        }
        buffers.insert((0, u32::from(SLOT_TABLES), ROOT_CBV_SPACE), make_buf(512));
        buffers.insert((0, u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE), make_buf(512));

        let mut cbufs = HashMap::new();
        for slot in 0..4u32 {
            for space in [0u32, ROOT_CBV_SPACE] {
                let rows: Vec<[u32; 4]> = (0..32)
                    .map(|r| {
                        let w0 = if r == 0 {
                            (next_u32() % 4) + 1 // small loop count / uniform param
                        } else if (seed as usize + r) % 5 == 0 {
                            edge_words[(seed as usize + r) % edge_words.len()]
                        } else {
                            next_u32()
                        };
                        [w0, next_u32(), next_u32(), next_u32()]
                    })
                    .collect();
                cbufs.insert((slot, space), rows);
            }
        }

        Self {
            num_lanes,
            group_id: [next_u32() % 64, next_u32() % 64, 0],
            buffers,
            cbufs,
        }
    }
}

/// Evaluates a DXIL `Module` bit-exactly across `env.num_lanes` threads,
/// enforcing strict LDS bounds checks and raw-buffer alignment checks.
/// Returns the final UAV buffer contents (sorted by key) for bit-exact comparison.
fn eval_module(m: &Module, env: &SimEnv) -> Vec<((u8, u32, u32), Vec<u32>)> {
    let n_lanes = env.num_lanes;
    let mut buffers = env.buffers.clone();

    // Find LDS size (if any global in addrspace 3).
    let lds_dwords: usize = {
        let mut sz = 0usize;
        // Scan all instructions for Global(g) references in space 3.
        for inst in m.insts_slice() {
            if let Op::Gep(_, V::Global(g), _) = inst.op {
                let (_, ty, space) = m.global_info(g);
                if space == 3
                    && let TypeDef::Array(n, _) = m.type_def(ty)
                {
                    sz = sz.max(*n as usize);
                }
            }
        }
        sz
    };
    let mut lds = vec![0u32; lds_dwords];

    let n_insts = m.insts_slice().len();
    let mut lane_vals: Vec<Vec<Val>> = vec![vec![Val::Void; n_insts]; n_lanes];
    let mut lane_blk: Vec<usize> = vec![0; n_lanes];
    let mut lane_prev: Vec<usize> = vec![usize::MAX; n_lanes];
    let mut lane_pc: Vec<usize> = vec![0; n_lanes];
    let mut lane_done: Vec<bool> = vec![false; n_lanes];
    let mut lane_at_barrier: Vec<bool> = vec![false; n_lanes];
    let mut lane_sync_count: Vec<u32> = vec![0; n_lanes];
    let mut lane_phis_done: Vec<bool> = vec![false; n_lanes];

    let const_val = |m: &Module, v: V, vals: &[Val]| -> Val {
        match v {
            V::Const(c) => match &m.consts_slice()[c as usize].1 {
                Const::Int(k) => Val::Scalar(*k as u32),
                Const::Float(bits) => Val::Scalar(*bits),
                Const::Half(bits) => Val::Scalar(u32::from(*bits)),
                Const::Undef => Val::Scalar(0xDEAD_BEEF),
                Const::Aggregate(fs) => {
                    let mut out = [0u32; 5];
                    for (i, &fi) in fs.iter().take(5).enumerate() {
                        if let Const::Int(k) = m.consts_slice()[fi as usize].1 {
                            out[i] = k as u32;
                        }
                    }
                    Val::Agg(out)
                }
            },
            V::Inst(id) => vals[id as usize].clone(),
            V::Global(_) => Val::LdsPtr(0),
            V::Func(_) => Val::Void,
        }
    };

    let mut steps = 0usize;
    while lane_done.iter().any(|&d| !d) {
        steps += 1;
        assert!(steps < 50_000, "evaluator exceeded step budget (infinite loop?)");

        // Release SyncThreadGroup barrier ONLY if EVERY lane in the threadgroup has reached
        // a barrier! If some lanes finished (`lane_done`) while others are waiting at a
        // `SyncThreadGroup` barrier, that is a guaranteed GPU deadlock / TDR — panic immediately!
        let any_active_running = (0..n_lanes).any(|l| !lane_done[l] && !lane_at_barrier[l]);
        if !any_active_running {
            let waiting = (0..n_lanes).filter(|&l| lane_at_barrier[l]).count();
            if waiting > 0 {
                assert_eq!(
                    waiting, n_lanes,
                    "BARRIER DEADLOCK: only {waiting}/{n_lanes} lanes reached SyncThreadGroup barrier (asymmetric barrier deletion!)"
                );
                for l in 0..n_lanes {
                    lane_at_barrier[l] = false;
                    lane_pc[l] += 1;
                }
                continue;
            }
        }

        // Advance every non-done, non-barrier lane by 1 instruction (lockstep within waves
        // so wave ops see consistent active lane values!).
        // First evaluate phis for lanes entering a fresh block.
        for l in 0..n_lanes {
            if lane_done[l] || lane_at_barrier[l] || lane_phis_done[l] {
                continue;
            }
            let blk = &m.blocks_slice()[lane_blk[l]];
            if !blk.phis.is_empty() {
                let mut phi_results: Vec<(u32, Val)> = Vec::with_capacity(blk.phis.len());
                for &pid in &blk.phis {
                    let Op::Phi(inc) = &m.insts_slice()[pid as usize].op else {
                        unreachable!()
                    };
                    let val = inc
                        .iter()
                        .find(|&&(_, pb)| pb == lane_prev[l])
                        .map(|&(v, _)| const_val(m, v, &lane_vals[l]))
                        .expect("phi missing incoming edge");
                    phi_results.push((pid, val));
                }
                for (pid, v) in phi_results {
                    lane_vals[l][pid as usize] = v;
                }
            }
            lane_phis_done[l] = true;
        }

        // Check if any active lane is about to execute a wave op; execute wave ops
        // simultaneously across active lanes in the same host wave (32 lanes per wave).
        let mut deferred_wave: Vec<(usize, u32)> = Vec::new();
        for l in 0..n_lanes {
            if lane_done[l] || lane_at_barrier[l] {
                continue;
            }
            let b = lane_blk[l];
            let blk = &m.blocks_slice()[b];
            if lane_pc[l] >= blk.body.len() {
                match blk.term.expect("block terminator") {
                    Term::Ret => lane_done[l] = true,
                    Term::Br(next) => {
                        lane_prev[l] = b;
                        lane_blk[l] = next;
                        lane_pc[l] = 0;
                        lane_phis_done[l] = false;
                    }
                    Term::CondBr(c, t, f) => {
                        let taken = const_val(m, c, &lane_vals[l]).as_bool();
                        lane_prev[l] = b;
                        lane_blk[l] = if taken { t } else { f };
                        lane_pc[l] = 0;
                        lane_phis_done[l] = false;
                    }
                }
                continue;
            }

            let id = blk.body[lane_pc[l]];
            let inst = &m.insts_slice()[id as usize];
            if let Op::Call(f, args) = &inst.op {
                let fname = m.func_name(*f);
                if fname == "dx.op.barrier" {
                    let mode = args
                        .get(1)
                        .map_or(0, |&v| const_val(m, v, &lane_vals[l]).as_u32());
                    if (mode & 1) != 0 {
                        lane_at_barrier[l] = true;
                        lane_sync_count[l] += 1;
                    } else {
                        // Pure memory fence without SyncThreadGroup: no execution rendezvous.
                        lane_pc[l] += 1;
                    }
                    continue;
                }
                if fname.starts_with("dx.op.wave") && fname != "dx.op.waveGetLaneIndex" && fname != "dx.op.waveGetLaneCount" {
                    deferred_wave.push((l, id));
                    continue;
                }
            }

            let ty = m.type_def(inst.ty);
            let out = match &inst.op {
                Op::Bin(op, a, b_op) => {
                    let va = const_val(m, *a, &lane_vals[l]).as_u32();
                    let vb = const_val(m, *b_op, &lane_vals[l]).as_u32();
                    if *ty == TypeDef::Float {
                        let fa = f32::from_bits(va);
                        let fb = f32::from_bits(vb);
                        let res = match op {
                            Bin::Add => fa + fb,
                            Bin::Sub => fa - fb,
                            Bin::Mul => fa * fb,
                            Bin::SDiv => fa / fb,
                            _ => panic!("unsupported float binop {op:?}"),
                        };
                        Val::Scalar(res.to_bits())
                    } else {
                        let bits = match *ty {
                            TypeDef::Int(b) => b,
                            _ => 32,
                        };
                        let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
                        let ua = va & mask;
                        let ub = vb & mask;
                        let r = match op {
                            Bin::Add => ua.wrapping_add(ub),
                            Bin::Sub => ua.wrapping_sub(ub),
                            Bin::Mul => ua.wrapping_mul(ub),
                            Bin::UDiv => if ub == 0 { 0 } else { ua / ub },
                            Bin::SDiv => if ub == 0 { 0 } else { ((ua as i32).wrapping_div(ub as i32)) as u32 },
                            Bin::URem => if ub == 0 { 0 } else { ua % ub },
                            Bin::Shl => ua.wrapping_shl(ub & 31),
                            Bin::LShr => ua.wrapping_shr(ub & 31),
                            Bin::AShr => ((ua as i32).wrapping_shr(ub & 31)) as u32,
                            Bin::And => ua & ub,
                            Bin::Or => ua | ub,
                            Bin::Xor => ua ^ ub,
                        };
                        Val::Scalar(r & mask)
                    }
                }
                Op::Cast(cast, x) => {
                    let vx = const_val(m, *x, &lane_vals[l]).as_u32();
                    let src_ty = m.type_def(m.type_of(*x));
                    let r = match cast {
                        Cast::Bitcast => vx,
                        Cast::Trunc => match *ty {
                            TypeDef::Int(b) if b < 32 => vx & ((1u32 << b) - 1),
                            _ => vx,
                        },
                        Cast::ZExt => match *src_ty {
                            TypeDef::Int(b) if b < 32 => vx & ((1u32 << b) - 1),
                            _ => vx,
                        },
                        Cast::SExt => match *src_ty {
                            TypeDef::Int(b) if b < 32 => {
                                let shift = 32 - b;
                                (((vx << shift) as i32) >> shift) as u32
                            }
                            _ => vx,
                        },
                        Cast::UiToFp => (vx as f32).to_bits(),
                        Cast::SiToFp => ((vx as i32) as f32).to_bits(),
                        Cast::FpToUi => f32::from_bits(vx) as u32,
                        Cast::FpToSi => (f32::from_bits(vx) as i32) as u32,
                        _ => panic!("unsupported cast {cast:?}"),
                    };
                    Val::Scalar(r)
                }
                Op::Cmp(p, a, b_op) => {
                    let va = const_val(m, *a, &lane_vals[l]).as_u32();
                    let vb = const_val(m, *b_op, &lane_vals[l]).as_u32();
                    let src_ty = m.type_def(m.type_of(*a));
                    let res = if *src_ty == TypeDef::Float {
                        let fa = f32::from_bits(va);
                        let fb = f32::from_bits(vb);
                        let ord = !fa.is_nan() && !fb.is_nan();
                        match *p {
                            pred::OEQ => ord && fa == fb,
                            pred::OGT => ord && fa > fb,
                            pred::OGE => ord && fa >= fb,
                            pred::OLT => ord && fa < fb,
                            pred::OLE => ord && fa <= fb,
                            pred::ORD => ord,
                            pred::UNO => !ord,
                            pred::UEQ => !ord || fa == fb,
                            pred::UGT => !ord || fa > fb,
                            pred::UGE => !ord || fa >= fb,
                            pred::ULT => !ord || fa < fb,
                            pred::ULE => !ord || fa <= fb,
                            pred::UNE => !ord || fa != fb,
                            _ => panic!("unsupported fcmp {p}"),
                        }
                    } else {
                        let bits = match *src_ty {
                            TypeDef::Int(b) => b,
                            _ => 32,
                        };
                        let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
                        let ua = va & mask;
                        let ub = vb & mask;
                        let sa = if bits < 32 {
                            ((ua << (32 - bits)) as i32) >> (32 - bits)
                        } else {
                            ua as i32
                        };
                        let sb = if bits < 32 {
                            ((ub << (32 - bits)) as i32) >> (32 - bits)
                        } else {
                            ub as i32
                        };
                        match *p {
                            pred::EQ => ua == ub,
                            pred::NE => ua != ub,
                            pred::IUGT => ua > ub,
                            pred::IUGE => ua >= ub,
                            pred::IULT => ua < ub,
                            pred::IULE => ua <= ub,
                            pred::SGT => sa > sb,
                            pred::SGE => sa >= sb,
                            pred::SLT => sa < sb,
                            pred::SLE => sa <= sb,
                            _ => panic!("unsupported icmp {p}"),
                        }
                    };
                    Val::Scalar(u32::from(res))
                }
                Op::Select(c, t, f) => {
                    if const_val(m, *c, &lane_vals[l]).as_bool() {
                        const_val(m, *t, &lane_vals[l])
                    } else {
                        const_val(m, *f, &lane_vals[l])
                    }
                }
                Op::Extract(agg, idx) => match const_val(m, *agg, &lane_vals[l]) {
                    Val::Agg(arr) => Val::Scalar(arr[*idx as usize]),
                    other => panic!("extract on {other:?}"),
                },
                Op::Gep(_, ptr, idxs) => {
                    let base = const_val(m, *ptr, &lane_vals[l]).as_lds();
                    let off = const_val(m, *idxs.last().unwrap(), &lane_vals[l]).as_u32();
                    Val::LdsPtr(base.wrapping_add(off))
                }
                Op::Load(ptr) => {
                    let ix = const_val(m, *ptr, &lane_vals[l]).as_lds() as usize;
                    assert!(
                        ix < lds.len(),
                        "LDS OOB READ at index {ix} (lds_dwords={})!",
                        lds.len()
                    );
                    Val::Scalar(lds[ix])
                }
                Op::Store(ptr, val) => {
                    let ix = const_val(m, *ptr, &lane_vals[l]).as_lds() as usize;
                    assert!(
                        ix < lds.len(),
                        "LDS OOB WRITE at index {ix} (lds_dwords={})!",
                        lds.len()
                    );
                    lds[ix] = const_val(m, *val, &lane_vals[l]).as_u32();
                    Val::Void
                }
                Op::AtomicRmw(rmw, ptr, val) => {
                    let ix = const_val(m, *ptr, &lane_vals[l]).as_lds() as usize;
                    assert!(ix < lds.len(), "LDS OOB ATOMIC at {ix}");
                    let old = lds[ix];
                    let v = const_val(m, *val, &lane_vals[l]).as_u32();
                    lds[ix] = match rmw {
                        Rmw::Xchg => v,
                        Rmw::Add => old.wrapping_add(v),
                        Rmw::Sub => old.wrapping_sub(v),
                        Rmw::And => old & v,
                        Rmw::Or => old | v,
                        Rmw::Xor => old ^ v,
                        Rmw::Max => (old as i32).max(v as i32) as u32,
                        Rmw::Min => (old as i32).min(v as i32) as u32,
                        Rmw::UMax => old.max(v),
                        Rmw::UMin => old.min(v),
                    };
                    Val::Scalar(old)
                }
                Op::Call(f, args) => {
                    let full = m.func_name(*f);
                    let short = full.strip_prefix("dx.op.").unwrap_or(full);
                    match short {
                        "threadId.i32" => {
                            let d = const_val(m, args[1], &lane_vals[l]).as_u32();
                            Val::Scalar(if d == 0 {
                                env.group_id[0] * (n_lanes as u32) + (l as u32)
                            } else {
                                env.group_id[d as usize % 3]
                            })
                        }
                        "groupId.i32" => {
                            let d = const_val(m, args[1], &lane_vals[l]).as_u32();
                            Val::Scalar(env.group_id[d as usize % 3])
                        }
                        "threadIdInGroup.i32" | "flattenedThreadIdInGroup.i32" => {
                            Val::Scalar(l as u32)
                        }
                        "waveGetLaneIndex" => Val::Scalar((l % 32) as u32),
                        "waveGetLaneCount" => Val::Scalar(32),
                        "binary.i32" => {
                            let op = const_val(m, args[0], &lane_vals[l]).as_u32();
                            let a = const_val(m, args[1], &lane_vals[l]).as_u32();
                            let b = const_val(m, args[2], &lane_vals[l]).as_u32();
                            let r = match op {
                                37 => (a as i32).max(b as i32) as u32,
                                38 => (a as i32).min(b as i32) as u32,
                                39 => a.max(b),
                                40 => a.min(b),
                                _ => panic!("unsupported binary.i32 op {op}"),
                            };
                            Val::Scalar(r)
                        }
                        "tertiary.i32" => {
                            let op = const_val(m, args[0], &lane_vals[l]).as_u32();
                            let w = const_val(m, args[1], &lane_vals[l]).as_u32() & 31;
                            let o = const_val(m, args[2], &lane_vals[l]).as_u32() & 31;
                            let a = const_val(m, args[3], &lane_vals[l]).as_u32();
                            let r = if w == 0 {
                                0
                            } else if op == 52 {
                                if w + o < 32 {
                                    (a << (32 - (w + o))) >> (32 - w)
                                } else {
                                    a >> o
                                }
                            } else if w + o < 32 {
                                (((a << (32 - (w + o))) as i32) >> (32 - w)) as u32
                            } else {
                                ((a as i32) >> o) as u32
                            };
                            Val::Scalar(r)
                        }
                        "createHandleFromBinding" => {
                            let Val::Agg(bind) = const_val(m, args[1], &lane_vals[l]) else {
                                panic!("bad ResBind")
                            };
                            let first = bind[0];
                            let space = bind[2];
                            let class = bind[3] as u8;
                            let is_sys_srv = class == 0
                                && space == ROOT_CBV_SPACE
                                && (first == u32::from(SLOT_TABLES)
                                    || first == u32::from(SLOT_SHIFTS));
                            // CRITICAL: Title root SRV gets 4B-aligned base `0x1004`!
                            // Any illegal upgrade to align=8/16 triggers an immediate fault!
                            let base_addr = if class == 0 && !is_sys_srv { 0x1004 } else { 0x2000 };
                            Val::Handle(HandleDesc {
                                kind: class,
                                slot: first,
                                space,
                                base_addr,
                            })
                        }
                        "createHandleFromHeap" => {
                            let idx = const_val(m, args[1], &lane_vals[l]).as_u32();
                            Val::Handle(HandleDesc {
                                kind: 10,
                                slot: idx % 16,
                                space: 0,
                                base_addr: 0x2000,
                            })
                        }
                        "annotateHandle" => {
                            let mut h = const_val(m, args[1], &lane_vals[l]).as_handle();
                            let Val::Agg(props) = const_val(m, args[2], &lane_vals[l]) else {
                                panic!("bad props")
                            };
                            if h.kind == 10 && (props[0] & 0x1000) != 0 {
                                h.kind = 11;
                            }
                            Val::Handle(h)
                        }
                        "cbufferLoadLegacy.i32" | "cbufferLoadLegacy.f32" => {
                            let h = const_val(m, args[1], &lane_vals[l]).as_handle();
                            let row = const_val(m, args[2], &lane_vals[l]).as_u32() as usize;
                            let rows = env
                                .cbufs
                                .get(&(h.slot, h.space))
                                .expect("missing cbuf");
                            let r = rows[row % rows.len()];
                            Val::Agg([r[0], r[1], r[2], r[3], 0])
                        }
                        "rawBufferLoad.i32" | "rawBufferLoad.f32" => {
                            let h = const_val(m, args[1], &lane_vals[l]).as_handle();
                            let byte_off = const_val(m, args[2], &lane_vals[l]).as_u32();
                            let mask = const_val(m, args[4], &lane_vals[l]).as_u32();
                            let align = const_val(m, args[5], &lane_vals[l]).as_u32();
                            assert!(
                                align >= 1 && align.is_power_of_two(),
                                "invalid align {align}"
                            );
                            assert_eq!(
                                (h.base_addr.wrapping_add(byte_off)) % align,
                                0,
                                "RAW BUFFER LOAD ALIGNMENT FAULT: handle={h:?} off={byte_off:#x} align={align}"
                            );
                            let buf = buffers
                                .get(&(h.kind, h.slot, h.space))
                                .expect("missing raw buffer");
                            let mut out = [0u32; 5];
                            for lane_i in 0..4u32 {
                                if (mask & (1 << lane_i)) != 0 {
                                    let b_addr = byte_off.wrapping_add(lane_i * 4);
                                    let dw = ((b_addr / 4) as usize) % buf.len();
                                    out[lane_i as usize] = buf[dw];
                                }
                            }
                            Val::Agg(out)
                        }
                        "rawBufferStore.i32" | "rawBufferStore.f32" => {
                            let h = const_val(m, args[1], &lane_vals[l]).as_handle();
                            let byte_off = const_val(m, args[2], &lane_vals[l]).as_u32();
                            let mask = const_val(m, args[8], &lane_vals[l]).as_u32();
                            let align = const_val(m, args[9], &lane_vals[l]).as_u32();
                            assert!(
                                align >= 1 && align.is_power_of_two(),
                                "invalid store align {align}"
                            );
                            assert_eq!(
                                (h.base_addr.wrapping_add(byte_off)) % align,
                                0,
                                "RAW BUFFER STORE ALIGNMENT FAULT: handle={h:?} off={byte_off:#x} align={align}"
                            );
                            let buf = buffers
                                .get_mut(&(h.kind, h.slot, h.space))
                                .expect("missing raw uav");
                            for lane_i in 0..4u32 {
                                if (mask & (1 << lane_i)) != 0 {
                                    let b_addr = byte_off.wrapping_add(lane_i * 4);
                                    let dw = ((b_addr / 4) as usize) % buf.len();
                                    buf[dw] = const_val(m, args[4 + lane_i as usize], &lane_vals[l])
                                        .as_u32();
                                }
                            }
                            Val::Void
                        }
                        other => panic!("unsupported dx.op.{other} in evaluator"),
                    }
                }
                other => panic!("unsupported op {other:?}"),
            };
            lane_vals[l][id as usize] = out;
            lane_pc[l] += 1;
        }

        // Execute deferred wave ops across each 32-lane host wave at the same `(block, inst)`.
        if !deferred_wave.is_empty() {
            for wave_id in 0..n_lanes.div_ceil(32) {
                let lo = wave_id * 32;
                let hi = (lo + 32).min(n_lanes);
                let wave_lanes: Vec<(usize, u32)> = deferred_wave
                    .iter()
                    .copied()
                    .filter(|&(l, _)| l >= lo && l < hi)
                    .collect();
                if wave_lanes.is_empty() {
                    continue;
                }
                // Group by instruction id (divergent lanes may be at different PCs).
                let mut by_id: HashMap<u32, Vec<usize>> = HashMap::new();
                for (l, id) in wave_lanes {
                    by_id.entry(id).or_default().push(l);
                }
                for (id, active) in by_id {
                    let Op::Call(f, args) = &m.insts_slice()[id as usize].op else {
                        unreachable!()
                    };
                    let short = m
                        .func_name(*f)
                        .strip_prefix("dx.op.")
                        .unwrap_or(m.func_name(*f));
                    let first_l = *active.iter().min().unwrap();
                    let result = if short.starts_with("waveReadLaneFirst.") {
                        const_val(m, args[1], &lane_vals[first_l])
                    } else if short.starts_with("waveActiveAllEqual.") {
                        let v0 = const_val(m, args[1], &lane_vals[first_l]).as_u32();
                        let all_eq = if short == "waveActiveAllEqual.f32"
                            || short == "waveActiveAllEqual.f64"
                        {
                            let f0 = f32::from_bits(v0);
                            !f0.is_nan()
                                && active.iter().all(|&l| {
                                    let fl = f32::from_bits(
                                        const_val(m, args[1], &lane_vals[l]).as_u32(),
                                    );
                                    fl == f0
                                })
                        } else if short == "waveActiveAllEqual.f16" {
                            let h_to_f32 = |bits: u32| -> f32 {
                                let h = (bits & 0xFFFF) as u16;
                                let sign = u32::from(h >> 15);
                                let exp = u32::from((h >> 10) & 0x1F);
                                let mant = u32::from(h & 0x3FF);
                                if exp == 0x1F {
                                    if mant != 0 {
                                        f32::NAN
                                    } else if sign != 0 {
                                        f32::NEG_INFINITY
                                    } else {
                                        f32::INFINITY
                                    }
                                } else if exp == 0 {
                                    if mant == 0 {
                                        f32::from_bits(sign << 31)
                                    } else {
                                        let v = (mant as f32) * (2.0f32).powi(-24);
                                        if sign != 0 { -v } else { v }
                                    }
                                } else {
                                    f32::from_bits((sign << 31) | ((exp + 112) << 23) | (mant << 13))
                                }
                            };
                            let f0 = h_to_f32(v0);
                            !f0.is_nan()
                                && active.iter().all(|&l| {
                                    h_to_f32(const_val(m, args[1], &lane_vals[l]).as_u32()) == f0
                                })
                        } else {
                            active
                                .iter()
                                .all(|&l| const_val(m, args[1], &lane_vals[l]).as_u32() == v0)
                        };
                        Val::Scalar(u32::from(all_eq))
                    } else if short == "waveActiveAllTrue" {
                        let all_t = active
                            .iter()
                            .all(|&l| const_val(m, args[1], &lane_vals[l]).as_bool());
                        Val::Scalar(u32::from(all_t))
                    } else if short == "waveActiveAnyTrue" {
                        let any_t = active
                            .iter()
                            .any(|&l| const_val(m, args[1], &lane_vals[l]).as_bool());
                        Val::Scalar(u32::from(any_t))
                    } else if short.starts_with("waveActiveBit.") {
                        let op = const_val(m, args[2], &lane_vals[first_l]).as_u32();
                        let mut acc = const_val(m, args[1], &lane_vals[first_l]).as_u32();
                        for &l in active.iter().skip(1) {
                            let v = const_val(m, args[1], &lane_vals[l]).as_u32();
                            acc = match op {
                                0 => acc & v,
                                1 => acc | v,
                                2 => acc ^ v,
                                _ => panic!("unsupported waveActiveBit op {op}"),
                            };
                        }
                        Val::Scalar(acc)
                    } else if short == "waveActiveOp.i32" {
                        let op = const_val(m, args[2], &lane_vals[first_l]).as_u32();
                        let sop = const_val(m, args[3], &lane_vals[first_l]).as_u32();
                        let mut acc = const_val(m, args[1], &lane_vals[first_l]).as_u32();
                        for &l in active.iter().skip(1) {
                            let v = const_val(m, args[1], &lane_vals[l]).as_u32();
                            acc = match (op, sop) {
                                (0, _) => acc.wrapping_add(v),
                                (2, 1) => acc.min(v),
                                (2, 0) => (acc as i32).min(v as i32) as u32,
                                (3, 1) => acc.max(v),
                                (3, 0) => (acc as i32).max(v as i32) as u32,
                                _ => panic!("unsupported waveActiveOp ({op}, {sop})"),
                            };
                        }
                        Val::Scalar(acc)
                    } else {
                        panic!("unsupported wave op {short}");
                    };
                    for l in active {
                        lane_vals[l][id as usize] = result.clone();
                        lane_pc[l] += 1;
                    }
                }
            }
        }
    }

    assert!(
        lane_sync_count.iter().all(|&c| c == lane_sync_count[0]),
        "BARRIER MISMATCH: lanes executed different SyncThreadGroup counts: {lane_sync_count:?}"
    );

    let mut uav_out: Vec<((u8, u32, u32), Vec<u32>)> = buffers
        .into_iter()
        .filter(|((k, _, _), _)| *k == 1 || *k == 11)
        .collect();
    uav_out.sort_by_key(|(k, _)| *k);
    uav_out
}

// ---------------------------------------------------------------------------
// 4 Realistic Synthetic Shader Archetypes (100% Clean-Room)
// ---------------------------------------------------------------------------

/// Archetype 1: Clustered Deferred Lighting PS
/// - High VGPR live-value pressure (~105 live regs -> hovers above 96-VGPR cliff)
/// - Repeated loop-invariant descriptor & `SLOT_SHIFTS` (`t253`) loads
/// - Contiguous `+4` scalar `rawBufferLoad`s off a 16B-aligned loop induction phi
/// - Complementary guarded selects & redundant tile-index masks/bounds checks
fn build_clustered_deferred_lighting_ps() -> Module {
    let mut b = Builder::new(None, 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k8 = b.m.i32(8);
    let k12 = b.m.i32(12);
    let k16 = b.m.i32(16);
    let iu = b.m.undef(b.t_i32);

    let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
    let uav_out = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let tid = b.tid(e, 0);
    let gid = b.gid(e, 0);
    let cb0 = b.cbuf_load_i32(e, cb, k0);
    let light_cnt_raw = b.m.extract(e, cb0, 0);
    let k3 = b.m.i32(3);
    let light_cnt = b.m.bin(e, Bin::And, light_cnt_raw, k3);
    let light_cnt = b.m.bin(e, Bin::Add, light_cnt, k1); // 1..=4 lights

    // Stage 1: Materialize 18 cheap uniform handles/offsets/sysvals early in entry
    // that remain live across the high-pressure lighting accumulator span (modeling
    // G-buffer + shadow + BRDF descriptors & tile address constants hovering above the
    // 96-VGPR Wave32 occupancy cliff!).
    let mut early_cheap: Vec<V> = Vec::new();
    for s in 0..16u32 {
        let kc = b.m.i32(s * 16);
        let h_early = b.handle_binding(e, (s % 4) as u32, ROOT_CBV_SPACE, 2, k0, false);
        let addr_c = b.m.bin(e, Bin::Add, gid, kc);
        let _ = h_early;
        early_cheap.push(addr_c);
    }

    // Create ~76 genuinely live working accumulators (surface normal, albedo, F0,
    // irradiance SH, specular probes) + 16 early cheap addresses so baseline peak
    // pressure hovers at ~108 VGPRs (above the 96-VGPR Wave32 occupancy cliff!).
    let srv_gbuf = b.handle_heap(e, k0, false, false);
    let base_pix = b.m.bin(e, Bin::Shl, tid, k4);
    let mut live_regs: Vec<V> = Vec::with_capacity(76);
    for i in 0..19u32 {
        let off = b.m.i32(i * 16);
        let addr = b.m.bin(e, Bin::Add, base_pix, off);
        let ld = b.raw_load_f32(e, srv_gbuf, addr, 15, 4);
        for c in 0..4u32 {
            live_regs.push(b.m.extract(e, ld, c));
        }
    }

    // Loop over cluster lights: tests DESCHOIST (`SLOT_SHIFTS` + `createHandleFromBinding`),
    // `tz32` loop-phi alignment (`phi(0, off + 16)` -> align=16) + v4 scalar load coalescing,
    // and integer range / complementary guarded select elimination.
    let hdr = b.m.new_block();
    let exit = b.m.new_block();
    b.m.terminate(e, Term::Br(hdr));

    let i_phi = b.m.phi(hdr, b.t_i32);
    let off_phi = b.m.phi(hdr, b.t_i32);
    let acc_phi = b.m.phi(hdr, b.t_i32);

    // Loop-invariant binding handle (with redundant nonUniformIndex=true) + SLOT_SHIFTS load.
    let t253 = b.handle_binding(hdr, u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0, k0, true);
    let shift_off = b.m.bin(hdr, Bin::Shl, gid, k4);
    let shift_ld = b.raw_load_i32(hdr, t253, shift_off, 1, 4);
    let shift_v = b.m.extract(hdr, shift_ld, 0);

    // 4 contiguous scalar rawBufferLoads on heap SRV at loop-phi 16B-aligned offset
    // clamped with Cesium's standard `UMin(off, 0x7fff_ffc0)` signed-32-bit guard!
    let light_srv = b.handle_heap(hdr, k1, false, false);
    let k_raw_cap = b.m.i32(0x7fff_ffc0);
    let off_clamped = b.umin(hdr, off_phi, k_raw_cap);
    let o0 = off_clamped;
    let o1 = b.m.bin(hdr, Bin::Or, off_clamped, k4);
    let o2 = b.m.bin(hdr, Bin::Or, off_clamped, k8);
    let o3 = b.m.bin(hdr, Bin::Or, off_clamped, k12);
    let l0 = b.raw_load_i32(hdr, light_srv, o0, 1, 4);
    let l1 = b.raw_load_i32(hdr, light_srv, o1, 1, 4);
    let l2 = b.raw_load_i32(hdr, light_srv, o2, 1, 4);
    let l3 = b.raw_load_i32(hdr, light_srv, o3, 1, 4);
    let w0 = b.m.extract(hdr, l0, 0);
    let w1 = b.m.extract(hdr, l1, 0);
    let w2 = b.m.extract(hdr, l2, 0);
    let w3 = b.m.extract(hdr, l3, 0);

    // Complementary guarded select + redundant UMin/bitmask on cluster tile index.
    let k255 = b.m.i32(255);
    let k511 = b.m.i32(511);
    let tile_lo = b.m.bin(hdr, Bin::And, w0, k255); // [0, 255]
    let tile_clamped = b.umin(hdr, tile_lo, k511); // redundant: <= 255 <= 511!
    let tile_remask = b.m.bin(hdr, Bin::And, tile_clamped, k511); // redundant mask!
    let cmp_lt = b.m.cmp(hdr, pred::IULT, w1, k16);
    let cmp_ge = b.m.cmp(hdr, pred::IUGE, w1, k16);
    let inner_sel = b.m.select(hdr, cmp_ge, w2, w3); // dead false arm when outer is false!
    let outer_sel = b.m.select(hdr, cmp_lt, tile_remask, inner_sel);

    let step = b.m.bin(hdr, Bin::Add, w3, shift_v);
    let step = b.m.bin(hdr, Bin::Add, step, outer_sel);
    let acc_next = b.m.bin(hdr, Bin::Add, acc_phi, step);
    let i_next = b.m.bin(hdr, Bin::Add, i_phi, k1);
    let off_next = b.m.bin(hdr, Bin::Add, off_phi, k16);
    let cont = b.m.cmp(hdr, pred::IULT, i_next, light_cnt);
    b.m.terminate(hdr, Term::CondBr(cont, hdr, exit));
    b.m.set_phi(i_phi, vec![(k0, e), (i_next, hdr)]);
    b.m.set_phi(off_phi, vec![(k0, e), (off_next, hdr)]);
    b.m.set_phi(acc_phi, vec![(k0, e), (acc_next, hdr)]);

    // Combine all 84 live float regs + early cheap addresses in exit (so all were live!).
    let mut f_sum = live_regs[0];
    for &fv in &live_regs[1..] {
        f_sum = b.m.bin(exit, Bin::Add, f_sum, fv);
    }
    let f_bits = b.m.cast(exit, Cast::Bitcast, f_sum, b.t_i32);
    let mut final_i = b.m.bin(exit, Bin::Xor, acc_next, f_bits);
    for &ec in &early_cheap {
        final_i = b.m.bin(exit, Bin::Add, final_i, ec);
    }
    let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
    b.raw_store_i32(exit, uav_out, out_off, [final_i, iu, iu, iu], 1, 4);
    b.m.terminate(exit, Term::Ret);
    b.m
}

/// Archetype 2: Wave64-on-Wave32 Compute Tile/Shadow Shader
/// - `[numthreads(64, 1, 1)]` with 256-dword LDS
/// - Redundant LDS bounds clamps (`UMin(tid * 2, 255)`, `Select(neigh < 128, neigh, 0)`, `And(neigh, 255)`)
///   that baseline `opt.rs` (only knowing `tid <= 1023`) cannot remove, while `LDSRANGE`
///   proves `tid <= 63` from `[numthreads(64, 1, 1)]` and removes them!
/// - Cross-half `GroupUniform` LDS exchange (`exchange_halves` pattern)
/// - Uniform wave reductions (`waveReadLaneFirst`, `waveActiveAllEqual`, `waveActiveAllTrue`)
/// - Adjacent mergeable fences (`barrier(8)` + `barrier(2)`) and redundant duplicate/trailing `barrier(9)`
fn build_wave64_tile_shadow_cs() -> Module {
    let mut b = Builder::new(Some([64, 1, 1]), 256);
    let e = b.entry;
    let lds = b.lds.unwrap();
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k5 = b.m.i32(5);
    let k128 = b.m.i32(128);
    let k255 = b.m.i32(255);
    let iu = b.m.undef(b.t_i32);

    let tid = b.tid_flat(e); // [0, 63] proven by `[numthreads(64, 1, 1)]`!
    let gid = b.gid(e, 0);
    let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let cb_row = b.cbuf_load_i32(e, cb, k1);
    let tile_hdr = b.m.extract(e, cb_row, 0); // GroupUniform!
    let tile_hdr_u = b.m.bin(e, Bin::Xor, tile_hdr, gid); // GroupUniform!

    // Redundant wave ops on GroupUniform values.
    let w_first = b.wave_read_first(e, tile_hdr_u);
    let w_eq = b.wave_all_equal(e, tile_hdr_u);
    let w_cond = b.m.cmp(e, pred::NE, tile_hdr_u, k0);
    let w_all_t = b.wave_all_true(e, w_cond);
    let w_pick = b.m.select(e, w_all_t, w_first, k1);
    let w_pick2 = b.m.select(e, w_eq, w_pick, k0);

    // Cross-half wave64-on-wave32 LDS exchange on GroupUniform `w_pick2`!
    let pair = b.m.i32(200);
    let half = b.m.bin(e, Bin::LShr, tid, k5);
    let ex_idx = b.m.bin(e, Bin::Add, pair, half);
    let ex_ptr = b.m.element(e, lds, ex_idx);
    b.m.store(e, ex_ptr, w_pick2);
    b.barrier(e, 9); // Exchange sync
    let pair1 = b.m.bin(e, Bin::Add, pair, k1);
    let p0 = b.m.element(e, lds, pair);
    let p1 = b.m.element(e, lds, pair1);
    let ex_lo = b.m.load(e, p0);
    let ex_hi = b.m.load(e, p1);
    let ex_mix = b.m.bin(e, Bin::Add, ex_lo, ex_hi);

    // Redundant LDS clamps on `tid * 2` (`<= 126 < 256`) where baseline only knows `<= 2046`!
    let tid2 = b.m.bin(e, Bin::Shl, tid, k1);
    let idx_umin = b.umin(e, tid2, k255);
    let ptr_w = b.m.element(e, lds, idx_umin);
    let val_w = b.m.bin(e, Bin::Add, tid, ex_mix);
    b.m.store(e, ptr_w, val_w);

    // Real RAW sync barrier + redundant duplicate barrier right after it!
    b.barrier(e, 9);
    b.barrier(e, 9); // Redundant consecutive duplicate!

    // Neighbor read with redundant Select-clamp and And-mask!
    let neigh_raw = b.m.bin(e, Bin::Xor, tid, k1);
    let neigh = b.m.bin(e, Bin::Shl, neigh_raw, k1); // [0, 126]
    let cmp_ib = b.m.cmp(e, pred::IULT, neigh, k128);
    let idx_sel = b.m.select(e, cmp_ib, neigh, k0); // Redundant select clamp!
    let idx_and = b.m.bin(e, Bin::And, idx_sel, k255); // Redundant mask!
    let ptr_r = b.m.element(e, lds, idx_and);
    let loaded = b.m.load(e, ptr_r);

    // Trailing hazard-free post-read TGSM barrier (no LDS writes follow!)
    b.barrier(e, 9);

    // Adjacent compatible memory fences separated only by pure ALU!
    b.barrier(e, 8); // TGSMFence (also hazard-free)
    let out_val = b.m.bin(e, Bin::Add, loaded, w_pick2);
    b.barrier(e, 2); // UAVFenceGlobal (kept because UAV store follows; merged with above)

    let out_off = b.m.bin(e, Bin::Shl, tid, k4);
    b.raw_store_i32(e, uav, out_off, [out_val, iu, iu, iu], 1, 4);
    b.m.terminate(e, Term::Ret);
    b.m
}

/// Archetype 3: Ray-Query / RT Compute Shader
/// - Loop-invariant handles + `SLOT_SHIFTS` (`t253`) inside BVH traversal loop
/// - Loop-phi 16B-aligned scalar raw loads on heap SRV (upgraded to v4, align=16)
/// - Title root SRV (`root_srv_handle(0)`) at 16B-aligned offset (MUST stay align=4!)
/// - Integer wrap-check elimination (`(a + b) < a`), shift round-trips, undemanded bit ops
fn build_ray_query_rt_cs() -> Module {
    let mut b = Builder::new(Some([32, 1, 1]), 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k3 = b.m.i32(3);
    let k4 = b.m.i32(4);
    let k8 = b.m.i32(8);
    let k12 = b.m.i32(12);
    let k16 = b.m.i32(16);
    let iu = b.m.undef(b.t_i32);

    let tid = b.tid_flat(e); // [0, 31]
    let gid = b.gid(e, 0);
    let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let cb0 = b.cbuf_load_i32(e, cb, k0);
    let cb0_0 = b.m.extract(e, cb0, 0);
    let steps = b.m.bin(e, Bin::And, cb0_0, k3);
    let steps = b.m.bin(e, Bin::Add, steps, k1); // 1..=4 steps

    let hdr = b.m.new_block();
    let exit = b.m.new_block();
    b.m.terminate(e, Term::Br(hdr));

    let i_phi = b.m.phi(hdr, b.t_i32);
    let node_off = b.m.phi(hdr, b.t_i32); // 0, 16, 32, ... -> tz32 == 4!
    let hit_acc = b.m.phi(hdr, b.t_i32);

    // Loop-invariant handles inside BVH loop (DESCHOIST target).
    let bvh_heap = b.handle_heap(hdr, k0, false, false);
    let title_srv = b.handle_binding(hdr, 0, ROOT_CBV_SPACE, 0, k0, false); // TITLE ROOT SRV!
    let t253 = b.handle_binding(hdr, u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0, k0, true);
    let sh_off = b.m.bin(hdr, Bin::Shl, gid, k4);
    let sh_ld = b.raw_load_i32(hdr, t253, sh_off, 1, 4);
    let sh_v = b.m.extract(hdr, sh_ld, 0);

    // 4 contiguous scalar loads on heap SRV at 16B-aligned loop-phi offset
    // clamped with Cesium's standard `UMin(node_off, 0x7fff_ffc0)` -> v4 align=16!
    let k_raw_cap = b.m.i32(0x7fff_ffc0);
    let node_clamped = b.umin(hdr, node_off, k_raw_cap);
    let p0 = b.raw_load_i32(hdr, bvh_heap, node_clamped, 1, 4);
    let off4 = b.m.bin(hdr, Bin::Add, node_clamped, k4);
    let off8 = b.m.bin(hdr, Bin::Add, node_clamped, k8);
    let off12 = b.m.bin(hdr, Bin::Add, node_clamped, k12);
    let p1 = b.raw_load_i32(hdr, bvh_heap, off4, 1, 4);
    let p2 = b.raw_load_i32(hdr, bvh_heap, off8, 1, 4);
    let p3 = b.raw_load_i32(hdr, bvh_heap, off12, 1, 4);
    let d0 = b.m.extract(hdr, p0, 0);
    let d1 = b.m.extract(hdr, p1, 0);
    let d2 = b.m.extract(hdr, p2, 0);
    let d3 = b.m.extract(hdr, p3, 0);

    // Title root SRV load at 16B-aligned `node_off`: MUST STAY `align=4` (verified by 0x1004 base!).
    let t_ld = b.raw_load_i32(hdr, title_srv, node_off, 15, 4);
    let t0 = b.m.extract(hdr, t_ld, 0);

    // Integer range / known-bits / wrap-check / shift-chain / undemanded-bits simplifications:
    let k255 = b.m.i32(255);
    let masked = b.ubfe(hdr, 8, 0, d0); // [0, 255]
    let sh_up = b.m.bin(hdr, Bin::Shl, masked, k4);
    let sh_rt = b.m.bin(hdr, Bin::LShr, sh_up, k4); // round-trip == masked!
    let sum_small = b.m.bin(hdr, Bin::Add, sh_rt, tid); // max 255 + 31 = 286 (cannot wrap!)
    let wrapped = b.m.cmp(hdr, pred::IULT, sum_small, sh_rt); // ALWAYS false!
    let no_wrap_sel = b.m.select(hdr, wrapped, k0, sum_small);

    // High-bit `or` completely undemanded before low-8-bit `and` / `trunc`:
    let k_hi = b.m.i32(0xFF00_0000);
    let noisy = b.m.bin(hdr, Bin::Or, d1, k_hi);
    let low8 = b.m.bin(hdr, Bin::And, noisy, k255);

    let mix = b.m.bin(hdr, Bin::Xor, d2, d3);
    let mix = b.m.bin(hdr, Bin::Add, mix, t0);
    let mix = b.m.bin(hdr, Bin::Add, mix, no_wrap_sel);
    let mix = b.m.bin(hdr, Bin::Add, mix, low8);
    let mix = b.m.bin(hdr, Bin::Add, mix, sh_v);

    let hit_next = b.m.bin(hdr, Bin::Add, hit_acc, mix);
    let i_next = b.m.bin(hdr, Bin::Add, i_phi, k1);
    let off_next = b.m.bin(hdr, Bin::Add, node_off, k16);
    let cont = b.m.cmp(hdr, pred::IULT, i_next, steps);
    b.m.terminate(hdr, Term::CondBr(cont, hdr, exit));
    b.m.set_phi(i_phi, vec![(k0, e), (i_next, hdr)]);
    b.m.set_phi(node_off, vec![(k0, e), (off_next, hdr)]);
    b.m.set_phi(hit_acc, vec![(k0, e), (hit_next, hdr)]);

    let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
    b.raw_store_i32(exit, uav, out_off, [hit_next, iu, iu, iu], 1, 4);
    b.m.terminate(exit, Term::Ret);
    b.m
}

/// Archetype 4: G-Buffer / Cutout PS
/// - Packed material integer address math (`zext(trunc)`, redundant `UMin`/`UMax`, masks)
/// - Complementary & shift-propagated guarded selects (including IEEE-754 float `-0.0` / `NaN`!)
/// - Contiguous scalar raw buffer attribute loads at 8B/16B aligned offsets
fn build_gbuffer_cutout_ps() -> Module {
    let mut b = Builder::new(None, 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k8 = b.m.i32(8);
    let k12 = b.m.i32(12);
    let k255 = b.m.i32(255);
    let k1023 = b.m.i32(1023);
    let k65535 = b.m.i32(65535);
    let iu = b.m.undef(b.t_i32);

    let tid = b.tid(e, 0);
    let k2 = b.m.i32(2);
    let srv_mat = b.handle_heap(e, k2, false, false);
    let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

    // 4 contiguous scalar raw loads at 16B-aligned pixel offset -> coalesced v4 align=16!
    let tid_m = b.m.bin(e, Bin::And, tid, k255);
    let base16 = b.m.bin(e, Bin::Shl, tid_m, k4);
    let off_4 = b.m.bin(e, Bin::Add, base16, k4);
    let off_8 = b.m.bin(e, Bin::Add, base16, k8);
    let off_12 = b.m.bin(e, Bin::Add, base16, k12);
    let r0 = b.raw_load_i32(e, srv_mat, base16, 1, 4);
    let r1 = b.raw_load_i32(e, srv_mat, off_4, 1, 4);
    let r2 = b.raw_load_i32(e, srv_mat, off_8, 1, 4);
    let r3 = b.raw_load_i32(e, srv_mat, off_12, 1, 4);
    let m0 = b.m.extract(e, r0, 0);
    let m1 = b.m.extract(e, r1, 0);
    let m2 = b.m.extract(e, r2, 0);
    let m3 = b.m.extract(e, r3, 0);

    // Integer range & cast simplifications:
    let byte_v = b.m.bin(e, Bin::And, m0, k255); // [0, 255]
    let tr16 = b.m.cast(e, Cast::Trunc, byte_v, b.t_i16);
    let zx32 = b.m.cast(e, Cast::ZExt, tr16, b.t_i32); // redundant zext(trunc)!
    let cl_min = b.umin(e, zx32, k1023); // redundant UMin: <= 255 <= 1023!
    let cl_max = b.umax(e, cl_min, k0); // redundant UMax: >= 0!
    let remask = b.m.bin(e, Bin::And, cl_max, k65535); // redundant mask!

    // Shift-propagated + complementary guarded selects on float/int values (bit-exact NaN/-0.0!).
    let cb_f = b.cbuf_load_f32(e, cb, k1);
    let f_a = b.m.extract(e, cb_f, 0);
    let f_b = b.m.extract(e, cb_f, 1);
    let c_lt = b.m.cmp(e, pred::IULT, m1, k12);
    let c_ge = b.m.cmp(e, pred::IUGE, m1, k12);
    // Inside `c_lt == true`, `c_ge` is guaranteed `false`; inside `c_lt == false`, `c_ge` is `true`!
    let s_inner_t = b.m.select(e, c_ge, m2, remask);
    let shifted_t = b.m.bin(e, Bin::Shl, s_inner_t, k1);
    let s_inner_f = b.m.select(e, c_ge, m3, m2);
    let sel_i = b.m.select(e, c_lt, shifted_t, s_inner_f);

    // IEEE-754 float select + arithmetic: must preserve exact NaN payload & `-0.0`!
    let sel_f = b.m.select(e, c_lt, f_a, f_b);
    let f_neg0 = b.m.f32(0x8000_0000);
    let f_sum = b.m.bin(e, Bin::Add, sel_f, f_neg0);
    let f_bits = b.m.cast(e, Cast::Bitcast, f_sum, b.t_i32);

    // Undemanded high-bit mask before `Ubfe(8, 0, ...)`:
    let k_noise = b.m.i32(0x00FF_0000);
    let with_noise = b.m.bin(e, Bin::Or, sel_i, k_noise);
    let out_low = b.ubfe(e, 8, 0, with_noise);

    let tid_m2 = b.m.bin(e, Bin::And, tid, k255);
    let out_off = b.m.bin(e, Bin::Shl, tid_m2, k4);
    b.raw_store_i32(e, uav, out_off, [out_low, f_bits, iu, iu], 3, 4);
    b.m.terminate(e, Term::Ret);
    b.m
}

// ---------------------------------------------------------------------------
// GPU Cost Estimator (hardware-grounded Ada/RDNA2 analytical model)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct CostEstimate {
    base_ms: f64,
    est_after_ms: f64,
    saved_ms: f64,
}

fn estimate_gpu_ms(base_ms: f64, before: &ModuleStats, after: &ModuleStats) -> CostEstimate {
    // Weighted GPU cycle proxy per wave:
    // - Scalar raw load: 24 cycles; coalesced vec raw load: 30 cycles (amortizes 2-4 loads)
    // - Alignment >= 16 bonus: -2 cycles per aligned raw op (LDG.128 / single sector)
    // - Barrier stall: 60 cycles per threadgroup barrier
    // - Pure ALU / select / LDS clamp: 1.5 cycles
    let cycles = |s: &ModuleStats| -> f64 {
        let alu = s.insts.saturating_sub(
            s.scalar_raw_loads + s.vec_raw_loads + s.barriers + s.wave_ops,
        ) as f64;
        let mem = (s.scalar_raw_loads as f64) * 24.0 + (s.vec_raw_loads as f64) * 30.0
            - (s.align_16_raw_ops as f64) * 2.0
            - ((s.align_ge8_raw_ops.saturating_sub(s.align_16_raw_ops)) as f64) * 1.0;
        let bar = (s.barriers as f64) * 60.0;
        let wave = (s.wave_ops as f64) * 8.0;
        (alu * 1.5 + mem.max(0.0) + bar + wave).max(1.0)
    };
    let c_before = cycles(before);
    let c_after = cycles(after);

    // Occupancy-cliff throughput gain: conservative sqrt scaling on active wave32 waves
    // when crossing a VGPR cliff (e.g. 4 -> 5 waves gives ~11% latency-hiding gain).
    let occ_ratio = (after.pressure.wave32_occupancy_waves as f64)
        / (before.pressure.wave32_occupancy_waves.max(1) as f64);
    let occ_factor = occ_ratio.sqrt().clamp(0.85, 1.35);

    let effective_ratio = (c_after / c_before) / occ_factor;
    let est_after_ms = base_ms * effective_ratio;
    let saved_ms = base_ms - est_after_ms;
    CostEstimate {
        base_ms,
        est_after_ms,
        saved_ms,
    }
}

// ---------------------------------------------------------------------------
// Main Benchmark + Differential Equivalence Test Suite
// ---------------------------------------------------------------------------

#[test]
fn synthetic_corpus_benchmark_and_differential_verifier() {
    type BuilderFn = fn() -> Module;
    let corpus: &[(&str, usize, f64, BuilderFn)] = &[
        ("1_clustered_deferred_ps", 32, 3.50, build_clustered_deferred_lighting_ps),
        ("2_wave64_tile_shadow_cs", 64, 2.50, build_wave64_tile_shadow_cs),
        ("3_ray_query_rt_cs", 32, 3.00, build_ray_query_rt_cs),
        ("4_gbuffer_cutout_ps", 32, 2.00, build_gbuffer_cutout_ps),
    ];

    println!("\n=== SYNTHETIC DXIL CORPUS: BEFORE (baseline opt.rs) vs AFTER (extended passes) ===");
    println!(
        "{:<24} | {:>9} | {:>11} | {:>9} | {:>7} | {:>7} | {:>7} | {:>15} | {:>9} | {:>8} | {:>9}",
        "Archetype",
        "Insts",
        "RawLd S/V",
        "Aln>=8/16",
        "Barrier",
        "LDSClmp",
        "Select",
        "VGPR(W32 Occ)",
        "DXIL B",
        "Comp us",
        "Est ms"
    );
    println!("{}", "-".repeat(142));

    let mut total_base_ms = 0.0;
    let mut total_after_ms = 0.0;

    for &(name, lanes, base_ms, build_fn) in corpus {
        // 1. Differential semantic verification across 32 randomized + edge-case seeds!
        let raw = build_fn();
        let mut base = build_fn();
        let t0 = Instant::now();
        base.optimise_baseline(ALL);
        let base_us = t0.elapsed().as_micros();

        let mut ext = build_fn();
        let t1 = Instant::now();
        ext.optimise(ALL);
        let ext_us = t1.elapsed().as_micros();

        for seed in 0..32u64 {
            let env = SimEnv::seeded(seed * 1337 + lanes as u64, lanes);
            let out_raw = eval_module(&raw, &env);
            let out_base = eval_module(&base, &env);
            let out_ext = eval_module(&ext, &env);
            assert_eq!(
                out_raw, out_base,
                "{name}: baseline diverged from raw IR on seed {seed}"
            );
            assert_eq!(
                out_raw, out_ext,
                "{name}: extended passes diverged from raw IR on seed {seed}"
            );
        }

        // 2. Collect exact before/after metrics & valid DXIL bitcode emission.
        let sb = base.stats();
        let sa = ext.stats();
        let dxil_b = base.write();
        let dxil_a = ext.write();
        assert!(!dxil_b.is_empty() && !dxil_a.is_empty());

        let cost = estimate_gpu_ms(base_ms, &sb, &sa);
        total_base_ms += cost.base_ms;
        total_after_ms += cost.est_after_ms;

        println!(
            "{:<24} | {:>4}->{:<4} | {:>2}/{:<2}->{:>2}/{:<2} | {:>2}/{:<2}->{:>2}/{:<2} | {:>2}->{:<4} | {:>2}->{:<4} | {:>2}->{:<4} | {:>3}({}w)->{:>3}({}w) | {:>4}->{:<4} | {:>3}->{:<4} | {:+.3}ms",
            name,
            sb.insts,
            sa.insts,
            sb.scalar_raw_loads,
            sb.vec_raw_loads,
            sa.scalar_raw_loads,
            sa.vec_raw_loads,
            sb.align_ge8_raw_ops,
            sb.align_16_raw_ops,
            sa.align_ge8_raw_ops,
            sa.align_16_raw_ops,
            sb.barriers,
            sa.barriers,
            sb.lds_clamps,
            sa.lds_clamps,
            sb.selects,
            sa.selects,
            sb.pressure.peak_est_vgprs,
            sb.pressure.wave32_occupancy_waves,
            sa.pressure.peak_est_vgprs,
            sa.pressure.wave32_occupancy_waves,
            dxil_b.len(),
            dxil_a.len(),
            base_us,
            ext_us,
            -cost.saved_ms,
        );

        // 3. Assert concrete, non-vacuous improvements per archetype!
        match name {
            "1_clustered_deferred_ps" => {
                assert!(
                    sa.vec_raw_loads > sb.vec_raw_loads,
                    "expected loop-phi scalar loads to coalesce into vector load"
                );
                assert!(
                    sa.align_16_raw_ops > sb.align_16_raw_ops,
                    "expected tz32 loop-phi alignment upgrade to 16B"
                );
                assert!(
                    sa.selects < sb.selects,
                    "expected complementary guarded select elimination"
                );
                assert!(
                    sa.pressure.peak_est_vgprs < sb.pressure.peak_est_vgprs,
                    "expected occupancy-cliff pressure reduction (before={} after={})",
                    sb.pressure.peak_est_vgprs,
                    sa.pressure.peak_est_vgprs
                );
            }
            "2_wave64_tile_shadow_cs" => {
                assert!(
                    sa.barriers < sb.barriers,
                    "expected MEMFENCE + BARRIER + WAVESPLIT barrier reduction ({} -> {})",
                    sb.barriers,
                    sa.barriers
                );
                assert!(
                    sa.lds_clamps < sb.lds_clamps,
                    "expected LDSRANGE clamp elimination ({} -> {})",
                    sb.lds_clamps,
                    sa.lds_clamps
                );
                assert!(
                    sa.wave_ops < sb.wave_ops,
                    "expected WAVESPLIT uniform wave-op elimination ({} -> {})",
                    sb.wave_ops,
                    sa.wave_ops
                );
            }
            "3_ray_query_rt_cs" => {
                assert!(
                    sa.vec_raw_loads > sb.vec_raw_loads,
                    "expected RT loop-phi scalar loads to vectorize"
                );
                assert!(
                    sa.align_16_raw_ops > sb.align_16_raw_ops,
                    "expected heap SRV loop-phi align=16 upgrade (while title root SRV stayed 4B!)"
                );
                assert!(sa.insts < sb.insts, "expected int_range + wrap-check reductions");
            }
            "4_gbuffer_cutout_ps" => {
                assert!(sa.selects < sb.selects, "expected guarded select elimination");
                assert!(sa.insts < sb.insts, "expected int_range + demanded-bits reductions");
            }
            _ => unreachable!(),
        }
    }

    let total_saved = total_base_ms - total_after_ms;
    println!("{}", "-".repeat(142));
    println!(
        "TOTAL ESTIMATED GPU SHADER BUDGET: {:.3} ms -> {:.3} ms ({:+.3} ms, {:.1}% faster)",
        total_base_ms,
        total_after_ms,
        -total_saved,
        (total_saved / total_base_ms) * 100.0
    );
}

// ---------------------------------------------------------------------------
// Adversarial Negative / Soundness Boundary Tests
// ---------------------------------------------------------------------------

#[test]
fn adversarial_soundness_boundaries_stay_conservative() {
    // 1. Title root SRV alignment MUST stay strictly 4B even with 16B-aligned offset!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let off16 = b.m.bin(e, Bin::Shl, tid, k4); // tz32 >= 4
        let title_srv = b.handle_binding(e, 0, ROOT_CBV_SPACE, 0, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let ld = b.raw_load_i32(e, title_srv, off16, 15, 4);
        let v0 = b.m.extract(e, ld, 0);
        b.raw_store_i32(e, uav, off16, [v0, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let raw_out = eval_module(&b.m, &SimEnv::seeded(42, 32));
        b.m.optimise(ALL);
        // Title root SRV has base 0x1004 in SimEnv: any align > 4 immediately panics here!
        let opt_out = eval_module(&b.m, &SimEnv::seeded(42, 32));
        assert_eq!(raw_out, opt_out);
        let V::Inst(ld_id) = ld else { unreachable!() };
        let Op::Call(_, args) = &b.m.insts_slice()[ld_id as usize].op else {
            unreachable!()
        };
        assert_eq!(b.m.int_value(args[5]), Some(4), "title root SRV MUST stay align=4");
    }

    // 2. Real loop-carried LDS WAR hazard barrier MUST NOT be eliminated!
    {
        let mut b = Builder::new(Some([64, 1, 1]), 64);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k63 = b.m.i32(63);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let hdr = b.m.new_block();
        let exit = b.m.new_block();
        b.m.terminate(e, Term::Br(hdr));
        let i_phi = b.m.phi(hdr, b.t_i32);
        let acc_phi = b.m.phi(hdr, b.t_i32);
        let p_self = b.m.element(hdr, lds, tid);
        let wv = b.m.bin(hdr, Bin::Add, tid, i_phi);
        b.m.store(hdr, p_self, wv);
        b.barrier(hdr, 9); // RAW barrier (MUST KEEP!)
        let tid_p1 = b.m.bin(hdr, Bin::Add, tid, k1);
        let neigh = b.m.bin(hdr, Bin::And, tid_p1, k63);
        let p_neigh = b.m.element(hdr, lds, neigh);
        let rv = b.m.load(hdr, p_neigh);
        b.barrier(hdr, 9); // Loop-carried WAR barrier (MUST KEEP!)
        let acc_next = b.m.bin(hdr, Bin::Add, acc_phi, rv);
        let i_next = b.m.bin(hdr, Bin::Add, i_phi, k1);
        let cont = b.m.cmp(hdr, pred::IULT, i_next, k4);
        b.m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        b.m.set_phi(i_phi, vec![(k0, e), (i_next, hdr)]);
        b.m.set_phi(acc_phi, vec![(k0, e), (acc_next, hdr)]);

        let exit_off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, exit_off, [acc_next, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        let raw_out = eval_module(&b.m, &SimEnv::seeded(7, 64));
        b.m.optimise(ALL);
        let opt_out = eval_module(&b.m, &SimEnv::seeded(7, 64));
        assert_eq!(raw_out, opt_out);
        assert_eq!(
            b.m.stats().barriers,
            2,
            "both RAW and loop-carried WAR barriers MUST be preserved"
        );
    }

    // 3. Potentially out-of-bounds LDS clamp MUST NOT be eliminated!
    {
        let mut b = Builder::new(Some([64, 1, 1]), 64);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let k0 = b.m.i32(0);
        let k4 = b.m.i32(4);
        let k63 = b.m.i32(63);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let k1 = b.m.i32(1);
        let cb_ld = b.cbuf_load_i32(e, cb, k1);
        let unk = b.m.extract(e, cb_ld, 0);
        let dyn_idx = b.m.bin(e, Bin::Add, tid, unk); // MAY BE >= 64!
        let clamped = b.umin(e, dyn_idx, k63);
        let ptr = b.m.element(e, lds, clamped);
        b.m.store(e, ptr, tid);
        b.barrier(e, 9);
        let rv = b.m.load(e, ptr);
        let out_off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, out_off, [rv, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let env = SimEnv::seeded(99, 64);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        // If `clamped` were unsafely removed, `eval_module` panics with LDS OOB!
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
        assert_eq!(
            b.m.stats().lds_clamps,
            1,
            "potentially OOB LDS clamp MUST be preserved"
        );
    }

    // 4. Potentially wrapping 32-bit add check MUST NOT be folded!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let cb_ld = b.cbuf_load_i32(e, cb, k1);
        let big = b.m.extract(e, cb_ld, 0); // may be u32::MAX!
        let sum = b.m.bin(e, Bin::Add, big, tid);
        let wrapped = b.m.cmp(e, pred::IULT, sum, big);
        let res = b.m.select(e, wrapped, k1, sum);
        let out_off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, out_off, [res, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        // Force `big = u32::MAX` so `big + tid` wraps for all `tid > 0`!
        let mut env = SimEnv::seeded(5, 32);
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][0] = u32::MAX;
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out, "wrapping add check must stay bit-exact!");
    }
}

// ---------------------------------------------------------------------------
// Adversarial Regression Tests for All 8 Critical + Moderate Fixes
// ---------------------------------------------------------------------------

/// Verifies every SSA operand used in reachable blocks is defined and dominates its use.
fn assert_valid_ssa(m: &Module) {
    let blocks = m.blocks_slice();
    let insts = m.insts_slice();
    let n = blocks.len();
    if n == 0 {
        return;
    }
    let succs = |term: Option<Term>| -> Vec<usize> {
        match term {
            Some(Term::Br(t)) => vec![t],
            Some(Term::CondBr(_, t, f)) => vec![t, f],
            _ => Vec::new(),
        }
    };
    // Reachability + RPO
    let mut seen = vec![false; n];
    let mut post = Vec::new();
    let mut stack = vec![(0usize, 0usize)];
    seen[0] = true;
    while let Some(top) = stack.last_mut() {
        let (b, k) = *top;
        top.1 += 1;
        let s_list = succs(blocks[b].term);
        if let Some(&s) = s_list.get(k) {
            if !seen[s] {
                seen[s] = true;
                stack.push((s, 0));
            }
        } else {
            post.push(b);
            stack.pop();
        }
    }
    post.reverse();
    let order = post;
    let mut num = vec![usize::MAX; n];
    for (i, &b) in order.iter().enumerate() {
        num[b] = i;
    }
    let mut preds = vec![Vec::new(); n];
    for &b in &order {
        for s in succs(blocks[b].term) {
            preds[s].push(b);
        }
    }
    let mut idom = vec![usize::MAX; n];
    idom[0] = 0;
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new_id = usize::MAX;
            for &p in &preds[b] {
                if idom[p] == usize::MAX {
                    continue;
                }
                if new_id == usize::MAX {
                    new_id = p;
                    continue;
                }
                let (mut x, mut y) = (p, new_id);
                while x != y {
                    while num[x] > num[y] {
                        x = idom[x];
                    }
                    while num[y] > num[x] {
                        y = idom[y];
                    }
                }
                new_id = x;
            }
            if idom[b] != new_id {
                idom[b] = new_id;
                changed = true;
            }
        }
    }
    let dom = |a: usize, mut b: usize| -> bool {
        while b != a {
            if b == 0 || idom[b] == usize::MAX {
                return false;
            }
            b = idom[b];
        }
        true
    };

    // Record `(block, pos_in_block)` where phis have `pos = 0` and body[i] has `pos = i + 1`.
    let mut def_loc: Vec<Option<(usize, usize)>> = vec![None; insts.len()];
    for &b in &order {
        for &pid in &blocks[b].phis {
            def_loc[pid as usize] = Some((b, 0));
        }
        for (i, &id) in blocks[b].body.iter().enumerate() {
            def_loc[id as usize] = Some((b, i + 1));
        }
    }

    let check_op = |src: u32, use_b: usize, use_pos: usize, user: u32| {
        let Some((db, dp)) = def_loc[src as usize] else {
            panic!("DANGLING SSA REF: inst %{user} in bb{use_b} references deleted/unreachable %{src}");
        };
        if db == use_b {
            assert!(
                dp < use_pos,
                "SSA USE-BEFORE-DEF in bb{use_b}: inst %{user} (pos {use_pos}) uses %{src} (pos {dp})"
            );
        } else {
            assert!(
                dom(db, use_b),
                "SSA DOMINANCE VIOLATION: inst %{user} in bb{use_b} uses %{src} from non-dominating bb{db}"
            );
        }
    };

    for &b in &order {
        for &pid in &blocks[b].phis {
            if let Op::Phi(inc) = &insts[pid as usize].op {
                for &(v, pb) in inc {
                    if seen[pb]
                        && let V::Inst(src) = v
                    {
                        let Some((db, _)) = def_loc[src as usize] else {
                            panic!("DANGLING PHI REF: phi %{pid} in bb{b} references deleted %{src}");
                        };
                        assert!(
                            dom(db, pb),
                            "PHI DOMINANCE VIOLATION: phi %{pid} edge bb{pb} uses %{src} from bb{db}"
                        );
                    }
                }
            }
        }
        for (i, &id) in blocks[b].body.iter().enumerate() {
            let pos = i + 1;
            match &insts[id as usize].op {
                Op::Bin(_, a, b_op) | Op::Cmp(_, a, b_op) | Op::Store(a, b_op) | Op::AtomicRmw(_, a, b_op) => {
                    if let V::Inst(s) = *a { check_op(s, b, pos, id); }
                    if let V::Inst(s) = *b_op { check_op(s, b, pos, id); }
                }
                Op::Cast(_, a) | Op::Extract(a, _) | Op::Load(a) => {
                    if let V::Inst(s) = *a { check_op(s, b, pos, id); }
                }
                Op::Select(a, b_op, c) | Op::CmpXchg(a, b_op, c) => {
                    if let V::Inst(s) = *a { check_op(s, b, pos, id); }
                    if let V::Inst(s) = *b_op { check_op(s, b, pos, id); }
                    if let V::Inst(s) = *c { check_op(s, b, pos, id); }
                }
                Op::Call(_, args) => {
                    for &a in args {
                        if let V::Inst(s) = a { check_op(s, b, pos, id); }
                    }
                }
                Op::Gep(_, p, idxs) => {
                    if let V::Inst(s) = *p { check_op(s, b, pos, id); }
                    for &ix in idxs {
                        if let V::Inst(s) = ix { check_op(s, b, pos, id); }
                    }
                }
                Op::Phi(_) => {}
            }
        }
        if let Some(Term::CondBr(V::Inst(c), ..)) = blocks[b].term {
            check_op(c, b, blocks[b].body.len() + 1, c);
        }
    }
}

fn root_uav0(out: &[((u8, u32, u32), Vec<u32>)]) -> &[u32] {
    &out.iter()
        .find(|&&(k, _)| k == (1, 0, ROOT_CBV_SPACE))
        .expect("missing root UAV 0")
        .1
}

fn count_barriers_in_block(m: &Module, b: usize) -> usize {
    m.blocks_slice()[b]
        .body
        .iter()
        .filter(|&&id| {
            matches!(
                &m.insts_slice()[id as usize].op,
                Op::Call(f, _) if m.func_name(*f) == "dx.op.barrier"
            )
        })
        .count()
}

#[test]
fn regression_bug1_barrier_no_asymmetric_sync_tg_deletion() {
    // Repro: entry stores LDS, diverges on `tid < 32` into `then` and `else`:
    // - `then`: load lds, B1 (`barrier(9)`), store lds
    // - `else`: B2 (`barrier(9)`)
    // - `join`: B3 (`barrier(9)`), load lds, store UAV
    // Deleting B2 on `else` while keeping B1 on `then` causes GPU TDR / deadlock!
    let mut b = Builder::new(Some([64, 1, 1]), 64);
    let e = b.entry;
    let lds = b.lds.unwrap();
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k32 = b.m.i32(32);
    let k63 = b.m.i32(63);
    let iu = b.m.undef(b.t_i32);
    let tid = b.tid_flat(e);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

    let p_self = b.m.element(e, lds, tid);
    b.m.store(e, p_self, tid);
    let is_lo = b.m.cmp(e, pred::IULT, tid, k32);
    let then_b = b.m.new_block();
    let else_b = b.m.new_block();
    let join_b = b.m.new_block();
    b.m.terminate(e, Term::CondBr(is_lo, then_b, else_b));

    // then: read, B1, write
    let v_t = b.m.load(then_b, p_self);
    b.barrier(then_b, 9);
    let v_t2 = b.m.bin(then_b, Bin::Add, v_t, k1);
    b.m.store(then_b, p_self, v_t2);
    b.m.terminate(then_b, Term::Br(join_b));

    // else: B2
    b.barrier(else_b, 9);
    b.m.terminate(else_b, Term::Br(join_b));

    // join: B3, read neighbor, store UAV
    b.barrier(join_b, 9);
    let neigh = b.m.bin(join_b, Bin::Xor, tid, k63);
    let p_n = b.m.element(join_b, lds, neigh);
    let loaded = b.m.load(join_b, p_n);
    let off = b.m.bin(join_b, Bin::Shl, tid, k4);
    b.raw_store_i32(join_b, uav, off, [loaded, iu, iu, iu], 1, 4);
    b.m.terminate(join_b, Term::Ret);

    let env = SimEnv::seeded(101, 64);
    let raw_out = eval_module(&b.m, &env);
    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    assert_eq!(
        (
            count_barriers_in_block(&b.m, then_b),
            count_barriers_in_block(&b.m, else_b),
            count_barriers_in_block(&b.m, join_b),
        ),
        (1, 1, 1),
        "then/else/join must preserve (1, 1, 1) SyncThreadGroup barriers"
    );
    let opt_out = eval_module(&b.m, &env);
    assert_eq!(raw_out, opt_out);
}

#[test]
fn regression_bug2_memfence_no_sync_tg_merge_in_divergent_blocks() {
    // Repro: divergent `then` (2 adjacent SyncTG barriers) and `else` (2 SyncTG barriers
    // separated by LDS op). Merging `then`'s 2 barriers into 1 causes a deadlock with `else`!
    let mut b = Builder::new(Some([64, 1, 1]), 64);
    let e = b.entry;
    let lds = b.lds.unwrap();
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k32 = b.m.i32(32);
    let iu = b.m.undef(b.t_i32);
    let tid = b.tid_flat(e);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let p_self = b.m.element(e, lds, tid);

    let is_lo = b.m.cmp(e, pred::IULT, tid, k32);
    let then_b = b.m.new_block();
    let else_b = b.m.new_block();
    let join_b = b.m.new_block();
    b.m.terminate(e, Term::CondBr(is_lo, then_b, else_b));

    // then: 2 adjacent barrier(9) separated only by pure ALU
    b.barrier(then_b, 9);
    let tmp_t = b.m.bin(then_b, Bin::Add, tid, k1);
    b.barrier(then_b, 9);
    b.m.terminate(then_b, Term::Br(join_b));

    // else: 2 barrier(9) separated by LDS write
    b.barrier(else_b, 9);
    b.m.store(else_b, p_self, tid);
    b.barrier(else_b, 9);
    let tmp_e = b.m.load(else_b, p_self);
    b.m.terminate(else_b, Term::Br(join_b));

    let res = b.m.phi(join_b, b.t_i32);
    b.m.set_phi(res, vec![(tmp_t, then_b), (tmp_e, else_b)]);
    let off = b.m.bin(join_b, Bin::Shl, tid, k4);
    b.raw_store_i32(join_b, uav, off, [res, iu, iu, iu], 1, 4);
    b.m.terminate(join_b, Term::Ret);

    let env = SimEnv::seeded(102, 64);
    let raw_out = eval_module(&b.m, &env);
    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    assert_eq!(
        (
            count_barriers_in_block(&b.m, then_b),
            count_barriers_in_block(&b.m, else_b),
        ),
        (2, 2),
        "divergent branches must keep (2, 2) SyncThreadGroup barriers"
    );
    let opt_out = eval_module(&b.m, &env);
    assert_eq!(raw_out, opt_out);
}

#[test]
fn regression_bug3_wavesplit_pass2_strict_lane_id_group_size_and_atomics() {
    // 3a. Arbitrary `(tid | 128) >> 5` writes to slots 14/15, NOT 10/11:
    // lds[11] holds 99 and MUST produce 99, NEVER 42!
    {
        let mut b = Builder::new(Some([64, 1, 1]), 32);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k5 = b.m.i32(5);
        let k10 = b.m.i32(10);
        let k11 = b.m.i32(11);
        let k42 = b.m.i32(42);
        let k99 = b.m.i32(99);
        let k128 = b.m.i32(128);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let p11_init = b.m.element(e, lds, k11);
        b.m.store(e, p11_init, k99);
        let bogus_tid = b.m.bin(e, Bin::Or, tid, k128);
        let bogus_half = b.m.bin(e, Bin::LShr, bogus_tid, k5); // 4 or 5!
        let idx = b.m.bin(e, Bin::Add, k10, bogus_half); // 14 or 15!
        let p_bogus = b.m.element(e, lds, idx);
        b.m.store(e, p_bogus, k42);
        b.barrier(e, 9);
        let k10p1 = b.m.bin(e, Bin::Add, k10, k1);
        let p10 = b.m.element(e, lds, k10);
        let p11 = b.m.element(e, lds, k10p1);
        let _lo = b.m.load(e, p10);
        let hi = b.m.load(e, p11);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [hi, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let env = SimEnv::seeded(103, 64);
        let raw_out = eval_module(&b.m, &env);
        assert_eq!(root_uav0(&raw_out)[0], 99);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(
            root_uav0(&opt_out)[0],
            99,
            "WAVESPLIT must not mis-rewrite bogus lshr(_, 5)!"
        );
        assert_eq!(raw_out, opt_out);
    }

    // 3b. Group size 32 (NOT multiple of 64): `tid >> 5` is ALWAYS 0, so lds[11] is never written!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 32);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k5 = b.m.i32(5);
        let k10 = b.m.i32(10);
        let k11 = b.m.i32(11);
        let k42 = b.m.i32(42);
        let k99 = b.m.i32(99);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let p11_init = b.m.element(e, lds, k11);
        b.m.store(e, p11_init, k99);
        let half = b.m.bin(e, Bin::LShr, tid, k5); // always 0 for 32-thread group!
        let idx = b.m.bin(e, Bin::Add, k10, half);
        let p_w = b.m.element(e, lds, idx);
        b.m.store(e, p_w, k42);
        b.barrier(e, 9);
        let k10p1 = b.m.bin(e, Bin::Add, k10, k1);
        let p10 = b.m.element(e, lds, k10);
        let p11 = b.m.element(e, lds, k10p1);
        let _lo = b.m.load(e, p10);
        let hi = b.m.load(e, p11);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [hi, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let env = SimEnv::seeded(104, 32);
        let raw_out = eval_module(&b.m, &env);
        assert_eq!(root_uav0(&raw_out)[0], 99);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(
            root_uav0(&opt_out)[0],
            99,
            "WAVESPLIT must not fire on 32-thread group!"
        );
        assert_eq!(raw_out, opt_out);
    }

    // 3c. Subsequent `AtomicRmw` on `lds[11]` MUST prevent deletion of the exchange store!
    {
        let mut b = Builder::new(Some([64, 1, 1]), 32);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k5 = b.m.i32(5);
        let k10 = b.m.i32(10);
        let k42 = b.m.i32(42);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let half = b.m.bin(e, Bin::LShr, tid, k5);
        let idx = b.m.bin(e, Bin::Add, k10, half);
        let p_w = b.m.element(e, lds, idx);
        b.m.store(e, p_w, k42);
        b.barrier(e, 9);
        let k10p1 = b.m.bin(e, Bin::Add, k10, k1);
        let p10 = b.m.element(e, lds, k10);
        let p11 = b.m.element(e, lds, k10p1);
        let lo = b.m.load(e, p10);
        let hi = b.m.load(e, p11);
        let old = b.m.atomic(e, Rmw::Add, p11, k1);
        let sum = b.m.bin(e, Bin::Add, lo, hi);
        let sum = b.m.bin(e, Bin::Add, sum, old);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [sum, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let env = SimEnv::seeded(105, 64);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out, "WAVESPLIT must preserve store read by AtomicRmw!");
    }
}

#[test]
fn regression_bug4_wavesplit_never_folds_float_wave_active_all_equal_nan() {
    let mut b = Builder::new(Some([32, 1, 1]), 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let iu = b.m.undef(b.t_i32);
    let tid = b.tid_flat(e);
    let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

    // GroupUniform f32 NaN loaded from cbuffer.
    let cb_f = b.cbuf_load_f32(e, cb, k1);
    let nan_v = b.m.extract(e, cb_f, 0);
    let all_eq = b.call_dx(e, "waveActiveAllEqual.f32", Attr::NoUnwind, b.t_i1, 115, &[nan_v]);
    let res = b.m.select(e, all_eq, k1, k0);
    let off = b.m.bin(e, Bin::Shl, tid, k4);
    b.raw_store_i32(e, uav, off, [res, iu, iu, iu], 1, 4);
    b.m.terminate(e, Term::Ret);

    let mut env = SimEnv::seeded(106, 32);
    env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][0] = 0x7FC0_0000; // qNaN
    let raw_out = eval_module(&b.m, &env);
    assert_eq!(root_uav0(&raw_out)[0], 0, "WaveActiveAllEqual(NaN) must be false (0)");
    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    let opt_out = eval_module(&b.m, &env);
    assert_eq!(
        root_uav0(&opt_out)[0],
        0,
        "WAVESPLIT must NEVER fold waveActiveAllEqual.f32(NaN) to true!"
    );
    assert_eq!(raw_out, opt_out);
}

#[test]
fn regression_bug5_deschoist_nested_loop_ssa_and_guarded_slot_shifts() {
    // 5a. Nested loop where `%h = createHandleFromBinding(idx = outer_phi)` and
    // `%ann = annotateHandle(%h)` live in `inner_hdr`. Hoisting `%h` to `inner_pre`
    // must NEVER allow outer loop to hoist `%ann` to `entry` above `%h`!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k2 = b.m.i32(2);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let outer_hdr = b.m.new_block();
        let inner_hdr = b.m.new_block();
        let outer_latch = b.m.new_block();
        let exit = b.m.new_block();
        b.m.terminate(e, Term::Br(outer_hdr));

        let oi = b.m.phi(outer_hdr, b.t_i32);
        let oacc = b.m.phi(outer_hdr, b.t_i32);
        b.m.terminate(outer_hdr, Term::Br(inner_hdr));

        let ii = b.m.phi(inner_hdr, b.t_i32);
        let iacc = b.m.phi(inner_hdr, b.t_i32);
        // `createHandleFromBinding` depends on `oi` (defined in `outer_hdr`, invariant to inner loop!).
        let h_ann = b.handle_binding(inner_hdr, 0, ROOT_CBV_SPACE, 2, oi, true);
        let cb_r = b.cbuf_load_i32(inner_hdr, h_ann, k0);
        let v = b.m.extract(inner_hdr, cb_r, 0);
        let iacc_n = b.m.bin(inner_hdr, Bin::Add, iacc, v);
        let ii_n = b.m.bin(inner_hdr, Bin::Add, ii, k1);
        let i_cont = b.m.cmp(inner_hdr, pred::IULT, ii_n, k2);
        b.m.terminate(inner_hdr, Term::CondBr(i_cont, inner_hdr, outer_latch));
        b.m.set_phi(ii, vec![(k0, outer_hdr), (ii_n, inner_hdr)]);
        b.m.set_phi(iacc, vec![(oacc, outer_hdr), (iacc_n, inner_hdr)]);

        let oi_n = b.m.bin(outer_latch, Bin::Add, oi, k1);
        let o_cont = b.m.cmp(outer_latch, pred::IULT, oi_n, k2);
        b.m.terminate(outer_latch, Term::CondBr(o_cont, outer_hdr, exit));
        b.m.set_phi(oi, vec![(k0, e), (oi_n, outer_latch)]);
        b.m.set_phi(oacc, vec![(k0, e), (iacc_n, outer_latch)]);

        let off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, off, [iacc_n, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        let env = SimEnv::seeded(107, 32);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        assert!(!b.m.write().is_empty());
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
    }

    // 5b. Guarded loop with unbounded `t253` (`SLOT_SHIFTS`) load MUST NOT be speculatively
    // hoisted into `entry` above the loop-entry guard!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let gid = b.gid(e, 0);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let cb0 = b.cbuf_load_i32(e, cb, k0);
        let n_iters = b.m.extract(e, cb0, 0);
        let run_loop = b.m.cmp(e, pred::NE, n_iters, k0);
        let hdr = b.m.new_block();
        let exit = b.m.new_block();
        b.m.terminate(e, Term::CondBr(run_loop, hdr, exit));

        let i_phi = b.m.phi(hdr, b.t_i32);
        let acc_phi = b.m.phi(hdr, b.t_i32);
        let t253 = b.handle_binding(hdr, u32::from(SLOT_SHIFTS), ROOT_CBV_SPACE, 0, k0, false);
        let sh_off = b.m.bin(hdr, Bin::Shl, gid, k4); // unbounded!
        let sh_ld = b.raw_load_i32(hdr, t253, sh_off, 1, 4);
        let sh_v = b.m.extract(hdr, sh_ld, 0);
        let acc_n = b.m.bin(hdr, Bin::Add, acc_phi, sh_v);
        let i_n = b.m.bin(hdr, Bin::Add, i_phi, k1);
        let cont = b.m.cmp(hdr, pred::IULT, i_n, n_iters);
        b.m.terminate(hdr, Term::CondBr(cont, hdr, exit));
        b.m.set_phi(i_phi, vec![(k0, e), (i_n, hdr)]);
        b.m.set_phi(acc_phi, vec![(k0, e), (acc_n, hdr)]);

        let res = b.m.phi(exit, b.t_i32);
        b.m.set_phi(res, vec![(k0, e), (acc_n, hdr)]);
        let off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, off, [res, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let entry_has_raw_load = b.m.blocks_slice()[e].body.iter().any(|&id| {
            matches!(
                &b.m.insts_slice()[id as usize].op,
                Op::Call(f, _) if b.m.func_name(*f).starts_with("dx.op.rawBufferLoad.")
            )
        });
        assert!(
            !entry_has_raw_load,
            "DESCHOIST must not speculatively hoist unbounded t253 load above loop-entry guard!"
        );
    }
}

#[test]
fn regression_bug6_demanded_bits_no_symmetric_sibling_mask_deletion() {
    // 6a: `a = and(x, 1); b = and(y, 1); c = and(a, b); trunc i32 c to i2; zext to i32`
    // With x = 3, y = 3, result MUST be 1 (NEVER 3!).
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let t_i2 = b.m.int(2);
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let row = b.cbuf_load_i32(e, cb, k1);
        let x = b.m.extract(e, row, 0);
        let y = b.m.extract(e, row, 1);

        let a = b.m.bin(e, Bin::And, x, k1);
        let bb = b.m.bin(e, Bin::And, y, k1);
        let c = b.m.bin(e, Bin::And, a, bb);
        let tr = b.m.cast(e, Cast::Trunc, c, t_i2);
        let zx = b.m.cast(e, Cast::ZExt, tr, b.t_i32);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [zx, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let mut env = SimEnv::seeded(108, 32);
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][0] = 3;
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][1] = 3;
        let raw_out = eval_module(&b.m, &env);
        assert_eq!(root_uav0(&raw_out)[0], 1);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(
            root_uav0(&opt_out)[0],
            1,
            "and(and(x,1), and(y,1)) must yield 1, NEVER 3!"
        );
        assert_eq!(raw_out, opt_out);
    }

    // 6b: `a = or(x, 2); b = or(y, 2); c = or(a, b); trunc i32 c to i2; zext to i32`
    // With x = 0, y = 0, result MUST be 2 (NEVER 0!).
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let t_i2 = b.m.int(2);
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k2 = b.m.i32(2);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let row = b.cbuf_load_i32(e, cb, k1);
        let x = b.m.extract(e, row, 0);
        let y = b.m.extract(e, row, 1);

        let a = b.m.bin(e, Bin::Or, x, k2);
        let bb = b.m.bin(e, Bin::Or, y, k2);
        let c = b.m.bin(e, Bin::Or, a, bb);
        let tr = b.m.cast(e, Cast::Trunc, c, t_i2);
        let zx = b.m.cast(e, Cast::ZExt, tr, b.t_i32);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [zx, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let mut env = SimEnv::seeded(109, 32);
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][0] = 0;
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][1] = 0;
        let raw_out = eval_module(&b.m, &env);
        assert_eq!(root_uav0(&raw_out)[0], 2);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(
            root_uav0(&opt_out)[0],
            2,
            "or(or(x,2), or(y,2)) must yield 2, NEVER 0!"
        );
        assert_eq!(raw_out, opt_out);
    }
}

#[test]
fn regression_bug7_load_vec_transitive_rewrites_no_dangling_extract() {
    // Repro: `off_phi` (16B aligned loop phi), `L0 = load(off_phi)`,
    // `L1 = load(off_phi | 4)`, `L2 = load(off_phi + 4)`.
    // L2 deduplicates to L1, then L1 coalesces into L0 lane 1: L2's Extract MUST
    // transitively rewrite to `Extract(L0, 1)`, NEVER dangling `Extract(L1, 0)`!
    let mut b = Builder::new(Some([32, 1, 1]), 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k1 = b.m.i32(1);
    let k4 = b.m.i32(4);
    let k16 = b.m.i32(16);
    let iu = b.m.undef(b.t_i32);
    let tid = b.tid_flat(e);
    let srv = b.handle_heap(e, k0, false, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

    let hdr = b.m.new_block();
    let exit = b.m.new_block();
    b.m.terminate(e, Term::Br(hdr));

    let i_phi = b.m.phi(hdr, b.t_i32);
    let off_phi = b.m.phi(hdr, b.t_i32);
    let acc_phi = b.m.phi(hdr, b.t_i32);

    let off_or4 = b.m.bin(hdr, Bin::Or, off_phi, k4);
    let off_add4 = b.m.bin(hdr, Bin::Add, off_phi, k4);
    let l0 = b.raw_load_i32(hdr, srv, off_phi, 1, 4);
    let l1 = b.raw_load_i32(hdr, srv, off_or4, 1, 4);
    let l2 = b.raw_load_i32(hdr, srv, off_add4, 1, 4);
    let v0 = b.m.extract(hdr, l0, 0);
    let v1 = b.m.extract(hdr, l1, 0);
    let v2 = b.m.extract(hdr, l2, 0);

    let s = b.m.bin(hdr, Bin::Add, v0, v1);
    let s = b.m.bin(hdr, Bin::Add, s, v2);
    let acc_n = b.m.bin(hdr, Bin::Add, acc_phi, s);
    let i_n = b.m.bin(hdr, Bin::Add, i_phi, k1);
    let off_n = b.m.bin(hdr, Bin::Add, off_phi, k16);
    let cont = b.m.cmp(hdr, pred::IULT, i_n, k4);
    b.m.terminate(hdr, Term::CondBr(cont, hdr, exit));
    b.m.set_phi(i_phi, vec![(k0, e), (i_n, hdr)]);
    b.m.set_phi(off_phi, vec![(k0, e), (off_n, hdr)]);
    b.m.set_phi(acc_phi, vec![(k0, e), (acc_n, hdr)]);

    let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
    b.raw_store_i32(exit, uav, out_off, [acc_n, iu, iu, iu], 1, 4);
    b.m.terminate(exit, Term::Ret);

    let env = SimEnv::seeded(110, 32);
    let raw_out = eval_module(&b.m, &env);
    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    assert!(!b.m.write().is_empty());
    let opt_out = eval_module(&b.m, &env);
    assert_eq!(raw_out, opt_out);
}

#[test]
fn regression_bug8_reverse_block_index_chains_converge_soundly() {
    // 8a. 36-block chain in REVERSE block-index order: `entry -> b35 -> b34 -> ... -> b1 -> exit`
    // Propagates varying `tid` down the chain; `waveActiveAllEqual.i32` MUST NOT fold to true!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let srv = b.handle_heap(e, k0, false, false);

        // Allocate blocks 1..=36 first so execution order 36 -> 35 -> ... -> 1 is reverse index!
        let exit = b.m.new_block(); // block 1
        let mut chain = Vec::new();
        for _ in 0..36 {
            chain.push(b.m.new_block()); // blocks 2..=37
        }
        chain.reverse(); // execution order: 37, 36, ..., 2, 1 (exit)
        b.m.terminate(e, Term::Br(chain[0]));

        let mut cur_v = b.m.bin(e, Bin::Or, tid, k1); // varying & odd (align = 1, tz32 = 0!)
        for i in 0..chain.len() {
            let blk = chain[i];
            let next = if i + 1 < chain.len() { chain[i + 1] } else { exit };
            // Add a dummy diamond or direct step so CFG stays intact; keep value flowing via xor/add.
            cur_v = b.m.bin(blk, Bin::Add, cur_v, k4);
            b.m.terminate(blk, Term::Br(next));
        }

        // Test BOTH uniformity (`waveActiveAllEqual.i32`) AND `tz32` (`rawBufferLoad` at odd*4 = 4B)!
        let all_eq = b.wave_all_equal(exit, cur_v);
        let eq_i = b.m.select(exit, all_eq, k1, k0);
        let off4 = b.m.bin(exit, Bin::Shl, cur_v, k1); // tz32 = 1 -> 2B aligned? Wait: shift by 2 -> 4B aligned (NOT 8/16!)
        let off4 = b.m.bin(exit, Bin::Shl, off4, k1); // odd * 4 -> 4B aligned ONLY!
        let ld = b.raw_load_i32(exit, srv, off4, 1, 4);
        let lv = b.m.extract(exit, ld, 0);
        let res = b.m.bin(exit, Bin::Add, lv, eq_i);
        let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, out_off, [res, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        let env = SimEnv::seeded(111, 32);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        // `eval_module` panics immediately if `tz32` falsely upgraded `off4` to align=8/16,
        // and `opt_out != raw_out` fails immediately if `uniformity` falsely folded `all_eq`!
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
    }

    // 8b. 18-block reverse-index-ordered chain for backward `demanded_bits` & `guarded_selects`
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k16 = b.m.i32(16);
        let k255 = b.m.i32(255);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let row = b.cbuf_load_i32(e, cb, k1);
        let x = b.m.extract(e, row, 0);

        let exit = b.m.new_block();
        let mut chain = Vec::new();
        for _ in 0..18 {
            chain.push(b.m.new_block());
        }
        chain.reverse();
        b.m.terminate(e, Term::Br(chain[0]));

        let c_lt = b.m.cmp(e, pred::IULT, tid, k16);
        let masked = b.m.bin(e, Bin::And, x, k255); // MUST NOT be deleted because exit reads full 32 bits!
        let mut cur = b.m.select(e, c_lt, masked, tid);
        for i in 0..chain.len() {
            let blk = chain[i];
            let next = if i + 1 < chain.len() { chain[i + 1] } else { exit };
            cur = b.m.bin(blk, Bin::Xor, cur, k1);
            b.m.terminate(blk, Term::Br(next));
        }

        let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, out_off, [cur, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        let mut env = SimEnv::seeded(112, 32);
        env.cbufs.get_mut(&(0, ROOT_CBV_SPACE)).unwrap()[1][0] = 0x1234_5678;
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
    }
}

#[test]
fn regression_moderate_urem_zero_undef_cmp_and_sibling_loops() {
    // Mod 2a: `URem` with divisor that may be 0 (`b.lo == 0`) must NOT fold `ult(urem, 10) -> true`.
    // Mod 2b: `canon_int_cmp` must reject `Const::Undef` so two compares against undef do not fold.
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k4 = b.m.i32(4);
        let k7 = b.m.i32(7);
        let k10 = b.m.i32(10);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let cb = b.handle_binding(e, 0, ROOT_CBV_SPACE, 2, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let row = b.cbuf_load_i32(e, cb, k1);
        let x = b.m.extract(e, row, 0);
        let d_raw = b.m.extract(e, row, 1);
        let d = b.m.bin(e, Bin::And, d_raw, k7); // [0, 7] -> lo == 0!
        let rem = b.m.bin(e, Bin::URem, x, d);
        let lt10 = b.m.cmp(e, pred::IULT, rem, k10);
        let sel_rem = b.m.select(e, lt10, k1, k0);

        let c_u1 = b.m.cmp(e, pred::IULT, x, iu);
        let c_u2 = b.m.cmp(e, pred::IUGE, x, iu);
        let s_inner = b.m.select(e, c_u2, k7, k10);
        let s_outer = b.m.select(e, c_u1, k1, s_inner);

        let out_v = b.m.bin(e, Bin::Add, sel_rem, s_outer);
        let out_off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, out_off, [out_v, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        // Verify neither the URem compare nor the undef-compared select was wrongly folded away.
        let has_urem = b.m.blocks_slice()[e].body.iter().any(|&id| {
            matches!(b.m.insts_slice()[id as usize].op, Op::Bin(Bin::URem, ..))
        });
        assert!(has_urem, "URem with potentially-zero divisor must not be folded away");
        let n_selects = b.m.stats().selects;
        assert!(n_selects >= 2, "undef-compared complementary select must not be folded (got {n_selects})");
    }

    // Mod 4: `pressure.rs` must NEVER sink/clone an instruction defined in Loop 1 (depth 1)
    // into a sibling Loop 2 (depth 1) even when Loop 2 has > 64 VGPR pressure!
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k1 = b.m.i32(1);
        let k2 = b.m.i32(2);
        let k4 = b.m.i32(4);
        let k77 = b.m.i32(77);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e);
        let gid = b.gid(e, 0);
        let srv = b.handle_heap(e, k0, false, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);

        let loop1 = b.m.new_block();
        let loop2 = b.m.new_block();
        let exit = b.m.new_block();
        b.m.terminate(e, Term::Br(loop1));

        // Loop 1 (depth 1): defines `cheap_in_l1 = add(gid, 77)` which dominates `loop2`.
        let i1 = b.m.phi(loop1, b.t_i32);
        let cheap_in_l1 = b.m.bin(loop1, Bin::Add, gid, k77);
        let i1_n = b.m.bin(loop1, Bin::Add, i1, k1);
        let c1 = b.m.cmp(loop1, pred::IULT, i1_n, k2);
        b.m.terminate(loop1, Term::CondBr(c1, loop1, loop2));
        b.m.set_phi(i1, vec![(k0, e), (i1_n, loop1)]);

        // Loop 2 (sibling depth 1): > 68 live VGPRs, uses `cheap_in_l1`!
        let i2 = b.m.phi(loop2, b.t_i32);
        let acc2 = b.m.phi(loop2, b.t_i32);
        let mut regs = Vec::new();
        let base_p = b.m.bin(loop2, Bin::Shl, tid, k4);
        for k in 0..18u32 {
            let ko = b.m.i32(k * 16);
            let ad = b.m.bin(loop2, Bin::Add, base_p, ko);
            let ld = b.raw_load_f32(loop2, srv, ad, 15, 4);
            for lane in 0..4u32 {
                regs.push(b.m.extract(loop2, ld, lane));
            }
        }
        let mut fsum = regs[0];
        for &r in &regs[1..] {
            fsum = b.m.bin(loop2, Bin::Add, fsum, r);
        }
        let fbits = b.m.cast(loop2, Cast::Bitcast, fsum, b.t_i32);
        let mix = b.m.bin(loop2, Bin::Add, fbits, cheap_in_l1);
        let acc2_n = b.m.bin(loop2, Bin::Add, acc2, mix);
        let i2_n = b.m.bin(loop2, Bin::Add, i2, k1);
        let c2 = b.m.cmp(loop2, pred::IULT, i2_n, k2);
        b.m.terminate(loop2, Term::CondBr(c2, loop2, exit));
        b.m.set_phi(i2, vec![(k0, loop1), (i2_n, loop2)]);
        b.m.set_phi(acc2, vec![(k0, loop1), (acc2_n, loop2)]);

        let out_off = b.m.bin(exit, Bin::Shl, tid, k4);
        b.raw_store_i32(exit, uav, out_off, [acc2_n, iu, iu, iu], 1, 4);
        b.m.terminate(exit, Term::Ret);

        let env = SimEnv::seeded(113, 32);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
        // Verify `add(gid, 77)` was NOT sunk into sibling loop 2!
        let in_loop2 = b.m.blocks_slice()[loop2].body.iter().any(|&id| {
            matches!(
                b.m.insts_slice()[id as usize].op,
                Op::Bin(Bin::Add, a, b_op)
                    if b.m.int_value(a) == Some(77) || b.m.int_value(b_op) == Some(77)
            )
        });
        assert!(
            !in_loop2,
            "pressure.rs must NEVER sink an instruction from Loop 1 into sibling Loop 2!"
        );
    }

    // Mod 1: `compute_group_bounds` supports mesh shader `dx.entryPoints` tag 9 (`!{!{x,y,z}, ...}`).
    {
        let mut b = Builder::new(None, 64);
        let e = b.entry;
        let lds = b.lds.unwrap();
        let main_fn = V::Func(0);
        let k9 = b.m.i32(9);
        let k32 = b.m.i32(32);
        let k1 = b.m.i32(1);
        let k0 = b.m.i32(0);
        let tag9 = b.m.md_value(k9);
        let mx = b.m.md_value(k32);
        let my = b.m.md_value(k1);
        let mz = b.m.md_value(k1);
        let dims = b.m.md_node(vec![Some(mx), Some(my), Some(mz)]);
        let mv = b.m.md_value(k32);
        let m0 = b.m.md_value(k0);
        let mesh_state = b.m.md_node(vec![Some(dims), Some(mv), Some(mv), Some(my), Some(m0)]);
        let props = b.m.md_node(vec![Some(tag9), Some(mesh_state)]);
        let m_fn = b.m.md_value(main_fn);
        let m_name = b.m.md_str("main");
        let ep = b.m.md_node(vec![Some(m_fn), Some(m_name), None, None, Some(props)]);
        b.m.named_md("dx.entryPoints", vec![ep]);

        let k4 = b.m.i32(4);
        let k63 = b.m.i32(63);
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid_flat(e); // [0, 31] proven by mesh tag 9!
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let cl = b.umin(e, tid, k63); // redundant: <= 31 <= 63 < 64!
        let ptr = b.m.element(e, lds, cl);
        b.m.store(e, ptr, tid);
        b.barrier(e, 9);
        let rv = b.m.load(e, ptr);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [rv, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        let env = SimEnv::seeded(114, 32);
        let raw_out = eval_module(&b.m, &env);
        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        assert_eq!(
            b.m.stats().lds_clamps,
            0,
            "mesh shader tag 9 group bounds must eliminate redundant LDS clamp"
        );
        let opt_out = eval_module(&b.m, &env);
        assert_eq!(raw_out, opt_out);
    }
}

#[test]
#[should_panic(expected = "BARRIER DEADLOCK")]
fn simulator_catches_asymmetric_sync_tg_barrier_deadlock() {
    let mut b = Builder::new(Some([64, 1, 1]), 0);
    let e = b.entry;
    let k32 = b.m.i32(32);
    let tid = b.tid_flat(e);
    let is_lo = b.m.cmp(e, pred::IULT, tid, k32);
    let then_b = b.m.new_block();
    let else_b = b.m.new_block();
    b.m.terminate(e, Term::CondBr(is_lo, then_b, else_b));
    b.barrier(then_b, 9); // Only lanes 0..31 hit SyncThreadGroup!
    b.m.terminate(then_b, Term::Ret);
    b.m.terminate(else_b, Term::Ret);

    let env = SimEnv::seeded(115, 64);
    let _ = eval_module(&b.m, &env);
}

#[test]
fn regression_wavesplit_preserves_amd_slot_table_wave_read_lane_first() {
    // `shader.rs` wraps `SLOT_TABLES` (`t252`) descriptor index loads in `waveReadLaneFirst.i32`
    // as a mandatory AMD RDNA Windows driver workaround (#151/#636). `WAVESPLIT` must NEVER
    // fold `waveReadLaneFirst` away on a `rawBufferLoad` result even when uniform.
    let mut b = Builder::new(Some([32, 1, 1]), 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k4 = b.m.i32(4);
    let iu = b.m.undef(b.t_i32);
    let t252 = b.handle_binding(e, u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0, k0, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let ld = b.raw_load_i32(e, t252, k0, 1, 4);
    let idx = b.m.extract(e, ld, 0);
    let scalarized = b.wave_read_first(e, idx);
    let k_limit = b.m.i32(65536);
    let clamped = b.umin(e, scalarized, k_limit);
    let tex_h = b.handle_heap(e, clamped, false, false);
    let sampled = b.raw_load_i32(e, tex_h, k0, 1, 4);
    let val = b.m.extract(e, sampled, 0);
    let tid = b.tid_flat(e);
    let off = b.m.bin(e, Bin::Shl, tid, k4);
    b.raw_store_i32(e, uav, off, [val, iu, iu, iu], 1, 4);
    b.m.terminate(e, Term::Ret);

    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    let has_wrlf = b.m.blocks_slice().iter().any(|blk| {
        blk.body.iter().any(|&id| {
            matches!(
                b.m.insts_slice()[id as usize].op,
                Op::Call(f, _) if b.m.func_name(f).starts_with("dx.op.waveReadLaneFirst.")
            )
        })
    });
    assert!(
        has_wrlf,
        "WAVESPLIT must preserve waveReadLaneFirst on rawBufferLoad (AMD SLOT_TABLES workaround)"
    );
}

#[test]
fn regression_uniformity_marks_quad_deriv_varying_and_infinite_loop_arm_divergent() {
    // 1. Quad derivative `dx.op.unary.f32(85, x)` (`DerivFineX`) inside divergent control flow
    //    must NOT be treated as `GroupUniform`, so `waveReadLaneFirst` on it must be kept.
    {
        let mut b = Builder::new(None, 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k4 = b.m.i32(4);
        let f1 = b.m.f32(1.0f32.to_bits());
        let iu = b.m.undef(b.t_i32);
        let tid = b.tid(e, 0);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let cond = b.m.cmp(e, pred::EQ, tid, k0);
        let then_b = b.m.new_block();
        let exit_b = b.m.new_block();
        b.m.terminate(e, Term::CondBr(cond, then_b, exit_b));

        let t_f32 = b.m.float();
        let deriv_ty = b.m.func_ty(t_f32, vec![b.t_i32, t_f32]);
        let fn_deriv = b.m.function("dx.op.unary.f32", deriv_ty, Some(Attr::ReadNone), false);
        let k85 = b.m.i32(85);
        let dx = b.m.call(then_b, fn_deriv, vec![k85, f1]);
        let wrlf_ty = b.m.func_ty(t_f32, vec![b.t_i32, t_f32]);
        let fn_wrlf_f32 = b.m.function("dx.op.waveReadLaneFirst.f32", wrlf_ty, Some(Attr::NoUnwind), false);
        let k118 = b.m.i32(118);
        let wr = b.m.call(then_b, fn_wrlf_f32, vec![k118, dx]);
        let wr_i = b.m.cast(then_b, Cast::Bitcast, wr, b.t_i32);
        let off = b.m.bin(then_b, Bin::Shl, tid, k4);
        b.raw_store_i32(then_b, uav, off, [wr_i, iu, iu, iu], 1, 4);
        b.m.terminate(then_b, Term::Br(exit_b));
        b.m.terminate(exit_b, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let kept = b.m.blocks_slice().iter().any(|blk| {
            blk.body.iter().any(|&id| {
                matches!(
                    b.m.insts_slice()[id as usize].op,
                    Op::Call(f, _) if b.m.func_name(f) == "dx.op.waveReadLaneFirst.f32"
                )
            })
        });
        assert!(
            kept,
            "DerivFineX (unary opcode 85) must be Varying so WAVESPLIT keeps waveReadLaneFirst"
        );
    }

    // 2. Divergent branch where one arm is a non-terminating loop (`spin -> spin`) and the
    //    other arm returns (`ret_arm`): `compute_ipdom` must NOT treat `ret_arm` as GroupUniform
    //    and merge two `SyncThreadGroup` barriers in `ret_arm`.
    {
        let mut b = Builder::new(Some([64, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let tid = b.tid_flat(e);
        let cond = b.m.cmp(e, pred::EQ, tid, k0);
        let spin = b.m.new_block();
        let ret_arm = b.m.new_block();
        b.m.terminate(e, Term::CondBr(cond, spin, ret_arm));
        b.m.terminate(spin, Term::Br(spin));
        b.barrier(ret_arm, 9);
        b.barrier(ret_arm, 9);
        b.m.terminate(ret_arm, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let n_barriers = b.m.blocks_slice()[ret_arm]
            .body
            .iter()
            .filter(|&&id| {
                matches!(
                    b.m.insts_slice()[id as usize].op,
                    Op::Call(f, _) if b.m.func_name(f) == "dx.op.barrier"
                )
            })
            .count();
        assert_eq!(
            n_barriers, 2,
            "divergent return arm beside non-terminating loop must not be marked GroupUniform"
        );
    }
}

#[test]
fn regression_load_vec_respects_signed_32bit_offset_cap() {
    // Unclamped loop-phi offset whose `unsigned_max` widens to `u32::MAX` (> `0x7fff_ffc0`)
    // must NOT be widened by `vectorize_raw_loads_tz32` into a vector load.
    let mut b = Builder::new(None, 0);
    let e = b.entry;
    let k0 = b.m.i32(0);
    let k4 = b.m.i32(4);
    let k16 = b.m.i32(16);
    let iu = b.m.undef(b.t_i32);
    let srv = b.handle_heap(e, k0, false, false);
    let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
    let hdr = b.m.new_block();
    let exit = b.m.new_block();
    b.m.terminate(e, Term::Br(hdr));

    let off = b.m.phi(hdr, b.t_i32);
    let o1 = b.m.bin(hdr, Bin::Or, off, k4);
    let l0 = b.raw_load_i32(hdr, srv, off, 1, 4);
    let l1 = b.raw_load_i32(hdr, srv, o1, 1, 4);
    let w0 = b.m.extract(hdr, l0, 0);
    let w1 = b.m.extract(hdr, l1, 0);
    let sum = b.m.bin(hdr, Bin::Add, w0, w1);
    let off_next = b.m.bin(hdr, Bin::Add, off, k16);
    let done = b.m.cmp(hdr, pred::EQ, sum, k0);
    b.m.terminate(hdr, Term::CondBr(done, exit, hdr));
    b.m.set_phi(off, vec![(k0, e), (off_next, hdr)]);

    b.raw_store_i32(exit, uav, k0, [sum, iu, iu, iu], 1, 4);
    b.m.terminate(exit, Term::Ret);

    b.m.optimise(ALL);
    assert_valid_ssa(&b.m);
    assert_eq!(
        b.m.stats().vec_raw_loads,
        0,
        "unclamped offset (> 0x7fff_ffc0) must not be vectorized into a wide raw load"
    );
}

#[test]
fn regression_wavesplit_and_opt_preserve_wrlf_through_select_and_multi_umin() {
    // 1. WAVESPLIT must preserve `waveReadLaneFirst.i32` over a `Select` of two `rawBufferLoad`
    //    results (AMD RDNA Windows #151/#636 `SLOT_TABLES` workaround).
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k4 = b.m.i32(4);
        let iu = b.m.undef(b.t_i32);
        let t252 = b.handle_binding(e, u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let ld0 = b.raw_load_i32(e, t252, k0, 1, 4);
        let ld1 = b.raw_load_i32(e, t252, k4, 1, 4);
        let x0 = b.m.extract(e, ld0, 0);
        let x1 = b.m.extract(e, ld1, 0);
        let cond = b.m.cmp(e, pred::EQ, x0, k0);
        let sel = b.m.select(e, cond, x0, x1);
        let scalarized = b.wave_read_first(e, sel);
        let k_limit = b.m.i32(65536);
        let clamped = b.umin(e, scalarized, k_limit);
        let tex_h = b.handle_heap(e, clamped, false, false);
        let sampled = b.raw_load_i32(e, tex_h, k0, 1, 4);
        let val = b.m.extract(e, sampled, 0);
        let tid = b.tid_flat(e);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [val, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let has_wrlf = b.m.blocks_slice().iter().any(|blk| {
            blk.body.iter().any(|&id| {
                matches!(
                    b.m.insts_slice()[id as usize].op,
                    Op::Call(f, _) if b.m.func_name(f).starts_with("dx.op.waveReadLaneFirst.")
                )
            })
        });
        assert!(
            has_wrlf,
            "WAVESPLIT must preserve waveReadLaneFirst over Select(rawBufferLoad, rawBufferLoad)"
        );
    }

    // 2. `feeds_heap_handle` in `opt.rs` must recognize `waveReadLaneFirst.i32` feeding
    //    `createHandleFromHeap` even when the same `waveReadLaneFirst` feeds an earlier non-heap
    //    `UMin` clamp first.
    {
        let mut b = Builder::new(Some([32, 1, 1]), 0);
        let e = b.entry;
        let k0 = b.m.i32(0);
        let k4 = b.m.i32(4);
        let k100 = b.m.i32(100);
        let k_limit = b.m.i32(65536);
        let iu = b.m.undef(b.t_i32);
        let t252 = b.handle_binding(e, u32::from(SLOT_TABLES), ROOT_CBV_SPACE, 0, k0, false);
        let uav = b.handle_binding(e, 0, ROOT_CBV_SPACE, 1, k0, false);
        let ld = b.raw_load_i32(e, t252, k0, 1, 4);
        let idx = b.m.extract(e, ld, 0);
        let scalarized = b.wave_read_first(e, idx);
        // First UMin does NOT feed a heap handle; second UMin DOES feed createHandleFromHeap.
        let non_heap = b.umin(e, scalarized, k100);
        let heap_idx = b.umin(e, scalarized, k_limit);
        let tex_h = b.handle_heap(e, heap_idx, false, false);
        let sampled = b.raw_load_i32(e, tex_h, k0, 1, 4);
        let val = b.m.extract(e, sampled, 0);
        let out = b.m.bin(e, Bin::Add, val, non_heap);
        let tid = b.tid_flat(e);
        let off = b.m.bin(e, Bin::Shl, tid, k4);
        b.raw_store_i32(e, uav, off, [out, iu, iu, iu], 1, 4);
        b.m.terminate(e, Term::Ret);

        b.m.optimise(ALL);
        assert_valid_ssa(&b.m);
        let has_wrlf = b.m.blocks_slice().iter().any(|blk| {
            blk.body.iter().any(|&id| {
                matches!(
                    b.m.insts_slice()[id as usize].op,
                    Op::Call(f, _) if b.m.func_name(f).starts_with("dx.op.waveReadLaneFirst.")
                )
            })
        });
        assert!(
            has_wrlf,
            "opt must preserve waveReadLaneFirst feeding createHandleFromHeap via a second UMin"
        );
    }
}
