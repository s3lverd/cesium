//! Proven raw-buffer alignment propagation (`tz32` fixed-point lattice) and
//! enhanced contiguous raw-buffer load vectorization (`v2`/`v3`/`v4`).
//!
//! Key soundness invariants:
//! 1. **Monotone trailing-zero lattice (`tz32`)**: tracks the provable count of
//!    trailing zero bits (`0..=32`) for every 32-bit SSA value, starting loop
//!    phis at `TOP = 32` and iterating `min` to a fixed point. This proves
//!    alignment through loop induction variables (`phi(0, off + 16)` => `tz = 4`
//!    => `align = 16`) that depth-bounded recursive DFS cannot solve.
//! 2. **Hardware base-alignment classification**:
//!    - `dx.op.createHandleFromHeap`: `16` bytes
//!    - Root UAV (`createHandleFromBinding`, `class == 1`): `16` bytes
//!    - System root SRVs (`SLOT_TABLES`, `SLOT_SHIFTS`, `SLOT_STRIDES`,
//!      `SLOT_MEMORY`, `SLOT_FAULTS` in `ROOT_CBV_SPACE`): `16` bytes
//!    - Root CBV (`class == 2`): `16` bytes
//!    - **Title root SRV** (`createHandleFromBinding`, `class == 0`, not a
//!      system slot): **strictly `4` bytes maximum** — NEVER upgraded above 4B!
//! 3. **Write-free epoch coalescing**: groups contiguous `+4` scalar
//!    `rawBufferLoad.i32`/`f32` (`mask == 1`, `elem_off = undef`) sharing a
//!    handle and base offset (including loop-phi bases and `or(base, 4/8/12)`
//!    when `tz32(base)` proves bit-disjointness and no 32-bit wrap) into
//!    `v2`/`v3`/`v4` loads with proven alignment.

use super::{Bin, Cast, Const, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand};
use super::opt::Effect;
use crate::emit::shader::{
    ROOT_CBV_SPACE, SLOT_FAULTS, SLOT_MEMORY, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES,
};

/// Monotone trailing-zero table (`0..=32`) for all SSA instructions.
pub(crate) struct Tz32 {
    tz: Vec<u8>,
}

impl Tz32 {
    /// Returns the provable trailing-zero count (`0..=32`) of value `v`.
    #[inline]
    pub(crate) fn value_tz(&self, m: &Module, v: V) -> u8 {
        match v {
            V::Const(c) => match m.consts[c as usize].1 {
                Const::Int(k) => (k as u32).trailing_zeros() as u8,
                _ => 0,
            },
            V::Inst(id) => self.tz.get(id as usize).copied().unwrap_or(0),
            _ => 0,
        }
    }

    /// Provable power-of-two byte alignment of `v`, capped at `max_align` (`4`, `8`, or `16`).
    #[inline]
    pub(crate) fn byte_align(&self, m: &Module, v: V, max_align: u32) -> u32 {
        let pow = self.value_tz(m, v).min(4);
        (1u32 << pow).min(max_align)
    }
}

impl Module {
    /// Computes the fixed-point trailing-zero lattice (`tz32`) over all reachable
    /// SSA instructions.
    pub(crate) fn analyze_tz32(&self) -> Tz32 {
        let n_insts = self.insts.len();
        if self.blocks.is_empty() || n_insts == 0 {
            return Tz32 { tz: Vec::new() };
        }
        let rpo = self.compute_rpo();
        let mut reached = vec![false; self.blocks.len()];
        for &b in &rpo {
            reached[b] = true;
        }
        // Start at TOP = 32 for reachable integer phis/insts; 0 for unreachable/non-int.
        let mut tz = vec![0u8; n_insts];
        for &b in &rpo {
            let blk = &self.blocks[b];
            for &id in blk.phis.iter().chain(&blk.body) {
                if matches!(self.types[self.insts[id as usize].ty.0 as usize], TypeDef::Int(b) if (1..=32).contains(&b))
                {
                    tz[id as usize] = 32;
                }
            }
        }

        let val_tz = |tz: &[u8], v: V| -> u8 {
            match v {
                V::Const(c) => match self.consts[c as usize].1 {
                    Const::Int(k) => (k as u32).trailing_zeros() as u8,
                    _ => 0,
                },
                V::Inst(id) => tz[id as usize],
                _ => 0,
            }
        };

        let mut converged = false;
        for _ in 0..64 {
            let mut changed = false;
            for &b in &rpo {
                let blk = &self.blocks[b];
                for &id in &blk.phis {
                    let TypeDef::Int(bits) = self.types[self.insts[id as usize].ty.0 as usize] else {
                        continue;
                    };
                    if bits == 0 || bits > 32 {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[id as usize].op else {
                        continue;
                    };
                    let mut best = 32u8;
                    let mut any_in = false;
                    for &(v, pred_b) in inc {
                        if !reached[pred_b] {
                            continue;
                        }
                        any_in = true;
                        best = best.min(val_tz(&tz, v));
                    }
                    let next = if any_in { best.min(bits as u8) } else { 0 };
                    if next < tz[id as usize] {
                        tz[id as usize] = next;
                        changed = true;
                    }
                }

                for &id in &blk.body {
                    let TypeDef::Int(bits) = self.types[self.insts[id as usize].ty.0 as usize] else {
                        continue;
                    };
                    if bits == 0 || bits > 32 {
                        continue;
                    }
                    let bits_u8 = bits as u8;
                    let next = match &self.insts[id as usize].op {
                        Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::Xor, a, b_op) => {
                            val_tz(&tz, *a).min(val_tz(&tz, *b_op))
                        }
                        Op::Bin(Bin::And, a, b_op) => val_tz(&tz, *a).max(val_tz(&tz, *b_op)),
                        Op::Bin(Bin::Mul, a, b_op) => {
                            val_tz(&tz, *a).saturating_add(val_tz(&tz, *b_op)).min(bits_u8)
                        }
                        Op::Bin(Bin::Shl, a, sh) => match self.int_k(*sh) {
                            Some((_, s)) if s < u64::from(bits) => {
                                val_tz(&tz, *a).saturating_add(s as u8).min(bits_u8)
                            }
                            _ => val_tz(&tz, *a),
                        },
                        Op::Bin(Bin::LShr | Bin::AShr, a, sh) => match self.int_k(*sh) {
                            Some((_, s)) if s < u64::from(bits) => {
                                val_tz(&tz, *a).saturating_sub(s as u8)
                            }
                            _ => 0,
                        },
                        Op::Cast(Cast::ZExt | Cast::SExt, x) => val_tz(&tz, *x).min(bits_u8),
                        Op::Cast(Cast::Trunc, x) => val_tz(&tz, *x).min(bits_u8),
                        Op::Select(_, a, b_op) => val_tz(&tz, *a).min(val_tz(&tz, *b_op)),
                        Op::Call(f, args)
                            if self.funcs[*f as usize].name == "dx.op.binary.i32"
                                && args.len() == 3
                                && matches!(self.int_value(args[0]), Some(37..=40)) =>
                        {
                            // IMax(37), IMin(38), UMax(39), UMin(40)
                            val_tz(&tz, args[1]).min(val_tz(&tz, args[2]))
                        }
                        _ => 0,
                    }
                    .min(bits_u8);

                    if next < tz[id as usize] {
                        tz[id as usize] = next;
                        changed = true;
                    }
                }
            }
            if !changed {
                converged = true;
                break;
            }
        }

        if !converged {
            tz.fill(0);
        }

        Tz32 { tz }
    }

    /// Hardware base-alignment cap for a raw-buffer resource handle:
    /// - `createHandleFromHeap`: `16`
    /// - Root UAV (`class == 1`) or CBV (`class == 2`): `16`
    /// - System root SRV (`t252`/`t253`/`t255`/`SLOT_MEMORY`/`SLOT_FAULTS` in
    ///   `ROOT_CBV_SPACE`): `16`
    /// - **Title root SRV** (`class == 0`, not a system slot): **strictly `4`**!
    /// - Unknown / phi of mixed handles: `min` of incoming (conservative `4`).
    pub(crate) fn handle_base_align(&self, h: V) -> u32 {
        let mut visiting = Vec::new();
        self.handle_base_align_rec(h, 8, &mut visiting)
    }

    fn handle_base_align_rec(&self, mut h: V, depth: u32, visiting: &mut Vec<u32>) -> u32 {
        for _ in 0..8 {
            let V::Inst(id) = h else { return 4 };
            match &self.insts[id as usize].op {
                Op::Call(f, args) => {
                    let name = self.funcs[*f as usize].name.as_str();
                    if name == "dx.op.annotateHandle" && args.len() >= 2 {
                        h = args[1];
                        continue;
                    }
                    if name == "dx.op.createHandleFromHeap" {
                        return 16;
                    }
                    if name == "dx.op.createHandleFromBinding" && args.len() >= 2 {
                        let V::Const(bind) = args[1] else { return 4 };
                        let Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                            return 4;
                        };
                        if fields.len() < 4 {
                            return 4;
                        }
                        let field = |n: usize| self.int_k(V::Const(fields[n])).map(|(_, k)| k);
                        let (Some(first), Some(last), Some(space), Some(class)) =
                            (field(0), field(1), field(2), field(3))
                        else {
                            return 4;
                        };
                        // class: 0 = SRV, 1 = UAV, 2 = CBV, 3 = Sampler
                        if class == 1 || class == 2 {
                            return 16;
                        }
                        if class == 0
                            && space == u64::from(ROOT_CBV_SPACE)
                            && first == last
                            && (first == u64::from(SLOT_TABLES)
                                || first == u64::from(SLOT_SHIFTS)
                                || first == u64::from(SLOT_STRIDES)
                                || first == u64::from(SLOT_MEMORY)
                                || first == u64::from(SLOT_FAULTS))
                        {
                            return 16;
                        }
                        // Title root SRV: strictly 4B max!
                        return 4;
                    }
                    return 4;
                }
                Op::Select(_, t, f) if depth > 0 => {
                    let a = self.handle_base_align_rec(*t, depth - 1, visiting);
                    let b = self.handle_base_align_rec(*f, depth - 1, visiting);
                    return a.min(b);
                }
                Op::Phi(inc) if depth > 0 && !inc.is_empty() && !visiting.contains(&id) => {
                    visiting.push(id);
                    let mut best = 16u32;
                    for &(v, _) in inc {
                        best = best.min(self.handle_base_align_rec(v, depth - 1, visiting));
                        if best <= 4 {
                            break;
                        }
                    }
                    visiting.pop();
                    return best;
                }
                _ => return 4,
            }
        }
        4
    }

    /// Proven raw-buffer alignment upgrade using the `tz32` fixed-point lattice
    /// and [`Self::handle_base_align`].
    ///
    /// Upgrades `rawBufferLoad` (139) and `rawBufferStore` (140) with `elem_off = undef`
    /// from `align = 4` (or `8`) to `8` / `16` ONLY when BOTH the offset is proven
    /// aligned AND the resource handle's base alignment allows it (title root SRVs
    /// are strictly capped at 4 bytes).
    pub(crate) fn upgrade_raw_alignments_proven(&mut self) -> bool {
        let mut is_raw_load = vec![false; self.funcs.len()];
        let mut is_raw_store = vec![false; self.funcs.len()];
        let mut any = false;
        for (idx, f) in self.funcs.iter().enumerate() {
            let short = f.name.strip_prefix("dx.op.").unwrap_or(&f.name);
            if short.starts_with("rawBufferLoad.") {
                is_raw_load[idx] = true;
                any = true;
            } else if short.starts_with("rawBufferStore.") {
                is_raw_store[idx] = true;
                any = true;
            }
        }
        if !any {
            return false;
        }
        let tz = self.analyze_tz32();
        let reached = self.reached();
        let mut updates: Vec<(u32, usize, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let (align_idx, expect_op, expect_len) = if is_raw_load[*f as usize] {
                    (5usize, 139u64, 6usize)
                } else if is_raw_store[*f as usize] {
                    (9usize, 140u64, 10usize)
                } else {
                    continue;
                };
                if args.len() != expect_len
                    || self.int_k(args[0]) != Some((32, expect_op))
                    || !self.is_undef_val(args[3])
                {
                    continue;
                }
                let Some((32, orig)) = self.int_k(args[align_idx]) else {
                    continue;
                };
                let orig = orig as u32;
                if !(4..16).contains(&orig) {
                    continue;
                }
                let base_cap = self.handle_base_align(args[1]);
                if base_cap <= orig {
                    continue;
                }
                let proven = tz.byte_align(self, args[2], base_cap).max(orig);
                if proven > orig {
                    updates.push((id, align_idx, proven));
                }
            }
        }
        if updates.is_empty() {
            return false;
        }
        for (id, align_idx, next) in updates {
            let a_val = self.i32(next);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[align_idx] = a_val;
            }
        }
        true
    }

    /// Enhanced write-free epoch raw-buffer load coalescing (`v2`/`v3`/`v4`)
    /// powered by [`Tz32`] and [`super::int_range::IntFacts`].
    ///
    /// Complements `opt::coalesce_raw_loads` by handling:
    /// - Read-only raw SRV handles (`is_read_only_raw_srv_handle`, never UAVs)
    ///   inside write-free epochs.
    /// - Loop-phi bases whose alignment `tz32(base) >= 4` proves that offsets
    ///   `base + {0, 4, 8, 12}` (or `base | {4, 8, 12}`) lie inside the same
    ///   16-byte chunk and can NEVER wrap 32-bit unsigned arithmetic!
    /// - Respects hardware base alignment (never exceeding `handle_base_align`).
    pub(crate) fn vectorize_raw_loads_tz32(&mut self, effects: &[Effect]) -> bool {
        let is_raw_load: Vec<bool> = self
            .funcs
            .iter()
            .map(|f| f.name == "dx.op.rawBufferLoad.i32" || f.name == "dx.op.rawBufferLoad.f32")
            .collect();
        if !is_raw_load.iter().any(|&x| x) {
            return false;
        }
        let tz = self.analyze_tz32();
        let facts = self.analyze_int_facts();
        let ff = self.fixed_funcs();
        let heap_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromHeap")
            .map(|i| i as u32);
        let reached = self.reached();
        let n_insts = self.insts.len();

        // Only coalesce scalar loads (`mask == 1`) whose result is ONLY read via
        // `Op::Extract(_, 0)`.
        let mut only_extract0 = vec![true; n_insts];
        let mut has_extract0 = vec![false; n_insts];
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &u in blk.phis.iter().chain(&blk.body) {
                match &self.insts[u as usize].op {
                    Op::Extract(V::Inst(src), 0) => {
                        has_extract0[*src as usize] = true;
                    }
                    Op::Extract(V::Inst(src), _) => {
                        only_extract0[*src as usize] = false;
                    }
                    op => for_each_operand(op, |v| {
                        if let V::Inst(src) = v {
                            only_extract0[src as usize] = false;
                        }
                    }),
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = blk.term {
                only_extract0[src as usize] = false;
            }
        }

        // Decompose offset `v` into `(base, delta_bytes, nowrap_chunk_16)` where
        // `v == base + delta_bytes` (wrapping-exact) and `delta_bytes % 4 == 0`.
        let decompose = |v: V| -> (Option<V>, u32, bool) {
            if let Some((32, k)) = self.int_k(v) {
                return (None, k as u32, true);
            }
            if let V::Inst(id) = v {
                match self.insts[id as usize].op {
                    Op::Bin(Bin::Add, a, b) => {
                        let pair = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((32, k))) => Some((a, k as u32)),
                            (Some((32, k)), None) => Some((b, k as u32)),
                            _ => None,
                        };
                        if let Some((base, d)) = pair {
                            let same_chunk = tz.value_tz(self, base) >= 4 && d <= 12;
                            let range_nowrap =
                                u64::from(facts.unsigned_max(self, base)) + u64::from(d)
                                    <= u64::from(u32::MAX);
                            if same_chunk || range_nowrap {
                                return (Some(base), d, same_chunk);
                            }
                        }
                    }
                    Op::Bin(Bin::Or, a, b) => {
                        let pair = match (self.int_k(a), self.int_k(b)) {
                            (None, Some((32, k))) => Some((a, k as u32)),
                            (Some((32, k)), None) => Some((b, k as u32)),
                            _ => None,
                        };
                        if let Some((base, d)) = pair {
                            let bt = tz.value_tz(self, base);
                            let low_mask = if bt >= 32 {
                                u32::MAX
                            } else if bt == 0 {
                                0
                            } else {
                                (1u32 << bt) - 1
                            };
                            if (d & !low_mask) == 0 {
                                let same_chunk = bt >= 4 && d <= 12;
                                return (Some(base), d, same_chunk);
                            }
                        }
                    }
                    _ => {}
                }
            }
            (Some(v), 0, tz.value_tz(self, v) >= 4)
        };

        #[derive(Clone, Copy)]
        struct ScalarLoad {
            id: u32,
            pos: usize,
            func_id: u32,
            handle: V,
            off_v: V,
            base: Option<V>,
            delta: u32,
            orig_align: u32,
        }

        let mut widened: Vec<(u32, u8, u32)> = Vec::new();
        let mut removed = vec![false; n_insts];
        // Map removed load id -> (anchor_load_id, lane_index 0..4)
        let mut rewrites: Vec<Option<(u32, u32)>> = vec![None; n_insts];
        // Instruction hoisting needed when anchor isn't the earliest in the group.
        let mut move_after: Vec<(usize, u32, u32)> = Vec::new();

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] || blk.body.len() < 2 {
                continue;
            }
            let mut epoch_loads: Vec<ScalarLoad> = Vec::new();

            let flush_epoch = |m: &Module,
                               loads: &mut Vec<ScalarLoad>,
                               widened: &mut Vec<(u32, u8, u32)>,
                               removed: &mut [bool],
                               rewrites: &mut [Option<(u32, u32)>],
                               move_after: &mut Vec<(usize, u32, u32)>| {
                if loads.len() < 2 {
                    loads.clear();
                    return;
                }
                // Group by `(func_id, handle, base)`.
                let mut groups: FxHashMap<(u32, V, Option<V>), Vec<usize>> = FxHashMap::default();
                for (idx, ld) in loads.iter().enumerate() {
                    groups
                        .entry((ld.func_id, ld.handle, ld.base))
                        .or_default()
                        .push(idx);
                }

                // Deterministic order by earliest load position in each group.
                let mut group_list: Vec<Vec<usize>> = groups.into_values().collect();
                group_list.sort_by_key(|g| loads[g[0]].pos);

                for idxs in group_list {
                    if idxs.len() < 2 {
                        continue;
                    }
                    let mut items: Vec<ScalarLoad> = idxs.iter().map(|&i| loads[i]).collect();
                    items.sort_by_key(|x| (x.delta, x.pos));
                    // Deduplicate identical deltas within the same write-free epoch.
                    let mut uniq: Vec<ScalarLoad> = Vec::with_capacity(items.len());
                    for item in items {
                        if let Some(last) = uniq.last()
                            && last.delta == item.delta
                        {
                            // Identical load in same write-free epoch: reuse earlier one.
                            if last.pos < item.pos {
                                removed[item.id as usize] = true;
                                rewrites[item.id as usize] = Some((last.id, 0));
                            }
                            continue;
                        }
                        uniq.push(item);
                    }

                    let mut i = 0;
                    while i + 1 < uniq.len() {
                        let start = uniq[i];
                        // Match baseline `coalesce_raw_loads` signed-32-bit raw-offset guard
                        // (`<= 0x7fff_ffc0`) before widening scalar raw loads into vector loads.
                        if facts.unsigned_max(m, start.off_v) > 0x7fff_ffc0 {
                            i += 1;
                            continue;
                        }
                        let mut run = 1usize;
                        while i + run < uniq.len()
                            && run < 4
                            && uniq[i + run].delta == start.delta.wrapping_add((run as u32) * 4)
                        {
                            // Verify no 32-bit wrap between `start.delta` and `uniq[i + run].delta`.
                            let d_end = uniq[i + run].delta;
                            let no_wrap = match start.base {
                                None => d_end >= start.delta,
                                Some(base_v) => {
                                    let btz = tz.value_tz(m, base_v);
                                    let same_16b = btz >= 4 && (start.delta & !15) == (d_end & !15);
                                    let range_ok = u64::from(facts.unsigned_max(m, base_v))
                                        + u64::from(d_end)
                                        <= u64::from(u32::MAX);
                                    same_16b || range_ok
                                }
                            };
                            if !no_wrap {
                                break;
                            }
                            run += 1;
                        }

                        if run >= 2 {
                            let group = &uniq[i..i + run];
                            // Only coalesce if anchor `start` dominates (appears before or can
                            // safely move before) all other members of the group.
                            let earliest_pos = group.iter().map(|x| x.pos).min().unwrap();
                            let can_place_at_earliest = if start.pos == earliest_pos {
                                true
                            } else {
                                // Check that `start.off_v` and `start.handle` are defined before
                                // `earliest_pos` in this block (or outside this block).
                                let ok_v = |v: V| -> bool {
                                    let V::Inst(vid) = v else { return true };
                                    match m.blocks[b].body.iter().position(|&x| x == vid) {
                                        Some(p) => p < earliest_pos,
                                        None => true,
                                    }
                                };
                                ok_v(start.off_v) && ok_v(start.handle)
                            };

                            if can_place_at_earliest {
                                let new_mask: u8 = match run {
                                    2 => 3,
                                    3 => 7,
                                    4 => 15,
                                    _ => unreachable!(),
                                };
                                let base_cap = m.handle_base_align(start.handle);
                                let new_align = tz
                                    .byte_align(m, start.off_v, base_cap)
                                    .max(start.orig_align)
                                    .min(base_cap)
                                    .max(4);
                                widened.push((start.id, new_mask, new_align));
                                if start.pos > earliest_pos {
                                    let earliest_id =
                                        group.iter().min_by_key(|x| x.pos).unwrap().id;
                                    move_after.push((b, start.id, earliest_id));
                                }
                                for (lane, item) in group.iter().enumerate().skip(1) {
                                    removed[item.id as usize] = true;
                                    rewrites[item.id as usize] = Some((start.id, lane as u32));
                                }
                                i += run;
                                continue;
                            }
                        }
                        i += 1;
                    }
                }
                loads.clear();
            };

            for (pos, &id) in blk.body.iter().enumerate() {
                let inst = &self.insts[id as usize];
                let breaks_epoch = match &inst.op {
                    Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => true,
                    Op::Call(f, _) => effects[*f as usize] == Effect::Writes,
                    _ => false,
                };
                if breaks_epoch {
                    flush_epoch(
                        self,
                        &mut epoch_loads,
                        &mut widened,
                        &mut removed,
                        &mut rewrites,
                        &mut move_after,
                    );
                    continue;
                }
                let Op::Call(f, args) = &inst.op else {
                    continue;
                };
                if !is_raw_load[*f as usize]
                    || args.len() != 6
                    || self.int_k(args[0]) != Some((32, 139))
                    || !self.is_undef_val(args[3])
                    || self.int_k(args[4]) != Some((8, 1))
                    || !only_extract0[id as usize]
                    || !has_extract0[id as usize]
                    || !self.is_read_only_raw_srv_handle(args[1], &ff, heap_fn)
                {
                    continue;
                }
                let Some((32, orig_align)) = self.int_k(args[5]) else {
                    continue;
                };
                let (base, delta, _chunk) = decompose(args[2]);
                if delta % 4 != 0 {
                    continue;
                }
                epoch_loads.push(ScalarLoad {
                    id,
                    pos,
                    func_id: *f,
                    handle: args[1],
                    off_v: args[2],
                    base,
                    delta,
                    orig_align: orig_align as u32,
                });
            }
            flush_epoch(
                self,
                &mut epoch_loads,
                &mut widened,
                &mut removed,
                &mut rewrites,
                &mut move_after,
            );
        }

        if widened.is_empty() && !removed.iter().any(|&r| r) {
            return false;
        }

        // Apply moves so every widened anchor dominates all extracts that rewrite to it.
        for (b, anchor_id, before_id) in move_after {
            let body = &mut self.blocks[b].body;
            if let Some(a_pos) = body.iter().position(|&x| x == anchor_id)
                && let Some(b_pos) = body.iter().position(|&x| x == before_id)
                && a_pos > b_pos
            {
                let elem = body.remove(a_pos);
                body.insert(b_pos, elem);
            }
        }

        // Update widened anchors' mask & alignment.
        for (anchor_id, new_mask, new_align) in widened {
            let m_val = self.i8(new_mask);
            let a_val = self.i32(new_align);
            if let Op::Call(_, args) = &mut self.insts[anchor_id as usize].op {
                args[4] = m_val;
                args[5] = a_val;
            }
        }

        // Rewrite `Op::Extract(removed_load, 0)` -> `Op::Extract(anchor_load, lane)`
        // transitively so deduplicated loads whose target was later coalesced never
        // leave dangling references to deleted loads.
        let resolve_rewrite = |start: u32| -> Option<(u32, u32)> {
            let (mut cur, mut lane) = rewrites[start as usize]?;
            for _ in 0..16 {
                if let Some((next, next_lane)) = rewrites[cur as usize] {
                    if next == cur {
                        break;
                    }
                    cur = next;
                    lane += next_lane;
                } else {
                    break;
                }
            }
            Some((cur, lane))
        };
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                if let Op::Extract(V::Inst(src), 0) = self.insts[id as usize].op
                    && let Some((anchor, lane)) = resolve_rewrite(src)
                {
                    self.insts[id as usize].op = Op::Extract(V::Inst(anchor), lane);
                }
            }
        }

        // Remove coalesced redundant scalar loads from block bodies.
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&id| !removed[id as usize]);
        }

        true
    }
}
