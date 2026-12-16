//! Register-pressure occupancy-cliff analyzer and recovery pass.
//!
//! Targets high-pressure Wave32 compute and pixel shaders hovering above
//! NVIDIA Ada/Ampere and AMD RDNA2/3 VGPR occupancy cliffs (`64`, `80`, `96`,
//! `128`, `168` registers):
//! 1. Computes exact per-instruction SSA live counts and register-width
//!    estimates (`analyze_pressure`) across every reachable basic block.
//! 2. When peak estimated VGPR pressure exceeds 64 (and especially near an
//!    occupancy cliff), performs:
//!    - **Same-block sinking** of 0-operand handles/sysvals (`createHandleFromBinding`,
//!      `createHandleFromHeap(const)`, `threadId`, `groupId`, `waveGetLaneIndex`)
//!      and cheap 1-operand address/cast/ALU ops past intervening live spans
//!      directly to their sole use.
//!    - **Cross-block sinking** of single-use cheap pure/uniform/handle/sysval
//!      instructions from a dominating block into the use block (never into a
//!      deeper loop!) immediately before their sole use.
//!    - **Bounded rematerialization (cloning)** of multi-use (`2..=4` uses)
//!      cheap 0-operand or 1-operand pure/uniform/address/handle/sysval ops
//!      whose live range spans the peak-pressure point, pulling peak live
//!      registers across the occupancy cliff without changing semantics.

use super::{Bin, Cast, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::opt::dominates;

/// Wave32 VGPR occupancy cliffs (conservative NVIDIA Ada/Ampere + AMD RDNA2/3 tiers).
pub const WAVE32_CLIFFS: &[usize] = &[32, 40, 48, 64, 80, 96, 128, 168, 255];

/// Maps estimated VGPR count to active Wave32 waves per SM partition / SIMD.
pub fn wave32_occupancy_waves(est_vgprs: usize) -> u32 {
    match est_vgprs {
        0..=32 => 16,
        33..=40 => 12,
        41..=48 => 10,
        49..=64 => 8,
        65..=80 => 6,
        81..=96 => 5,
        97..=128 => 4,
        129..=168 => 3,
        169..=255 => 2,
        _ => 1,
    }
}

/// Summary of SSA live-range pressure and Wave32 occupancy tier for a [`Module`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PressureReport {
    /// Peak simultaneous live SSA values across all reachable blocks.
    pub peak_live_values: usize,
    /// Peak width-weighted estimated VGPR count across all reachable blocks.
    pub peak_est_vgprs: usize,
    /// Estimated Wave32 occupancy (waves per partition/SIMD).
    pub wave32_occupancy_waves: u32,
    /// Target cliff immediately below `peak_est_vgprs` (if `peak_est_vgprs > 32`).
    pub target_cliff: Option<usize>,
    /// Number of reachable blocks whose peak estimated VGPRs exceed 64.
    pub blocks_above_64: usize,
    /// Block index where peak pressure occurs.
    pub peak_block: usize,
}

/// Estimated register footprint (in 32-bit VGPR equivalents) of an SSA value's type.
/// `i1` predicates are counted as 0 VGPRs here (or tracked in `peak_live_values`),
/// `i32`/`f32`/`half`/`Handle`/`Ptr` = 1, `i64`/`f64` = 2, 4-element `ResRet`/`CBufRet` = 4.
fn type_reg_weight(m: &Module, id: u32) -> usize {
    match &m.types[m.insts[id as usize].ty.0 as usize] {
        TypeDef::Void => 0,
        TypeDef::Int(1) => 0, // predicate register, not VGPR
        TypeDef::Int(b) if *b <= 32 => 1,
        TypeDef::Int(b) => ((*b as usize) + 31) / 32,
        TypeDef::Half | TypeDef::Float | TypeDef::Ptr(..) => 1,
        TypeDef::Double => 2,
        TypeDef::Struct(name, fields) => {
            if name.as_deref() == Some("dx.types.Handle") {
                1
            } else {
                fields.len().clamp(1, 4)
            }
        }
        TypeDef::Array(n, _) => (*n as usize).min(4),
        TypeDef::Func(..) => 0,
    }
}

/// Internal per-block liveness snapshot used by both reporting and cliff recovery.
struct LivenessDetail {
    peak_values: Vec<usize>,
    peak_vgprs: Vec<usize>,
    /// Set of SSA instruction IDs live at the single highest-pressure point of each block.
    live_at_peak: Vec<Vec<u32>>,
    def_block: Vec<usize>,
    /// Deduplicated natural loops (one membership bitmap per unique loop header).
    loops: Vec<Vec<bool>>,
}

impl LivenessDetail {
    /// True iff every natural loop containing `use_b` also contains `def_b`
    /// (prevents sinking/cloning into deeper nested loops OR into sibling loops).
    #[inline]
    fn same_or_outer_loop(&self, def_b: usize, use_b: usize) -> bool {
        self.loops.iter().all(|in_l| !in_l[use_b] || in_l[def_b])
    }
}

fn compute_natural_loops(m: &Module, tree: &super::opt::Tree) -> Vec<Vec<bool>> {
    let n = m.blocks.len();
    let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
    for &b in &tree.order {
        for &h in successors(m.blocks[b].term).iter() {
            if !dominates(&tree.idom, h, b) {
                continue;
            }
            let at = match loops.iter().position(|l| l.0 == h) {
                Some(at) => at,
                None => {
                    let mut in_loop = vec![false; n];
                    in_loop[h] = true;
                    loops.push((h, in_loop));
                    loops.len() - 1
                }
            };
            let mut stack = vec![b];
            while let Some(x) = stack.pop() {
                if !loops[at].1[x] {
                    loops[at].1[x] = true;
                    stack.extend(tree.preds[x].iter().copied());
                }
            }
        }
    }
    loops.into_iter().map(|(_, in_l)| in_l).collect()
}

fn compute_liveness_detail(m: &Module, tree: &super::opt::Tree) -> LivenessDetail {
    let n_blk = m.blocks.len();
    let n_insts = m.insts.len();
    let mut def_block = vec![usize::MAX; n_insts];
    for &b in &tree.order {
        for &id in m.blocks[b].phis.iter().chain(&m.blocks[b].body) {
            def_block[id as usize] = b;
        }
    }
    let loops = compute_natural_loops(m, tree);

    // Collect cross-block values (values used in a block != def_block, or in any Phi).
    let mut is_cross = vec![false; n_insts];
    for &b in &tree.order {
        for &p in &m.blocks[b].phis {
            for_each_operand(&m.insts[p as usize].op, |v| {
                if let V::Inst(src) = v
                    && def_block[src as usize] != usize::MAX
                {
                    is_cross[src as usize] = true;
                }
            });
        }
        for &id in &m.blocks[b].body {
            for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && def_block[src as usize] != usize::MAX
                    && def_block[src as usize] != b
                {
                    is_cross[src as usize] = true;
                }
            });
        }
        if let Some(Term::CondBr(V::Inst(src), ..)) = m.blocks[b].term
            && def_block[src as usize] != usize::MAX
            && def_block[src as usize] != b
        {
            is_cross[src as usize] = true;
        }
    }

    let mut cross_ids: Vec<u32> = Vec::new();
    let mut cross_slot = vec![u32::MAX; n_insts];
    for id in 0..n_insts {
        if is_cross[id] {
            cross_slot[id] = cross_ids.len() as u32;
            cross_ids.push(id as u32);
        }
    }

    let words = cross_ids.len().div_ceil(64);
    let mut live_in = vec![vec![0u64; words]; n_blk];
    let mut live_out = vec![vec![0u64; words]; n_blk];

    if words > 0 {
        let mut use_before_def = vec![vec![0u64; words]; n_blk];
        let mut defs = vec![vec![0u64; words]; n_blk];
        let mut phi_defs = vec![vec![0u64; words]; n_blk];
        for &b in &tree.order {
            for &p in &m.blocks[b].phis {
                let c = cross_slot[p as usize];
                if c != u32::MAX {
                    phi_defs[b][(c >> 6) as usize] |= 1u64 << (c & 63);
                }
            }
            for &id in &m.blocks[b].body {
                for_each_operand(&m.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        let c = cross_slot[src as usize];
                        if c != u32::MAX {
                            let w = (c >> 6) as usize;
                            let bit = 1u64 << (c & 63);
                            if (defs[b][w] & bit) == 0 && (phi_defs[b][w] & bit) == 0 {
                                use_before_def[b][w] |= bit;
                            }
                        }
                    }
                });
                let c = cross_slot[id as usize];
                if c != u32::MAX {
                    defs[b][(c >> 6) as usize] |= 1u64 << (c & 63);
                }
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = m.blocks[b].term {
                let c = cross_slot[src as usize];
                if c != u32::MAX {
                    let w = (c >> 6) as usize;
                    let bit = 1u64 << (c & 63);
                    if (defs[b][w] & bit) == 0 && (phi_defs[b][w] & bit) == 0 {
                        use_before_def[b][w] |= bit;
                    }
                }
            }
        }

        // Standard backward dataflow fixed point.
        for _ in 0..64 {
            let mut changed = false;
            for &b in tree.order.iter().rev() {
                for w in 0..words {
                    let mut out_w = 0u64;
                    for &s in successors(m.blocks[b].term).iter() {
                        out_w |= live_in[s][w] & !phi_defs[s][w];
                    }
                    // Add phi incoming operands from predecessor `b`.
                    for &s in successors(m.blocks[b].term).iter() {
                        for &p in &m.blocks[s].phis {
                            if let Op::Phi(inc) = &m.insts[p as usize].op {
                                for &(val, pred_b) in inc {
                                    if pred_b == b
                                        && let V::Inst(src) = val
                                    {
                                        let c = cross_slot[src as usize];
                                        if c != u32::MAX && (c >> 6) as usize == w {
                                            out_w |= 1u64 << (c & 63);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let in_w = use_before_def[b][w] | (out_w & !defs[b][w]) | phi_defs[b][w];
                    if out_w != live_out[b][w] || in_w != live_in[b][w] {
                        live_out[b][w] = out_w;
                        live_in[b][w] = in_w;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
    }

    let weights: Vec<usize> = (0..n_insts)
        .map(|id| type_reg_weight(m, id as u32))
        .collect();

    let mut peak_values = vec![0usize; n_blk];
    let mut peak_vgprs = vec![0usize; n_blk];
    let mut live_at_peak: Vec<Vec<u32>> = vec![Vec::new(); n_blk];

    let mut cur_live = vec![false; n_insts];
    let mut cur_list: Vec<u32> = Vec::new();

    for &b in &tree.order {
        cur_list.clear();
        let mut cur_vals = 0usize;
        let mut cur_regs = 0usize;

        let add_live = |id: u32,
                        cur_live: &mut [bool],
                        cur_list: &mut Vec<u32>,
                        cur_vals: &mut usize,
                        cur_regs: &mut usize| {
            if !cur_live[id as usize] {
                cur_live[id as usize] = true;
                cur_list.push(id);
                *cur_vals += 1;
                *cur_regs += weights[id as usize];
            }
        };
        let rem_live = |id: u32,
                        cur_live: &mut [bool],
                        cur_vals: &mut usize,
                        cur_regs: &mut usize| {
            if cur_live[id as usize] {
                cur_live[id as usize] = false;
                *cur_vals = cur_vals.saturating_sub(1);
                *cur_regs = cur_regs.saturating_sub(weights[id as usize]);
            }
        };

        // Seed from `live_out[b]`.
        for (w, &bits) in live_out[b].iter().enumerate() {
            let mut x = bits;
            while x != 0 {
                let tz = x.trailing_zeros() as usize;
                let cid = (w << 6) + tz;
                add_live(
                    cross_ids[cid],
                    &mut cur_live,
                    &mut cur_list,
                    &mut cur_vals,
                    &mut cur_regs,
                );
                x &= x - 1;
            }
        }
        if let Some(Term::CondBr(V::Inst(c), ..)) = m.blocks[b].term
            && def_block[c as usize] != usize::MAX
        {
            add_live(c, &mut cur_live, &mut cur_list, &mut cur_vals, &mut cur_regs);
        }

        let mut best_vals = cur_vals;
        let mut best_regs = cur_regs;
        let mut best_snapshot: Vec<u32> = Vec::new();
        if best_regs > 64 {
            best_snapshot = cur_list.iter().copied().filter(|&x| cur_live[x as usize]).collect();
        }

        for &id in m.blocks[b].body.iter().rev() {
            // Check pressure right at definition (before retiring `id` and adding operands,
            // and right after adding operands).
            rem_live(id, &mut cur_live, &mut cur_vals, &mut cur_regs);
            for_each_operand(&m.insts[id as usize].op, |v| {
                if let V::Inst(src) = v
                    && def_block[src as usize] != usize::MAX
                {
                    add_live(src, &mut cur_live, &mut cur_list, &mut cur_vals, &mut cur_regs);
                }
            });
            if cur_vals > best_vals {
                best_vals = cur_vals;
            }
            if cur_regs > best_regs {
                best_regs = cur_regs;
                if best_regs > 64 {
                    best_snapshot = cur_list
                        .iter()
                        .copied()
                        .filter(|&x| cur_live[x as usize])
                        .collect();
                }
            }
        }

        // Clean `cur_live` flags for next block.
        for &x in &cur_list {
            cur_live[x as usize] = false;
        }

        peak_values[b] = best_vals;
        peak_vgprs[b] = best_regs;
        live_at_peak[b] = best_snapshot;
    }

    LivenessDetail {
        peak_values,
        peak_vgprs,
        live_at_peak,
        def_block,
        loops,
    }
}

/// Whether `id` is a cheap 0- or 1-operand pure/uniform/handle/sysval instruction
/// safe to sink or rematerialize (clone) to relieve VGPR occupancy pressure.
fn is_remat_candidate(m: &Module, id: u32) -> Option<Option<u32>> {
    let inst = &m.insts[id as usize];
    let ok = match &inst.op {
        Op::Cast(Cast::Bitcast | Cast::Trunc | Cast::ZExt | Cast::SExt, _) => true,
        Op::Gep(..) => true,
        Op::Bin(Bin::Add | Bin::Sub | Bin::Or | Bin::And | Bin::Xor, a, b)
            if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(_))
                && (m.int_k(*a).is_some() || m.int_k(*b).is_some()) =>
        {
            true
        }
        Op::Bin(Bin::Shl | Bin::LShr | Bin::AShr, _, rhs)
            if matches!(m.types[inst.ty.0 as usize], TypeDef::Int(bits) if m.int_k(*rhs).is_some_and(|(_, k)| k < u64::from(bits))) =>
        {
            true
        }
        Op::Call(f, args) => {
            let full = m.funcs[*f as usize].name.as_str();
            let short = full.strip_prefix("dx.op.").unwrap_or(full);
            let base = short.split('.').next().unwrap_or(short);
            match base {
                "createHandleFromBinding" | "annotateHandle" => true,
                "createHandleFromHeap" => args.get(3).and_then(|&nu| m.int_k(nu)) == Some((1, 0)),
                "threadId"
                | "groupId"
                | "threadIdInGroup"
                | "flattenedThreadIdInGroup"
                | "waveGetLaneIndex"
                | "waveGetLaneCount" => true,
                _ => false,
            }
        }
        _ => false,
    };
    if !ok {
        return None;
    }
    // Require <= 1 distinct SSA operand so sinking/cloning never increases net live count!
    let mut sole_op: Option<u32> = None;
    let mut valid = true;
    for_each_operand(&inst.op, |v| {
        if let V::Inst(src) = v {
            match sole_op {
                None => sole_op = Some(src),
                Some(prev) if prev == src => {}
                Some(_) => valid = false,
            }
        }
    });
    if valid { Some(sole_op) } else { None }
}

impl Module {
    /// Computes exact SSA live-range pressure and Wave32 occupancy tier report.
    pub fn analyze_pressure(&self) -> PressureReport {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return PressureReport {
                wave32_occupancy_waves: 16,
                ..Default::default()
            };
        }
        let tree = self.dominator_tree();
        let detail = compute_liveness_detail(self, &tree);
        let mut peak_live_values = 0usize;
        let mut peak_est_vgprs = 0usize;
        let mut peak_block = 0usize;
        let mut blocks_above_64 = 0usize;
        for &b in &tree.order {
            if detail.peak_values[b] > peak_live_values {
                peak_live_values = detail.peak_values[b];
            }
            if detail.peak_vgprs[b] > peak_est_vgprs {
                peak_est_vgprs = detail.peak_vgprs[b];
                peak_block = b;
            }
            if detail.peak_vgprs[b] > 64 {
                blocks_above_64 += 1;
            }
        }
        let target_cliff = WAVE32_CLIFFS
            .iter()
            .rev()
            .copied()
            .find(|&c| c < peak_est_vgprs);
        PressureReport {
            peak_live_values,
            peak_est_vgprs,
            wave32_occupancy_waves: wave32_occupancy_waves(peak_est_vgprs),
            target_cliff,
            blocks_above_64,
            peak_block,
        }
    }

    /// Occupancy-cliff register-pressure recovery pass.
    ///
    /// Runs when peak estimated VGPR pressure exceeds 64:
    /// 1. Sinks single-use cheap handles/sysvals/address/ALU ops (both same-block
    ///    and cross-block at `<=` loop depth) directly before their sole use.
    /// 2. Rematerializes (clones) multi-use (`2..=4`) cheap 0/1-operand ops whose
    ///    live range spans the peak-pressure cliff (`64 / 80 / 96 / 128 / 168`)
    ///    when cloning strictly relieves peak live pressure without deepening loops.
    pub(crate) fn recover_occupancy_cliffs(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.len() <= 64 {
            return false;
        }
        let tree = self.dominator_tree();
        let detail = compute_liveness_detail(self, &tree);
        let max_vgprs = tree
            .order
            .iter()
            .map(|&b| detail.peak_vgprs[b])
            .max()
            .unwrap_or(0);
        if max_vgprs <= 64 {
            return false;
        }

        let n_insts = self.insts.len();
        // Record all uses `(block, inst_or_u32max_for_phi_or_term)` per SSA instruction.
        let mut uses: Vec<Vec<(usize, u32)>> = vec![Vec::new(); n_insts];
        let mut has_phi_or_term_use = vec![false; n_insts];
        for &b in &tree.order {
            for &p in &self.blocks[b].phis {
                for_each_operand(&self.insts[p as usize].op, |v| {
                    if let V::Inst(src) = v {
                        has_phi_or_term_use[src as usize] = true;
                        uses[src as usize].push((b, u32::MAX));
                    }
                });
            }
            for &id in &self.blocks[b].body {
                for_each_operand(&self.insts[id as usize].op, |v| {
                    if let V::Inst(src) = v {
                        uses[src as usize].push((b, id));
                    }
                });
            }
            if let Some(Term::CondBr(V::Inst(src), ..)) = self.blocks[b].term {
                has_phi_or_term_use[src as usize] = true;
                uses[src as usize].push((b, u32::MAX));
            }
        }

        let mut changed = false;

        // Collect the set of instructions live at peak in any block above 64 VGPRs.
        let mut live_at_cliff = vec![false; n_insts];
        for &b in &tree.order {
            if detail.peak_vgprs[b] > 64 {
                for &id in &detail.live_at_peak[b] {
                    live_at_cliff[id as usize] = true;
                }
            }
        }

        // Phase 1: Single-use same-block & cross-block sinking for instructions live at a cliff.
        // Only sink when `loop_depth[use_b] <= loop_depth[def_b]` and every operand
        // is already live at the peak (or 0-operand), so net peak pressure strictly drops!
        let mut sink_moves: Vec<(usize, usize, u32, u32)> = Vec::new();
        let mut moved = vec![false; n_insts];
        for id in (0..n_insts as u32).rev() {
            if !live_at_cliff[id as usize] || has_phi_or_term_use[id as usize] {
                continue;
            }
            if uses[id as usize].len() != 1 {
                continue;
            }
            let Some(sole_op) = is_remat_candidate(self, id) else {
                continue;
            };
            if let Some(op_id) = sole_op
                && (!live_at_cliff[op_id as usize] || moved[op_id as usize])
            {
                continue;
            }
            let def_b = detail.def_block[id as usize];
            let (use_b, use_id) = uses[id as usize][0];
            if def_b == usize::MAX || use_id == u32::MAX || use_id == id || moved[use_id as usize] {
                continue;
            }
            if !detail.same_or_outer_loop(def_b, use_b) {
                continue;
            }
            if !dominates(&tree.idom, def_b, use_b) {
                continue;
            }
            // Ensure operand (if any) dominates `use_b`.
            if let Some(op_id) = sole_op {
                let op_b = detail.def_block[op_id as usize];
                if op_b == usize::MAX || !dominates(&tree.idom, op_b, use_b) {
                    continue;
                }
            }
            if def_b == use_b {
                let body = &self.blocks[def_b].body;
                let (Some(dp), Some(up)) = (
                    body.iter().position(|&x| x == id),
                    body.iter().position(|&x| x == use_id),
                ) else {
                    continue;
                };
                if up <= dp + 2 {
                    continue;
                }
            }
            moved[id as usize] = true;
            sink_moves.push((def_b, use_b, id, use_id));
        }

        for (def_b, use_b, id, use_id) in sink_moves {
            if let Some(dp) = self.blocks[def_b].body.iter().position(|&x| x == id) {
                self.blocks[def_b].body.remove(dp);
                if let Some(up) = self.blocks[use_b].body.iter().position(|&x| x == use_id) {
                    self.blocks[use_b].body.insert(up, id);
                    changed = true;
                } else {
                    // Fallback: restore if use disappeared.
                    self.blocks[def_b].body.insert(dp, id);
                    moved[id as usize] = false;
                }
            }
        }

        // Phase 2: Bounded rematerialization (cloning) of 2..=4-use cheap 0/1-operand ops
        // that are live at a high-pressure peak cliff (`> 64`), capped at 32 clones per shader
        // so code size never bloats.
        let mut cloned_budget = 32usize;
        let mut scheduled_clone = vec![false; n_insts];
        let mut to_clone: Vec<(usize, u32, Vec<(usize, u32)>)> = Vec::new();
        for id in 0..n_insts as u32 {
            if cloned_budget == 0 {
                break;
            }
            if !live_at_cliff[id as usize]
                || has_phi_or_term_use[id as usize]
                || moved[id as usize]
            {
                continue;
            }
            let ulist = &uses[id as usize];
            if !(2..=4).contains(&ulist.len()) {
                continue;
            }
            if ulist
                .iter()
                .any(|&(_, uid)| uid == u32::MAX || moved[uid as usize] || scheduled_clone[uid as usize])
            {
                continue;
            }
            let Some(sole_op) = is_remat_candidate(self, id) else {
                continue;
            };
            // Only clone 0-operand ops, or 1-operand ops whose operand is ALREADY live at cliff
            // (so removing the original live range frees 1 register at the cliff!).
            if let Some(op_id) = sole_op
                && (!live_at_cliff[op_id as usize]
                    || moved[op_id as usize]
                    || scheduled_clone[op_id as usize])
            {
                continue;
            }
            let def_b = detail.def_block[id as usize];
            if def_b == usize::MAX {
                continue;
            }
            // Never clone into a strictly deeper loop or a sibling loop outside `def_b`'s loops.
            let all_safe_depth = ulist.iter().all(|&(ub, uid)| {
                uid != u32::MAX
                    && detail.same_or_outer_loop(def_b, ub)
                    && dominates(&tree.idom, def_b, ub)
            });
            if !all_safe_depth {
                continue;
            }
            // Group uses by block and verify they are spread far enough from `def_b`
            // (either in different blocks or >= 4 instructions past def).
            let mut per_block_first: FxHashMap<usize, usize> = FxHashMap::default();
            let mut worthwhile = false;
            for &(ub, uid) in ulist {
                if ub != def_b {
                    worthwhile = true;
                }
                if let Some(up) = self.blocks[ub].body.iter().position(|&x| x == uid) {
                    per_block_first
                        .entry(ub)
                        .and_modify(|p| *p = (*p).min(up))
                        .or_insert(up);
                }
            }
            if !worthwhile {
                if let Some(dp) = self.blocks[def_b].body.iter().position(|&x| x == id) {
                    // Worthwhile in same block if uses are separated by a long live span
                    // (e.g., last use is >= 16 instructions after def, or first use is >= 8 after def).
                    let positions: Vec<usize> = ulist
                        .iter()
                        .filter_map(|&(_, uid)| self.blocks[def_b].body.iter().position(|&x| x == uid))
                        .collect();
                    if let (Some(&min_p), Some(&max_p)) =
                        (positions.iter().min(), positions.iter().max())
                        && (min_p >= dp + 8 || max_p >= dp + 24)
                    {
                        worthwhile = true;
                    }
                }
            }
            if !worthwhile {
                continue;
            }
            scheduled_clone[id as usize] = true;
            to_clone.push((def_b, id, ulist.clone()));
            cloned_budget = cloned_budget.saturating_sub(ulist.len());
        }

        for (def_b, orig_id, ulist) in to_clone {
            let orig_inst = self.insts[orig_id as usize].clone();
            // Deduplicate `(ub, uid)` pairs so an instruction using `orig_id` twice gets one clone.
            let mut uniq_uses: Vec<(usize, u32)> = Vec::new();
            for pair in ulist {
                if !uniq_uses.contains(&pair) {
                    uniq_uses.push(pair);
                }
            }
            let mut all_patched = true;
            let mut new_ids: Vec<(usize, u32, u32)> = Vec::new();
            for &(ub, uid) in &uniq_uses {
                if self.blocks[ub].body.iter().position(|&x| x == uid).is_none() {
                    all_patched = false;
                    break;
                }
                let clone_id = self.insts.len() as u32;
                self.insts.push(orig_inst.clone());
                new_ids.push((ub, uid, clone_id));
            }
            if !all_patched {
                continue;
            }
            for (ub, uid, clone_id) in new_ids {
                if let Some(up) = self.blocks[ub].body.iter().position(|&x| x == uid) {
                    self.blocks[ub].body.insert(up, clone_id);
                    super::opt::map_operands(&mut self.insts[uid as usize].op, |v| {
                        if v == V::Inst(orig_id) {
                            V::Inst(clone_id)
                        } else {
                            v
                        }
                    });
                }
            }
            if let Some(dp) = self.blocks[def_b].body.iter().position(|&x| x == orig_id) {
                self.blocks[def_b].body.remove(dp);
            }
            changed = true;
        }

        changed
    }
}
