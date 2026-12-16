//! CFG + SSA uniformity and divergence analysis (`GroupUniform` / `WaveUniform` / `Varying`).
//!
//! Computes a sound monotone greatest fixed point over reachable blocks and SSA
//! instructions:
//! - [`UniformityLevel::GroupUniform`]: identical across every active lane in
//!   the entire threadgroup (and therefore across both 32-lane halves of a
//!   wave64-on-wave32 compute shader), invariant across divergence/reconvergence.
//! - [`UniformityLevel::WaveUniform`]: identical across all currently active
//!   lanes of a host wave at the point of definition (includes wave reductions
//!   and `waveReadLaneFirst` inside wave-uniform control flow).
//! - [`UniformityLevel::Varying`]: may vary from lane to lane.
//!
//! Control-flow divergence is propagated via reverse post-dominators: any
//! conditional branch whose condition is below level `L` marks every block
//! strictly between the branch and its immediate post-dominator below `L`, and
//! marks the merge block (`ipdom`) as having divergent incoming edges so phis
//! with distinct incoming values drop below `L`.

use super::{Module, Op, Term, TypeDef, V, for_each_operand, successors};
use super::opt::dominates;

/// Three-level uniformity lattice (`GroupUniform > WaveUniform > Varying`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
#[repr(u8)]
pub(crate) enum UniformityLevel {
    Varying = 0,
    WaveUniform = 1,
    GroupUniform = 2,
}

impl UniformityLevel {
    #[inline]
    pub(crate) fn meet(self, other: Self) -> Self {
        if self < other { self } else { other }
    }
}

/// Results of CFG + SSA uniformity analysis on a [`Module`].
pub(crate) struct Uniformity {
    inst_level: Vec<UniformityLevel>,
    def_block: Vec<usize>,
    block_level: Vec<UniformityLevel>,
}

impl Uniformity {
    /// Returns the provable uniformity level of value `v`.
    #[inline]
    pub(crate) fn value_level(&self, m: &Module, v: V) -> UniformityLevel {
        match v {
            V::Const(c) => {
                if m.consts[c as usize].1 == super::Const::Undef {
                    UniformityLevel::Varying
                } else {
                    UniformityLevel::GroupUniform
                }
            }
            V::Global(_) | V::Func(_) => UniformityLevel::GroupUniform,
            V::Inst(id) => self
                .inst_level
                .get(id as usize)
                .copied()
                .unwrap_or(UniformityLevel::Varying),
        }
    }

    #[inline]
    pub(crate) fn is_group_uniform(&self, m: &Module, v: V) -> bool {
        self.value_level(m, v) == UniformityLevel::GroupUniform
    }

    #[inline]
    pub(crate) fn is_wave_uniform(&self, m: &Module, v: V) -> bool {
        self.value_level(m, v) >= UniformityLevel::WaveUniform
    }

    #[inline]
    pub(crate) fn block_level(&self, b: usize) -> UniformityLevel {
        self.block_level
            .get(b)
            .copied()
            .unwrap_or(UniformityLevel::Varying)
    }

    #[inline]
    pub(crate) fn def_block(&self, id: u32) -> usize {
        self.def_block
            .get(id as usize)
            .copied()
            .unwrap_or(usize::MAX)
    }
}

/// Computes immediate post-dominators over reachable blocks.
///
/// Virtual exit node is `n_blocks`, connected from every reachable `Term::Ret`
/// block (and any reachable block with no successors). Blocks that cannot reach
/// any exit get `ipdom[b] = n_blocks` (virtual exit), which conservatively
/// treats divergent branches inside non-terminating loops as diverging through
/// the entire loop body.
pub(super) fn compute_ipdom(m: &Module, reached: &[bool]) -> Vec<usize> {
    let n = m.blocks.len();
    let vexit = n;
    let total = n + 1;

    // Reverse CFG adjacency: rev_succs[u] = predecessors of u in forward CFG.
    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];

    for (b, blk) in m.blocks.iter().enumerate() {
        if !reached[b] {
            continue;
        }
        let succs = successors(blk.term);
        if succs.is_empty() {
            rev_succs[vexit].push(b);
            rev_preds[b].push(vexit);
        } else {
            for &s in succs.iter() {
                if reached[s] {
                    rev_succs[s].push(b);
                    rev_preds[b].push(s);
                }
            }
        }
    }

    // Iterative post-order DFS on reverse CFG from `vexit`.
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(vexit, 0)];
    visited[vexit] = true;
    while let Some((u, idx)) = stack.pop() {
        if idx < rev_succs[u].len() {
            stack.push((u, idx + 1));
            let next = rev_succs[u][idx];
            if !visited[next] {
                visited[next] = true;
                stack.push((next, 0));
            }
        } else {
            postorder.push(u);
        }
    }
    // Reverse postorder (RPO) from `vexit`.
    postorder.reverse();
    let mut rpo_num = vec![usize::MAX; total];
    for (rank, &node) in postorder.iter().enumerate() {
        rpo_num[node] = rank;
    }

    let mut ipdom = vec![usize::MAX; total];
    ipdom[vexit] = vexit;

    let intersect = |ipdom: &[usize], rpo_num: &[usize], mut a: usize, mut b: usize| -> usize {
        while a != b {
            while rpo_num[a] > rpo_num[b] {
                a = ipdom[a];
            }
            while rpo_num[b] > rpo_num[a] {
                b = ipdom[b];
            }
        }
        a
    };

    let mut changed = true;
    while changed {
        changed = false;
        for &u in &postorder {
            if u == vexit {
                continue;
            }
            let mut new_idom = usize::MAX;
            for &p in &rev_preds[u] {
                // Any successor `p` that cannot reach `vexit` (a non-terminating loop arm)
                // never reconverges with the other arm at a finite post-dominator; map it to
                // `vexit` so `u`'s ipdom becomes `vexit` instead of falsely picking the other arm.
                let eff_p = if rpo_num[p] == usize::MAX { vexit } else { p };
                if ipdom[eff_p] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        eff_p
                    } else {
                        intersect(&ipdom, &rpo_num, eff_p, new_idom)
                    };
                }
            }
            if new_idom != usize::MAX && ipdom[u] != new_idom {
                ipdom[u] = new_idom;
                changed = true;
            }
        }
    }

    // Any reachable block that could not reach `vexit` (infinite loop) gets `vexit`.
    for b in 0..n {
        if reached[b] && ipdom[b] == usize::MAX {
            ipdom[b] = vexit;
        }
    }
    ipdom.truncate(n);
    ipdom
}

impl Module {
    /// Computes CFG + SSA uniformity analysis across all reachable blocks.
    pub(crate) fn analyze_uniformity(&self) -> Uniformity {
        let n_blocks = self.blocks.len();
        let n_insts = self.insts.len();
        let mut def_block = vec![usize::MAX; n_insts];
        if n_blocks == 0 {
            return Uniformity {
                inst_level: Vec::new(),
                def_block,
                block_level: Vec::new(),
            };
        }

        let rpo = self.compute_rpo();
        let mut reached = vec![false; n_blocks];
        for &b in &rpo {
            reached[b] = true;
        }
        for &b in &rpo {
            let blk = &self.blocks[b];
            for &id in blk.phis.iter().chain(&blk.body) {
                def_block[id as usize] = b;
            }
        }

        let ipdom = compute_ipdom(self, &reached);
        let vexit = n_blocks;

        // Precompute immutable host table / constant table facts for speed.
        let mut inst_level = vec![UniformityLevel::GroupUniform; n_insts];
        for (id, &b) in def_block.iter().enumerate() {
            if b == usize::MAX {
                inst_level[id] = UniformityLevel::Varying;
            }
        }

        let mut block_level = vec![UniformityLevel::GroupUniform; n_blocks];
        let mut merge_level = vec![UniformityLevel::GroupUniform; n_blocks];
        for b in 0..n_blocks {
            if !reached[b] {
                block_level[b] = UniformityLevel::Varying;
                merge_level[b] = UniformityLevel::Varying;
            }
        }

        // Precompute function classification so the fixed-point loop does no string matching.
        #[derive(Clone, Copy)]
        enum CallUniformKind {
            /// Always GroupUniform if all operands are.
            GroupPure,
            /// GroupUniform if handle is immutable host table and offsets are GroupUniform.
            HostTableLoad,
            /// WaveUniform if executed in wave-uniform control flow (and never GroupUniform
            /// unless all operands are GroupUniform for waveReadLaneFirst/waveActiveAllEqual).
            WaveOp,
            /// `createHandleFromBinding` / `createHandleFromHeap`: uniform if index & args uniform.
            HandleCreate,
            /// Always Varying (threadId, laneIndex, texture/buffer loads, atomics, etc.).
            Varying,
        }

        let fn_kind: Vec<CallUniformKind> = self
            .funcs
            .iter()
            .map(|f| {
                let full = f.name.as_str();
                let name = full.strip_prefix("dx.op.").unwrap_or(full);
                if name.starts_with("groupId.")
                    || name.starts_with("cbufferLoadLegacy.")
                    || name == "annotateHandle"
                    || name == "getDimensions"
                    || name == "waveGetLaneCount"
                    || name.starts_with("unary.")
                    || name.starts_with("unaryBits.")
                    || name.starts_with("binary.")
                    || name.starts_with("tertiary.")
                    || name.starts_with("dot")
                    || name.starts_with("makeDouble")
                    || name.starts_with("splitDouble")
                    || name.starts_with("legacyF32ToF16")
                    || name.starts_with("legacyF16ToF32")
                    || name.starts_with("isSpecialFloat.")
                {
                    CallUniformKind::GroupPure
                } else if name == "createHandleFromBinding" || name == "createHandleFromHeap" {
                    CallUniformKind::HandleCreate
                } else if name.starts_with("rawBufferLoad.") {
                    CallUniformKind::HostTableLoad
                } else if name.starts_with("waveReadLaneFirst.")
                    || name.starts_with("waveActiveAllEqual.")
                    || name == "waveActiveAllTrue"
                    || name == "waveActiveAnyTrue"
                    || name == "waveAllTrue"
                    || name == "waveAnyTrue"
                    || name == "waveActiveBallot"
                    || name.starts_with("waveActiveOp.")
                    || name.starts_with("waveActiveBit.")
                    || name == "waveAllBitCount"
                {
                    CallUniformKind::WaveOp
                } else {
                    CallUniformKind::Varying
                }
            })
            .collect();

        // Reusable BFS buffers for branch-divergence propagation.
        let mut bfs_mark = vec![0u32; n_blocks];
        let mut bfs_epoch = 0u32;
        let mut bfs_queue: Vec<usize> = Vec::new();

        // Monotone greatest fixed point in RPO order: values only ever decrease
        // (`GroupUniform -> WaveUniform -> Varying`), so termination is guaranteed.
        // If the cap is ever hit without convergence, fall back conservatively to Varying.
        let mut converged = false;
        for _iter in 0..64 {
            let mut changed = false;

            // Step 1: Propagate control-flow divergence from conditional branches.
            for &b in &rpo {
                let Some(Term::CondBr(cond, t, f)) = self.blocks[b].term else {
                    continue;
                };
                if t == f {
                    continue;
                }
                let c_lvl = match cond {
                    V::Const(c) if self.consts[c as usize].1 != super::Const::Undef => {
                        UniformityLevel::GroupUniform
                    }
                    V::Const(_) => UniformityLevel::Varying,
                    V::Global(_) | V::Func(_) => UniformityLevel::GroupUniform,
                    V::Inst(cid) => inst_level[cid as usize],
                };
                let branch_lvl = block_level[b].meet(c_lvl);
                if branch_lvl == UniformityLevel::GroupUniform {
                    continue;
                }
                // Every block strictly between `b` and `ipdom[b]` has block_level <= branch_lvl,
                // and `ipdom[b]` has merge_level <= branch_lvl.
                let stop = ipdom[b];
                if stop != vexit && merge_level[stop] > branch_lvl {
                    merge_level[stop] = branch_lvl;
                    changed = true;
                }
                bfs_epoch = bfs_epoch.wrapping_add(1);
                if bfs_epoch == 0 {
                    bfs_mark.fill(0);
                    bfs_epoch = 1;
                }
                bfs_queue.clear();
                for start in [t, f] {
                    if start != stop && reached[start] && bfs_mark[start] != bfs_epoch {
                        bfs_mark[start] = bfs_epoch;
                        bfs_queue.push(start);
                    }
                }
                let mut qi = 0;
                while qi < bfs_queue.len() {
                    let u = bfs_queue[qi];
                    qi += 1;
                    if block_level[u] > branch_lvl {
                        block_level[u] = branch_lvl;
                        changed = true;
                    }
                    if merge_level[u] > branch_lvl {
                        merge_level[u] = branch_lvl;
                        changed = true;
                    }
                    for &s in successors(self.blocks[u].term).iter() {
                        if s != stop && reached[s] && bfs_mark[s] != bfs_epoch {
                            bfs_mark[s] = bfs_epoch;
                            bfs_queue.push(s);
                        }
                    }
                }
            }

            // Step 2: Evaluate every reachable instruction's uniformity level.
            let val_lvl = |inst_level: &[UniformityLevel], v: V| -> UniformityLevel {
                match v {
                    V::Const(c) => {
                        if self.consts[c as usize].1 == super::Const::Undef {
                            UniformityLevel::Varying
                        } else {
                            UniformityLevel::GroupUniform
                        }
                    }
                    V::Global(_) | V::Func(_) => UniformityLevel::GroupUniform,
                    V::Inst(id) => inst_level[id as usize],
                }
            };

            for &b in &rpo {
                // Phis
                for &id in &self.blocks[b].phis {
                    let cur = inst_level[id as usize];
                    if cur == UniformityLevel::Varying {
                        continue;
                    }
                    let Op::Phi(inc) = &self.insts[id as usize].op else {
                        continue;
                    };
                    let mut next = UniformityLevel::GroupUniform;
                    let mut first_val: Option<V> = None;
                    let mut all_identical = true;
                    for &(v, pred_b) in inc {
                        if !reached[pred_b] {
                            continue;
                        }
                        if let Some(fv) = first_val {
                            if fv != v {
                                all_identical = false;
                            }
                        } else {
                            first_val = Some(v);
                        }
                        next = next.meet(val_lvl(&inst_level, v));
                    }
                    if !all_identical {
                        next = next.meet(merge_level[b]);
                    }
                    if next < cur {
                        inst_level[id as usize] = next;
                        changed = true;
                    }
                }

                // Body instructions
                for &id in &self.blocks[b].body {
                    let cur = inst_level[id as usize];
                    if cur == UniformityLevel::Varying {
                        continue;
                    }
                    let inst = &self.insts[id as usize];
                    let next = match &inst.op {
                        Op::Bin(_, a, b_op) | Op::Cmp(_, a, b_op) => {
                            val_lvl(&inst_level, *a).meet(val_lvl(&inst_level, *b_op))
                        }
                        Op::Cast(_, x) | Op::Extract(x, _) => val_lvl(&inst_level, *x),
                        Op::Select(c, t, f) => val_lvl(&inst_level, *c)
                            .meet(val_lvl(&inst_level, *t))
                            .meet(val_lvl(&inst_level, *f)),
                        Op::Gep(_, ptr, idxs) => {
                            let mut lvl = val_lvl(&inst_level, *ptr);
                            for &ix in idxs {
                                lvl = lvl.meet(val_lvl(&inst_level, ix));
                            }
                            lvl
                        }
                        Op::Load(ptr) => {
                            // Only immutable constant-table loads are provably group-uniform.
                            if self.is_const_global_ptr(*ptr) {
                                val_lvl(&inst_level, *ptr)
                            } else {
                                UniformityLevel::Varying
                            }
                        }
                        Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) | Op::Phi(_) => {
                            UniformityLevel::Varying
                        }
                        Op::Call(f, args) => {
                            let kind = fn_kind[*f as usize];
                            match kind {
                                CallUniformKind::GroupPure => {
                                    let name = self.funcs[*f as usize]
                                        .name
                                        .strip_prefix("dx.op.")
                                        .unwrap_or(&self.funcs[*f as usize].name);
                                    // DXIL quad derivatives (`DerivCoarseX/Y`, `DerivFineX/Y`:
                                    // opcodes 83..=86) read neighbor quad lanes and can diverge
                                    // across active lanes inside divergent control flow even when
                                    // their operand is `GroupUniform`.
                                    let is_quad_deriv = name.starts_with("unary.")
                                        && args
                                            .first()
                                            .and_then(|&a| self.int_value(a))
                                            .is_some_and(|op| (83..=86).contains(&op));
                                    if is_quad_deriv {
                                        UniformityLevel::Varying
                                    } else if name == "waveGetLaneCount" {
                                        UniformityLevel::GroupUniform
                                    } else {
                                        let mut lvl = UniformityLevel::GroupUniform;
                                        for &a in args {
                                            lvl = lvl.meet(val_lvl(&inst_level, a));
                                        }
                                        lvl
                                    }
                                }
                                CallUniformKind::HandleCreate => {
                                    // Uniformity of handle creation depends on its index & args
                                    // (even if `nonUniformIndex` flag is conservatively `1`).
                                    let mut lvl = UniformityLevel::GroupUniform;
                                    for (ai, &a) in args.iter().enumerate() {
                                        if ai == 3 {
                                            continue; // skip nonUniformIndex flag itself
                                        }
                                        lvl = lvl.meet(val_lvl(&inst_level, a));
                                    }
                                    lvl
                                }
                                CallUniformKind::HostTableLoad => {
                                    if args.len() == 6
                                        && self.int_k(args[0]) == Some((32, 139))
                                        && self.is_immutable_host_table_handle(args[1])
                                        && self.int_k(args[4]).is_some()
                                        && self.int_k(args[5]).is_some()
                                    {
                                        let off_lvl = val_lvl(&inst_level, args[2]);
                                        let elem_lvl = if self.is_undef_val(args[3]) {
                                            UniformityLevel::GroupUniform
                                        } else {
                                            val_lvl(&inst_level, args[3])
                                        };
                                        val_lvl(&inst_level, args[1])
                                            .meet(off_lvl)
                                            .meet(elem_lvl)
                                    } else {
                                        UniformityLevel::Varying
                                    }
                                }
                                CallUniformKind::WaveOp => {
                                    // A wave op produces a WaveUniform value only in wave-uniform
                                    // control flow; inside divergent flow, active lane masks may
                                    // differ across re-convergences.
                                    if block_level[b] >= UniformityLevel::WaveUniform {
                                        UniformityLevel::WaveUniform
                                    } else {
                                        UniformityLevel::Varying
                                    }
                                }
                                CallUniformKind::Varying => UniformityLevel::Varying,
                            }
                        }
                    };
                    if next < cur {
                        inst_level[id as usize] = next;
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
            inst_level.fill(UniformityLevel::Varying);
            block_level.fill(UniformityLevel::Varying);
        }

        Uniformity {
            inst_level,
            def_block,
            block_level,
        }
    }

    /// Helper: whether `v` is `Const::Undef`.
    #[inline]
    pub(super) fn is_undef_val(&self, v: V) -> bool {
        matches!(v, V::Const(c) if self.consts[c as usize].1 == super::Const::Undef)
    }

    /// Helper: whether pointer `p` derives from an immutable initialized constant global.
    pub(super) fn is_const_global_ptr(&self, mut p: V) -> bool {
        for _ in 0..8 {
            match p {
                V::Global(g) => return self.globals[g as usize].init.is_some(),
                V::Inst(id) => match self.insts[id as usize].op {
                    Op::Gep(_, base, _) => p = base,
                    _ => return false,
                },
                _ => return false,
            }
        }
        false
    }

    /// Helper: whether `h` is an immutable host metadata root SRV (`t252`/`t253`/`t255`).
    pub(super) fn is_immutable_host_table_handle(&self, mut h: V) -> bool {
        use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS, SLOT_STRIDES, SLOT_TABLES};
        for _ in 0..4 {
            let V::Inst(id) = h else { return false };
            let Op::Call(f, args) = &self.insts[id as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            if name == "dx.op.annotateHandle" && args.len() >= 2 {
                h = args[1];
                continue;
            }
            if name == "dx.op.createHandleFromBinding" && args.len() >= 2 {
                let V::Const(bind) = args[1] else { return false };
                let super::Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                if fields.len() < 4 {
                    return false;
                }
                let field = |n: usize| self.int_k(V::Const(fields[n])).map(|(_, k)| k);
                let (Some(first), Some(last), Some(space), Some(class)) =
                    (field(0), field(1), field(2), field(3))
                else {
                    return false;
                };
                return class == 0
                    && space == u64::from(ROOT_CBV_SPACE)
                    && first == last
                    && (first == u64::from(SLOT_TABLES)
                        || first == u64::from(SLOT_SHIFTS)
                        || first == u64::from(SLOT_STRIDES));
            }
            return false;
        }
        false
    }

    /// Helper: whether `h` is the `SLOT_SHIFTS` (`t253`) host metadata root SRV.
    pub(super) fn is_slot_shifts_handle(&self, mut h: V) -> bool {
        use crate::emit::shader::{ROOT_CBV_SPACE, SLOT_SHIFTS};
        for _ in 0..4 {
            let V::Inst(id) = h else { return false };
            let Op::Call(f, args) = &self.insts[id as usize].op else {
                return false;
            };
            let name = self.funcs[*f as usize].name.as_str();
            if name == "dx.op.annotateHandle" && args.len() >= 2 {
                h = args[1];
                continue;
            }
            if name == "dx.op.createHandleFromBinding" && args.len() >= 2 {
                let V::Const(bind) = args[1] else { return false };
                let super::Const::Aggregate(fields) = &self.consts[bind as usize].1 else {
                    return false;
                };
                if fields.len() < 4 {
                    return false;
                }
                let field = |n: usize| self.int_k(V::Const(fields[n])).map(|(_, k)| k);
                let (Some(first), Some(last), Some(space), Some(class)) =
                    (field(0), field(1), field(2), field(3))
                else {
                    return false;
                };
                return class == 0
                    && space == u64::from(ROOT_CBV_SPACE)
                    && first == last
                    && first == u64::from(SLOT_SHIFTS);
            }
            return false;
        }
        false
    }

    /// Helper: returns true if `a` strictly dominates `b` in the dominator tree,
    /// exposed for sibling bitcode optimization modules.
    #[allow(dead_code)]
    pub(super) fn block_dominates(idom: &[usize], a: usize, b: usize) -> bool {
        dominates(idom, a, b)
    }

    /// Helper: checks whether an instruction is a pure lane-local operation with
    /// zero memory, wave, quad, or control effects.
    pub(super) fn is_pure_lane_local_inst(&self, id: u32) -> bool {
        let inst = &self.insts[id as usize];
        match &inst.op {
            Op::Bin(op, _, rhs) => {
                // Integer div/rem by non-constant could trap; treat only non-trapping binops.
                if matches!(self.types[inst.ty.0 as usize], TypeDef::Int(_))
                    && matches!(op, super::Bin::UDiv | super::Bin::SDiv | super::Bin::URem)
                {
                    self.int_k(*rhs).is_some_and(|(_, k)| k != 0)
                } else {
                    true
                }
            }
            Op::Cast(..) | Op::Cmp(..) | Op::Select(..) | Op::Extract(..) | Op::Gep(..) => true,
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let short = full.strip_prefix("dx.op.").unwrap_or(full);
                self.is_speculatable_pure_call(short, args)
                    || short == "createHandleFromBinding"
                    || short == "createHandleFromHeap"
                    || short == "annotateHandle"
            }
            Op::Phi(..) | Op::Load(..) | Op::Store(..) | Op::AtomicRmw(..) | Op::CmpXchg(..) => {
                false
            }
        }
    }

    /// Helper: counts distinct SSA instruction operands of `id`.
    #[allow(dead_code)]
    pub(super) fn distinct_ssa_operands(&self, id: u32) -> usize {
        let mut seen = [u32::MAX; 4];
        let mut n = 0usize;
        for_each_operand(&self.insts[id as usize].op, |v| {
            if let V::Inst(src) = v {
                if !seen[..n.min(4)].contains(&src) {
                    if n < 4 {
                        seen[n] = src;
                    }
                    n += 1;
                }
            }
        });
        n
    }
}
