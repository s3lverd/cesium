//! Clean-room D2 lifting optimization passes built on [`super::uniformity`] and
//! [`super::int_range`]:
//! - **`MEMFENCE`** (`coalesce_memory_fences`): merges adjacent compatible
//!   `dx.op.barrier` calls separated only by pure lane-local operations into a
//!   single barrier with combined fence mask (`m1 | m2`).
//! - **`BARRIER`** (`eliminate_redundant_barriers`): removes `dx.op.barrier`
//!   calls proven hazard-free across the entire CFG (no LDS/UAV RAW, WAR, or
//!   WAW hazard across the barrier, respecting global UAV fences and loop
//!   back-edges) or strictly subsumed by a preceding barrier.
//! - **`LDSRANGE`** (`eliminate_redundant_lds_clamps`): eliminates redundant
//!   `UMin`, `Select(cmp_ult)`, and bitmask bounds clamps on LDS (`addrspace(3)`)
//!   indices when [`super::int_range::IntFacts`] proves the raw index is already
//!   strictly within the declared LDS array bounds.
//! - **`WAVESPLIT`** (`optimize_wave_split_uniforms`): specializes provably
//!   uniform wave intrinsics (`waveReadLaneFirst`, `waveActiveAllEqual`,
//!   `waveActiveAllTrue`, `waveActiveAnyTrue`, `waveActiveBit` And/Or, integer
//!   `waveActiveOp` Min/Max) and eliminates redundant wave64-on-wave32
//!   cross-half LDS exchanges when the exchanged value is `GroupUniform`.
//! - **`DESCHOIST`** (`optimize_descriptor_hoisting`): downgrades
//!   `nonUniformIndex: true -> false` on `createHandleFromHeap` and
//!   `createHandleFromBinding` when `Uniformity` proves the index is uniform,
//!   and hoists uniform `createHandleFromBinding` (+ `annotateHandle`) and
//!   uniform `SLOT_SHIFTS` (`t253`) loads under an occupancy-aware live-pressure
//!   cap.

use super::{Bin, FxHashMap, Module, Op, Term, TypeDef, V, for_each_operand, pred, successors};
use super::opt::dominates;
use super::uniformity::{UniformityLevel, compute_ipdom};

/// Memory-domain effect bitmask for barrier hazard analysis.
const EFF_LDS_READ: u8 = 1 << 0;
const EFF_LDS_WRITE: u8 = 1 << 1;
const EFF_UAV_READ: u8 = 1 << 2;
const EFF_UAV_WRITE: u8 = 1 << 3;
/// Any opaque effect (unknown call, discard, etc.) that conservatively hazards everything.
const EFF_OPAQUE: u8 = 1 << 4;

/// DXIL `dx.op.barrier` mode bits.
const BAR_SYNC_TG: u32 = 1; // SyncThreadGroup
const BAR_UAV_GLOBAL: u32 = 2; // UAVFenceGlobal
const BAR_UAV_TG: u32 = 4; // UAVFenceThreadGroup
const BAR_TGSM: u32 = 8; // TGSMFence

/// Occupancy-aware live-pressure cap for `DESCHOIST` hoisting.
const DESCHOIST_PRESSURE_CAP: usize = 80;

impl Module {
    /// Runs all D2 clean-room passes (`MEMFENCE`, `BARRIER`, `LDSRANGE`,
    /// `WAVESPLIT`, `DESCHOIST`) in a coordinated sequence.
    pub(crate) fn run_d2_passes(&mut self) -> bool {
        let mut changed = false;
        changed |= self.optimize_wave_split_uniforms();
        changed |= self.eliminate_redundant_lds_clamps();
        changed |= self.coalesce_memory_fences();
        changed |= self.eliminate_redundant_barriers();
        changed |= self.optimize_descriptor_hoisting();
        changed
    }

    /// Helper: returns `Some(mode)` if `id` is `dx.op.barrier(80, mode)` with constant `mode`.
    fn barrier_mode(&self, id: u32) -> Option<u32> {
        let Op::Call(f, args) = &self.insts[id as usize].op else {
            return None;
        };
        if self.funcs[*f as usize].name == "dx.op.barrier"
            && args.len() == 2
            && self.int_value(args[0]) == Some(80)
            && let Some((_, mode)) = self.int_k(args[1])
        {
            Some(mode as u32)
        } else {
            None
        }
    }

    /// Classifies an instruction's LDS / UAV memory effects for `BARRIER` analysis.
    fn mem_domain_effect(&self, id: u32) -> u8 {
        match &self.insts[id as usize].op {
            Op::Load(ptr) => {
                if self.is_const_global_ptr(*ptr) {
                    0
                } else if self.is_lds_ptr(*ptr) {
                    EFF_LDS_READ
                } else {
                    EFF_UAV_READ
                }
            }
            Op::Store(ptr, _) => {
                if self.is_lds_ptr(*ptr) {
                    EFF_LDS_WRITE
                } else {
                    EFF_UAV_WRITE
                }
            }
            Op::AtomicRmw(_, ptr, _) | Op::CmpXchg(ptr, _, _) => {
                if self.is_lds_ptr(*ptr) {
                    EFF_LDS_READ | EFF_LDS_WRITE
                } else {
                    EFF_UAV_READ | EFF_UAV_WRITE
                }
            }
            Op::Call(f, args) => {
                let full = self.funcs[*f as usize].name.as_str();
                let short = full.strip_prefix("dx.op.").unwrap_or(full);
                if short == "barrier" {
                    0
                } else if self.is_pure_lane_local_inst(id)
                    || short.starts_with("cbufferLoad")
                    || short == "getDimensions"
                    || short.starts_with("loadInput")
                    || short.starts_with("storeOutput")
                    || short.starts_with("sample")
                    || short.starts_with("textureGather")
                    || short.starts_with("calculateLOD")
                    || short.starts_with("flattenedThreadIdInGroup")
                    || short.starts_with("threadId")
                    || short.starts_with("groupId")
                    || short == "waveGetLaneIndex"
                    || short == "waveGetLaneCount"
                {
                    0
                } else if short.starts_with("rawBufferLoad.")
                    || short.starts_with("bufferLoad.")
                    || short.starts_with("textureLoad.")
                {
                    if short.starts_with("rawBufferLoad.")
                        && args.len() >= 2
                        && self.is_immutable_host_table_handle(args[1])
                    {
                        0
                    } else {
                        EFF_UAV_READ
                    }
                } else if short.starts_with("rawBufferStore.")
                    || short.starts_with("bufferStore.")
                    || short.starts_with("textureStore.")
                {
                    EFF_UAV_WRITE
                } else if short.starts_with("atomicBinOp")
                    || short.starts_with("atomicCompareExchange")
                {
                    EFF_UAV_READ | EFF_UAV_WRITE
                } else if short.starts_with("wave") || short.starts_with("quad") {
                    // Wave/quad ops don't write LDS/UAV memory, nor require group sync.
                    0
                } else {
                    EFF_OPAQUE
                }
            }
            _ => 0,
        }
    }

    /// Returns true if `ptr` points into thread-group shared memory (`addrspace(3)`).
    pub(super) fn is_lds_ptr(&self, ptr: V) -> bool {
        if matches!(ptr, V::Func(_)) {
            return false;
        }
        matches!(
            self.types[self.type_of(ptr).0 as usize],
            TypeDef::Ptr(_, 3)
        )
    }

    /// Returns `Some(array_len)` if `ptr` is a `Global` in `addrspace(3)` of type `[N x i32]`.
    fn lds_global_dwords(&self, ptr: V) -> Option<u32> {
        let V::Global(g) = ptr else { return None };
        let glob = &self.globals[g as usize];
        if glob.space != 3 {
            return None;
        }
        match self.types[glob.ty.0 as usize] {
            TypeDef::Array(n, _) => Some(n),
            _ => None,
        }
    }

    /// **`MEMFENCE`**: Effect-aware memory-barrier coalescing.
    ///
    /// Merges adjacent `dx.op.barrier(m1)` and `dx.op.barrier(m2)` in the same
    /// basic block when ONLY pure lane-local instructions (zero memory, wave,
    /// quad, or side effects) lie between them, replacing the pair with a single
    /// `dx.op.barrier(m1 | m2)`.
    pub(crate) fn coalesce_memory_fences(&mut self) -> bool {
        let has_barrier = self.funcs.iter().any(|f| f.name == "dx.op.barrier");
        if !has_barrier || self.blocks.is_empty() {
            return false;
        }
        let unif = self.analyze_uniformity();
        let reached = self.reached();
        let mut updates: Vec<(u32, u32)> = Vec::new();
        let mut to_remove = vec![false; self.insts.len()];

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] || blk.body.len() < 2 {
                continue;
            }
            let is_group_uniform_blk = unif.block_level(b) == UniformityLevel::GroupUniform;
            let mut active_barrier: Option<(u32, u32)> = None;
            for &id in &blk.body {
                if let Some(mode) = self.barrier_mode(id) {
                    if let Some((prev_id, prev_mode)) = active_barrier {
                        // Merging two `SyncThreadGroup` barriers reduces the execution
                        // rendezvous count by 1; only sound in `GroupUniform` blocks!
                        let both_sync_tg =
                            (prev_mode & BAR_SYNC_TG) != 0 && (mode & BAR_SYNC_TG) != 0;
                        if both_sync_tg && !is_group_uniform_blk {
                            active_barrier = Some((id, mode));
                            continue;
                        }
                        let merged = prev_mode | mode;
                        if merged != prev_mode {
                            updates.push((prev_id, merged));
                            active_barrier = Some((prev_id, merged));
                        }
                        to_remove[id as usize] = true;
                    } else {
                        active_barrier = Some((id, mode));
                    }
                } else if active_barrier.is_some() && !self.is_pure_lane_local_inst(id) {
                    active_barrier = None;
                }
            }
        }

        if updates.is_empty() && !to_remove.iter().any(|&r| r) {
            return false;
        }
        for (id, merged_mode) in updates {
            let mv = self.i32(merged_mode);
            if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                args[1] = mv;
            }
        }
        for (b, blk) in self.blocks.iter_mut().enumerate() {
            if !reached[b] {
                continue;
            }
            blk.body.retain(|&id| !to_remove[id as usize]);
        }
        true
    }

    /// **`BARRIER`**: Removes provably redundant `dx.op.barrier` calls.
    ///
    /// A barrier `B(mode)` is provably redundant if:
    /// 1. `mode == 0` (no-op barrier), OR
    /// 2. No RAW (`write -> read`), WAR (`read -> write`), or WAW (`write -> write`)
    ///    hazard can occur across `B` along any CFG path (including loop back-edges):
    ///    - For `UAVFenceGlobal` (`mode & 2 != 0`): conservative against other
    ///      threadgroups — only removed if the entire shader has ZERO UAV
    ///      reads/writes/opaque ops (or if already merged by `MEMFENCE`).
    ///    - For `SyncThreadGroup` (`mode & 1 != 0`): requires zero hazard across
    ///      BOTH LDS and UAV domains (and zero opaque effects).
    ///    - For pure fence (`mode & 1 == 0`): checks only the domain(s) named by
    ///      `mode` (`BAR_TGSM` -> LDS, `BAR_UAV_TG` -> UAV).
    pub(crate) fn eliminate_redundant_barriers(&mut self) -> bool {
        let has_barrier = self.funcs.iter().any(|f| f.name == "dx.op.barrier");
        if !has_barrier || self.blocks.is_empty() {
            return false;
        }
        let n_blocks = self.blocks.len();
        let unif = self.analyze_uniformity();
        let reached = self.reached();

        // Build predecessor lists for backward reachability.
        let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n_blocks];
        let mut has_divergent_sync_or_ret = false;
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let blk_uniform = unif.block_level(b) == UniformityLevel::GroupUniform;
            if !blk_uniform && matches!(blk.term, Some(Term::Ret)) {
                has_divergent_sync_or_ret = true;
            }
            for &s in successors(blk.term).iter() {
                if reached[s] {
                    preds[s].push(b);
                }
            }
        }

        // Precompute per-instruction memory effects and collect candidate barriers.
        let inst_eff: Vec<u8> = (0..self.insts.len())
            .map(|id| self.mem_domain_effect(id as u32))
            .collect();
        let mut module_eff: u8 = 0;
        let mut barriers: Vec<(usize, usize, u32, u32)> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            let blk_uniform = unif.block_level(b) == UniformityLevel::GroupUniform;
            for (pos, &id) in blk.body.iter().enumerate() {
                module_eff |= inst_eff[id as usize];
                if let Some(mode) = self.barrier_mode(id) {
                    if !blk_uniform && (mode & BAR_SYNC_TG) != 0 {
                        has_divergent_sync_or_ret = true;
                    }
                    barriers.push((b, pos, id, mode));
                }
            }
        }
        if barriers.is_empty() {
            return false;
        }

        // Remove redundant barriers one at a time (re-checking against still-live barriers
        // so we never remove BOTH halves of a redundant pair!).
        let mut removed = vec![false; self.insts.len()];
        let mut removed_any = false;

        for (blk_id, pos, id, mode) in barriers {
            if mode == 0 {
                removed[id as usize] = true;
                removed_any = true;
                continue;
            }
            // `SyncThreadGroup` is a threadgroup-wide execution rendezvous, NOT just a
            // memory fence: asymmetric deletion on any branch or across wave early-outs
            // causes a guaranteed GPU deadlock / TDR. Never delete a `BAR_SYNC_TG` barrier
            // unless the entire shader has zero LDS/UAV/opaque memory effects, this block
            // is `GroupUniform`, and no divergent block contains a sync or early `Ret`.
            // (Adjacent `BAR_SYNC_TG` barriers in the same `GroupUniform` block are safely
            // coalesced by `MEMFENCE` above.)
            if (mode & BAR_SYNC_TG) != 0 {
                if unif.block_level(blk_id) == UniformityLevel::GroupUniform
                    && module_eff == 0
                    && !has_divergent_sync_or_ret
                {
                    removed[id as usize] = true;
                    removed_any = true;
                }
                continue;
            }
            // Global UAV fence may synchronize with other threadgroups: never drop
            // if the shader touches any UAV or opaque effect.
            if (mode & BAR_UAV_GLOBAL) != 0
                && (module_eff & (EFF_UAV_READ | EFF_UAV_WRITE | EFF_OPAQUE)) != 0
            {
                continue;
            }

            let is_live_subsuming_barrier = |other: u32, removed: &[bool]| -> bool {
                if other == id || removed[other as usize] {
                    return false;
                }
                self.barrier_mode(other)
                    .is_some_and(|m2| (m2 & mode) == mode)
            };

            // Forward reachability from `(blk_id, pos + 1)` stopping at any live barrier
            // that subsumes `mode`.
            let mut after_eff = 0u8;
            let mut stopped_in_blk = false;
            for &nid in &self.blocks[blk_id].body[pos + 1..] {
                if is_live_subsuming_barrier(nid, &removed) {
                    stopped_in_blk = true;
                    break;
                }
                after_eff |= inst_eff[nid as usize];
            }
            if !stopped_in_blk {
                let mut vis = vec![false; n_blocks];
                let mut stack: Vec<usize> = Vec::new();
                for &s in successors(self.blocks[blk_id].term).iter() {
                    if reached[s] && !vis[s] {
                        vis[s] = true;
                        stack.push(s);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut stopped = false;
                    for &nid in &self.blocks[u].body {
                        if nid == id {
                            // Loop back to self: we reached before `id`, which is already
                            // handled by backward scan; stop here.
                            stopped = true;
                            break;
                        }
                        if is_live_subsuming_barrier(nid, &removed) {
                            stopped = true;
                            break;
                        }
                        after_eff |= inst_eff[nid as usize];
                    }
                    if !stopped {
                        for &s in successors(self.blocks[u].term).iter() {
                            if reached[s] && !vis[s] {
                                vis[s] = true;
                                stack.push(s);
                            }
                        }
                    }
                }
            }

            // Backward reachability from `(blk_id, pos - 1)` stopping at any live barrier
            // that subsumes `mode`.
            let mut before_eff = 0u8;
            let mut stopped_back_in_blk = false;
            for &pid in self.blocks[blk_id].body[..pos].iter().rev() {
                if is_live_subsuming_barrier(pid, &removed) {
                    stopped_back_in_blk = true;
                    break;
                }
                before_eff |= inst_eff[pid as usize];
            }
            if !stopped_back_in_blk {
                let mut vis = vec![false; n_blocks];
                let mut stack: Vec<usize> = Vec::new();
                for &p in &preds[blk_id] {
                    if !vis[p] {
                        vis[p] = true;
                        stack.push(p);
                    }
                }
                while let Some(u) = stack.pop() {
                    let mut stopped = false;
                    for &pid in self.blocks[u].body.iter().rev() {
                        if pid == id {
                            stopped = true;
                            break;
                        }
                        if is_live_subsuming_barrier(pid, &removed) {
                            stopped = true;
                            break;
                        }
                        before_eff |= inst_eff[pid as usize];
                    }
                    if !stopped {
                        for &p in &preds[u] {
                            if !vis[p] {
                                vis[p] = true;
                                stack.push(p);
                            }
                        }
                    }
                }
            }

            // Check RAW / WAR / WAW hazards in every covered domain.
            let has_hazard = |r_bit: u8, w_bit: u8| -> bool {
                let b_r = (before_eff & r_bit) != 0;
                let b_w = (before_eff & w_bit) != 0;
                let a_r = (after_eff & r_bit) != 0;
                let a_w = (after_eff & w_bit) != 0;
                (b_w && (a_r || a_w)) || (b_r && a_w)
            };

            let opaque_hazard = ((before_eff | after_eff) & EFF_OPAQUE) != 0;
            let check_lds = (mode & (BAR_TGSM | BAR_SYNC_TG)) != 0;
            let check_uav = (mode & (BAR_UAV_TG | BAR_UAV_GLOBAL | BAR_SYNC_TG)) != 0;

            let hazard = opaque_hazard
                || (check_lds && has_hazard(EFF_LDS_READ, EFF_LDS_WRITE))
                || (check_uav && has_hazard(EFF_UAV_READ, EFF_UAV_WRITE));

            if !hazard {
                removed[id as usize] = true;
                removed_any = true;
            }
        }

        if removed_any {
            for (b, blk) in self.blocks.iter_mut().enumerate() {
                if !reached[b] {
                    continue;
                }
                blk.body.retain(|&id| !removed[id as usize]);
            }
        }
        removed_any
    }

    /// **`LDSRANGE`**: Proof-based LDS index range / alignment analysis.
    ///
    /// Eliminates redundant bounds clamps (`UMin(raw, K)`, `Select(cmp_ult(raw, N), raw, fallback)`,
    /// `And(raw, mask)`) feeding LDS `Op::Gep` indices when [`super::int_range::IntFacts`]
    /// proves `raw` is already strictly in-bounds (`<= K` and `< lds_dwords`).
    pub(crate) fn eliminate_redundant_lds_clamps(&mut self) -> bool {
        if self.blocks.is_empty() || self.globals.iter().all(|g| g.space != 3) {
            return false;
        }
        let facts = self.analyze_int_facts();
        let reached = self.reached();
        let mut updates: Vec<(u32, usize, V)> = Vec::new();

        // Helper: unwrap one redundant bounds clamp on `idx_v` if `raw` is proven <= clamp_hi
        // and < lds_dwords.
        let unwrap_clamp = |idx_v: V, lds_dwords: u32| -> Option<V> {
            let V::Inst(id) = idx_v else { return None };
            match &self.insts[id as usize].op {
                // `UMin(raw, K)` where `raw.hi <= K` and `raw.hi < lds_dwords`.
                Op::Call(f, args)
                    if self.funcs[*f as usize].name == "dx.op.binary.i32"
                        && args.len() == 3
                        && self.int_value(args[0]) == Some(40) =>
                {
                    let (raw, bound) = match (self.int_k(args[1]), self.int_k(args[2])) {
                        (None, Some((32, k))) => (args[1], k as u32),
                        (Some((32, k)), None) => (args[2], k as u32),
                        _ => return None,
                    };
                    let raw_max = facts.unsigned_max(self, raw);
                    if raw_max <= bound && raw_max < lds_dwords {
                        return Some(raw);
                    }
                    None
                }
                // `And(raw, mask)` where every bit cleared by `mask` is already known 0 in `raw`.
                Op::Bin(Bin::And, a, b) => {
                    let (raw, mask) = match (self.int_k(*a), self.int_k(*b)) {
                        (None, Some((32, k))) => (*a, k as u32),
                        (Some((32, k)), None) => (*b, k as u32),
                        _ => return None,
                    };
                    let zeros = facts.known_zeros(self, raw);
                    let raw_max = facts.unsigned_max(self, raw);
                    if (zeros | mask) == u32::MAX && raw_max < lds_dwords {
                        return Some(raw);
                    }
                    None
                }
                // `Select(cmp(IULT/IULE, raw, N), raw, fallback)` or flipped `IUGT/IUGE`.
                Op::Select(V::Inst(cid), t, f) => {
                    let Op::Cmp(p, ca, cb) = self.insts[*cid as usize].op else {
                        return None;
                    };
                    let (raw, limit, raw_on_true) = match (p, self.int_k(cb)) {
                        (pred::IULT, Some((32, k))) if *t == ca && k > 0 => (ca, (k as u32) - 1, true),
                        (pred::IULE, Some((32, k))) if *t == ca => (ca, k as u32, true),
                        (pred::IUGE, Some((32, k))) if *f == ca && k > 0 => (ca, (k as u32) - 1, false),
                        (pred::IUGT, Some((32, k))) if *f == ca => (ca, k as u32, false),
                        _ => return None,
                    };
                    let _ = raw_on_true;
                    let raw_max = facts.unsigned_max(self, raw);
                    if raw_max <= limit && raw_max < lds_dwords {
                        return Some(raw);
                    }
                    None
                }
                _ => None,
            }
        };

        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Op::Gep(_, ptr, idxs) = &self.insts[id as usize].op else {
                    continue;
                };
                let Some(lds_dwords) = self.lds_global_dwords(*ptr) else {
                    continue;
                };
                if idxs.len() != 2 || self.int_k(idxs[0]) != Some((32, 0)) {
                    continue;
                }
                let mut cur = idxs[1];
                let mut simplified = None;
                for _ in 0..4 {
                    if let Some(next) = unwrap_clamp(cur, lds_dwords) {
                        cur = next;
                        simplified = Some(next);
                    } else {
                        break;
                    }
                }
                if let Some(new_idx) = simplified {
                    updates.push((id, 1, new_idx));
                }
            }
        }

        if updates.is_empty() {
            return false;
        }
        for (id, idx_slot, new_v) in updates {
            if let Op::Gep(_, _, idxs) = &mut self.insts[id as usize].op {
                idxs[idx_slot] = new_v;
            }
        }
        true
    }

    /// **`WAVESPLIT`**: Specializes provably uniform wave operations and eliminates
    /// redundant cross-half wave64-on-wave32 LDS exchanges when the exchanged value
    /// is proven `GroupUniform`.
    pub(crate) fn optimize_wave_split_uniforms(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let unif = self.analyze_uniformity();
        let reached = self.reached();
        let n_insts = self.insts.len();
        let mut repl: Vec<Option<V>> = vec![None; n_insts];
        let mut changed = false;

        // Pass 1: Uniform wave intrinsic specialization.
        let mut set_true_ids: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let full = self.funcs[*f as usize].name.as_str();
                let short = full.strip_prefix("dx.op.").unwrap_or(full);

                // `waveReadLaneFirst.*(118, x)`:
                // - Always folds to `x` if `x` is `GroupUniform` (even through phis/CFG!),
                //   EXCEPT when `x` derives from a `rawBufferLoad` / `bufferLoad` / `Load`:
                //   `shader.rs` deliberately wraps `SLOT_TABLES` (`t252`) descriptor indices in
                //   `waveReadLaneFirst.i32` as a mandatory Windows AMD (`amdxc64.dll`, #151/#636)
                //   VGPR-to-SGPR scalarization workaround.
                // - Folds to `x` if `x` is `WaveUniform` AND defined in the SAME block `b`
                //   under wave-uniform control flow (never across divergent blocks!).
                if short.starts_with("waveReadLaneFirst.")
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(118)
                {
                    let x = args[1];
                    let is_loaded_vgpr = {
                        let mut work = vec![x];
                        let mut visited = [u32::MAX; 16];
                        let mut visited_len = 0usize;
                        let mut from_load = false;
                        while let Some(cur) = work.pop() {
                            let V::Inst(vid) = cur else { continue };
                            if visited[..visited_len].contains(&vid) {
                                continue;
                            }
                            if visited_len >= visited.len() {
                                // Conservative bailout on deep DAGs: treat as potentially loaded.
                                from_load = true;
                                break;
                            }
                            visited[visited_len] = vid;
                            visited_len += 1;
                            match &self.insts[vid as usize].op {
                                Op::Load(_) => {
                                    from_load = true;
                                    break;
                                }
                                Op::Call(cf, _) => {
                                    let cname = self.funcs[*cf as usize].name.as_str();
                                    if cname.starts_with("dx.op.rawBufferLoad.")
                                        || cname.starts_with("dx.op.bufferLoad.")
                                        || cname.starts_with("dx.op.textureLoad.")
                                    {
                                        from_load = true;
                                        break;
                                    }
                                }
                                Op::Extract(src, _) | Op::Cast(_, src) => {
                                    work.push(*src);
                                }
                                Op::Bin(_, a, b_op) => {
                                    work.push(*a);
                                    work.push(*b_op);
                                }
                                Op::Select(_, t_val, f_val) => {
                                    work.push(*t_val);
                                    work.push(*f_val);
                                }
                                Op::Phi(arms) => {
                                    for &(arm_v, _) in arms {
                                        work.push(arm_v);
                                    }
                                }
                                _ => {}
                            }
                        }
                        from_load
                    };
                    if is_loaded_vgpr {
                        continue;
                    }
                    let lvl = unif.value_level(self, x);
                    let same_block_wave = lvl == UniformityLevel::WaveUniform
                        && unif.block_level(b) >= UniformityLevel::WaveUniform
                        && match x {
                            V::Inst(xid) => unif.def_block(xid) == b,
                            _ => true,
                        };
                    if lvl == UniformityLevel::GroupUniform || same_block_wave {
                        repl[id as usize] = Some(x);
                        changed = true;
                    }
                    continue;
                }

                // Integer `waveActiveAllEqual.{i1,i8,i16,i32,i64}(115, x)` -> `true` if `x` is
                // `GroupUniform` (or `WaveUniform` in same block under wave-uniform control flow).
                // NEVER fold float overloads (`.f16`/`.f32`/`.f64`): `WaveActiveAllEqual(NaN)` is `false`!
                if short
                    .strip_prefix("waveActiveAllEqual.")
                    .is_some_and(|t| matches!(t, "i1" | "i8" | "i16" | "i32" | "i64"))
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(115)
                {
                    let x = args[1];
                    let lvl = unif.value_level(self, x);
                    let same_block_wave = lvl == UniformityLevel::WaveUniform
                        && unif.block_level(b) >= UniformityLevel::WaveUniform
                        && match x {
                            V::Inst(xid) => unif.def_block(xid) == b,
                            _ => true,
                        };
                    if lvl == UniformityLevel::GroupUniform || same_block_wave {
                        set_true_ids.push(id);
                    }
                    continue;
                }

                // `waveActiveAllTrue(114, c)` / `waveActiveAnyTrue(113, c)`:
                // If `c` is `GroupUniform` (or same-block `WaveUniform`), every active lane
                // holds the exact same boolean `c`, so AllTrue(c) == AnyTrue(c) == c.
                if (short == "waveActiveAllTrue" && self.int_value(args[0]) == Some(114))
                    || (short == "waveActiveAnyTrue" && self.int_value(args[0]) == Some(113))
                {
                    if args.len() == 2 {
                        let c = args[1];
                        let lvl = unif.value_level(self, c);
                        let same_block_wave = lvl == UniformityLevel::WaveUniform
                            && unif.block_level(b) >= UniformityLevel::WaveUniform
                            && match c {
                                V::Inst(cid) => unif.def_block(cid) == b,
                                _ => true,
                            };
                        if lvl == UniformityLevel::GroupUniform || same_block_wave {
                            repl[id as usize] = Some(c);
                            changed = true;
                        }
                    }
                    continue;
                }

                // `waveActiveBit.i32(120, x, op)` for idempotent ops: And(0) / Or(1) (NOT Xor(2)!).
                if short.starts_with("waveActiveBit.")
                    && args.len() == 3
                    && self.int_value(args[0]) == Some(120)
                    && matches!(self.int_value(args[2]), Some(0 | 1))
                {
                    let x = args[1];
                    if unif.is_group_uniform(self, x) {
                        repl[id as usize] = Some(x);
                        changed = true;
                    }
                    continue;
                }

                // Integer `waveActiveOp.i32(119, x, op, sop)` for idempotent Min(2)/Max(3).
                // Restricted to integer types to stay 100% NaN / signed-zero bit-exact.
                if short == "waveActiveOp.i32"
                    && args.len() == 4
                    && self.int_value(args[0]) == Some(119)
                    && matches!(self.int_value(args[2]), Some(2 | 3))
                {
                    let x = args[1];
                    if unif.is_group_uniform(self, x) {
                        repl[id as usize] = Some(x);
                        changed = true;
                    }
                    continue;
                }
            }
        }
        if !set_true_ids.is_empty() {
            let t = self.bool(true);
            for id in set_true_ids {
                repl[id as usize] = Some(t);
                changed = true;
            }
        }

        // Pass 2: Wave64-on-wave32 cross-half LDS exchange elimination when the
        // stored value `mine` is provably `GroupUniform` (identical in both halves!).
        //
        // Matches `lower::exchange_halves` pattern within a block:
        //   %half  = lshr %cl, 5
        //   %index = add %pair, %half
        //   %ptr   = gep @lds, 0, %index
        //   store %mine, %ptr        (where %mine is GroupUniform!)
        //   call dx.op.barrier(80, mode_with_tgsm_sync)
        //   %k1    = add %pair, 1
        //   %p0    = gep @lds, 0, %pair
        //   %p1    = gep @lds, 0, %k1
        //   %lo    = load %p0
        //   %hi    = load %p1
        // Since both halves store the identical GroupUniform `%mine` into `pair + 0`
        // and `pair + 1` with no intervening write to `@lds`, both `%lo` and `%hi`
        // are provably identical to `%mine`!
        let mut dead_stores = vec![false; n_insts];
        // Pass 2 requires a known threadgroup size that is a positive multiple of 64
        // so `lane_id >> 5` is guaranteed to cover BOTH halves `{0, 1}` across the group.
        let pass2_dims = self.compute_group_bounds().filter(|dims| {
            let total = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
            total >= 64 && total % 64 == 0
        });
        if let Some(dims) = pass2_dims {
            let group_size = dims[0].saturating_mul(dims[1]).saturating_mul(dims[2]);
            let facts = self.analyze_int_facts();

            // Verify `v` is specifically the console-wave64 lane ID (`0..63`):
            // - `flattenedThreadIdInGroup` or 1D `threadIdInGroup.x` when `group_size == 64`, OR
            // - `and(flat_tid, 63)` when `group_size % 64 == 0`.
            let is_flat_tid = |x: V| -> bool {
                let V::Inst(tid_id) = x else { return false };
                let Op::Call(f, args) = &self.insts[tid_id as usize].op else {
                    return false;
                };
                let short = self.funcs[*f as usize]
                    .name
                    .strip_prefix("dx.op.")
                    .unwrap_or(&self.funcs[*f as usize].name);
                if (short == "flattenedThreadIdInGroup.i32" || short == "flattenedThreadIdInGroup")
                    && args.first().and_then(|&a| self.int_value(a)) == Some(96)
                {
                    return true;
                }
                if (short == "threadIdInGroup.i32" || short == "threadIdInGroup")
                    && args.len() == 2
                    && self.int_value(args[0]) == Some(95)
                    && self.int_k(args[1]) == Some((32, 0))
                    && dims[1] == 1
                    && dims[2] == 1
                {
                    return true;
                }
                false
            };
            let is_wave64_lane_id = |v: V| -> bool {
                if group_size == 64 && is_flat_tid(v) {
                    return true;
                }
                if let V::Inst(aid) = v
                    && let Op::Bin(Bin::And, a, b) = self.insts[aid as usize].op
                {
                    return (is_flat_tid(a) && self.int_k(b) == Some((32, 63)))
                        || (is_flat_tid(b) && self.int_k(a) == Some((32, 63)));
                }
                false
            };

            for (b, blk) in self.blocks.iter().enumerate() {
                if !reached[b]
                    || blk.body.len() < 4
                    || unif.block_level(b) != UniformityLevel::GroupUniform
                {
                    continue;
                }
                // Helper to extract `(lds_global, index)` from an LDS `Op::Gep`.
                let lds_gep = |v: V| -> Option<(V, V)> {
                    let V::Inst(gid) = v else { return None };
                    let Op::Gep(_, base, idxs) = &self.insts[gid as usize].op else {
                        return None;
                    };
                    if idxs.len() == 2
                        && self.int_k(idxs[0]) == Some((32, 0))
                        && self.lds_global_dwords(*base).is_some()
                    {
                        Some((*base, idxs[1]))
                    } else {
                        None
                    }
                };
                // Match `add(pair, half)` where `half = lshr(wave64_lane_id, 5)` (0 for low half,
                // 1 for high half) and `pair` is `GroupUniform`.
                let match_half_add = |idx: V| -> Option<V> {
                    let V::Inst(aid) = idx else { return None };
                    let Op::Bin(Bin::Add, x, y) = self.insts[aid as usize].op else {
                        return None;
                    };
                    let is_half = |v: V| -> bool {
                        let V::Inst(hid) = v else { return false };
                        matches!(
                            self.insts[hid as usize].op,
                            Op::Bin(Bin::LShr, lane, sh)
                                if self.int_k(sh) == Some((32, 5)) && is_wave64_lane_id(lane)
                        )
                    };
                    let candidate = if is_half(y) {
                        Some(x)
                    } else if is_half(x) {
                        Some(y)
                    } else {
                        None
                    }?;
                    unif.is_group_uniform(self, candidate).then_some(candidate)
                };
                let is_pair_plus_one = |idx: V, pair: V| -> bool {
                    let V::Inst(aid) = idx else { return false };
                    let Op::Bin(Bin::Add, x, y) = self.insts[aid as usize].op else {
                        return false;
                    };
                    (x == pair && self.int_k(y) == Some((32, 1)))
                        || (y == pair && self.int_k(x) == Some((32, 1)))
                };

                let body = &blk.body;
                for i in 0..body.len() {
                    let sid = body[i];
                    let Op::Store(ptr, val) = self.insts[sid as usize].op else {
                        continue;
                    };
                    if !unif.is_group_uniform(self, val) {
                        continue;
                    }
                    let Some((lds, idx)) = lds_gep(ptr) else {
                        continue;
                    };
                    let Some(lds_dwords) = self.lds_global_dwords(lds) else {
                        continue;
                    };
                    let Some(pair) = match_half_add(idx) else {
                        continue;
                    };
                    // Hardware drops out-of-bounds LDS stores and returns 0 on load; only fold
                    // when `pair + 1` is proven strictly within the declared LDS array bounds.
                    if !facts
                        .unsigned_max(self, pair)
                        .checked_add(1)
                        .is_some_and(|hi| hi < lds_dwords)
                    {
                        continue;
                    }
                    // Look forward past a single group sync barrier with no other LDS writes.
                    let mut saw_sync = false;
                    let mut lo_id = None;
                    let mut hi_id = None;
                    let mut safe = true;
                    for &nid in &body[i + 1..] {
                        if let Some(mode) = self.barrier_mode(nid) {
                            if !saw_sync
                                && (mode & (BAR_SYNC_TG | BAR_TGSM)) == (BAR_SYNC_TG | BAR_TGSM)
                            {
                                saw_sync = true;
                                continue;
                            } else {
                                // Second barrier marks end of this exchange window.
                                break;
                            }
                        }
                        match self.insts[nid as usize].op {
                            Op::Store(p2, _) | Op::AtomicRmw(_, p2, _) | Op::CmpXchg(p2, _, _)
                                if self.is_lds_ptr(p2) =>
                            {
                                safe = false;
                                break;
                            }
                            Op::Load(p2) if saw_sync => {
                                if let Some((lds2, idx2)) = lds_gep(p2)
                                    && lds2 == lds
                                {
                                    if idx2 == pair && lo_id.is_none() {
                                        lo_id = Some(nid);
                                    } else if is_pair_plus_one(idx2, pair) && hi_id.is_none() {
                                        hi_id = Some(nid);
                                    } else {
                                        // Unrelated LDS load in between: stop conservatively.
                                        safe = false;
                                        break;
                                    }
                                }
                            }
                            _ => {}
                        }
                        if lo_id.is_some() && hi_id.is_some() {
                            break;
                        }
                    }
                    if safe && saw_sync && (lo_id.is_some() || hi_id.is_some()) {
                        if let Some(lid) = lo_id {
                            repl[lid as usize] = Some(val);
                        }
                        if let Some(hid) = hi_id {
                            repl[hid as usize] = Some(val);
                        }
                        // Only delete the exchange store if BOTH lo and hi were matched AND no
                        // other reachable instruction can read, atomically modify, or escape a
                        // pointer to `{pair, pair + 1}` in `lds`.
                        if lo_id.is_some() && hi_id.is_some() {
                            let pair_const = self.int_k(pair).map(|(_, k)| k as u32);
                            let pair_used_elsewhere =
                                self.blocks.iter().enumerate().any(|(ob, oblk)| {
                                    if !reached[ob] {
                                        return false;
                                    }
                                    let check_inst = |oid: u32| -> bool {
                                        if oid == sid || Some(oid) == lo_id || Some(oid) == hi_id {
                                            return false;
                                        }
                                        match &self.insts[oid as usize].op {
                                            Op::Gep(..) | Op::Store(..) => false,
                                            Op::AtomicRmw(_, p, _) | Op::CmpXchg(p, _, _) => {
                                                self.is_lds_ptr(*p)
                                            }
                                            Op::Load(p) => {
                                                if !self.is_lds_ptr(*p) {
                                                    return false;
                                                }
                                                let Some((l, ix)) = lds_gep(*p) else {
                                                    return true;
                                                };
                                                if l != lds {
                                                    return false;
                                                }
                                                if let Some(p_k) = pair_const
                                                    && let Some((_, fx)) = facts.fact(self, ix)
                                                    && !fx.bot
                                                    && (fx.hi < p_k
                                                        || fx.lo > p_k.saturating_add(1))
                                                {
                                                    return false;
                                                }
                                                true
                                            }
                                            op => {
                                                // Reject if any Call/Phi/Select/Cast touches an
                                                // addrspace(3) pointer (potential escape/aliasing).
                                                let mut touches_lds = false;
                                                for_each_operand(op, |v| {
                                                    if self.is_lds_ptr(v) {
                                                        touches_lds = true;
                                                    }
                                                });
                                                touches_lds
                                            }
                                        }
                                    };
                                    oblk.phis.iter().any(|&oid| check_inst(oid))
                                        || oblk.body.iter().any(|&oid| check_inst(oid))
                                });
                            if !pair_used_elsewhere {
                                dead_stores[sid as usize] = true;
                            }
                        }
                        changed = true;
                    }
                }
            }
        }

        if changed {
            self.apply_replacements(&repl);
            if dead_stores.iter().any(|&d| d) {
                for (b, blk) in self.blocks.iter_mut().enumerate() {
                    if !reached[b] {
                        continue;
                    }
                    blk.body.retain(|&id| !dead_stores[id as usize]);
                }
            }
        }
        changed
    }

    /// **`DESCHOIST`**: Uniform descriptor specialization + occupancy-capped
    /// handle / `SLOT_SHIFTS` hoisting.
    ///
    /// 1. Downgrades `nonUniformIndex: true (1) -> false (0)` on
    ///    `dx.op.createHandleFromHeap` and `dx.op.createHandleFromBinding` whenever
    ///    [`super::uniformity::Uniformity`] proves the index is `>= WaveUniform`.
    ///    (Eliminates unnecessary waterfall loops and unlocks `hoist_handles`!)
    /// 2. Hoists loop-invariant uniform `createHandleFromBinding` (+ its
    ///    `annotateHandle`) and uniform `SLOT_SHIFTS` (`t253`) loads out of
    ///    natural loops into dominating preheaders when peak live register
    ///    pressure is strictly below [`DESCHOIST_PRESSURE_CAP`].
    pub(crate) fn optimize_descriptor_hoisting(&mut self) -> bool {
        if self.blocks.is_empty() || self.insts.is_empty() {
            return false;
        }
        let unif = self.analyze_uniformity();
        let reached = self.reached();
        let mut changed = false;

        // Step 1: Downgrade `nonUniformIndex: true -> false` on
        // `createHandleFromBinding` when index is provably uniform.
        // Note: never touch explicit `nonUniformIndex = true` on
        // `createHandleFromHeap`, which Cesium sets deliberately as an AMD
        // Windows D3D12 driver workaround in `size_view_handle`.
        let mut clear_nonuniform: Vec<u32> = Vec::new();
        for (b, blk) in self.blocks.iter().enumerate() {
            if !reached[b] {
                continue;
            }
            for &id in &blk.body {
                let Op::Call(f, args) = &self.insts[id as usize].op else {
                    continue;
                };
                let name = self.funcs[*f as usize].name.as_str();
                if name == "dx.op.createHandleFromBinding"
                    && args.len() == 4
                    && self.int_k(args[3]) == Some((1, 1))
                {
                    if unif.is_wave_uniform(self, args[2]) {
                        clear_nonuniform.push(id);
                    }
                }
            }
        }
        if !clear_nonuniform.is_empty() {
            let f_false = self.bool(false);
            for id in clear_nonuniform {
                if let Op::Call(_, args) = &mut self.insts[id as usize].op {
                    args[3] = f_false;
                    changed = true;
                }
            }
        }

        // Step 2: Hoist loop-invariant `createHandleFromBinding` (+ `annotateHandle`)
        // and uniform `SLOT_SHIFTS` loads out of natural loops under occupancy cap.
        if self.blocks.len() <= 1 {
            return changed;
        }
        let binding_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.createHandleFromBinding")
            .map(|i| i as u32);
        let annotate_fn = self
            .funcs
            .iter()
            .position(|f| f.name == "dx.op.annotateHandle")
            .map(|i| i as u32);
        let has_raw_load = self
            .funcs
            .iter()
            .any(|f| f.name.starts_with("dx.op.rawBufferLoad."));
        if binding_fn.is_none() && !has_raw_load {
            return changed;
        }

        let tree = self.dominator_tree();
        let n_blocks = self.blocks.len();
        let peak_live = self.compute_block_live_pressure(&tree);
        let ipdom = compute_ipdom(self, &reached);
        let facts = self.analyze_int_facts();

        let post_dominates = |pdom_b: usize, from_b: usize| -> bool {
            let mut cur = from_b;
            let mut hops = 0usize;
            while cur != pdom_b && cur < n_blocks && hops <= n_blocks {
                let next = ipdom[cur];
                if next == cur || next >= n_blocks {
                    return false;
                }
                cur = next;
                hops += 1;
            }
            cur == pdom_b
        };

        let mut inst_block = vec![usize::MAX; self.insts.len()];
        for &b in &tree.order {
            for &id in self.blocks[b].phis.iter().chain(&self.blocks[b].body) {
                inst_block[id as usize] = b;
            }
        }

        // Identify natural loops `(header, in_loop)`.
        let mut loops: Vec<(usize, Vec<bool>)> = Vec::new();
        for &b in &tree.order {
            for &h in successors(self.blocks[b].term).iter() {
                if !dominates(&tree.idom, h, b) || h == 0 {
                    continue;
                }
                let at = match loops.iter().position(|l| l.0 == h) {
                    Some(at) => at,
                    None => {
                        let mut in_l = vec![false; n_blocks];
                        in_l[h] = true;
                        loops.push((h, in_l));
                        loops.len() - 1
                    }
                };
                let mut lstack = vec![b];
                while let Some(x) = lstack.pop() {
                    if !loops[at].1[x] {
                        loops[at].1[x] = true;
                        lstack.extend(tree.preds[x].iter().copied());
                    }
                }
            }
        }
        if loops.is_empty() {
            return changed;
        }

        let mut hoisted_per_target: FxHashMap<usize, usize> = FxHashMap::default();
        let mut moves: Vec<(usize, usize, u32)> = Vec::new();
        let mut moved = vec![false; self.insts.len()];

        for (header, in_loop) in &loops {
            let target = tree.idom[*header];
            if target == usize::MAX {
                continue;
            }
            let loop_peak = in_loop
                .iter()
                .enumerate()
                .filter(|&(_, &in_l)| in_l)
                .map(|(b, _)| peak_live[b])
                .max()
                .unwrap_or(0);
            if loop_peak >= DESCHOIST_PRESSURE_CAP {
                continue;
            }

            // Collect loop-invariant `createHandleFromBinding`, `annotateHandle` on
            // invariant handles, and bounded, non-speculative uniform `SLOT_SHIFTS` (`t253`) loads.
            for &b in &tree.order {
                if !in_loop[b] {
                    continue;
                }
                for &id in &self.blocks[b].body {
                    if moved[id as usize] {
                        continue;
                    }
                    let count = hoisted_per_target.get(&target).copied().unwrap_or(0);
                    if loop_peak + count * 2 >= DESCHOIST_PRESSURE_CAP {
                        break;
                    }
                    let Op::Call(f, args) = &self.insts[id as usize].op else {
                        continue;
                    };
                    let is_binding = binding_fn == Some(*f)
                        && args.len() == 4
                        && self.int_k(args[3]) == Some((1, 0))
                        && (self.int_k(args[2]).is_some()
                            || (unif.is_wave_uniform(self, args[2]) && post_dominates(b, target)));
                    let is_annotate = annotate_fn == Some(*f) && args.len() >= 2;
                    let is_slot_shift_load = has_raw_load
                        && self.funcs[*f as usize]
                            .name
                            .starts_with("dx.op.rawBufferLoad.")
                        && args.len() == 6
                        && self.int_k(args[0]) == Some((32, 139))
                        && self.is_slot_shifts_handle(args[1])
                        && (self.is_undef_val(args[3]) || self.int_k(args[3]) == Some((32, 0)))
                        && unif.is_wave_uniform(self, args[2])
                        && facts.unsigned_max(self, args[2]) <= 0x7fff_ffc0
                        && post_dominates(b, target);
                    if !(is_binding || is_annotate || is_slot_shift_load) {
                        continue;
                    }
                    // Every SSA operand's CURRENT block (including any prior hoist) must dominate
                    // `target` (note: within the same loop, operands in `b` hoisted earlier in
                    // RPO/body order now have `inst_block[src] == target`, which dominates `target`
                    // and appears before `id` in `moves`).
                    let mut all_inv = true;
                    for_each_operand(&self.insts[id as usize].op, |v| {
                        if let V::Inst(src) = v {
                            let sb = inst_block[src as usize];
                            if sb == usize::MAX || !dominates(&tree.idom, sb, target) {
                                all_inv = false;
                            }
                        }
                    });
                    if all_inv {
                        inst_block[id as usize] = target;
                        moved[id as usize] = true;
                        moves.push((b, target, id));
                        *hoisted_per_target.entry(target).or_insert(0) += 1;
                    }
                }
            }
        }

        if !moves.is_empty() {
            for (from_b, to_b, id) in moves {
                if let Some(pos) = self.blocks[from_b].body.iter().position(|&x| x == id) {
                    self.blocks[from_b].body.remove(pos);
                    self.blocks[to_b].body.push(id);
                    changed = true;
                }
            }
        }

        changed
    }
}
