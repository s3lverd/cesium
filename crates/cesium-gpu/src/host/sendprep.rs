//! Group-wise submission pipelining (`sendprep`): splits a large title
//! submission's command lists at safe closed prefix boundaries so each group
//! goes to the host GPU queue as soon as it is prepared while the CPU prepares
//! the next group in parallel.
//!
//! Planning and all groups execute under a single `host.submitted` lock hold so
//! no other submission path (`drain_held`, `execute_own`, `watch_values`, or the
//! other queue) can interleave between groups or invalidate the `LINE` snapshot.
//!
//! A cut between `lists[..j]` and `lists[j..]` is taken only when the suffix
//! cannot invalidate or depend on the prefix's preparation:
//! - No `Step::Run` (arbitrary title memory write) in the suffix;
//! - No title buffer copy (`Step::Copy`) in the suffix overlapping any
//!   `watch::PAGE`-aligned range read by the prefix;
//! - No read in the suffix overlapping any `watch::PAGE`-aligned write (GPU
//!   write, readback, or in-flight card copy) produced by the prefix (with
//!   same-copy refreshes distinguished via `touches_other`);
//! - No non-carded `Shadow` refreshed in both the prefix and the suffix
//!   (preventing write-after-read into host-readable shadow memory while the
//!   prefix is still executing on the GPU).

use crate::object::This;

/// Number of target groups for a large submission (2 groups -> single cut at 50%
/// weight, balancing CPU/GPU overlap against per-group pre-submission overhead).
const PARTS: usize = 2;
/// Minimum total submission weight before splitting is worthwhile.
const MIN_WEIGHT: u64 = 96;
/// Maximum failed cut checks before sending the remainder as one group.
const MAX_TRIES: usize = 4;
/// Maximum uncompleted flights on the target host queue at which mid-batch
/// splitting is still worthwhile (`<= 1` means the GPU is idle or nearly
/// caught up; `>= 2` means the GPU already has a deep queue ahead of it).
const SHALLOW_QUEUE_MAX_FLIGHTS: usize = 1;

/// Escape hatch (`CESIUM_SENDPREP_ALWAYS_SPLIT=1`) that restores unconditional
/// weight-based splitting regardless of GPU queue depth.
fn always_split_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("CESIUM_SENDPREP_ALWAYS_SPLIT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"))
    })
}

/// Returns `true` when `sendprep` should inspect and split a batch given the
/// target queue's current hardware depth.
///
/// Splits when:
/// - `always_split` (`CESIUM_SENDPREP_ALWAYS_SPLIT=1`) is enabled; OR
/// - the GPU has caught up to `gpu_sent` (`gpu_completed >= gpu_sent`); OR
/// - uncompleted flights in the air are at most the shallow threshold: `0` when
///   `async_submit` (`cesium-submit`) is active (disabling artificial `PARTS = 2`
///   mid-batch splitting once `flights_in_air >= 1`), or
///   `SHALLOW_QUEUE_MAX_FLIGHTS` (`1`) on the synchronous path.
#[inline]
fn should_split_for_queue_depth(
    always_split: bool,
    async_submit: bool,
    flights_in_air: usize,
    gpu_sent: u64,
    gpu_completed: u64,
) -> bool {
    let max_flights = if async_submit { 0 } else { SHALLOW_QUEUE_MAX_FLIGHTS };
    always_split || gpu_completed >= gpu_sent || flights_in_air <= max_flights
}

const K_REFRESH: u8 = 0;
const K_COPY: u8 = 1;
const K_FILL: u8 = 2;
const K_HOST: u8 = 3;

/// Aligns `[from, to)` outward to `crate::watch::PAGE` (64 KiB) boundaries so
/// overlap checks match the page granularity of `watch` / `Shadow::copy_stale`.
#[inline]
fn page_align(from: usize, to: usize) -> (usize, usize) {
    let page = crate::watch::PAGE;
    let mask = page - 1;
    let a = from & !mask;
    let b = to.saturating_add(mask) & !mask;
    (a, b.max(a))
}

#[derive(Default)]
struct Summary {
    weight: u64,
    /// A step that may write title memory anywhere (`Step::Run`).
    run: bool,
    /// What its steps read: `(copy_ptr for Refresh/Exact else 0, from, to, kind)` (page-aligned).
    reads: Vec<(usize, usize, usize, u8)>,
    /// What it writes for later preparation to see: `(owner_copy_ptr else 0, from, to)` (page-aligned).
    writes: Vec<(usize, usize, usize)>,
    /// Title memory ranges its buffer copies write: `(from, to)` (page-aligned).
    title_writes: Vec<(usize, usize)>,
    /// Non-carded `Shadow` pointers refreshed in this list (cannot be refreshed
    /// again in a later group while the earlier group is still reading them).
    non_carded_refreshes: Vec<usize>,
}

fn summary(
    hosts: &[&super::HostList],
    line: Option<(&[(usize, usize)], &[(usize, usize, usize)])>,
) -> Summary {
    use super::Step;
    let mut s = Summary::default();
    for h in hosts {
        let d = h.deferred();
        s.weight += 1;
        for step in &d.copies {
            s.weight += 1;
            match step {
                &Step::Copy(dst, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let src_end = src.saturating_add(len);
                    let dst_end = dst.saturating_add(len);
                    let (sa, sb) = page_align(src, src_end);
                    let (da, db) = page_align(dst, dst_end);
                    s.reads.push((0, sa, sb, K_COPY));
                    s.reads.push((0, da, db, K_COPY));
                    s.title_writes.push((da, db));
                    if let Some((w, _)) = line
                        && (super::touches(w, src, src_end) || super::touches(w, dst, dst_end))
                    {
                        s.writes.push((0, da, db));
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    s.weight += (len >> 16) as u64;
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_FILL));
                }
                &Step::HostRead(src, len, _) => {
                    let (sa, sb) = page_align(src, src.saturating_add(len));
                    s.reads.push((0, sa, sb, K_HOST));
                }
                Step::Refresh(copy, address, len, _) | Step::Exact(copy, address, len, _) => {
                    let (from, to) = (*address, address.saturating_add(*len));
                    let (pa, pb) = page_align(from, to);
                    let mine = std::sync::Arc::as_ptr(copy) as usize;
                    s.reads.push((mine, pa, pb, K_REFRESH));
                    if !copy.carded() && !s.non_carded_refreshes.contains(&mine) {
                        s.non_carded_refreshes.push(mine);
                    }
                    if matches!(step, Step::Refresh(..))
                        && let Some((w, by)) = line
                        && super::touches_other(w, by, mine, from, to)
                    {
                        for &(o, a, b) in by.iter().filter(|&&(o, a, b)| o != mine && a < to && from < b) {
                            let (oa, ob) = page_align(a.max(from), b.min(to));
                            s.writes.push((o, oa, ob));
                        }
                    }
                }
                Step::GpuWrite(copy, address, len) => {
                    let (wa, wb) = page_align(*address, address.saturating_add(*len));
                    s.writes.push((std::sync::Arc::as_ptr(copy) as usize, wa, wb));
                }
                Step::Run(_) => s.run = true,
                Step::Host(_) => {}
            }
        }
        for &(_, at, [row, rows, pitch]) in d.backs.iter() {
            if row > 0 && rows > 0 {
                let span = rows.saturating_sub(1).saturating_mul(pitch).saturating_add(row);
                let (ba, bb) = page_align(at, at.saturating_add(span));
                s.writes.push((0, ba, bb));
            }
        }
    }
    s
}

#[derive(Default)]
struct Prefix {
    written: Vec<(usize, usize)>,
    by_copy: Vec<(usize, usize, usize)>,
    read: Vec<(usize, usize)>,
    non_carded_refreshes: Vec<usize>,
}

impl Prefix {
    fn take(&mut self, s: &Summary) {
        super::join_ranges(&mut self.written, s.writes.iter().map(|&(_, a, b)| (a, b)));
        super::join_copy_ranges(&mut self.by_copy, s.writes.iter().copied());
        super::join_ranges(&mut self.read, s.reads.iter().map(|&(_, a, b, _)| (a, b)));
        for &copy in &s.non_carded_refreshes {
            if !self.non_carded_refreshes.contains(&copy) {
                self.non_carded_refreshes.push(copy);
            }
        }
    }
}

/// Whether `[from, to)` of `copy` overlaps a prefix write belonging to `copy`
/// itself.
fn touches_same(by_copy: &[(usize, usize, usize)], copy: usize, from: usize, to: usize) -> bool {
    copy != 0
        && from < to
        && by_copy
            .iter()
            .any(|&(owner, a, b)| owner == copy && a < to && b > from)
}

/// Returns `true` if `rest` is closed against `p` (safe to cut before `rest`).
fn is_cut_safe(p: &Prefix, rest: &[Summary]) -> bool {
    if rest.iter().any(|s| s.run) {
        return false;
    }
    if !p.non_carded_refreshes.is_empty()
        && rest
            .iter()
            .flat_map(|s| s.non_carded_refreshes.iter())
            .any(|copy| p.non_carded_refreshes.contains(copy))
    {
        return false;
    }
    if rest.iter().flat_map(|s| s.title_writes.iter()).any(|&(a, b)| super::touches(&p.read, a, b)) {
        return false;
    }
    if p.written.is_empty() {
        return true;
    }
    // Page-aligned per-shadow refresh envelopes across the suffix (`(copy, min, max, count)`),
    // matching `Batch::add`'s `[min(from), max(to)]` widening.
    // - Cross-copy (`touches_other`): any suffix refresh envelope meeting a
    //   prefix write of *another* shadow or read-back blocks the cut.
    // - Same-copy (`touches_same`): a single same-copy refresh is safe, but a
    //   *widened* envelope (`count > 1`) spanning across a prefix `GpuWrite` of
    //   that same shadow would cause `Batch::update` to re-upload the intermediate
    //   stale host page over the bytes the prefix GPU write just produced.
    let mut envelopes: Vec<(usize, usize, usize, usize)> = Vec::new();
    for s in rest {
        for &(copy, a, b, kind) in &s.reads {
            if kind == K_REFRESH {
                if let Some(entry) = envelopes.iter_mut().find(|e| e.0 == copy) {
                    entry.1 = entry.1.min(a);
                    entry.2 = entry.2.max(b);
                    entry.3 += 1;
                } else {
                    envelopes.push((copy, a, b, 1));
                }
            }
        }
    }
    for &(copy, ea, eb, count) in &envelopes {
        if super::touches_other(&p.written, &p.by_copy, copy, ea, eb) {
            return false;
        }
        if count > 1 && touches_same(&p.by_copy, copy, ea, eb) {
            return false;
        }
    }
    for s in rest {
        for &(_, a, b, kind) in &s.reads {
            if kind != K_REFRESH && super::touches(&p.written, a, b) {
                return false;
            }
        }
    }
    true
}

/// Computes group boundaries `[0, ..., sums.len()]` for `sums`.
fn plan_bounds(sums: &[Summary]) -> Vec<usize> {
    let n = sums.len();
    if n < 2 {
        return vec![0, n];
    }
    let total: u64 = sums.iter().map(|s| s.weight).sum();
    if total < MIN_WEIGHT {
        return vec![0, n];
    }
    let targets: [u64; PARTS - 1] = [total >> 1];
    let mut bounds = vec![0];
    let mut t = 0;
    let mut weight = 0u64;
    let mut prefix = Prefix::default();
    let mut tries = 0;
    for j in 1..n {
        weight += sums[j - 1].weight;
        prefix.take(&sums[j - 1]);
        if t >= targets.len() || weight < targets[t] {
            continue;
        }
        if is_cut_safe(&prefix, &sums[j..]) {
            bounds.push(j);
            while t < targets.len() && weight >= targets[t] {
                t += 1;
            }
        } else {
            tries += 1;
            if tries >= MAX_TRIES {
                break;
            }
        }
    }
    bounds.push(n);
    bounds
}

/// Cheap zero-allocation weight pre-check: returns `true` only if `hosts`
/// reaches `MIN_WEIGHT`, stopping as soon as the threshold is crossed so small
/// submissions skip cloning `line` and allocating per-list `Summary` vectors.
fn reaches_min_weight(hosts: &[Vec<&super::HostList>]) -> bool {
    let mut weight = 0u64;
    for group in hosts {
        for h in group {
            let d = h.deferred();
            weight += 1 + d.copies.len() as u64;
            if weight >= MIN_WEIGHT {
                return true;
            }
            for step in &d.copies {
                match step {
                    &super::Step::Copy(_, _, len, _) | &super::Step::Fill(_, _, len, _) => {
                        weight += (len >> 16) as u64;
                        if weight >= MIN_WEIGHT {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
    }
    false
}

/// Splits pre-detached non-cut lists into safe closed groups when worthwhile
/// (for the `cesium-submit` async worker, where title command lists were already
/// detached synchronously on the title thread) and sends each group atomically
/// under a single `host.submitted` lock hold via `execute_late_locked`.
pub(crate) fn execute_detached(
    host: &super::Host,
    batch: crate::list::DetachedBatch,
    queue: usize,
) {
    host.send_late(queue, |submitted| execute_detached_locked(host, submitted, batch, queue));
}

fn execute_detached_locked(
    host: &super::Host,
    submitted: &mut [u64; 2],
    batch: crate::list::DetachedBatch,
    queue: usize,
) -> usize {
    let crate::list::DetachedBatch { taken, order, group_bounds } = batch;
    let num_groups = group_bounds.len().saturating_sub(1);
    if num_groups < 2 {
        return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
    }
    let always_split = always_split_enabled();
    if !always_split {
        let sent = submitted[queue];
        let (flights_in_air, completed) = host.queue_depth(queue, sent);
        if !should_split_for_queue_depth(false, true, flights_in_air, sent, completed) {
            return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
        }
    }
    let bounds = {
        let hosts: Vec<Vec<&super::HostList>> = group_bounds
            .windows(2)
            .map(|w| taken[w[0]..w[1]].iter().map(crate::list::Detached::host).collect())
            .collect();
        if !reaches_min_weight(&hosts) {
            None
        } else {
            let (written, by_copy) = {
                let line = super::line();
                (line.written.clone(), line.by_copy.clone())
            };
            let sums: Vec<Summary> = hosts
                .iter()
                .map(|h| summary(h, Some((&written, &by_copy))))
                .collect();
            let bounds = plan_bounds(&sums);
            (bounds.len() > 2).then_some(bounds)
        }
    };
    let Some(bounds) = bounds else {
        return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
    };
    let mut iter = taken.into_iter();
    let mut total_lists = 0;
    for pair in bounds.windows(2) {
        let start = group_bounds[pair[0]];
        let end = group_bounds[pair[1]];
        let chunk: Vec<_> = iter.by_ref().take(end - start).collect();
        let chunk_order: Vec<usize> = (0..chunk.len()).collect();
        total_lists += host.execute_late_locked(submitted, chunk, chunk_order, queue, [0; 2]);
    }
    total_lists
}

/// Splits `lists` into safe closed groups when worthwhile and sends each group
/// atomically under a single `host.submitted` lock hold via `execute_late_locked`.
pub(crate) fn execute(host: &super::Host, lists: &[This], queue: usize) {
    host.send_late(queue, |submitted| execute_locked(host, submitted, lists, queue));
}

fn execute_locked(host: &super::Host, submitted: &mut [u64; 2], lists: &[This], queue: usize) -> usize {
    let n = lists.len();
    if n < 2 || (1..n).any(|i| !lists[i].is_null() && lists[..i].contains(&lists[i])) {
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
    }
    let always_split = always_split_enabled();
    if !always_split {
        let sent = submitted[queue];
        let (flights_in_air, completed) = host.queue_depth(queue, sent);
        if !should_split_for_queue_depth(false, false, flights_in_air, sent, completed) {
            let (taken, order) = crate::list::detach(lists);
            return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
        }
    }
    let hosts: Vec<Vec<&super::HostList>> = lists.iter().map(|&l| crate::list::host_lists_of(l)).collect();
    if !reaches_min_weight(&hosts) {
        drop(hosts);
        let (taken, order) = crate::list::detach(lists);
        return host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
    }
    let (written, by_copy) = {
        let line = super::line();
        (line.written.clone(), line.by_copy.clone())
    };
    let sums: Vec<Summary> = hosts.iter().map(|h| summary(h, Some((&written, &by_copy)))).collect();
    let bounds = plan_bounds(&sums);
    let mut total_lists = 0;
    for pair in bounds.windows(2) {
        let (taken, order) = crate::list::detach(&lists[pair[0]..pair[1]]);
        total_lists += host.execute_late_locked(submitted, taken, order, queue, [0; 2]);
    }
    total_lists
}

#[cfg(test)]
mod tests {
    use super::{K_COPY, K_REFRESH, Summary, page_align, plan_bounds};

    #[test]
    fn splits_independent_heavy_lists_into_groups() {
        let sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        let bounds = plan_bounds(&sums);
        assert_eq!(bounds, vec![0, 4, 8]);
    }

    #[test]
    fn refuses_cut_when_suffix_has_run_or_overlapping_write() {
        // Suffix with `Step::Run` blocks all cuts before it.
        let mut sums: Vec<Summary> = (0..8)
            .map(|_| Summary { weight: 20, ..Default::default() })
            .collect();
        sums[7].run = true;
        assert_eq!(plan_bounds(&sums), vec![0, 8]);

        // Suffix title write overlapping prefix read (even on different bytes
        // within the same 64 KiB watch::PAGE) blocks the cut.
        let mut sums2: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        let (ra, rb) = page_align(0x10_0000, 0x10_0100);
        let (wa, wb) = page_align(0x10_8000, 0x10_8100);
        sums2[0].reads.push((0, ra, rb, K_COPY));
        sums2[3].title_writes.push((wa, wb));
        assert_eq!(plan_bounds(&sums2), vec![0, 4]);

        // Suffix refresh of another copy overlapping prefix GPU write blocks cut,
        // while same-copy refresh (carded) allows cut.
        let mut sums3: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums3[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums3[3].reads.push((0xBBB, 0x40000, 0x50000, K_REFRESH));
        assert_eq!(plan_bounds(&sums3), vec![0, 4]);

        sums3[3].reads[0].0 = 0xAAA;
        assert!(plan_bounds(&sums3).len() > 2);

        // Non-carded shadow refreshed in both prefix and suffix blocks the cut
        // (prevents WAR into host-readable shadow memory while prefix runs on GPU).
        let mut sums4: Vec<Summary> = (0..4)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums4[0].non_carded_refreshes.push(0xCCC);
        sums4[3].non_carded_refreshes.push(0xCCC);
        assert_eq!(plan_bounds(&sums4), vec![0, 4]);
    }

    #[test]
    fn refuses_cut_when_disjoint_suffix_refreshes_envelope_covers_prefix_write() {
        // Kronik19's exact same-copy envelope case:
        // - Prefix list 0: Step::GpuWrite(S, 0x40000..0x50000)
        // - Suffix list 2: Step::Refresh(S, 0x30000..0x31000) and Step::Refresh(S, 0x60000..0x61000)
        // Neither suffix refresh touches [0x40000..0x50000) on its own, but
        // `Batch::add` widens S's refresh to [0x30000..0x61000), which covers
        // the prefix write. Both cuts before list 2 (`j = 1` and `j = 2`) must
        // be refused.
        let mut sums: Vec<Summary> = (0..3)
            .map(|_| Summary { weight: 32, ..Default::default() })
            .collect();
        sums[0].writes.push((0xAAA, 0x40000, 0x50000));
        sums[1].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x30000, 0x31000, K_REFRESH));
        sums[2].reads.push((0xAAA, 0x60000, 0x61000, K_REFRESH));

        let mut p1 = super::Prefix::default();
        p1.take(&sums[0]);
        assert!(!super::is_cut_safe(&p1, &sums[1..]));

        p1.take(&sums[1]);
        assert!(!super::is_cut_safe(&p1, &sums[2..]));
        assert_eq!(plan_bounds(&sums), vec![0, 3]);

        // Cross-copy envelope case: S_a written in prefix at [0x40000..0x50000),
        // S_b refreshed in suffix at [0x30000..0x31000) and [0x60000..0x61000).
        let mut cross: Vec<Summary> = (0..2)
            .map(|_| Summary { weight: 64, ..Default::default() })
            .collect();
        cross[0].writes.push((0xAAA, 0x40000, 0x50000));
        cross[1].reads.push((0xBBB, 0x30000, 0x31000, K_REFRESH));
        cross[1].reads.push((0xBBB, 0x60000, 0x61000, K_REFRESH));
        assert_eq!(plan_bounds(&cross), vec![0, 2]);
    }

    #[test]
    fn queue_depth_gates_splitting_to_shallow_queues_unless_overridden() {
        use super::should_split_for_queue_depth;
        // Synchronous path (`async_submit == false`):
        // Idle / caught-up GPU: split.
        assert!(should_split_for_queue_depth(false, false, 0, 10, 10));
        assert!(should_split_for_queue_depth(false, false, 0, 10, 12));
        // Shallow queue (0 or 1 uncompleted flights ahead): split.
        assert!(should_split_for_queue_depth(false, false, 0, 11, 10));
        assert!(should_split_for_queue_depth(false, false, 1, 11, 10));
        // Deep queue (>= 2 uncompleted flights ahead): skip redundant split.
        assert!(!should_split_for_queue_depth(false, false, 2, 12, 10));
        assert!(!should_split_for_queue_depth(false, false, 6, 20, 10));

        // Async submit path (`async_submit == true`):
        // Idle / 0 flights in air: still splits to kick off the GPU immediately.
        assert!(should_split_for_queue_depth(false, true, 0, 10, 10));
        assert!(should_split_for_queue_depth(false, true, 0, 11, 10));
        // >= 1 flight already in air: skip artificial PARTS=2 mid-batch split.
        assert!(!should_split_for_queue_depth(false, true, 1, 11, 10));
        assert!(!should_split_for_queue_depth(false, true, 2, 12, 10));

        // Explicit `CESIUM_SENDPREP_ALWAYS_SPLIT=1` override always splits.
        assert!(should_split_for_queue_depth(true, false, 2, 12, 10));
        assert!(should_split_for_queue_depth(true, true, 1, 11, 10));
        assert!(should_split_for_queue_depth(true, true, 8, 25, 10));
    }
}
