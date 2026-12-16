//! The ExecuteCommandLists calls inside a submission's existing fence groups.

use crate::barriers::SubresourceKey;

#[derive(Default)]
pub(super) struct Scopes {
    named: super::FastMap<(usize, SubresourceKey), bool>,
    by_tex: super::FastMap<usize, Vec<SubresourceKey>>,
    cuts: Vec<usize>,
    /// True iff any entry currently in `self.named` has `after_none == true`.
    has_after_none: bool,
}

impl Scopes {
    pub(super) fn end(&mut self) {
        self.named.clear();
        self.by_tex.clear();
        self.has_after_none = false;
    }

    /// Resets all per-submission scope state while retaining map/vector
    /// capacities (bounded by `Reuse`) for TLS reuse across submissions.
    pub(super) fn clear(&mut self) {
        use super::Reuse;
        self.named.reuse();
        self.by_tex.reuse();
        self.cuts.reuse();
        self.has_after_none = false;
    }

    #[inline]
    pub(super) fn has_after_none(&self) -> bool {
        self.has_after_none
    }

    pub(super) fn title(
        &mut self,
        first: usize,
        named: impl IntoIterator<Item = (usize, SubresourceKey, [bool; 2]), IntoIter: Clone>,
    ) {
        let uses = named
            .into_iter()
            .map(|(copy, sub, [before, after])| (copy, sub, before, after));
        let any_after = uses.clone().any(|(_, _, _, after)| after);
        if crate::barriers::scope_cut_sub(&mut self.named, &mut self.by_tex, uses) {
            self.cuts.push(first);
            self.has_after_none = any_after;
        } else if any_after {
            self.has_after_none = true;
        }
    }

    pub(super) fn copyback<T>(
        &mut self,
        lists: &mut Vec<T>,
        list: T,
        sources: &[(usize, bool, bool)],
    ) {
        let uses = sources
            .iter()
            .copied()
            .map(|(copy, before, after)| (copy, SubresourceKey::All, before, after));
        let any_after = sources.iter().any(|&(_, _, after)| after);
        if crate::barriers::scope_cut_sub(&mut self.named, &mut self.by_tex, uses) {
            self.cuts.push(lists.len());
            self.has_after_none = any_after;
        } else if any_after {
            self.has_after_none = true;
        }
        lists.push(list);
    }

    /// Appends `list` to `lists`, recording a scope cut before it when `cut` is
    /// true (used when a bypassed tail run conflicts with a `copyback`
    /// `before_none` source).
    pub(super) fn push_with_cut<T>(&mut self, lists: &mut Vec<T>, list: T, cut: bool) {
        if cut {
            self.cuts.push(lists.len());
            self.end();
        }
        lists.push(list);
    }

    pub(super) fn execute<T>(&self, lists: &[T], base: usize, mut call: impl FnMut(&[T])) {
        let mut from = 0;
        for &cut in &self.cuts {
            let at = cut.saturating_sub(base).min(lists.len());
            if at > from {
                call(&lists[from..at]);
                from = at;
            }
        }
        if from < lists.len() {
            call(&lists[from..]);
        }
    }
}

pub(super) fn fence_groups<T, E>(
    lists: &[T],
    ends: &[usize],
    mut send: impl FnMut(&[T], usize, bool) -> Result<u64, E>,
) -> Result<(Vec<u64>, u64), E> {
    let mut marks = Vec::with_capacity(ends.len());
    let mut start = 0;
    for &end in ends {
        marks.push(send(&lists[start..end], start, false)?);
        start = end;
    }
    Ok((marks, send(&lists[start..], start, true)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Debug, PartialEq)]
    enum Event {
        Execute(Vec<&'static str>),
        Signal(u64),
    }

    fn submit(
        scopes: &Scopes,
        lists: &[&'static str],
        ends: &[usize],
    ) -> (Vec<Event>, Vec<u64>, u64) {
        let mut events = Vec::new();
        let mut fence = 40;
        let (marks, last) = fence_groups(lists, ends, |group, base, _last| {
            scopes.execute(group, base, |call| {
                events.push(Event::Execute(call.to_vec()))
            });
            fence += 1;
            events.push(Event::Signal(fence));
            Ok::<_, std::convert::Infallible>(fence)
        })
        .unwrap();
        (events, marks, last)
    }

    #[test]
    fn barriers_cut_a_shader_read_without_a_barrier_before_sync_none() {
        use Event::*;
        let mut scopes = Scopes::default();
        // Only the keys from HostList::uses; no title barrier in the first list.
        scopes.title(0, [(7, SubresourceKey::All, [false; 2])]);
        scopes.title(1, [(7, SubresourceKey::All, [true, false])]);
        assert_eq!(
            submit(&scopes, &["shader read", "from undefined"], &[]),
            (
                vec![
                    Execute(vec!["shader read"]),
                    Execute(vec!["from undefined"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }

    #[test]
    fn barriers_do_not_cut_disjoint_subresources_on_same_texture() {
        use Event::*;
        let mut scopes = Scopes::default();
        let mip0 = SubresourceKey::from_single([4, 2, 1], 0);
        let mip1 = SubresourceKey::from_single([4, 2, 1], 1);
        scopes.title(0, [(7, mip0, [false, false])]);
        scopes.title(1, [(7, mip1, [true, false])]);
        assert_eq!(
            submit(&scopes, &["mip 0", "mip 1 from undefined"], &[]),
            (
                vec![
                    Execute(vec!["mip 0", "mip 1 from undefined"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }

    #[test]
    fn barriers_cut_overlapping_subresource_range_and_all_sentinel() {
        use Event::*;
        let mut scopes = Scopes::default();
        let mip0 = SubresourceKey::from_single([4, 1, 1], 0);
        let mips01 = SubresourceKey::from_barrier([4, 1, 1], [0, 2, 0, 1, 0, 1]);
        scopes.title(0, [(7, mip0, [false, false])]);
        scopes.title(1, [(7, mips01, [true, false])]);
        assert_eq!(
            submit(&scopes, &["mip 0", "mips 0..2 from undefined"], &[]),
            (
                vec![
                    Execute(vec!["mip 0"]),
                    Execute(vec!["mips 0..2 from undefined"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }

    #[test]
    fn barriers_do_not_split_work_for_an_access_before_a_group_fence() {
        use Event::*;
        let mut scopes = Scopes::default();
        scopes.title(0, [(7, SubresourceKey::All, [false; 2])]);
        scopes.end();
        scopes.title(1, [(8, SubresourceKey::All, [false; 2])]);
        scopes.title(2, [(7, SubresourceKey::All, [true, false])]);
        assert_eq!(
            submit(&scopes, &["read", "unrelated", "from undefined"], &[1]),
            (
                vec![
                    Execute(vec!["read"]),
                    Signal(41),
                    Execute(vec!["unrelated", "from undefined"]),
                    Signal(42)
                ],
                vec![41],
                42,
            )
        );
    }

    #[test]
    fn barriers_cut_generated_copyback_after_discard_without_moving_fence_marks() {
        use Event::*;
        let mut lists = vec!["value write", "prelude", "discard"];
        let mut scopes = Scopes::default();
        scopes.title(1, [(7, SubresourceKey::All, [false, true])]);
        scopes.copyback(&mut lists, "readback", &[(7, true, true)]);
        // The late value write is marked immediately. Neither the cut before
        // the copy nor its return to UNDEFINED adds a signal of its own.
        assert_eq!(
            submit(&scopes, &lists, &[1]),
            (
                vec![
                    Execute(vec!["value write"]),
                    Signal(41),
                    Execute(vec!["prelude", "discard"]),
                    Execute(vec!["readback"]),
                    Signal(42)
                ],
                vec![41],
                42,
            )
        );
        // Synchronous, untimed: only the fence at the end of the submission.
        assert_eq!(
            submit(&scopes, &lists, &[]),
            (
                vec![
                    Execute(vec!["value write", "prelude", "discard"]),
                    Execute(vec!["readback"]),
                    Signal(41)
                ],
                vec![],
                41,
            )
        );
    }

    #[test]
    fn has_after_none_and_push_with_cut_track_scope_state() {
        use Event::*;
        let mut scopes = Scopes::default();
        assert!(!scopes.has_after_none());
        scopes.title(0, [(7, SubresourceKey::All, [false, false])]);
        assert!(!scopes.has_after_none());
        scopes.title(1, [(8, SubresourceKey::All, [false, true])]);
        assert!(scopes.has_after_none());
        // Cutting on `8` resets the scope; the new entry has `after_none == false`.
        scopes.title(2, [(8, SubresourceKey::All, [false, false])]);
        assert!(!scopes.has_after_none());
        let mut lists = vec!["a", "b", "c"];
        scopes.push_with_cut(&mut lists, "cb", true);
        assert_eq!(
            submit(&scopes, &lists, &[]),
            (
                vec![
                    Execute(vec!["a", "b"]),
                    Execute(vec!["c"]),
                    Execute(vec!["cb"]),
                    Signal(41),
                ],
                vec![],
                41,
            )
        );
        // `clear()` resets cuts and maps for TLS reuse across submissions.
        scopes.clear();
        assert!(!scopes.has_after_none());
        scopes.title(0, [(7, SubresourceKey::All, [false, false])]);
        assert_eq!(
            submit(&scopes, &["x", "y"], &[]),
            (vec![Execute(vec!["x", "y"]), Signal(41)], vec![], 41)
        );
    }
}
