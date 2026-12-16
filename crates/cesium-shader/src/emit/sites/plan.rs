//! Site verification and AST/IR rewriting for host ray queries (`super::substituted`).
//!
//! Kept in a child module so `emit::by_hash::rules_for` only hashes it into shader-cache
//! keys of programs listed in `super::TABLE` (tag 11).

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::ShaderError;
use crate::gfx10::{Fields, Operand};
use crate::ir::{Block, Exit, Value};
use crate::structure::{Atom, Bool, Bools, Structured};

use super::*;
/// One site as [`plan`] verified it.
#[derive(Debug)]
struct Planned {
    ordinal: u32,
    site: LiftedSite,
    /// The first of its spare registers.
    spare: u8,
    /// The first committed field register it writes: its own, or for the second site of a
    /// pair the first site's.
    fields: u8,
    /// Its E and X blocks and its body, in the program as decoded.
    e: usize,
    x: usize,
    body: Option<Range>,
    /// The scalar register that keeps VCC from E to X' ([`vcc_keeper`]).
    vcc: Option<u8>,
}

impl Planned {
    fn synthetic(&self, kind: Kind) -> Synthetic {
        Synthetic { kind, site: self.ordinal, spare: self.spare, fields: self.fields, extra: 0 }
    }
}

/// What [`plan`] verified: the sites to substitute.
#[derive(Debug)]
struct Plan {
    sites: Vec<Planned>,
    first_ordinal: u32,
    dynamic: bool,
    /// Per site, its structure slot ([`view_slots`]); `u32::MAX` for a heap view.
    view_slots: Vec<u32>,
}

impl Plan {
    /// Sites substituted.
    fn len(&self) -> usize {
        self.sites.len()
    }

    /// How the sites are substituted, for the log line.
    fn mode(&self) -> &'static str {
        let has_bodies = self.sites.iter().any(|s| s.site.body.is_some());
        match (self.dynamic, counted() && has_bodies) {
            (true, true) => "lifted dynamically in place of the walks (with candidate bodies; counted)",
            (true, false) => "lifted dynamically in place of the walks",
            (false, true) => "in place of the walks (with candidate bodies; counted)",
            (false, false) => "in place of the walks",
        }
    }

    fn active_sites(&self) -> ActiveSites {
        let lifted: Vec<LiftedSite> = self.sites.iter().map(|s| s.site.clone()).collect();
        ActiveSites {
            first_ordinal: self.first_ordinal,
            sites: lifted,
            view_slots: self.view_slots.clone(),
            dynamic: self.dynamic,
        }
    }
}

/// The sites of the program with this hash, checked against `p` (the program as decoded,
/// without substitution, whose resources `native` describes): `None` when the program is not
/// listed; otherwise the plan, or the name of the first check that failed.
fn plan_table(hash: u64, native: &crate::NativeProgram, p: &Program) -> Option<Result<Plan, String>> {
    let entry = TABLE.iter().find(|e| e.hash == hash)?;
    let lifted: Vec<LiftedSite> = entry.sites.iter().map(LiftedSite::from).collect();
    Some(check_all_lifted(first_ordinal(entry.hash), &lifted, false, native, p))
}

/// A body's instructions in the program as built: from C (block, index) up to J, which is
/// not one of them.
#[derive(Debug, Clone)]
struct Range {
    c: (usize, usize),
    j: (usize, usize),
    /// The blocks holding body instructions (C's and J's among them).
    blocks: Vec<bool>,
}

impl Range {
    fn contains(&self, b: usize, i: usize) -> bool {
        self.blocks[b] && (b != self.c.0 || i >= self.c.1) && (b != self.j.0 || i < self.j.1)
    }

    /// Whether the phis of block `b` are the body's: C's block is entered from the walk.
    fn phis(&self, b: usize) -> bool {
        self.blocks[b] && b != self.c.0
    }
}

/// A site in the program as built: its E and X blocks, and its body's instructions.
struct End<'a> {
    e: usize,
    x: usize,
    site: &'a LiftedSite,
    body: Option<Range>,
    /// The substitution keeps VCC around the loop ([`vcc_keeper`]).
    vcc_kept: bool,
}

fn check_all_lifted(
    first: u32,
    raw_sites: &[LiftedSite],
    dynamic: bool,
    native: &crate::NativeProgram,
    p: &Program,
) -> Result<Plan, String> {
    if !dynamic && p.wave64 {
        return Err("a wave64 program (the table sites are read for wave32)".into());
    }
    if raw_sites.is_empty() {
        return Err("no ray-query sites".into());
    }
    // Track VGPRs referenced anywhere in `p` so spare VGPRs for sites that
    // actually need them (candidate bodies or committed field loads) can reuse
    // unused VGPR slots when the shader has no relative VGPR indexing
    // (`v_movrels`/`v_movreld`/`v_movrelsd`), instead of failing on hardware-
    // padded `p.vgprs` or burning 16 spares on opaque sites with no field loads.
    let relative_vgprs = has_relative_vgpr(p);
    let mut used_vgprs = collect_used_vgprs(p);
    let pref_start = if relative_vgprs {
        usize::from(p.vgprs.max(highest_vgpr(p).map_or(0, |v| u16::from(v) + 1)))
    } else {
        highest_vgpr(p).map_or(0, |v| usize::from(v) + 1)
    };
    let st = crate::structure::structure(p).map_err(|e| format!("structurisation: {e}"))?;
    // The resources as the program translates with its walks (its per-lane loops proven
    // there are lowered as one pass). Untracked, none is taken as proven.
    let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok();
    let mut sites: Vec<Planned> = Vec::new();
    let mut walks: Vec<Vec<bool>> = Vec::new();
    let mut ranges: Vec<Option<Range>> = Vec::new();
    // Body-local spares (`PROCEED` + `CANDIDATE_FIELDS` = `BODY_SPARES` = 6 VGPRs) are only
    // live inside `[E..X]` of a site with a candidate body. Since walks are verified disjoint
    // below, all body sites in the program share one single 6-VGPR run instead of burning
    // 11 VGPRs per site.
    let mut shared_body_spare: Option<u8> = None;
    for (k, site) in raw_sites.iter().enumerate() {
        let at = |why: String| format!("site {k} (E {:#x}): {why}", site.entry);
        let w = check_site(site, p).map_err(at)?;
        meanings_check(site).map_err(at)?;
        for &m in &site.peers {
            if m == k || raw_sites.get(m).is_none_or(|o| !o.peers.contains(&k)) {
                return Err(at("pair: the other site does not name this one".into()));
            }
        }
        let range = match &site.body {
            Some(body) => Some(check_body(site, body, p, &w).map_err(at)?),
            None => None,
        };
        check_scalar_keeps(site, p, &w, range.as_ref()).map_err(at)?;
        let vcc = match &range {
            Some(r) => vcc_keeper(p, &w, r, site).map_err(at)?,
            None => None,
        };
        walks.push(w);
        ranges.push(range.clone());
        let site_spare = if site.body.is_some() {
            match shared_body_spare {
                Some(base) => base,
                None => {
                    let Some(base) = alloc_spare_run(&mut used_vgprs, usize::from(BODY_SPARES), pref_start, !relative_vgprs) else {
                        return Err("no spare VGPR for the queries".into());
                    };
                    shared_body_spare = Some(base);
                    base
                }
            }
        } else {
            0
        };
        let paired_earlier = site.peers.iter().copied().filter(|&m| m < k).min();
        let needs_committed = !site.loads.is_empty() || !site.peers.is_empty();
        let fields = if let Some(m) = paired_earlier {
            sites[m].fields
        } else if needs_committed {
            let count = committed_fields_count(site);
            let Some(base) = alloc_spare_run(&mut used_vgprs, usize::from(count), pref_start, !relative_vgprs) else {
                return Err("no spare VGPR for the queries".into());
            };
            base
        } else {
            0
        };
        let (e, x) = (block_at(p, site.entry).unwrap_or(0), block_at(p, site.exit).unwrap_or(0));
        sites.push(Planned {
            ordinal: first + k as u32,
            site: site.clone(),
            spare: site_spare,
            fields,
            e,
            x,
            body: range,
            vcc,
        });
    }
    // Two sites must not share blocks.
    for a in 0..walks.len() {
        for b in a + 1..walks.len() {
            if walks[a].iter().zip(&walks[b]).any(|(x, y)| *x && *y) {
                return Err(format!("sites {a} and {b}: the walks overlap"));
            }
        }
    }
    let ends: Vec<End> = raw_sites
        .iter()
        .zip(&ranges)
        .zip(&sites)
        .map(|((site, body), planned)| End {
            e: block_at(p, site.entry).unwrap_or(0),
            x: block_at(p, site.exit).unwrap_or(0),
            site,
            body: body.clone(),
            vcc_kept: planned.vcc.is_some(),
        })
        .collect();
    // EXEC at X as the query leaves it.
    for (k, (w, end)) in walks.iter().zip(&ends).enumerate() {
        if !exec_kept(p, w, end.e, end.x) {
            return Err(format!(
                "site {k} (E {:#x}): EXEC at X: X does not set it and the walk may leave it other than at E",
                end.site.entry
            ));
        }
    }
    let view_slots = view_slots(raw_sites, native, p, res.as_ref());
    if view_slots.iter().any(|&k| k != u32::MAX && k >= u32::from(RTAS_VIEWS)) {
        return Err(format!("more structure views than the {RTAS_VIEWS} structure slots"));
    }
    let mut base_lanes = Lanes::new(p, &st, res.as_ref())?;
    base_lanes.set_walks(&walks);
    if let Err(err) = lane_checks(raw_sites, p, &base_lanes, &walks, &ends, &ranges) {
        if err.contains("a node pointer's value is used other than") {
            let mut refined = Lanes::new(p, &st, res.as_ref())?;
            refined.set_walks_impl(&walks, true);
            lane_checks(raw_sites, p, &refined, &walks, &ends, &ranges)?;
        } else {
            return Err(err);
        }
    }
    Ok(Plan { sites, first_ordinal: first, dynamic, view_slots })
}

/// Each site's structure slot `k` (`t<SLOT_RTAS + k>`), `u32::MAX` for a heap view. Sites
/// whose view loads read the same descriptor (one table's root parameter at one fixed byte,
/// as the lowering's `rtas_view` resolves it) share a slot: the console compiler reloads the
/// descriptor before each walk, so a program tracing one structure from several walks has
/// several view loads of one view. A load whose descriptor is not resolved here keeps a
/// slot of its own, keyed by its offset.
fn view_slots(
    sites: &[LiftedSite],
    native: &crate::NativeProgram,
    p: &Program,
    res: Option<&crate::resource::Resources>,
) -> Vec<u32> {
    #[derive(PartialEq)]
    enum Key {
        Table(usize, u32),
        Load(usize),
    }
    let key = |offset: usize| -> Key {
        let resolved = unique_inst(p, offset).and_then(|at| {
            let (_, a) = res?.scalar.iter().find(|(s, _)| *s == at)?;
            let rp = native.layout.get(a.param)?;
            (rp.root == crate::RootType::Table && a.dynamic.is_none() && a.offset % 32 == 0)
                .then_some(Key::Table(a.param, a.offset))
        });
        resolved.unwrap_or(Key::Load(offset))
    };
    let mut keys: Vec<Key> = Vec::new();
    sites
        .iter()
        .map(|s| {
            if s.heap_view {
                return u32::MAX;
            }
            let k = key(s.view);
            let at = keys.iter().position(|x| *x == k).unwrap_or_else(|| {
                keys.push(k);
                keys.len() - 1
            });
            at as u32
        })
        .collect()
}

/// The checks made on the lane conditions of `base_lanes`: check 4, the reads of the node
/// pointers a walk leaves, and [`memory_check`]. Each phase clones from `base_lanes` (and
/// batches register liveness) so independent checks never exhaust the shared BDD node table.
fn lane_checks(
    sites: &[LiftedSite],
    p: &Program,
    base_lanes: &Lanes,
    walks: &[Vec<bool>],
    ends: &[End],
    ranges: &[Option<Range>],
) -> Result<(), String> {
    // 4. What a walk defines (in a site with a body: its part outside the body) and a lane
    // may read after its X, with every walk a query: only its listed outputs; and what such
    // a walk defines and its body reads: only the candidate registers.
    // EXEC at X is the query's (checked above).
    // The code kept outside the walks runs on the substituted program, where the walks'
    // conditions no longer exist: its guards must not name them ([`Lanes::set_walks`] takes
    // them out of its reach).
    {
        let mut check_lanes = base_lanes.clone();
        let mut checked_guards: HashSet<Bool> = HashSet::new();
        for b in 0..p.blocks.len() {
            if check_lanes.walk_of[b].is_some() || check_lanes.index[b] == usize::MAX {
                continue;
            }
            for i in 0..p.blocks[b].insts.len() {
                if let Some(g) = check_lanes.guards[b][i]
                    && checked_guards.insert(g)
                {
                    if check_lanes.b.node_count() > 512_000 {
                        check_lanes = base_lanes.clone();
                    }
                    let fg = check_lanes.forget_walks(g);
                    if check_lanes.b.overflowed() {
                        return Err(TOO_LARGE.into());
                    }
                    if fg != g {
                        return Err(format!(
                            "the code at {:#x} outside the walks runs under a condition a walk makes",
                            p.blocks[b].insts[i].machine.offset
                        ));
                    }
                }
            }
        }
    }
    let defined_per_site: Vec<HashSet<Reg>> = walks
        .iter()
        .zip(ends)
        .map(|(w, end)| walk_defs(p, w, end.body.as_ref(), end.vcc_kept))
        .collect();
    let body_sgpr_defs: Vec<HashSet<Reg>> = ends
        .iter()
        .map(|end| {
            let mut set = HashSet::new();
            if let Some(range) = &end.body {
                for inst in range_insts(p, range) {
                    for &(r, _) in &inst.writes {
                        if let Reg::S(s) = r
                            && s != EXEC
                            && (!p.wave64 || s != EXEC + 1)
                            && s != crate::ir::VCC
                            && (!p.wave64 || s != crate::ir::VCC + 1)
                        {
                            set.insert(r);
                        }
                    }
                }
            }
            set
        })
        .collect();
    let mut tracked_pass1: HashSet<Reg> = HashSet::new();
    for ((defined, body_s), end) in defined_per_site.iter().zip(&body_sgpr_defs).zip(ends) {
        for &r in defined {
            if r != Reg::S(EXEC)
                && (!p.wave64 || r != Reg::S(EXEC + 1))
                && !end.site.kept_scalar(r, p.wave64)
                && (!end.site.output(r) || (end.body.is_some() && !end.site.candidate(r)))
            {
                tracked_pass1.insert(r);
            }
        }
        tracked_pass1.extend(body_s.iter().copied());
    }
    let (live_at_x, live_at_c) =
        lane_live_sets(p, base_lanes, ends, &|_, _| false, &tracked_pass1)?;
    for (k, ((defined, body_s), end)) in defined_per_site.iter().zip(&body_sgpr_defs).zip(ends).enumerate() {
        let read = live_at_x[k].iter().find(|r| {
            **r != Reg::S(EXEC)
                && (!p.wave64 || **r != Reg::S(EXEC + 1))
                && ((defined.contains(r)
                    && !end.site.output(**r)
                    && !end.site.kept_scalar(**r, p.wave64))
                    || body_s.contains(r))
        });
        if let Some(r) = read {
            return Err(format!(
                "site {k} (E {:#x}): live out: {r:?}, which the walk defines, may be read after X and is not listed",
                end.site.entry
            ));
        }
        if let (Some(body), Some(range)) = (&end.site.body, &end.body) {
            let into = |r: &Reg| {
                *r != Reg::S(EXEC)
                    && (!p.wave64 || *r != Reg::S(EXEC + 1))
                    && defined.contains(r)
                    && !end.site.candidate(*r)
                    && !end.site.kept_scalar(*r, p.wave64)
            };
            if let Some(r) = live_at_c[k].iter().find(|r| into(r)) {
                return Err(format!(
                    "site {k} (E {:#x}): live into the body: {r:?}, which the walk defines, is read in the body and is not a candidate register",
                    end.site.entry
                ));
            }
            if !body.scalar_candidates.is_empty() {
                let mut sc_vals: HashSet<Value> = HashSet::new();
                for &sc in &body.scalar_candidates {
                    sc_vals.extend(walk_values_reg(p, &walks[k], Some(range), Reg::S(sc)));
                }
                propagate_in_range(p, range, &mut sc_vals);
                let body_load_offs: HashSet<usize> = body.loads.iter().map(|&(o, _)| o).collect();
                for inst in range_insts(p, range) {
                    let operands = reads_of(p, inst);
                    for &(r, val) in &inst.reads {
                        if !sc_vals.contains(&val) || !operands.contains(&r) {
                            continue;
                        }
                        let ok = scalar_status_test(inst, r)
                            || data_sources(inst).is_some_and(|d| d.contains(&r))
                            || (inst.name() == "global_load_dword"
                                && body_load_offs.contains(&inst.machine.offset));
                        if !ok {
                            return Err(format!(
                                "site {k} (E {:#x}): scalar candidate {r:?} read at {:#x} ({}) other than by status test or listed candidate load",
                                end.site.entry,
                                inst.machine.offset,
                                inst.name()
                            ));
                        }
                    }
                }
            }
        }
    }
    // A node pointer a walk leaves is read after X only by the committed-status test
    // and, in a program that lists field loads, by address arithmetic ([`memory_check`]
    // follows where that goes).
    let fields = sites.iter().any(|s| !s.loads.is_empty() || s.body.is_some());
    let pointers: HashSet<Reg> = sites
        .iter()
        .flat_map(|s| s.outputs.iter().filter(|o| o.1.pointer()).map(|o| Reg::V(o.0)))
        .collect();
    let plain_mov = |inst: &Inst| {
        inst.name() == "v_mov_b32"
            && matches!(
                inst.fields,
                Fields::Valu(ref v)
                    if v.abs == 0
                        && v.neg == 0
                        && v.opsel == 0
                        && !v.clamp
                        && v.omod == 0
                        && v.sdwa.is_none()
                        && v.dpp.is_none()
            )
    };
    let committed_loads: HashSet<usize> = sites
        .iter()
        .flat_map(|s| s.loads.iter().map(|&(o, _)| o))
        .collect();
    let skip = |inst: &Inst, r: Reg| {
        pointers.contains(&r)
            && (status_test(inst, r)
                || plain_mov(inst)
                || fields
                    && (data_sources(inst).is_some_and(|d| d.contains(&r))
                        || matches!(inst.name(), "global_load_dword" | "global_load_dwordx4")
                            && committed_loads.contains(&inst.machine.offset)))
    };
    let (other_at_x, _) = lane_live_sets(p, base_lanes, ends, &skip, &pointers)?;
    for (k, end) in ends.iter().enumerate() {
        let site = end.site;
        let hit: Vec<Reg> = site.outputs.iter().filter(|o| o.1 == Meaning::Hit).map(|o| Reg::V(o.0)).collect();
        if hit.len() != 1 {
            return Err(format!("site {k} (E {:#x}): not exactly one hit output", site.entry));
        }
        for &(reg, meaning) in site.outputs.iter().filter(|o| o.1.pointer()) {
            if other_at_x[k].contains(&Reg::V(reg)) {
                let what = if meaning == Meaning::Hit { "hit" } else { "instance" };
                return Err(format!(
                    "site {k} (E {:#x}): {what} output {:?} may be read after X other than by the committed-status test",
                    site.entry,
                    Reg::V(reg)
                ));
            }
        }
    }
    memory_check(sites, p, base_lanes, walks, ranges).map_err(|why| format!("structure memory: {why}"))
}

fn meanings_check(site: &LiftedSite) -> Result<(), String> {
    use Meaning::*;
    let bad = match &site.body {
        None => site.outputs.iter().find(|o| o.1 == T).map(|o| o.1),
        Some(body) => site
            .outputs
            .iter()
            .find(|o| o.1 == T)
            .or_else(|| body.candidates.iter().find(|o| o.1 == CommittedTOrEntry))
            .map(|o| o.1),
    };
    if let Some(m) = bad {
        return Err(format!("meanings: {m:?} where this site cannot give it"));
    }
    let twice = |list: &[(u8, Meaning)]| list.iter().enumerate().any(|(i, a)| list[..i].iter().any(|b| b.0 == a.0));
    if twice(&site.outputs) {
        return Err("meanings: an output listed twice".into());
    }
    if let Some(body) = &site.body {
        if twice(&body.candidates) {
            return Err("meanings: a candidate register listed twice".into());
        }
        if let Some(c) = body.candidates.iter().find(|c| site.output(Reg::V(c.0))) {
            return Err(format!("meanings: v{} is both an output and a candidate register", c.0));
        }
        if site.output(Reg::V(body.decision)) {
            return Err("meanings: the decision register is an output".into());
        }
        if body.candidates.iter().filter(|c| c.1 == Hit).count() > 1 {
            return Err("meanings: more than one candidate triangle pointer".into());
        }
    }
    Ok(())
}

/// The instruction at `offset`, if exactly one has it: (block, index).
fn unique_inst(p: &Program, offset: usize) -> Option<(usize, usize)> {
    let mut at = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .filter(|(_, _, inst)| inst.machine.offset == offset)
        .map(|(b, i, _)| (b, i));
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The checks of a body: from C to J it is entered only at C and left only to J,
/// inside the walk; it holds no node test and no LDS access; it writes its decision
/// register and no output register. Its instructions.
fn check_body(site: &LiftedSite, body: &LiftedBody, p: &Program, w: &[bool]) -> Result<Range, String> {
    // (a block's first instruction may be one the IR drops, `s_nop`: then the block's start)
    let at = |o: usize| unique_inst(p, o).or_else(|| block_at(p, o).map(|b| (b, 0)));
    let c = at(body.c).ok_or("body: no single instruction or block at C")?;
    let j = at(body.j).ok_or("body: no single instruction or block at J")?;
    if !w[c.0] || !w[j.0] {
        return Err("body: C or J outside the walk".into());
    }
    if block_at(p, site.entry).is_some_and(|e| e == c.0 || e == j.0) {
        return Err("body: C or J in E's block".into());
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c.0] = true;
    if c.0 == j.0 {
        if j.1 <= c.1 {
            return Err("body: J before C in one block".into());
        }
    } else {
        let mut work: Vec<usize> = p.blocks[c.0].exit.successors().to_vec();
        while let Some(b) = work.pop() {
            if b == c.0 {
                return Err("body: a way back to C inside the body".into());
            }
            if !blocks[b] {
                blocks[b] = true;
                if b != j.0 {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        if !blocks[j.0] {
            return Err("body: J is not reached from C".into());
        }
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| blocks[*b]) {
            if !w[b] {
                return Err("body: it leaves the walk".into());
            }
            if b != c.0 && block.preds.iter().any(|&q| !blocks[q]) {
                return Err("body: entered other than at C".into());
            }
        }
    }
    let range = Range { c, j, blocks };
    let r = &range;
    let insts = || {
        p.blocks.iter().enumerate().flat_map(move |(b, block)| {
            block.insts.iter().enumerate().filter(move |(i, _)| r.contains(b, *i)).map(|(_, inst)| inst)
        })
    };
    for inst in insts() {
        if inst.name().starts_with("image_bvh") {
            return Err(format!("body: a node test at {:#x}", inst.machine.offset));
        }
        if matches!(inst.fields, Fields::Ds { .. }) {
            return Err(format!("body: an LDS access at {:#x}", inst.machine.offset));
        }
        // Read-only scalar loads (uniform descriptor tables / constant buffers / per-lane
        // lowered buffer reads) and `v_readfirstlane_b32` (lowered per-lane inside lifted
        // candidate bodies) are allowed; scalar stores/atomics and other cross-lane ops remain
        // forbidden.
        if matches!(inst.fields, Fields::Smem { .. })
            && (inst.name().contains("store") || inst.name().contains("atomic"))
        {
            return Err(format!("body: a scalar store/atomic at {:#x}", inst.machine.offset));
        }
        if across_lanes_in_body(inst) {
            return Err(format!("body: a cross-lane operation at {:#x} ({})", inst.machine.offset, inst.name()));
        }
        if let Some(&(r, _)) = inst.writes.iter().find(|w| site.output(w.0)) {
            return Err(format!("body: it writes the output {r:?} at {:#x}", inst.machine.offset));
        }
    }
    if !insts().any(|i| i.write(Reg::V(body.decision)).is_some()) {
        return Err("body: it does not write its decision register".into());
    }
    if !body_exec_kept(p, &range) {
        return Err("body: EXEC is not preserved from C to J".into());
    }
    commit_check(site, body, p, &range)?;
    Ok(range)
}

/// Whether `EXEC` at `range.j` (just before instruction `range.j.1`) is guaranteed to equal
/// `EXEC` on entry to `range.c` (at instruction `range.c.1`), mirroring [`exec_kept`] over the
/// body region `C..J`.
fn body_exec_kept(p: &Program, range: &Range) -> bool {
    let exec = Reg::S(EXEC);
    let exec_hi = Reg::S(EXEC + 1);
    let transfer = |held: &mut BTreeSet<Reg>, inst: &Inst| {
        let name = inst.name();
        let before = held.clone();
        let src: Vec<Vec<Reg>> = match &inst.fields {
            Fields::Sop { src, .. } => src.iter().map(regs_of).collect(),
            _ => Vec::new(),
        };
        let single = |k: usize| match src.get(k).map(Vec::as_slice) {
            Some(&[r]) => Some(r),
            _ => None,
        };
        let pair_src = |k: usize| match src.get(k).map(Vec::as_slice) {
            Some(&[lo, hi]) => Some((lo, hi)),
            _ => None,
        };
        let dst_regs = match &inst.fields {
            Fields::Sop { dst: Some(d), .. } => regs_of(d),
            _ => Vec::new(),
        };
        if p.wave64 {
            let carried = match name {
                "s_mov_b64" => pair_src(0).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi)),
                "s_and_b64" | "s_or_b64" => {
                    pair_src(0).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi))
                        && pair_src(1).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi))
                }
                _ if name.contains("saveexec_b64") => before.contains(&exec) && before.contains(&exec_hi),
                _ => false,
            };
            for (r, _) in &inst.writes {
                held.remove(r);
            }
            if carried && dst_regs.len() == 2 {
                held.insert(dst_regs[0]);
                held.insert(dst_regs[1]);
            }
            return;
        }
        let dst = match dst_regs.as_slice() {
            &[r] => Some(r),
            _ => None,
        };
        let carried = match name {
            "s_mov_b32" => single(0).is_some_and(|s| before.contains(&s)),
            "s_and_b32" | "s_or_b32" => {
                single(0).is_some_and(|s| before.contains(&s)) && single(1).is_some_and(|s| before.contains(&s))
            }
            _ if name.contains("saveexec") => before.contains(&exec),
            _ => false,
        };
        for (r, _) in &inst.writes {
            held.remove(r);
        }
        if carried && let Some(d) = dst {
            held.insert(d);
        }
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut out: Vec<Option<BTreeSet<Reg>>> = vec![None; p.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| range.blocks[b]) {
            let mut held: Option<BTreeSet<Reg>> = (b == range.c.0).then(|| {
                if p.wave64 {
                    BTreeSet::from([exec, exec_hi])
                } else {
                    BTreeSet::from([exec])
                }
            });
            for &q in p.blocks[b].preds.iter().filter(|&&q| range.blocks[q]) {
                if let Some(o) = &out[q] {
                    held = Some(match held {
                        None => o.clone(),
                        Some(h) => h.intersection(o).copied().collect(),
                    });
                }
            }
            let Some(mut held) = held else { continue };
            let start = if b == range.c.0 { range.c.1 } else { 0 };
            let end = if b == range.j.0 { range.j.1 } else { p.blocks[b].insts.len() };
            for inst in &p.blocks[b].insts[start..end] {
                transfer(&mut held, inst);
            }
            if out[b].as_ref() != Some(&held) {
                out[b] = Some(held);
                changed = true;
            }
        }
    }
    out[range.j.0]
        .as_ref()
        .is_some_and(|h| h.contains(&exec) && (!p.wave64 || h.contains(&exec_hi)))
}

/// Whether `inst` makes a lane's value from other lanes': a cross-lane read (DPP, lane reads
/// and writes, permutes, a lane count), a lane mask turned into a number, a sample whose
/// level of detail comes from neighbouring lanes.
fn across_lanes(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || ["v_readlane", "v_readfirstlane", "v_writelane", "v_permlane", "v_mbcnt"].iter().any(|p| name.starts_with(p))
        }
        Fields::Sop { .. } => {
            ["s_bcnt", "s_ff0", "s_ff1", "s_flbit", "s_quadmask", "s_wqm", "s_bitreplicate"].iter().any(|p| name.starts_with(p))
        }
        Fields::Image { .. } => {
            let tokens: Vec<&str> = name.split('_').collect();
            (name.starts_with("image_sample") || name.starts_with("image_gather4"))
                && !tokens.iter().any(|t| matches!(*t, "l" | "lz" | "d" | "cd"))
        }
        _ => false,
    }
}

/// Like [`across_lanes`], for instructions inside a candidate body where plain
/// `v_readfirstlane_b32` (no DPP/SDWA) is lowered per-lane to the lane's own value.
fn across_lanes_in_body(inst: &Inst) -> bool {
    if inst.name() == "v_readfirstlane_b32"
        && let Fields::Valu(v) = &inst.fields
        && v.dpp.is_none()
        && v.sdwa.is_none()
    {
        return false;
    }
    across_lanes(inst)
}

/// Unwraps up to 2 `s_and_b32`/`s_and_b64` instructions masking a lane mask with `EXEC`.
fn unwrap_exec_and_mask<'a>(p: &'a Program, mut val: Value) -> Option<(usize, usize, &'a Inst)> {
    for _ in 0..3 {
        let (cb, ci, inst) = p
            .blocks
            .iter()
            .enumerate()
            .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
            .find(|(_, _, inst)| inst.writes.iter().any(|w| w.1 == val))?;
        if matches!(inst.name(), "s_and_b32" | "s_and_b64")
            && let Fields::Sop { src, .. } = &inst.fields
            && src.len() == 2
        {
            let is_exec = |op: &Operand| matches!(*op, Operand::Scalar { code, .. } if code == EXEC);
            let other = if is_exec(&src[0]) && !is_exec(&src[1]) {
                &src[1]
            } else if is_exec(&src[1]) && !is_exec(&src[0]) {
                &src[0]
            } else {
                return Some((cb, ci, inst));
            };
            let Operand::Scalar { code, .. } = *other else {
                return Some((cb, ci, inst));
            };
            val = inst.read(Reg::S(code))?;
            continue;
        }
        return Some((cb, ci, inst));
    }
    None
}

/// Decodes a finite float constant operand (`Const(128|240..=247)` or finite `Literal`) to IEEE bits.
fn float_const_bits(op: &Operand) -> Option<u32> {
    let f = match *op {
        Operand::Const(128) => 0.0f32,
        Operand::Const(240) => 0.5f32,
        Operand::Const(241) => -0.5f32,
        Operand::Const(242) => 1.0f32,
        Operand::Const(243) => -1.0f32,
        Operand::Const(244) => 2.0f32,
        Operand::Const(245) => -2.0f32,
        Operand::Const(246) => 4.0f32,
        Operand::Const(247) => -4.0f32,
        Operand::Literal(bits) => f32::from_bits(bits),
        _ => return None,
    };
    f.is_finite().then(|| f.to_bits())
}

/// Parses a plain compare instruction into `(decision_vgpr, Commit)` given whether the
/// candidate commits when the compare mask is set (`on_set == true`) or clear (`on_set == false`).
fn parse_commit_cmp(cmp: &Inst, on_set: bool) -> Option<(u8, Commit)> {
    let Fields::Valu(cv) = &cmp.fields else { return None };
    let plain = cv.abs == 0
        && cv.neg == 0
        && cv.opsel == 0
        && !cv.clamp
        && cv.omod == 0
        && cv.sdwa.is_none()
        && cv.dpp.is_none();
    if !plain || cv.src.len() != 2 {
        return None;
    }
    let name = cmp.name();
    match name {
        "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmp_ne_u32" | "v_cmp_ne_i32" => {
            let eq = matches!(name, "v_cmp_eq_u32" | "v_cmp_eq_i32");
            let (decision, val) = match &cv.src[..] {
                [Operand::Vector { reg, dwords: 1 }, c] | [c, Operand::Vector { reg, dwords: 1 }] => {
                    (*reg, constant(c)?)
                }
                _ => return None,
            };
            let commit = if eq == on_set { Commit::Eq(val) } else { Commit::Ne(val) };
            Some((decision, commit))
        }
        "v_cmp_gt_u32" | "v_cmp_lt_u32" | "v_cmp_le_u32" | "v_cmp_ge_u32" => {
            let (decision, ne_zero_on_true) = match (&cv.src[0], &cv.src[1]) {
                (Operand::Vector { reg, dwords: 1 }, c) if constant(c) == Some(0) => match name {
                    "v_cmp_gt_u32" => (*reg, true),
                    "v_cmp_le_u32" => (*reg, false),
                    _ => return None,
                },
                (c, Operand::Vector { reg, dwords: 1 }) if constant(c) == Some(0) => match name {
                    "v_cmp_lt_u32" => (*reg, true),
                    "v_cmp_ge_u32" => (*reg, false),
                    _ => return None,
                },
                _ => return None,
            };
            let commit = if ne_zero_on_true == on_set { Commit::Ne(0) } else { Commit::Eq(0) };
            Some((decision, commit))
        }
        "v_cmp_gt_f32" | "v_cmp_ge_f32" | "v_cmp_lt_f32" | "v_cmp_le_f32"
        | "v_cmp_ngt_f32" | "v_cmp_nge_f32" | "v_cmp_nlt_f32" | "v_cmp_nle_f32" => {
            let is_negated = name.starts_with("v_cmp_n");
            // Ordered match only: `gt/ge/lt/le` when `on_set == true`, or `ngt/nge/nlt/nle` when
            // `on_set == false` (since `!(a ngt b)` is IEEE-identical to ordered `a > b`, false on NaN).
            if is_negated == on_set {
                return None;
            }
            let (decision, bits, flipped) = match (&cv.src[0], &cv.src[1]) {
                (Operand::Vector { reg, dwords: 1 }, c) => (*reg, float_const_bits(c)?, false),
                (c, Operand::Vector { reg, dwords: 1 }) => (*reg, float_const_bits(c)?, true),
                _ => return None,
            };
            let commit = match (name, flipped) {
                ("v_cmp_gt_f32" | "v_cmp_ngt_f32", false)
                | ("v_cmp_lt_f32" | "v_cmp_nlt_f32", true) => Commit::FGt(bits),
                ("v_cmp_ge_f32" | "v_cmp_nge_f32", false)
                | ("v_cmp_le_f32" | "v_cmp_nle_f32", true) => Commit::FGe(bits),
                ("v_cmp_lt_f32" | "v_cmp_nlt_f32", false)
                | ("v_cmp_gt_f32" | "v_cmp_ngt_f32", true) => Commit::FLt(bits),
                ("v_cmp_le_f32" | "v_cmp_nle_f32", false)
                | ("v_cmp_ge_f32" | "v_cmp_nge_f32", true) => Commit::FLe(bits),
                _ => return None,
            };
            Some((decision, commit))
        }
        _ => None,
    }
}

/// J: the walk after J takes the candidate's triangle pointer (its candidate
/// register of meaning [`Meaning::Hit`]), or (for distance-/flag-only walks without a
/// candidate triangle pointer) selects a candidate `T` into `ray[0]` or a non-zero constant
/// into the `Meaning::Hit` output, by a select whose lane mask is a compare of the decision
/// register's value at J with a constant, under J's EXEC.
fn commit_check(site: &LiftedSite, body: &LiftedBody, p: &Program, range: &Range) -> Result<(), String> {
    let cand_hit = body.candidates.iter().find(|c| c.1 == Meaning::Hit).map(|c| c.0);
    let cand_t = body.candidates.iter().find(|c| c.1 == Meaning::T).map(|c| c.0);
    let hit_out = site.outputs.iter().find(|o| o.1 == Meaning::Hit).map(|o| o.0);
    let tmax_reg = site.ray[0];
    let (jb, ji) = range.j;
    let insts = &p.blocks[jb].insts;
    let mut select = None;
    for (k, inst) in insts.iter().enumerate().skip(ji) {
        if inst.name() == "v_cndmask_b32"
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
        {
            if let Some(cand) = cand_hit {
                if v.src[..2].contains(&Operand::Vector { reg: cand, dwords: 1 }) {
                    let on_set = v.src[1] == Operand::Vector { reg: cand, dwords: 1 };
                    select = Some((k, inst, v, on_set, Some(cand)));
                    break;
                }
            } else {
                let dst_v = inst.writes.iter().find_map(|(r, _)| match *r {
                    Reg::V(reg) => Some(reg),
                    _ => None,
                });
                // Distance-only commit into `tmax`: `v_cndmask_b32 tmax, tmax, cand_t, mask`.
                if let Some(ct) = cand_t
                    && dst_v == Some(tmax_reg)
                    && v.src[..2].contains(&Operand::Vector { reg: ct, dwords: 1 })
                {
                    let on_set = v.src[1] == Operand::Vector { reg: ct, dwords: 1 };
                    select = Some((k, inst, v, on_set, Some(ct)));
                    break;
                }
                // Boolean hit-flag commit: `v_cndmask_b32 hit_out, hit_out, non_zero_const, mask`.
                if let Some(ho) = hit_out
                    && dst_v == Some(ho)
                {
                    if v.src[0] == (Operand::Vector { reg: ho, dwords: 1 })
                        && constant(&v.src[1]).is_some_and(|c| c != 0)
                    {
                        select = Some((k, inst, v, true, None));
                        break;
                    }
                    if v.src[1] == (Operand::Vector { reg: ho, dwords: 1 })
                        && constant(&v.src[0]).is_some_and(|c| c != 0)
                    {
                        select = Some((k, inst, v, false, None));
                        break;
                    }
                }
            }
        }
        if cand_hit.is_some_and(|c| inst.write(Reg::V(c)).is_some())
            || inst.write(Reg::S(EXEC)).is_some()
        {
            return Err(format!("commit: J's block writes the candidate pointer or EXEC at {:#x} before its select", inst.machine.offset));
        }
    }
    let Some((k, select, v, on_set, checked_cand)) = select else {
        return Err("commit: no select of the candidate in J's block from J on".into());
    };
    let plain = |v: &crate::gfx10::Valu| v.abs == 0 && v.neg == 0 && v.opsel == 0 && !v.clamp && v.omod == 0 && v.sdwa.is_none() && v.dpp.is_none();
    if !plain(v) || v.src[0] == v.src[1] {
        return Err(format!("commit: the select at {:#x} is not a plain choice of the candidate", select.machine.offset));
    }
    let mask = match v.src.get(2) {
        Some(&Operand::Scalar { code, .. }) => Reg::S(code),
        _ => Reg::S(crate::ir::VCC),
    };
    let m = select.read(mask).ok_or("commit: the select's mask is not read")?;
    let Some((cb, ci, cmp)) = unwrap_exec_and_mask(p, m) else {
        return Err(format!("commit: the mask of the select at {:#x} is not an instruction's", select.machine.offset));
    };
    let Some((decision, commit)) = parse_commit_cmp(cmp, on_set) else {
        return Err(format!("commit: the compare {} at {:#x} is not a supported decision compare", cmp.name(), cmp.machine.offset));
    };
    if decision != body.decision {
        return Err(format!("commit: the compare at {:#x} tests V({decision}), not decision V({})", cmp.machine.offset, body.decision));
    }
    // The decision register's value the compare reads is the one at J.
    let read = cmp.read(Reg::V(body.decision)).ok_or("commit: the compare does not read the decision register")?;
    let at_j = if (cb, ci) == range.j {
        true
    } else if cb == jb && ci > ji && ci < k {
        !insts[ji..ci].iter().any(|i| i.write(Reg::V(body.decision)).is_some())
    } else {
        range.contains(cb, ci) && body_value_at_j(p, range, Reg::V(body.decision)) == Some(read)
    };
    if !at_j {
        return Err(format!("commit: the compare at {:#x} does not read the decision register's value at J", cmp.machine.offset));
    }
    if let Some(cand) = checked_cand
        && range_insts(p, range).any(|i| i.write(Reg::V(cand)).is_some())
    {
        return Err("commit: the body writes the candidate's register".into());
    }
    if commit != body.commit {
        return Err(format!("commit: the walk commits where the decision register is {commit:?}, the table says {:?}", body.commit));
    }
    Ok(())
}

/// The body's instructions.
fn range_insts<'a>(p: &'a Program, range: &'a Range) -> impl Iterator<Item = &'a Inst> + 'a {
    p.blocks.iter().enumerate().flat_map(move |(b, block)| {
        block.insts.iter().enumerate().filter(move |(i, _)| range.contains(b, *i)).map(|(_, inst)| inst)
    })
}

/// The registers a walk's blocks `w` define (instruction writes outside any body).
/// Phis are not included: a phi at `E` only merges values entering from outside `W`,
/// which `edit` preserves unchanged when no instruction in `W` writes that register.
/// Where the site has a body, VCC (and VCC_HI in wave64) is also defined by the
/// substituted loop's test unless [`vcc_keeper`] keeps it around the loop.
fn walk_defs(p: &Program, w: &[bool], body: Option<&Range>, vcc_kept: bool) -> HashSet<Reg> {
    let mut defined = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        for (i, inst) in block.insts.iter().enumerate() {
            if body.is_none_or(|r| !r.contains(b, i)) {
                defined.extend(inst.writes.iter().map(|w| w.0));
            }
        }
    }
    if body.is_some() && !vcc_kept {
        defined.insert(Reg::S(crate::ir::VCC));
        if p.wave64 {
            defined.insert(Reg::S(crate::ir::VCC + 1));
        }
    }
    defined
}

/// For a site with a body whose walk, body included, never writes VCC: the scalar register K
/// that keeps VCC from E to X' around the substituted loop, whose test writes VCC
/// ([`body_loop`]); `None` where the walk writes VCC itself, and the loop's write is one more
/// write of a register the walk defines. K is the lowest SGPR (for wave64 the lowest even
/// pair) that the walk outside the body writes and the body neither reads nor writes
/// (and that is not preserved by [`LiftedSite::scalar_keeps`]).
fn vcc_keeper(p: &Program, w: &[bool], range: &Range, site: &LiftedSite) -> Result<Option<u8>, String> {
    let n = 1 + u8::from(p.wave64);
    let vcc: Vec<Reg> = (0..n).map(|i| Reg::S(crate::ir::VCC + i)).collect();
    let walk = || {
        p.blocks
            .iter()
            .enumerate()
            .filter(|(b, _)| w[*b])
            .flat_map(|(b, block)| block.insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
    };
    if walk().any(|(_, _, inst)| vcc.iter().any(|&r| inst.write(r).is_some())) {
        return Ok(None);
    }
    if range_insts(p, range).any(|inst| vcc.iter().any(|&r| inst.read(r).is_some())) {
        return Err("VCC: the body reads VCC, which the substituted loop's test writes".into());
    }
    let written = |r: Reg| walk().any(|(b, i, inst)| !range.contains(b, i) && inst.write(r).is_some());
    let in_body = |r: Reg| range_insts(p, range).any(|inst| inst.read(r).is_some() || inst.write(r).is_some());
    (0..crate::ir::VCC)
        .step_by(usize::from(n))
        .find(|&k| {
            (k..k + n).all(|r| {
                let reg = Reg::S(r);
                written(reg) && !in_body(reg) && !site.kept_scalar(reg, p.wave64)
            })
        })
        .map(Some)
        .ok_or_else(|| "VCC: no scalar register the walk defines and the body leaves alone to keep VCC around the loop".into())
}

/// The highest VGPR any instruction names.
fn highest_vgpr(p: &Program) -> Option<u8> {
    p.blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .flat_map(|i| i.reads.iter().chain(&i.writes))
        .filter_map(|(r, _)| match r {
            Reg::V(v) => Some(*v),
            _ => None,
        })
        .max()
}

/// Whether `p` uses relative VGPR indexing (`v_movrels`/`v_movreld`/`v_movrelsd`),
/// which can address registers up to `p.vgprs`.
fn has_relative_vgpr(p: &Program) -> bool {
    p.blocks.iter().any(|b| {
        b.insts.iter().any(|i| {
            let n = i.name();
            n.starts_with("v_movrels") || n.starts_with("v_movreld") || n.starts_with("v_movrelsd")
        })
    })
}

/// Bitmap of every VGPR index `0..256` referenced anywhere in `p`.
fn collect_used_vgprs(p: &Program) -> [bool; 256] {
    let mut used = [false; 256];
    for b in &p.blocks {
        for i in &b.insts {
            for (r, _) in i.reads.iter().chain(&i.writes) {
                if let Reg::V(v) = *r {
                    used[usize::from(v)] = true;
                }
            }
        }
    }
    used
}

/// Allocates a contiguous run of `count` unused VGPRs in `used`, preferring
/// indices `>= pref_start` and optionally falling back to holes in `0..256`.
fn alloc_spare_run(used: &mut [bool; 256], count: usize, pref_start: usize, allow_holes: bool) -> Option<u8> {
    let find_from = |used: &[bool; 256], start: usize| -> Option<usize> {
        if count == 0 || start + count > 256 {
            return None;
        }
        let mut run = 0usize;
        for v in start..256 {
            if !used[v] {
                run += 1;
                if run == count {
                    return Some(v + 1 - count);
                }
            } else {
                run = 0;
            }
        }
        None
    };
    let base = find_from(used, pref_start).or_else(|| allow_holes.then(|| find_from(used, 0)).flatten())?;
    for v in base..base + count {
        used[v] = true;
    }
    Some(base as u8)
}

/// The one block at `offset` (copies of blocks share an offset: then none).
fn block_at(p: &Program, offset: usize) -> Option<usize> {
    let mut at = p.blocks.iter().enumerate().filter(|(_, b)| b.offset == offset).map(|(i, _)| i);
    let first = at.next()?;
    at.next().is_none().then_some(first)
}

/// The instruction at `offset`, with its block.
fn inst_at(p: &Program, offset: usize) -> Option<(usize, &Inst)> {
    p.blocks
        .iter()
        .enumerate()
        .find_map(|(b, block)| block.insts.iter().find(|i| i.machine.offset == offset).map(|i| (b, i)))
}

/// The registers of an operand (scalars and VGPRs only).
fn regs_of(op: &Operand) -> Vec<Reg> {
    match *op {
        Operand::Scalar { code, dwords } => (0..dwords).map(|k| Reg::S(code + k)).collect(),
        Operand::Vector { reg, dwords } => (0..dwords).map(|k| Reg::V(reg + k)).collect(),
        _ => Vec::new(),
    }
}

/// The VGPRs whose old value `inst` reads in the lanes it writes, as the lowering reads it:
/// an accumulator (`v_fmac_f32`, `v_mac_*`, `v_dot*c`), `v_writelane_b32` (the other lanes
/// keep theirs), and a write of part of a register (a 16-bit result, an SDWA destination
/// that keeps the other bits, a `_d16` load). [`crate::ir::operand_reads`] leaves them out.
fn old_reads(inst: &Inst) -> Vec<Reg> {
    let name = inst.name();
    let keeps = match &inst.fields {
        Fields::Valu(v) => {
            name.contains("mac_")
                || name.starts_with("v_dot") && name.contains("c_")
                || name == "v_writelane_b32"
                || match v.sdwa {
                    Some(s) => s.dst_sel < 6 && s.dst_unused == 2,
                    None => super::super::made::partial(name),
                }
        }
        _ => (name.contains("load") || name.contains("read")) && (name.ends_with("_d16") || name.ends_with("_d16_hi")),
    };
    if !keeps {
        return Vec::new();
    }
    inst.writes.iter().map(|w| w.0).filter(|r| matches!(r, Reg::V(_))).collect()
}

/// The registers `inst` reads as operands, with the old values of [`old_reads`].
fn reads_of(p: &Program, inst: &Inst) -> Vec<Reg> {
    let mut regs = crate::ir::operand_reads(p, inst);
    for r in old_reads(inst) {
        if !regs.contains(&r) {
            regs.push(r);
        }
    }
    regs
}

/// Checks 1 to 3, the ray and t min registers; the walk's blocks.
fn check_site(site: &LiftedSite, p: &Program) -> Result<Vec<bool>, String> {
    let e = block_at(p, site.entry).ok_or_else(|| "entry: no single block at E".to_string())?;
    let x = block_at(p, site.exit).ok_or_else(|| "exit: no single block at X".to_string())?;
    // W: reachable from E without passing X.
    let mut w = vec![false; p.blocks.len()];
    let mut work = vec![e];
    w[e] = true;
    let mut reaches_x = false;
    while let Some(b) = work.pop() {
        for s in p.blocks[b].exit.successors() {
            if s == x {
                reaches_x = true;
                continue;
            }
            if !w[s] {
                w[s] = true;
                work.push(s);
            }
        }
    }
    if !reaches_x {
        return Err("exit: X is not reached from E".into());
    }
    // 1. One entry, one exit. A block no path from the program's entry reaches has no edges
    // (an `s_nop` after a branch, falling into a loop head).
    let mut reached = vec![false; p.blocks.len()];
    for b in crate::ir::reverse_postorder(&p.blocks) {
        reached[b] = true;
    }
    if !reached[e] {
        return Err("entry: E is not reached from the program's entry".into());
    }
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if b != e && block.preds.iter().any(|&q| !w[q] && reached[q]) {
            return Err("one entry: an edge from outside enters the walk past E".into());
        }
        if block.exit.successors().iter().any(|&s| !w[s] && s != x) {
            return Err("one exit: an edge leaves the walk elsewhere than to X".into());
        }
    }
    let outside: Vec<usize> = p.blocks[e].preds.iter().copied().filter(|&q| !w[q] && reached[q]).collect();
    if outside.is_empty() {
        return Err("entry: E is not entered from outside the walk".into());
    }
    let walk = || p.blocks.iter().enumerate().filter(|(b, _)| w[*b]).flat_map(|(_, b)| b.insts.iter());
    // 2. The node tests: the listed ones, in the listed form.
    let tests: Vec<&Inst> = walk().filter(|i| i.name().starts_with("image_bvh")).collect();
    let (name, node_dwords) = match site.bottom {
        None => ("image_bvh64_intersect_ray", 2),
        Some(_) => ("image_bvh_intersect_ray", 1),
    };
    let listed: Vec<usize> = std::iter::once(site.test).chain(site.bottom).collect();
    if tests.len() != listed.len()
        || listed.iter().any(|&o| !tests.iter().any(|t| t.machine.offset == o && t.name() == name))
    {
        return Err(format!("node tests: not exactly the listed ones in the walk, as {name}"));
    }
    let test = tests.iter().find(|t| t.machine.offset == site.test).expect("found above");
    let Fields::Image { addr, .. } = &test.fields else {
        return Err("node tests: not an image instruction".into());
    };
    let regs: Vec<u8> = addr
        .iter()
        .flat_map(regs_of)
        .filter_map(|r| match r {
            Reg::V(v) => Some(v),
            _ => None,
        })
        .collect();
    if regs.len() != node_dwords + 10 || regs[node_dwords..node_dwords + 7] != site.ray {
        return Err("ray: the node test names other registers than the listed ones".into());
    }
    // `rayquery.rs` reads `site.ray[0..7]` at E's entry: fail closed if E overwrites any ray
    // component before the first `image_bvh*_intersect_ray` consumes it.
    for inst in &p.blocks[e].insts {
        if inst.machine.offset == site.test {
            break;
        }
        if let Some(&r) = site.ray.iter().find(|&&r| inst.write(Reg::V(r)).is_some()) {
            return Err(format!(
                "ray: E writes ray register V({r}) at {:#x} before the node test",
                inst.machine.offset
            ));
        }
    }
    // T min from a register: one the walk does not write, read by the listed test in W.
    match site.tmin {
        Tmin::Const(_) => {}
        Tmin::Reg { reg, test } => {
            if walk().any(|i| i.write(Reg::V(reg)).is_some()) {
                return Err("t min: the walk writes its register".into());
            }
            if !walk().any(|i| i.machine.offset == test && i.read(Reg::V(reg)).is_some()) {
                return Err("t min: the listed triangle test is not in the walk or does not read it".into());
            }
        }
        Tmin::SReg { reg, test } => {
            if walk().any(|i| i.write(Reg::S(reg)).is_some()) {
                return Err("t min: the walk writes its scalar register".into());
            }
            if !walk().any(|i| i.machine.offset == test && i.read(Reg::S(reg)).is_some()) {
                return Err("t min: the listed triangle test is not in the walk or does not read it".into());
            }
        }
    }
    // Dynamic instance mask from a register: must not be written inside the walk.
    if let InstanceMask::Reg { reg, .. } = site.mask
        && walk().any(|i| i.write(reg).is_some())
    {
        return Err("instance mask: the walk writes its register".into());
    }
    // 3. No store, atomic or export in the walk; LDS writes are its stack, and the exchange
    // that pops it (the top taken, the empty mark put) is the only LDS atomic allowed.
    for inst in walk() {
        let name = inst.name();
        let memory = matches!(
            inst.fields,
            Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
        );
        if matches!(inst.fields, Fields::Exp { .. })
            || memory && (name.contains("store") || name.contains("atomic"))
            || name == "s_sendmsg"
        {
            return Err("side effects: the walk stores, exports or sends".into());
        }
        if let Fields::Ds { gds, .. } = inst.fields {
            let plain = ["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute"]
                .iter()
                .any(|p| name.starts_with(p));
            if gds || !(plain || name == "ds_wrxchg_rtn_b32") {
                return Err(format!("side effects: the walk holds an LDS atomic ({name})"));
            }
        }
    }
    Ok(w)
}

/// Whether EXEC at X is EXEC at E, as the query leaves it: X's first instruction sets EXEC
/// from a register without reading it (check 4 then covers that register), or every edge
/// from the walk into X carries EXEC as it was at E. The latter by a must-analysis over W of
/// the registers that hold E's EXEC: a copy carries it, a save of EXEC carries its old value,
/// an AND or OR of two such registers is it again; any other write ends it.
fn exec_kept(p: &Program, w: &[bool], e: usize, x: usize) -> bool {
    let exec = Reg::S(EXEC);
    let exec_hi = Reg::S(EXEC + 1);
    if let Some(first) = p.blocks[x].insts.first() {
        let resets_exec = if p.wave64 {
            first.name() == "s_mov_b64"
                && first.write(exec).is_some()
                && first.write(exec_hi).is_some()
                && first.read(exec).is_none()
                && first.read(exec_hi).is_none()
        } else {
            first.name() == "s_mov_b32"
                && first.write(exec).is_some()
                && first.read(exec).is_none()
        };
        if resets_exec {
            return true;
        }
        // Pure `if`-merge restore: `s_or_b32/b64 exec, exec, sK` where `sK` was saved by
        // `s_and_saveexec_b32/b64` in E's single outside predecessor (never modified after,
        // and EXEC stays a subset of `sK` across W): both `exec_console | sK` and
        // `EXEC_at_E | sK` equal `sK`.
        if exec_or_restore_kept(p, w, e, first) {
            return true;
        }
    }
    let transfer = |held: &mut BTreeSet<Reg>, inst: &Inst| {
        let name = inst.name();
        let before = held.clone();
        let src: Vec<Vec<Reg>> = match &inst.fields {
            Fields::Sop { src, .. } => src.iter().map(regs_of).collect(),
            _ => Vec::new(),
        };
        let single = |k: usize| match src.get(k).map(Vec::as_slice) {
            Some(&[r]) => Some(r),
            _ => None,
        };
        let pair_src = |k: usize| match src.get(k).map(Vec::as_slice) {
            Some(&[lo, hi]) => Some((lo, hi)),
            _ => None,
        };
        let dst_regs = match &inst.fields {
            Fields::Sop { dst: Some(d), .. } => regs_of(d),
            _ => Vec::new(),
        };
        if p.wave64 {
            let carried = match name {
                "s_mov_b64" => pair_src(0).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi)),
                "s_and_b64" | "s_or_b64" => {
                    pair_src(0).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi))
                        && pair_src(1).is_some_and(|(lo, hi)| before.contains(&lo) && before.contains(&hi))
                }
                _ if name.contains("saveexec_b64") => before.contains(&exec) && before.contains(&exec_hi),
                _ => false,
            };
            for (r, _) in &inst.writes {
                held.remove(r);
            }
            if carried && dst_regs.len() == 2 {
                held.insert(dst_regs[0]);
                held.insert(dst_regs[1]);
            }
            return;
        }
        let dst = match dst_regs.as_slice() {
            &[r] => Some(r),
            _ => None,
        };
        let carried = match name {
            "s_mov_b32" => single(0).is_some_and(|s| before.contains(&s)),
            "s_and_b32" | "s_or_b32" => {
                single(0).is_some_and(|s| before.contains(&s)) && single(1).is_some_and(|s| before.contains(&s))
            }
            _ if name.contains("saveexec") => before.contains(&exec),
            _ => false,
        };
        for (r, _) in &inst.writes {
            held.remove(r);
        }
        if carried && let Some(d) = dst {
            held.insert(d);
        }
    };
    let order = crate::ir::reverse_postorder(&p.blocks);
    // `None`: not reached yet (every register).
    let mut out: Vec<Option<BTreeSet<Reg>>> = vec![None; p.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b]) {
            let mut held: Option<BTreeSet<Reg>> = (b == e).then(|| {
                if p.wave64 {
                    BTreeSet::from([exec, exec_hi])
                } else {
                    BTreeSet::from([exec])
                }
            });
            for &q in p.blocks[b].preds.iter().filter(|&&q| w[q]) {
                if let Some(o) = &out[q] {
                    held = Some(match held {
                        None => o.clone(),
                        Some(h) => h.intersection(o).copied().collect(),
                    });
                }
            }
            let Some(mut held) = held else { continue };
            for inst in &p.blocks[b].insts {
                transfer(&mut held, inst);
            }
            if out[b].as_ref() != Some(&held) {
                out[b] = Some(held);
                changed = true;
            }
        }
    }
    p.blocks[x].preds.iter().filter(|&&q| w[q]).all(|&q| {
        out[q].as_ref().is_some_and(|o| {
            o.contains(&exec) && (!p.wave64 || o.contains(&exec_hi))
        })
    })
}

/// Checks whether `first` (X's first instruction) is `s_or_b32/b64 exec, exec, sK` where
/// `sK` was saved by `s_and_saveexec_b32/b64` in E's single outside predecessor without
/// subsequently modifying `sK` or widening `exec`, and `W` never writes `sK` or widens
/// `exec` outside `sK`.
fn exec_or_restore_kept(p: &Program, w: &[bool], e: usize, first: &Inst) -> bool {
    let exec = Reg::S(EXEC);
    let exec_hi = Reg::S(EXEC + 1);
    let want_name = if p.wave64 { "s_or_b64" } else { "s_or_b32" };
    if first.name() != want_name || first.write(exec).is_none() || (p.wave64 && first.write(exec_hi).is_none()) {
        return false;
    }
    let Fields::Sop { src, .. } = &first.fields else { return false };
    if src.len() != 2 {
        return false;
    }
    let s0 = regs_of(&src[0]);
    let s1 = regs_of(&src[1]);
    let exec_regs = if p.wave64 { vec![exec, exec_hi] } else { vec![exec] };
    let saved_regs = if s0 == exec_regs {
        s1
    } else if s1 == exec_regs {
        s0
    } else {
        return false;
    };
    if saved_regs.len() != exec_regs.len()
        || saved_regs.iter().any(|r| !matches!(r, Reg::S(s) if *s < crate::ir::VCC))
    {
        return false;
    }

    // E must have a single reachable outside predecessor P that ran `s_and_saveexec`.
    let mut reached = vec![false; p.blocks.len()];
    for b in crate::ir::reverse_postorder(&p.blocks) {
        reached[b] = true;
    }
    let outside: Vec<usize> = p.blocks[e]
        .preds
        .iter()
        .copied()
        .filter(|&q| !w[q] && reached[q])
        .collect();
    if outside.len() != 1 {
        return false;
    }
    let pred = outside[0];
    let save_name = if p.wave64 { "s_and_saveexec_b64" } else { "s_and_saveexec_b32" };
    let mut saw_save = false;
    for inst in &p.blocks[pred].insts {
        if inst.name() == save_name
            && saved_regs.iter().all(|&r| inst.write(r).is_some())
            && exec_regs.iter().all(|&r| inst.write(r).is_some())
        {
            saw_save = true;
            continue;
        }
        if !saw_save {
            continue;
        }
        if saved_regs.iter().any(|&r| inst.write(r).is_some()) {
            return false;
        }
        if exec_regs.iter().any(|&r| inst.write(r).is_some()) {
            let narrows = inst.name().starts_with("s_and") || inst.name().starts_with("v_cmpx");
            if !narrows {
                return false;
            }
        }
    }
    if !saw_save {
        return false;
    }
    // Inside W, `saved_regs` must never be written and `exec` must stay a subset of `saved_regs`.
    let mut sub_exec: Vec<Option<BTreeSet<Reg>>> = vec![None; p.blocks.len()];
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b]) {
            let mut sub: Option<BTreeSet<Reg>> = (b == e).then(|| {
                let mut init: BTreeSet<Reg> = exec_regs.iter().copied().collect();
                init.extend(saved_regs.iter().copied());
                init
            });
            for &q in p.blocks[b].preds.iter().filter(|&&q| w[q]) {
                if let Some(o) = &sub_exec[q] {
                    sub = Some(match sub {
                        None => o.clone(),
                        Some(h) => h.intersection(o).copied().collect(),
                    });
                }
            }
            let Some(mut sub) = sub else { continue };
            for inst in &p.blocks[b].insts {
                if saved_regs.iter().any(|&r| inst.write(r).is_some()) {
                    return false;
                }
                let before = sub.clone();
                let name = inst.name();
                let src_regs: Vec<Vec<Reg>> = match &inst.fields {
                    Fields::Sop { src, .. } => src.iter().map(regs_of).collect(),
                    _ => Vec::new(),
                };
                let dst_regs = match &inst.fields {
                    Fields::Sop { dst: Some(d), .. } => regs_of(d),
                    _ => Vec::new(),
                };
                let all_sub = |regs: &[Reg]| !regs.is_empty() && regs.iter().all(|r| before.contains(r));
                let keeps_sub = if p.wave64 {
                    match name {
                        "s_mov_b64" => src_regs.first().is_some_and(|s| all_sub(s)),
                        "s_and_b64" | "s_andn2_b64" => {
                            src_regs.first().is_some_and(|s| all_sub(s))
                                || (name == "s_and_b64" && src_regs.get(1).is_some_and(|s| all_sub(s)))
                        }
                        "s_or_b64" => {
                            src_regs.first().is_some_and(|s| all_sub(s))
                                && src_regs.get(1).is_some_and(|s| all_sub(s))
                        }
                        _ if name.starts_with("s_and_saveexec_b64") || name.starts_with("s_andn2_saveexec_b64") => {
                            all_sub(&exec_regs)
                        }
                        _ => false,
                    }
                } else {
                    match name {
                        "s_mov_b32" => src_regs.first().is_some_and(|s| all_sub(s)),
                        "s_and_b32" | "s_andn2_b32" => {
                            src_regs.first().is_some_and(|s| all_sub(s))
                                || (name == "s_and_b32" && src_regs.get(1).is_some_and(|s| all_sub(s)))
                        }
                        "s_or_b32" => {
                            src_regs.first().is_some_and(|s| all_sub(s))
                                && src_regs.get(1).is_some_and(|s| all_sub(s))
                        }
                        _ if name.starts_with("s_and_saveexec_b32") || name.starts_with("s_andn2_saveexec_b32") => {
                            all_sub(&exec_regs)
                        }
                        _ => false,
                    }
                };
                let vcmpx = name.starts_with("v_cmpx") && all_sub(&exec_regs);
                for (r, _) in &inst.writes {
                    sub.remove(r);
                }
                if vcmpx {
                    sub.extend(exec_regs.iter().copied());
                } else if keeps_sub {
                    sub.extend(dst_regs);
                    if name.contains("saveexec") {
                        sub.extend(exec_regs.iter().copied());
                    }
                }
            }
            if sub_exec[b].as_ref() != Some(&sub) {
                sub_exec[b] = Some(sub);
                changed = true;
            }
        }
    }
    p.blocks.iter().enumerate().filter(|(b, _)| w[*b]).all(|(b, block)| {
        !block.exit.successors().iter().any(|&s| !w[s])
            || sub_exec[b].as_ref().is_some_and(|o| exec_regs.iter().all(|r| o.contains(r)))
    })
}

/// Whether `inst` is a pure scalar instruction eligible to be preserved in `E` via
/// [`ScalarKeep::Inst`] (no VGPR reads, no EXEC/VCC/M0 reads or writes, no branches or
/// memory stores/atomics; `Smem` loads are allowed only when `in_entry` is true).
fn is_pure_scalar_keep(inst: &Inst, in_entry: bool) -> bool {
    let name = inst.name();
    let allowed_kind = match &inst.fields {
        Fields::Sop { .. } => {
            !name.contains("saveexec")
                && !name.starts_with("s_setpc")
                && !name.starts_with("s_swappc")
                && !name.starts_with("s_call")
                && !name.starts_with("s_getpc")
        }
        Fields::Smem { .. } => in_entry && !name.contains("store") && !name.contains("atomic"),
        _ => false,
    };
    if !allowed_kind {
        return false;
    }
    let bad_reg = |r: Reg| match r {
        Reg::V(_) | Reg::ModeIeee => true,
        Reg::S(s) => s >= crate::ir::VCC && s < crate::ir::PARKED,
        Reg::Scc => false,
    };
    if inst.writes.is_empty() || inst.writes.iter().any(|(r, _)| bad_reg(*r)) {
        return false;
    }
    if inst.reads.iter().any(|(r, _)| bad_reg(*r)) {
        return false;
    }
    inst.writes.iter().any(|(r, _)| matches!(r, Reg::S(s) if *s < crate::ir::VCC || *s >= crate::ir::PARKED))
}

/// Constant value written by a plain scalar constant move (`s_mov_b32 sK, C` or `s_movk_i32`).
fn scalar_const_move(inst: &Inst) -> Option<(u8, u32)> {
    let name = inst.name();
    let Fields::Sop { dst: Some(dst), src, imm } = &inst.fields else { return None };
    let dst_regs = regs_of(dst);
    let &[Reg::S(reg)] = dst_regs.as_slice() else { return None };
    if reg >= crate::ir::VCC && reg < crate::ir::PARKED {
        return None;
    }
    let c = match name {
        "s_mov_b32" => {
            let [op] = src.as_slice() else { return None };
            constant(op)?
        }
        "s_movk_i32" => i32::from((*imm)? as i16) as u32,
        _ => return None,
    };
    Some((reg, c))
}

/// Blocks inside `w` that execute on EVERY path from `e` to `x` within `w`.
fn must_execute_in_walk(p: &Program, w: &[bool], e: usize, x: usize) -> Vec<bool> {
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    // Standard forward dominators restricted to `w` rooted at `e`, then intersect over
    // all exit predecessors `preds(x) ∩ w`.
    let mut dom: Vec<Option<Vec<bool>>> = vec![None; n];
    let mut init = vec![false; n];
    init[e] = true;
    dom[e] = Some(init);
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b] && b != e) {
            let mut cur: Option<Vec<bool>> = None;
            for &q in p.blocks[b].preds.iter().filter(|&&q| w[q]) {
                if let Some(dq) = &dom[q] {
                    cur = Some(match cur {
                        None => dq.clone(),
                        Some(mut acc) => {
                            for (a, &d) in acc.iter_mut().zip(dq) {
                                *a &= d;
                            }
                            acc
                        }
                    });
                }
            }
            if let Some(mut cur) = cur {
                cur[b] = true;
                if dom[b].as_ref() != Some(&cur) {
                    dom[b] = Some(cur);
                    changed = true;
                }
            }
        }
    }
    let mut must: Option<Vec<bool>> = None;
    for &q in p.blocks[x].preds.iter().filter(|&&q| w[q]) {
        if let Some(dq) = &dom[q] {
            must = Some(match must {
                None => dq.clone(),
                Some(mut acc) => {
                    for (a, &d) in acc.iter_mut().zip(dq) {
                        *a &= d;
                    }
                    acc
                }
            });
        }
    }
    must.unwrap_or_else(|| vec![false; n])
}

/// General SGPRs (`< VCC`, aligned in wave64) that provably hold `EXEC` at `E` on every edge
/// from `w` into `x` (either via pure `s_mov_b32/b64` copies of `EXEC` without `saveexec`,
/// or via an `SIAnnotateControlFlow` loop-break accumulator exiting on `exec == 0`).
fn exec_equal_regs_at_x(p: &Program, w: &[bool], e: usize, x: usize) -> Vec<u8> {
    let exec = Reg::S(EXEC);
    let exec_hi = Reg::S(EXEC + 1);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut result = BTreeSet::new();

    // 1. Direct copies of E's EXEC (`s_mov_b32/b64`, `s_and`/`s_or` of two held regs; no saveexec).
    let mut out: Vec<Option<BTreeSet<Reg>>> = vec![None; p.blocks.len()];
    let mut changed = true;
    while changed {
        changed = false;
        for &b in order.iter().filter(|&&b| w[b]) {
            let mut held: Option<BTreeSet<Reg>> = (b == e).then(|| {
                if p.wave64 {
                    BTreeSet::from([exec, exec_hi])
                } else {
                    BTreeSet::from([exec])
                }
            });
            for &q in p.blocks[b].preds.iter().filter(|&&q| w[q]) {
                if let Some(o) = &out[q] {
                    held = Some(match held {
                        None => o.clone(),
                        Some(h) => h.intersection(o).copied().collect(),
                    });
                }
            }
            let Some(mut held) = held else { continue };
            for inst in &p.blocks[b].insts {
                let name = inst.name();
                let before = held.clone();
                let src: Vec<Vec<Reg>> = match &inst.fields {
                    Fields::Sop { src, .. } => src.iter().map(regs_of).collect(),
                    _ => Vec::new(),
                };
                let dst_regs = match &inst.fields {
                    Fields::Sop { dst: Some(d), .. } => regs_of(d),
                    _ => Vec::new(),
                };
                let carried = if p.wave64 {
                    match name {
                        "s_mov_b64" => src.first().is_some_and(|s| s.len() == 2 && s.iter().all(|r| before.contains(r))),
                        "s_and_b64" | "s_or_b64" => {
                            src.first().is_some_and(|s| s.len() == 2 && s.iter().all(|r| before.contains(r)))
                                && src.get(1).is_some_and(|s| s.len() == 2 && s.iter().all(|r| before.contains(r)))
                        }
                        _ => false,
                    }
                } else {
                    match name {
                        "s_mov_b32" => src.first().is_some_and(|s| s.len() == 1 && before.contains(&s[0])),
                        "s_and_b32" | "s_or_b32" => {
                            src.first().is_some_and(|s| s.len() == 1 && before.contains(&s[0]))
                                && src.get(1).is_some_and(|s| s.len() == 1 && before.contains(&s[0]))
                        }
                        _ => false,
                    }
                };
                for (r, _) in &inst.writes {
                    held.remove(r);
                }
                if carried {
                    held.extend(dst_regs);
                }
            }
            if out[b].as_ref() != Some(&held) {
                out[b] = Some(held);
                changed = true;
            }
        }
    }
    let exit_preds: Vec<usize> = p.blocks[x].preds.iter().copied().filter(|&q| w[q]).collect();
    if !exit_preds.is_empty() {
        let step = 1 + usize::from(p.wave64);
        for reg in (0..crate::ir::VCC).step_by(step) {
            let ok = exit_preds.iter().all(|&q| {
                out[q].as_ref().is_some_and(|o| {
                    o.contains(&Reg::S(reg)) && (!p.wave64 || o.contains(&Reg::S(reg + 1)))
                })
            });
            if ok {
                result.insert(reg);
            }
        }
    }

    // 2. Loop-break accumulator: X's first instruction restores EXEC from `sK` (via `s_mov`
    //    or `s_or exec, exec, sK`), every exit edge from `w` to `x` is an `exec == 0` edge,
    //    and every write to `sK` in `w` is either zero-init in `e` or `s_or sK, sK, m` paired
    //    with `s_andn2 exec, exec, ...` in the same block.
    let all_exits_execz = !exit_preds.is_empty()
        && exit_preds.iter().all(|&q| match (p.blocks[q].insts.last(), p.blocks[q].exit) {
            (Some(br), Exit::Branch { taken, not_taken }) => {
                (br.name() == "s_cbranch_execz" && taken == x)
                    || (br.name() == "s_cbranch_execnz" && not_taken == x)
            }
            _ => false,
        });
    if all_exits_execz && let Some(first_x) = p.blocks[x].insts.first() {
        let or_name = if p.wave64 { "s_or_b64" } else { "s_or_b32" };
        let mov_name = if p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
        let andn2_name = if p.wave64 { "s_andn2_b64" } else { "s_andn2_b32" };
        let exec_regs = if p.wave64 { vec![exec, exec_hi] } else { vec![exec] };
        let candidate_k = if (first_x.name() == mov_name || first_x.name() == or_name)
            && exec_regs.iter().all(|&r| first_x.write(r).is_some())
            && let Fields::Sop { src, .. } = &first_x.fields
        {
            src.iter()
                .map(regs_of)
                .find(|rs| rs.len() == exec_regs.len() && *rs != exec_regs)
                .and_then(|rs| match rs[0] {
                    Reg::S(k) if k < crate::ir::VCC && (!p.wave64 || (k % 2 == 0 && rs[1] == Reg::S(k + 1))) => Some(k),
                    _ => None,
                })
        } else {
            None
        };
        if let Some(k) = candidate_k {
            let k_regs = if p.wave64 { vec![Reg::S(k), Reg::S(k + 1)] } else { vec![Reg::S(k)] };
            let mut saw_or = false;
            let mut valid = true;
            for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
                for (i, inst) in block.insts.iter().enumerate() {
                    if !k_regs.iter().any(|&r| inst.write(r).is_some()) {
                        continue;
                    }
                    // Allow zero-init in E.
                    if b == e
                        && inst.name() == mov_name
                        && let Fields::Sop { src, .. } = &inst.fields
                        && src.first().and_then(constant) == Some(0)
                    {
                        continue;
                    }
                    // Allow `s_or sK, sK, m` paired with `s_andn2 exec, exec, m/sK` in the same block.
                    if inst.name() == or_name
                        && let Fields::Sop { src, .. } = &inst.fields
                        && src.len() == 2
                        && (regs_of(&src[0]) == k_regs || regs_of(&src[1]) == k_regs)
                    {
                        let paired = block.insts[i + 1..].iter().any(|later| {
                            later.name() == andn2_name
                                && exec_regs.iter().all(|&r| later.write(r).is_some())
                        });
                        if paired {
                            saw_or = true;
                            continue;
                        }
                    }
                    valid = false;
                    break;
                }
                if !valid {
                    break;
                }
            }
            if valid && saw_or {
                result.insert(k);
            }
        }
    }

    result.into_iter().collect()
}

/// Formally verifies every [`ScalarKeep`] entry on `site`.
fn check_scalar_keeps(site: &LiftedSite, p: &Program, w: &[bool], body: Option<&Range>) -> Result<(), String> {
    if site.scalar_keeps.is_empty() {
        return Ok(());
    }
    let e = block_at(p, site.entry).ok_or_else(|| "scalar keep: no single block at E".to_string())?;
    let x = block_at(p, site.exit).ok_or_else(|| "scalar keep: no single block at X".to_string())?;
    let must_exec = must_execute_in_walk(p, w, e, x);
    let body_reads: HashSet<Reg> = body
        .map(|r| {
            range_insts(p, r)
                .flat_map(|inst| reads_of(p, inst))
                .collect()
        })
        .unwrap_or_default();
    let must_exec_c = body.map(|r| must_execute_in_walk(p, w, e, r.c.0));
    let exec_eq = exec_equal_regs_at_x(p, w, e, x);
    let mut provided: HashSet<Reg> = HashSet::new();
    let mut prev_inst_at: Option<(usize, usize, bool)> = None; // (block, idx, wrote_scc)

    for keep in &site.scalar_keeps {
        match keep {
            ScalarKeep::Exec { reg } => {
                if *reg >= crate::ir::VCC || (p.wave64 && reg % 2 != 0) || !exec_eq.contains(reg) {
                    return Err(format!("scalar keep: S({reg}) is not proven equal to EXEC at E"));
                }
                provided.insert(Reg::S(*reg));
                if p.wave64 {
                    provided.insert(Reg::S(reg + 1));
                }
                prev_inst_at = None;
            }
            ScalarKeep::Inst { offset, regs } => {
                let Some((b, i)) = unique_inst(p, *offset) else {
                    return Err(format!("scalar keep: no single instruction at {offset:#x}"));
                };
                if !w[b] || body.is_some_and(|r| r.contains(b, i)) {
                    return Err(format!("scalar keep: instruction at {offset:#x} is outside the walk"));
                }
                let inst = &p.blocks[b].insts[i];
                if !is_pure_scalar_keep(inst, b == e) {
                    return Err(format!("scalar keep: {} at {offset:#x} is not a pure scalar op", inst.name()));
                }
                let written_s: Vec<u8> = inst
                    .writes
                    .iter()
                    .filter_map(|(r, _)| match *r {
                        Reg::S(s) => Some(s),
                        _ => None,
                    })
                    .collect();
                if written_s != *regs || regs.is_empty() {
                    return Err(format!("scalar keep: register list mismatch at {offset:#x}"));
                }
                // Check constant-move dominance or unique dominating definition.
                let is_const_dom = if let Some((creg, cval)) = scalar_const_move(inst) {
                    let mut const_blocks = vec![false; p.blocks.len()];
                    let mut all_same = true;
                    for (wb, blk) in p.blocks.iter().enumerate().filter(|(wb, _)| w[*wb]) {
                        for (wi, winst) in blk.insts.iter().enumerate() {
                            if body.is_some_and(|r| r.contains(wb, wi)) {
                                continue;
                            }
                            if winst.write(Reg::S(creg)).is_some() {
                                if scalar_const_move(winst) == Some((creg, cval)) {
                                    const_blocks[wb] = true;
                                } else {
                                    all_same = false;
                                }
                            }
                        }
                    }
                    all_same && const_blocks.iter().enumerate().any(|(cb, &has)| has && must_exec[cb])
                } else {
                    false
                };
                if !is_const_dom {
                    if !must_exec[b] {
                        return Err(format!("scalar keep: instruction at {offset:#x} does not execute on every path to X"));
                    }
                    // If a candidate body reads any of `regs`, hoisting this instruction to E is
                    // only sound when it also executes on every path to C (before C), never when
                    // it runs only after the body loop (J..X) and overwrites a pre-walk SGPR.
                    if let (Some(r), Some(mc)) = (body, must_exec_c.as_ref())
                        && regs.iter().any(|&s| body_reads.contains(&Reg::S(s)))
                        && (!mc[b] || (b == r.c.0 && i >= r.c.1))
                    {
                        return Err(format!(
                            "scalar keep: instruction at {offset:#x} overwrites body-read SGPR after C"
                        ));
                    }
                    // No other write to any `s ∈ regs` inside the walk (outside body).
                    for (wb, blk) in p.blocks.iter().enumerate().filter(|(wb, _)| w[*wb]) {
                        for (wi, winst) in blk.insts.iter().enumerate() {
                            if (wb, wi) == (b, i) || body.is_some_and(|r| r.contains(wb, wi)) {
                                continue;
                            }
                            if regs.iter().any(|&s| winst.write(Reg::S(s)).is_some()) {
                                return Err(format!(
                                    "scalar keep: S({:?}) written at {offset:#x} is overwritten at {:#x}",
                                    regs, winst.machine.offset
                                ));
                            }
                        }
                    }
                    // Every read must be either unmodified by W or already provided by an earlier ScalarKeep.
                    let wdefs = walk_defs(p, w, body, true);
                    for r in reads_of(p, inst) {
                        if r == Reg::Scc {
                            let scc_ok = prev_inst_at.is_some_and(|(pb, pi, wrote_scc)| {
                                pb == b
                                    && pi < i
                                    && wrote_scc
                                    && !p.blocks[b].insts[pi + 1..i].iter().any(|m| m.write(Reg::Scc).is_some())
                            });
                            if !scc_ok {
                                return Err(format!("scalar keep: instruction at {offset:#x} reads unpreserved SCC"));
                            }
                        } else if wdefs.contains(&r) && !provided.contains(&r) {
                            return Err(format!("scalar keep: instruction at {offset:#x} reads walk-defined {r:?}"));
                        }
                    }
                }
                for &s in regs {
                    provided.insert(Reg::S(s));
                }
                prev_inst_at = Some((b, i, inst.write(Reg::Scc).is_some()));
            }
        }
    }
    Ok(())
}

/// Whether `inst` reads `r` only as the committed-status test reads a node pointer: a
/// compare of it with 0 (equality, or unsigned `> 0` / `<= 0`), clamping to 0/1 with
/// `v_min_u32 1, r`, or its bit 2 (`r & 4` or `v_bfe_u32 r, 2, 1`), which is 0 for a
/// committed triangle pointer and for the query's 0/1 alike. Each gives the same result
/// for the walk's pointer and the query's 0/1 value.
fn status_test(inst: &Inst, r: Reg) -> bool {
    if scalar_status_test(inst, r) {
        return true;
    }
    let Reg::V(reg) = r else { return false };
    let Fields::Valu(v) = &inst.fields else { return false };
    if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
        return false;
    }
    let this = Operand::Vector { reg, dwords: 1 };
    match (inst.name(), v.src.as_slice()) {
        (
            "v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmpx_eq_u32" | "v_cmpx_ne_u32"
            | "v_cmp_eq_i32" | "v_cmp_ne_i32" | "v_cmpx_eq_i32" | "v_cmpx_ne_i32",
            [a, b],
        ) => (*a == this && constant(b) == Some(0)) || (*b == this && constant(a) == Some(0)),
        ("v_cmp_gt_u32" | "v_cmpx_gt_u32" | "v_cmp_le_u32" | "v_cmpx_le_u32", [a, b]) => {
            *a == this && constant(b) == Some(0)
        }
        ("v_cmp_lt_u32" | "v_cmpx_lt_u32" | "v_cmp_ge_u32" | "v_cmpx_ge_u32", [a, b]) => {
            constant(a) == Some(0) && *b == this
        }
        ("v_min_u32", [a, b]) => {
            (*a == this && constant(b) == Some(1)) || (*b == this && constant(a) == Some(1))
        }
        ("v_and_b32", [a, b]) => {
            (*a == this && constant(b) == Some(4)) || (*b == this && constant(a) == Some(4))
        }
        ("v_bfe_u32", [a, off, width]) => {
            *a == this && constant(off) == Some(2) && constant(width) == Some(1)
        }
        _ => false,
    }
}

/// Whether `inst` tests a scalarized candidate pointer `r` only for zero vs non-zero.
fn scalar_status_test(inst: &Inst, r: Reg) -> bool {
    let Reg::S(reg) = r else { return false };
    let this = Operand::Scalar { code: reg, dwords: 1 };
    match &inst.fields {
        Fields::Sop { src, .. } => match (inst.name(), src.as_slice()) {
            ("s_cmp_eq_u32" | "s_cmp_lg_u32" | "s_cmp_eq_i32" | "s_cmp_lg_i32", [a, b]) => {
                (*a == this && constant(b) == Some(0)) || (*b == this && constant(a) == Some(0))
            }
            _ => false,
        },
        Fields::Valu(v)
            if v.abs == 0
                && v.neg == 0
                && v.opsel == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
                && v.dpp.is_none() =>
        {
            match (inst.name(), v.src.as_slice()) {
                ("v_cmp_eq_u32" | "v_cmp_ne_u32" | "v_cmp_eq_i32" | "v_cmp_ne_i32", [a, b]) => {
                    (*a == this && constant(b) == Some(0)) || (*b == this && constant(a) == Some(0))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

/// Why a check gave up: a condition outgrew the table of [`Bools`], after which every
/// condition built is wrong.
const TOO_LARGE: &str = "lane conditions too large";

/// The block of a read by an instruction that reads other lanes' registers ([`lane_live_in`]
/// follows one lane, and such a read sees another lane's value wherever that lane
/// is): no write on the reading lane's way ends it, and it always counts.
const ANYWHERE: usize = usize::MAX;
/// Sentinel block key for `v_readlane_b32` fed by `s_ff1_i32_b32/b64(mask)` where
/// `mask => EXEC` (so every non-zero mask reads an active lane, and only an empty mask
/// returns `-1`, reading the top lane `wave_size - 1`).
const TOP_LANE: usize = usize::MAX - 1;

/// The reads that may see a register's value: per block holding such reads, the lanes in
/// which one of them still sees it ([`ANYWHERE`] for reads of other lanes' registers).
type Reads = BTreeMap<usize, Bool>;

/// Live registers with the reads that may see them.
type Live = BTreeMap<Reg, Reads>;

/// The program's lane conditions as the lowering emits it, on a copy of
/// the structuriser's booleans in which the checks build their own.
///
/// A condition names lanes by the structuriser's atoms, each a lane's bit of a mask that is a
/// function of one SSA value. Outside loops an atom has one value per lane, so conditions
/// about one lane at different places can be met together. A value defined in a loop has one
/// value per pass: a condition carried from one pass to another (over a back edge), or
/// between a pass and code outside the loop that does not see that pass (backwards to the
/// code before the loop, forwards to the code after it), forgets its atoms born in the loop.
/// It then holds for any value of them, so it takes in every lane it took in before: that
/// errs toward "live" and "derived", never away from them.
#[derive(Clone)]
struct Lanes<'a> {
    p: &'a Program,
    b: Bools,
    /// Reverse-postorder index of each block (`usize::MAX`: not reached).
    index: Vec<usize>,
    /// Per block, in predecessor order (the order of its phis' arguments): the predecessor,
    /// and whether over its taken edge (the first successor).
    incoming: Vec<Vec<(usize, bool)>>,
    /// Per loop header: its loop's blocks, by reverse-postorder index.
    loops: HashMap<usize, Vec<bool>>,
    /// Natural loop headers whose back-edge brings a different `EXEC` mask than the header's
    /// (true shrinking/while-active loops, as opposed to loops that save/restore `EXEC`).
    exec_shrinking: HashSet<usize>,
    /// Per block: the headers of the loops holding it.
    within: Vec<Vec<usize>>,
    /// Per block: its mask joins, each its variable and what each predecessor brings.
    joins: Vec<Vec<(Bool, Vec<Bool>)>>,
    guards: Vec<Vec<Option<Bool>>>,
    reach: Vec<Bool>,
    /// Per block outside all walks: exact substituted-CFG reach predicate (replacing each walk
    /// `E -> X` with a direct edge carrying `sub_reach[E]`, with no walk atoms and no loop-shrinking
    /// `EXEC` phi in enclosing loops), for exact `X` entry predicates (`xe_exact`).
    must_reach: Vec<Option<Bool>>,
    /// Per block outside all walks (and outside EXEC-shrinking loops): sound lower-bound reach
    /// predicate with zero walk or enclosing-loop atoms (`<= orig_reach[b]`), used to subtract
    /// lanes guaranteed to overwrite a VGPR when the wave visits `b` during `ANYWHERE` killing.
    kill_reach: Vec<Option<Bool>>,
    /// Per block: true when its closing branch is a purely uniform (scalar) two-way branch
    /// (`wave_any[q].is_none()` and `when[q]` depends only on `Atom::Uniform`), so all lanes
    /// take the same edge.
    uniform_branch: Vec<bool>,
    /// Per block/instruction: true when an earlier instruction in the same block set
    /// `EXEC = -1` (all lanes active) with no later `EXEC` modification before this instruction.
    full_wave_write: Vec<Vec<bool>>,
    /// Per block closed by a branch on a lane condition: when a lane takes it.
    when: Vec<Option<Bool>>,
    /// The block defining each value.
    defs: HashMap<Value, usize>,
    /// The first-lane reads of the proven per-lane resource loops: each lane's own value
    /// (`lower.rs`).
    own: HashSet<Value>,
    /// Per block: the site whose walk holds it.
    walk_of: Vec<Option<usize>>,
    /// Per site: its walk's blocks, by reverse-postorder index.
    walk_sets: Vec<Vec<bool>>,
    /// Per site: its walk's unique entry block `E_k` (if any).
    walk_entries: Vec<Option<usize>>,
    /// Per site: exact set of VGPRs written inside the walk under widened EXEC (`full_wave_write`)
    /// or via `v_writelane_b32` (which can mutate inactive lanes).
    walk_widens_exec_regs: Vec<HashSet<Reg>>,
    /// Per site: subset of `walk_widens_exec_regs` that may mutate the wave's top lane
    /// (`wave_size - 1`): `full_wave_write` or `v_writelane_b32` with a dynamic lane or
    /// constant lane `== wave_size - 1`.
    walk_widens_top_lane_regs: Vec<HashSet<Reg>>,
    /// Per site: wave-shared walk-internal scratch/spill VGPRs (non-widening walk with >= 2
    /// constant `< top_lane` `v_writelane_b32` writes, no dynamic/top-lane `v_writelane_b32`,
    /// no `full_wave_write`, and >= 1 `v_readlane_b32` read inside the same walk). Exempt from
    /// per-lane inactive-lane widening while still forcing `xe_any = Bool::TRUE` for post-X
    /// `ANYWHERE` cross-lane reads.
    walk_spill_vgprs: Vec<HashSet<Reg>>,
    /// Per site: existential upper-bound outside-walk `EXEC` predicate entering `E_k`
    /// (walk-atom-free), used to scope walk-produced node-pointer taint in `memory_check`.
    walk_entry_exec: Vec<Bool>,
    /// Per site: universal lower-bound outside-walk `EXEC` predicate entering `E_k`
    /// (`∀w. exec_at_E`, defaults to `Bool::FALSE`), used to soundly drop overwritten pre-walk
    /// state in `Kept::through`.
    walk_entry_exec_lb: Vec<Bool>,
    /// Per site: true when `orig_reach[E_k] => exec_at_E_k` holds (every lane reaching `E_k`
    /// enters the query with `EXEC == 1`, so overwritten query outputs leave no pre-walk state).
    walk_entry_covers_reach: Vec<bool>,
    /// Lowered `st.masks` entries for `EXEC` values (for computing `walk_entry_exec`).
    exec_masks: HashMap<Value, Bool>,
    /// `v_readlane_b32` sites whose lane index is `s_ff1_i32_b32/b64(mask)` with `mask => EXEC`:
    /// `true` when `EXEC => mask` too (strictly active lane); `false` when `mask == 0` can fall
    /// back to `TOP_LANE` (`wave_size - 1`).
    active_readlanes: HashMap<(usize, usize), bool>,
    /// Header VGPR phis of counted natural loops whose entry-edge value is unconditionally
    /// overwritten on iteration 0 before any other read, latch, or exit.
    dead_loop_entry_phis: HashSet<Value>,
    /// Immediate dominator per block (`None` for entry / unreachable).
    idom: Vec<Option<usize>>,
    /// Wave64 defining site `(block, inst_or_usize_max_for_phi, is_64bit)` per scalar `Value`.
    scalar_def_site: HashMap<Value, (usize, usize, bool)>,
    /// Cached syntactic SSA `EXEC <= ev_w` closures per `(write_block, ev_w)` for sound
    /// cross-block per-lane kills of `walk_widens_exec_regs` registers.
    exec_sub_cache: HashMap<(usize, Value), HashSet<Value>>,
}

impl<'a> Lanes<'a> {
    /// The conditions of `st`, the structurised `p`, with the compares of the per-lane
    /// resource loops that resource tracking proved (`res`) true in every lane: so
    /// `lower.rs` `valu` emits them, and each lane that enters such a loop runs its body once
    /// and leaves (its retry mask is empty).
    fn new(p: &'a Program, st: &Structured, res: Option<&crate::resource::Resources>) -> Result<Self, String> {
        let mut b = st.bools.clone();
        let mut proven_ids: Vec<u32> = Vec::new();
        let mut own = HashSet::new();
        if let Some(res) = res {
            own.extend(res.waterfall.reads.iter().copied());
            for &(blk, i) in &res.waterfall.compares {
                let inst = &p.blocks[blk].insts[i];
                // (the lane atom of a compare names the low dword of the mask it writes)
                let mask = if inst.name().starts_with("v_cmpx") {
                    inst.write(Reg::S(EXEC))
                } else {
                    inst.writes.iter().find(|w| matches!(w.0, Reg::S(_))).map(|w| w.1)
                };
                if let Some(vid) = mask.and_then(|v| b.var_id(Atom::Lane(v))) {
                    proven_ids.push(vid);
                }
            }
        }
        let mut proven_vars = if let Some(&max_v) = proven_ids.iter().max() {
            let mut v = vec![false; max_v as usize + 1];
            for id in proven_ids {
                v[id as usize] = true;
            }
            v
        } else {
            Vec::new()
        };
        let mut restrict_memo: HashMap<Bool, Bool> = HashMap::new();
        let mut lowered = |b: &mut Bools, x: Bool| -> Bool {
            if proven_vars.is_empty() {
                x
            } else {
                b.restrict_true(x, &proven_vars, &mut restrict_memo)
            }
        };
        let guards: Vec<Vec<Option<Bool>>> = st
            .guards
            .iter()
            .map(|block| block.iter().map(|g| g.map(|g| lowered(&mut b, g))).collect())
            .collect();
        let reach: Vec<Bool> = st.reach.iter().map(|&r| lowered(&mut b, r)).collect();
        let full_wave_write: Vec<Vec<bool>> = p
            .blocks
            .iter()
            .map(|block| {
                let mut all_lanes = false;
                let mut out = Vec::with_capacity(block.insts.len());
                for inst in &block.insts {
                    out.push(all_lanes);
                    if inst.write(Reg::S(EXEC)).is_some()
                        || (p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some())
                    {
                        all_lanes = match (inst.name(), &inst.fields) {
                            (
                                "s_or_saveexec_b64" | "s_mov_b64",
                                Fields::Sop { src, .. },
                            ) if p.wave64 => src.iter().any(|op| matches!(op, Operand::Const(193))),
                            (
                                "s_or_saveexec_b32" | "s_mov_b32",
                                Fields::Sop { src, .. },
                            ) if !p.wave64 => src.iter().any(|op| {
                                matches!(op, Operand::Const(193) | Operand::Literal(u32::MAX))
                            }),
                            _ => false,
                        };
                    }
                }
                out
            })
            .collect();
        let when = st
            .exits
            .iter()
            .map(|e| match *e {
                crate::structure::LaneExit::Branch { when, .. } => Some(lowered(&mut b, when)),
                _ => None,
            })
            .collect();
        let uniform_branch: Vec<bool> = st
            .exits
            .iter()
            .enumerate()
            .map(|(q, e)| match *e {
                crate::structure::LaneExit::Branch { when, taken, not_taken }
                    if taken != not_taken && st.wave_any.get(q).copied().flatten().is_none() =>
                {
                    let sup = st.bools.support(when);
                    !sup.is_empty() && sup.iter().all(|a| matches!(a, Atom::Uniform(_)))
                }
                _ => false,
            })
            .collect();
        let n = p.blocks.len();
        let mut defs = HashMap::new();
        for (blk, block) in p.blocks.iter().enumerate() {
            defs.extend(block.phis.iter().map(|ph| (ph.value, blk)));
            defs.extend(block.insts.iter().flat_map(|i| i.writes.iter()).map(|w| (w.1, blk)));
        }
        // (in the order of the joins' values: the same conditions from run to run)
        let mut masks: Vec<(&Value, &Vec<Bool>)> = st.phi_masks.iter().collect();
        masks.sort_unstable_by_key(|m| *m.0);
        let mut joins = vec![Vec::new(); n];
        for (id, brought) in masks {
            if let (Some(&blk), Some(var)) = (defs.get(id), b.var(Atom::Phi(*id))) {
                let brought = brought.iter().map(|&m| lowered(&mut b, m)).collect();
                joins[blk].push((var, brought));
            }
        }
        let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
        for (blk, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                for &(_, w) in &inst.writes {
                    def_inst.insert(w, (blk, i));
                }
            }
        }
        let mut exec_masks: HashMap<Value, Bool> = HashMap::new();
        for (&v, &m) in &st.masks {
            exec_masks.insert(v, lowered(&mut b, m));
        }
        let mut active_readlanes: HashMap<(usize, usize), bool> = HashMap::new();
        let ff1_name = if p.wave64 { "s_ff1_i32_b64" } else { "s_ff1_i32_b32" };
        for (blk, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() != "v_readlane_b32" {
                    continue;
                }
                let Fields::Valu(v) = &inst.fields else { continue };
                let Some(&Operand::Scalar { code: lane_s, .. }) = v.src.get(1) else {
                    continue;
                };
                let Some(mut cur_v) = inst.read(Reg::S(lane_s)) else {
                    continue;
                };
                // Follow simple `s_mov_b32` scalar copies back to `s_ff1_i32_b32/b64`.
                let mut ff1 = None;
                for _ in 0..4 {
                    let Some(&(db, di)) = def_inst.get(&cur_v) else { break };
                    let d = &p.blocks[db].insts[di];
                    if d.name() == ff1_name {
                        ff1 = Some(d);
                        break;
                    }
                    if d.name() == "s_mov_b32"
                        && let Fields::Sop { src, .. } = &d.fields
                        && let Some(&Operand::Scalar { code, .. }) = src.first()
                        && let Some(next_v) = d.read(Reg::S(code))
                    {
                        cur_v = next_v;
                        continue;
                    }
                    break;
                }
                let Some(ff1) = ff1 else { continue };
                let Fields::Sop { src, .. } = &ff1.fields else { continue };
                let Some(&Operand::Scalar { code: m_code, .. }) = src.first() else {
                    continue;
                };
                let Some(m_lo) = ff1.read(Reg::S(m_code)) else { continue };
                let m_hi = if p.wave64 { ff1.read(Reg::S(m_code + 1)) } else { None };
                let Some(exec_lo) = inst.read(Reg::S(EXEC)) else { continue };
                let exec_hi = if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                // Pure-syntactic fast path: `m == EXEC`, `m = s_and(anything, EXEC)`, or
                // `m = s_andn2(EXEC, anything)` (matching wave width) guarantees `m <= EXEC`
                // even when the other operand (e.g. a subgroup lane bitmask) is untracked in `st`.
                let same_exec = |lo: Value, hi: Option<Value>| lo == exec_lo && (!p.wave64 || hi == exec_hi);
                let syntactic_sub = same_exec(m_lo, m_hi)
                    || def_inst.get(&m_lo).is_some_and(|&(db, di)| {
                        let d = &p.blocks[db].insts[di];
                        let hi_same_inst = !p.wave64 || m_hi.is_some_and(|h| def_inst.get(&h) == Some(&(db, di)));
                        if !hi_same_inst {
                            return false;
                        }
                        let (and_name, andn2_name) = if p.wave64 {
                            ("s_and_b64", "s_andn2_b64")
                        } else {
                            ("s_and_b32", "s_andn2_b32")
                        };
                        let Fields::Sop { src, .. } = &d.fields else { return false };
                        let op_is_exec = |op: &Operand| match *op {
                            Operand::Scalar { code, .. } => {
                                let lo = d.read(Reg::S(code));
                                let hi = if p.wave64 { d.read(Reg::S(code + 1)) } else { None };
                                lo.is_some_and(|l| same_exec(l, hi))
                            }
                            _ => false,
                        };
                        if d.name() == and_name {
                            src.iter().any(op_is_exec)
                        } else if d.name() == andn2_name {
                            src.first().is_some_and(op_is_exec)
                        } else {
                            false
                        }
                    });
                if syntactic_sub {
                    active_readlanes.insert((blk, i), false);
                    continue;
                }
                let Some(m_raw) = st.mask_bits(m_lo, m_hi) else { continue };
                let Some(exec_raw) = st.mask_bits(exec_lo, exec_hi) else { continue };
                let m_b = lowered(&mut b, m_raw);
                let exec_b = lowered(&mut b, exec_raw);
                // Only record `m => EXEC` across ALL lanes (without intersecting `m_b` with
                // `reach[blk]`): `s_ff1` inspects every lane bit in `s_mask`, and when
                // `s_mask == 0` returns -1 (`TOP_LANE`), so always keep `TOP_LANE` (`false`).
                // If `exec_b` collapsed to `Bool::TRUE` via a join, require `m_b => reach[blk]`.
                let exec_target = if exec_b == Bool::TRUE {
                    reach[blk]
                } else {
                    exec_b
                };
                if b.implies(m_b, exec_target) {
                    active_readlanes.insert((blk, i), false);
                }
            }
        }
        proven_vars.clear();
        let order = crate::ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; n];
        for (i, &blk) in order.iter().enumerate() {
            index[blk] = i;
        }
        let mut incoming = vec![Vec::new(); n];
        for (q, block) in p.blocks.iter().enumerate() {
            for (k, s) in block.exit.successors().into_iter().enumerate() {
                incoming[s].push((q, k == 0));
            }
        }
        // Natural loops: each back edge's header with the blocks that reach the edge's
        // source without passing the header (the graph is reducible: `structure`).
        let mut loops: HashMap<usize, Vec<bool>> = HashMap::new();
        for &q in &order {
            for s in p.blocks[q].exit.successors() {
                if index[s] > index[q] {
                    continue;
                }
                let set = loops.entry(s).or_insert_with(|| vec![false; order.len()]);
                set[index[s]] = true;
                let mut work = vec![q];
                while let Some(x) = work.pop() {
                    if index[x] == usize::MAX || std::mem::replace(&mut set[index[x]], true) {
                        continue;
                    }
                    work.extend(p.blocks[x].preds.iter().copied());
                }
            }
        }
        let exec_shrinking: HashSet<usize> = loops
            .iter()
            .filter(|&(&h, set)| {
                let has_exec_phi = p.blocks[h].phis.iter().any(|ph| {
                    (ph.reg == Reg::S(EXEC) || (p.wave64 && ph.reg == Reg::S(EXEC + 1)))
                        && p.blocks[h].preds.iter().zip(&ph.args).any(|(&q, &arg)| {
                            index[q] != usize::MAX && index[q] >= index[h] && arg != ph.value
                        })
                });
                let has_divergent_exit = (0..n).any(|blk| {
                    index[blk] != usize::MAX
                        && set[index[blk]]
                        && st.wave_any.get(blk).copied().flatten().is_some()
                        && match p.blocks[blk].exit {
                            Exit::Branch { taken, not_taken } => {
                                [taken, not_taken]
                                    .into_iter()
                                    .any(|t| index[t] == usize::MAX || !set[index[t]])
                            }
                            _ => false,
                        }
                });
                has_exec_phi || has_divergent_exit
            })
            .map(|(&h, _)| h)
            .collect();
        let within = (0..n)
            .map(|blk| {
                let mut hs: Vec<usize> =
                    loops.iter().filter(|(_, set)| index[blk] != usize::MAX && set[index[blk]]).map(|(&h, _)| h).collect();
                hs.sort_unstable();
                hs
            })
            .collect();
        let dead_loop_entry_phis = compute_dead_loop_entry_phis(p, &loops, &index, &guards);
        let idom = compute_idom(p, &order, &index);
        let mut scalar_def_site: HashMap<Value, (usize, usize, bool)> = HashMap::new();
        if p.wave64 {
            for (blk, block) in p.blocks.iter().enumerate() {
                for ph in &block.phis {
                    if matches!(ph.reg, Reg::S(_)) {
                        scalar_def_site.insert(ph.value, (blk, usize::MAX, true));
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    let is_wide = inst.name().starts_with("v_cmp") || inst.name().ends_with("_b64");
                    for &(r, wv) in &inst.writes {
                        if matches!(r, Reg::S(_)) {
                            scalar_def_site.insert(wv, (blk, i, is_wide));
                        }
                    }
                }
            }
        }
        if b.overflowed() {
            return Err("lane conditions too large".into());
        }
        Ok(Lanes {
            p,
            b,
            index,
            incoming,
            loops,
            exec_shrinking,
            within,
            joins,
            guards,
            reach,
            must_reach: vec![None; n],
            kill_reach: vec![None; n],
            uniform_branch,
            full_wave_write,
            when,
            defs,
            own,
            walk_of: vec![None; n],
            walk_sets: Vec::new(),
            walk_entries: Vec::new(),
            walk_widens_exec_regs: Vec::new(),
            walk_widens_top_lane_regs: Vec::new(),
            walk_spill_vgprs: Vec::new(),
            walk_entry_exec: Vec::new(),
            walk_entry_exec_lb: Vec::new(),
            walk_entry_covers_reach: Vec::new(),
            exec_masks,
            active_readlanes,
            dead_loop_entry_phis,
            idom,
            scalar_def_site,
            exec_sub_cache: HashMap::new(),
        })
    }

    /// The sites' walks (each the blocks of one).
    fn set_walks(&mut self, walks: &[Vec<bool>]) {
        self.set_walks_impl(walks, false);
    }

    fn set_walks_impl(&mut self, walks: &[Vec<bool>], refine_flags: bool) {
        let reached = self.index.iter().filter(|&&i| i != usize::MAX).count();
        self.walk_sets = walks
            .iter()
            .map(|w| {
                let mut set = vec![false; reached];
                for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                    if self.index[blk] != usize::MAX {
                        set[self.index[blk]] = true;
                    }
                }
                set
            })
            .collect();
        for (k, w) in walks.iter().enumerate() {
            for (blk, _) in w.iter().enumerate().filter(|(_, x)| **x) {
                self.walk_of[blk] = Some(k);
            }
        }
        if refine_flags {
            // Refine boolean flag compares (e.g. `flag = 0; if (P) { ...; flag = -1; } if (flag == -1)`)
            // before walk-atom forgetting so downstream passes see `Atom::Lane(cmp) => P`.
            self.refine_constant_flag_compares();
        }
        // Preserve pre-forget reach predicates for sound post-dominator `must_reach` recovery.
        let orig_reach = self.reach.clone();
        // Which lanes reach code kept outside the walks is said of the program as it is, in
        // part by the walks' conditions, which the substitution takes away: what is left
        // holds for any value of them (a block's reach only ever says which lanes may run it).
        for blk in 0..self.reach.len() {
            if self.walk_of[blk].is_none() {
                self.reach[blk] = self.forget_walks(self.reach[blk]);
            }
        }
        // Compute exact substituted-CFG reach (`must_reach`) for blocks outside walks that are
        // not inside an EXEC-shrinking loop: each walk `k` (with unique entry `E_k`) transfers
        // `must_reach[E_k]` directly to its exit `X_k` (since `exec_kept` preserves EXEC across
        // the query), avoiding `forget_walks` over-approximation on post-walk code.
        let walk_entry: Vec<Option<usize>> = walks
            .iter()
            .map(|w| {
                w.iter()
                    .enumerate()
                    .find(|&(b, &in_w)| {
                        in_w
                            && self.index[b] != usize::MAX
                            && self.p.blocks[b]
                                .preds
                                .iter()
                                .any(|&q| !w[q] && self.index[q] != usize::MAX)
                    })
                    .map(|(b, _)| b)
            })
            .collect();
        self.walk_entries = walk_entry.clone();
        let mut walk_entry_exec = Vec::with_capacity(walks.len());
        let mut walk_entry_exec_lb = Vec::with_capacity(walks.len());
        let mut walk_entry_covers_reach = Vec::with_capacity(walks.len());
        for (k, w) in walks.iter().enumerate() {
            let Some(e) = walk_entry[k] else {
                walk_entry_exec.push(Bool::TRUE);
                walk_entry_exec_lb.push(Bool::FALSE);
                walk_entry_covers_reach.push(false);
                continue;
            };
            let (raw_exec, has_outside_back_edge) = if let Some(ph) = self.p.blocks[e].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                let mut acc = Bool::FALSE;
                let mut saw = false;
                let mut all_known = true;
                let mut has_back = false;
                for n in 0..self.incoming[e].len() {
                    let (q, taken) = self.incoming[e][n];
                    if w[q] || self.index[q] == usize::MAX {
                        continue;
                    }
                    saw = true;
                    if let Some(&m) = self.exec_masks.get(&ph.args[n]) {
                        let edge = self.edge(q, taken);
                        let reached_edge = self.b.and(orig_reach[q], edge);
                        let mut c = self.b.and(reached_edge, m);
                        if self.index[q] >= self.index[e] {
                            has_back = true;
                            c = self.forget_loops(c, &[e]);
                        }
                        acc = self.b.or(acc, c);
                    } else {
                        all_known = false;
                        break;
                    }
                }
                (if saw && all_known { Some(acc) } else { None }, has_back)
            } else {
                let mut found = None;
                for inst in &self.p.blocks[e].insts {
                    if let Some(ev) = inst.read(Reg::S(EXEC)) {
                        if let Some(&m) = self.exec_masks.get(&ev) {
                            found = Some(self.b.and(orig_reach[e], m));
                        }
                        break;
                    }
                    if inst.write(Reg::S(EXEC)).is_some() {
                        break;
                    }
                }
                (found, false)
            };
            match raw_exec {
                Some(raw) => {
                    let ub = self.forget_walks(raw);
                    let (lb, covers) = if has_outside_back_edge {
                        (Bool::FALSE, false)
                    } else {
                        let covers = self.b.implies(orig_reach[e], raw);
                        let nr = self.b.not(raw);
                        let any_nr = self.forget_walks(nr);
                        (self.b.not(any_nr), covers)
                    };
                    walk_entry_exec.push(ub);
                    walk_entry_exec_lb.push(lb);
                    walk_entry_covers_reach.push(covers);
                }
                None => {
                    walk_entry_exec.push(Bool::TRUE);
                    walk_entry_exec_lb.push(Bool::FALSE);
                    walk_entry_covers_reach.push(false);
                }
            }
        }
        self.walk_entry_exec = walk_entry_exec;
        self.walk_entry_exec_lb = walk_entry_exec_lb;
        self.walk_entry_covers_reach = walk_entry_covers_reach;
        let top_lane = if self.p.wave64 { 63u32 } else { 31u32 };
        let mut widens_exec = Vec::with_capacity(walks.len());
        let mut widens_top = Vec::with_capacity(walks.len());
        let mut spill_vgprs = Vec::with_capacity(walks.len());
        let rpo_order = crate::ir::reverse_postorder(&self.p.blocks);
        // For wave64, record the defining site of every scalar Value so we can verify that
        // 64-bit SGPR mask pairs `(lo, hi)` were defined together by the same 64-bit op or
        // paired block phis (blocking 32-bit high-half widening like `s_mov_b32 s1, -1`).
        let mut scalar_def_site: HashMap<Value, (usize, usize, bool)> = HashMap::new();
        if self.p.wave64 {
            for (blk, block) in self.p.blocks.iter().enumerate() {
                for ph in &block.phis {
                    if matches!(ph.reg, Reg::S(_)) {
                        scalar_def_site.insert(ph.value, (blk, usize::MAX, true));
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    let is_wide = inst.name().starts_with("v_cmp") || inst.name().ends_with("_b64");
                    for &(r, wv) in &inst.writes {
                        if matches!(r, Reg::S(_)) {
                            scalar_def_site.insert(wv, (blk, i, is_wide));
                        }
                    }
                }
            }
        }
        for (k, w) in walks.iter().enumerate() {
            // Greatest-fixed-point (co-inductive) proof that EVERY `EXEC` write and `EXEC` phi in
            // walk `k` stays `<= EXEC_at_E_k` (pure syntactic SSA proof; no `exec_masks` or
            // `wave_reach` reliance):
            // 1. Seed `sub_of_entry` ONLY when walk `k` has a single entry block `E_k` whose
            //    outside-walk `EXEC` entry resolves to one unique SSA value (and intact high-half
            //    on wave64), plus direct outside-walk copies/narrowings of that unique SSA value.
            // 2. Optimistically include all in-walk scalar phis and all writes of width-matching
            //    mask-preserving ops, then iteratively evict any in-walk value whose rule fails.
            // 3. `walk_may_widen` is false iff every `EXEC` write (full width on wave64, with
            //    paired high dwords) and every `EXEC` / `EXEC+1` phi in walk `k` survives.
            let mut sub_of_entry: HashSet<Value> = HashSet::new();
            let walk_blocks: Vec<usize> = w.iter().enumerate().filter(|(_, in_w)| **in_w).map(|(b, _)| b).collect();
            let mask_width_ok = |name: &str| -> bool {
                if self.p.wave64 {
                    name.ends_with("_b64")
                } else {
                    name.ends_with("_b32")
                }
            };
            let pair_intact = |lo: Value, hi: Option<Value>| -> bool {
                if !self.p.wave64 {
                    return true;
                }
                let Some(hi) = hi else { return false };
                match (scalar_def_site.get(&lo), scalar_def_site.get(&hi)) {
                    (Some(&(b1, i1, w1)), Some(&(b2, i2, w2))) => w1 && w2 && b1 == b2 && i1 == i2,
                    (None, None) => true,
                    _ => false,
                }
            };
            let entry_count = walk_blocks
                .iter()
                .filter(|&&b| {
                    self.index[b] != usize::MAX
                        && self.p.blocks[b].preds.iter().any(|&q| !w[q] && self.index[q] != usize::MAX)
                })
                .count();
            if entry_count == 1
                && let Some(e) = walk_entry[k]
            {
                let mut entry_lo: Option<Value> = None;
                let mut entry_hi: Option<Value> = None;
                let mut entry_ok = true;
                let mut record_entry = |lo: Value, hi: Option<Value>| {
                    if !pair_intact(lo, hi) {
                        entry_ok = false;
                        return;
                    }
                    match entry_lo {
                        None => {
                            entry_lo = Some(lo);
                            entry_hi = hi;
                        }
                        Some(prev) if prev == lo && (!self.p.wave64 || entry_hi == hi) => {}
                        _ => entry_ok = false,
                    }
                };
                if let Some(ph) = self.p.blocks[e].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                    let hi_ph = if self.p.wave64 {
                        self.p.blocks[e].phis.iter().find(|p2| p2.reg == Reg::S(EXEC + 1))
                    } else {
                        None
                    };
                    for (n, &q) in self.p.blocks[e].preds.iter().enumerate() {
                        if !w[q] && self.index[q] != usize::MAX {
                            record_entry(ph.args[n], hi_ph.map(|hp| hp.args[n]));
                        }
                    }
                } else {
                    for &blk in &walk_blocks {
                        for ph in &self.p.blocks[blk].phis {
                            if ph.reg == Reg::S(EXEC) {
                                let hi_ph = if self.p.wave64 {
                                    self.p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(EXEC + 1))
                                } else {
                                    None
                                };
                                for (n, &a) in ph.args.iter().enumerate() {
                                    let q = self.p.blocks[blk].preds[n];
                                    if self.index[q] != usize::MAX
                                        && self.defs.get(&a).is_none_or(|&d| !w[d])
                                    {
                                        record_entry(a, hi_ph.map(|hp| hp.args[n]));
                                    }
                                }
                            }
                        }
                        for inst in &self.p.blocks[blk].insts {
                            if let Some(ev) = inst.read(Reg::S(EXEC))
                                && self.defs.get(&ev).is_none_or(|&d| !w[d])
                            {
                                let hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                                record_entry(ev, hi);
                            }
                        }
                    }
                }
                if entry_ok
                    && let Some(ev) = entry_lo
                {
                    sub_of_entry.insert(ev);
                }
            }
            // Also seed direct outside-walk copies/narrowings of `E_k`'s unique incoming `EXEC`
            // SSA value (e.g. `s_mov_b32 s_saved, exec_lo; s_branch E` right before `E_k`).
            if !sub_of_entry.is_empty() {
                for _ in 0..4 {
                    let mut added = false;
                    for &blk in &rpo_order {
                        if w[blk] {
                            continue;
                        }
                        for inst in &self.p.blocks[blk].insts {
                            let name = inst.name();
                            let Fields::Sop { src, .. } = &inst.fields else { continue };
                            if !mask_width_ok(name) {
                                continue;
                            }
                            let src_in_sub = |op: &Operand| match *op {
                                Operand::Scalar { code, .. } => {
                                    let Some(lo) = inst.read(Reg::S(code)) else { return false };
                                    let hi = if self.p.wave64 { inst.read(Reg::S(code + 1)) } else { None };
                                    sub_of_entry.contains(&lo) && pair_intact(lo, hi)
                                }
                                _ => false,
                            };
                            let ok = match name {
                                "s_mov_b32" | "s_mov_b64" | "s_andn2_b32" | "s_andn2_b64" => {
                                    src.first().is_some_and(&src_in_sub)
                                }
                                "s_and_b32" | "s_and_b64" => src.iter().any(&src_in_sub),
                                _ => false,
                            };
                            if ok {
                                for &(r, wv) in &inst.writes {
                                    if matches!(r, Reg::S(c) if c != EXEC && c != EXEC + 1) {
                                        added |= sub_of_entry.insert(wv);
                                    }
                                }
                            }
                        }
                    }
                    if !added {
                        break;
                    }
                }
            }
            // Optimistically add all in-walk scalar phis and in-walk writes of mask-preserving ops.
            let mut in_walk_candidates: HashSet<Value> = HashSet::new();
            for &blk in &walk_blocks {
                for ph in &self.p.blocks[blk].phis {
                    if matches!(ph.reg, Reg::S(_)) {
                        in_walk_candidates.insert(ph.value);
                    }
                }
                for inst in &self.p.blocks[blk].insts {
                    let name = inst.name();
                    let preserving = name.starts_with("v_cmpx")
                        || name.starts_with("v_cmp")
                        || (mask_width_ok(name)
                            && matches!(
                                name,
                                "s_and_saveexec_b32"
                                    | "s_and_saveexec_b64"
                                    | "s_andn1_saveexec_b32"
                                    | "s_andn1_saveexec_b64"
                                    | "s_andn2_saveexec_b32"
                                    | "s_andn2_saveexec_b64"
                                    | "s_andn1_wrexec_b32"
                                    | "s_andn1_wrexec_b64"
                                    | "s_andn2_wrexec_b32"
                                    | "s_andn2_wrexec_b64"
                                    | "s_or_saveexec_b32"
                                    | "s_or_saveexec_b64"
                                    | "s_and_b32"
                                    | "s_and_b64"
                                    | "s_andn2_b32"
                                    | "s_andn2_b64"
                                    | "s_or_b32"
                                    | "s_or_b64"
                                    | "s_xor_b32"
                                    | "s_xor_b64"
                                    | "s_cselect_b32"
                                    | "s_cselect_b64"
                                    | "s_mov_b32"
                                    | "s_mov_b64"
                            ));
                    if preserving {
                        for &(r, wv) in &inst.writes {
                            if matches!(r, Reg::S(_)) {
                                in_walk_candidates.insert(wv);
                            }
                        }
                    }
                }
            }
            sub_of_entry.extend(in_walk_candidates.iter().copied());
            let op_in_sub = |inst: &Inst, op: &Operand, sub: &HashSet<Value>| -> bool {
                match *op {
                    Operand::Const(128) | Operand::Literal(0) => true,
                    Operand::Scalar { code, .. } => {
                        let Some(lo) = inst.read(Reg::S(code)) else { return false };
                        let hi = if self.p.wave64 { inst.read(Reg::S(code + 1)) } else { None };
                        sub.contains(&lo) && pair_intact(lo, hi)
                    }
                    _ => false,
                }
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &blk in &walk_blocks {
                    for ph in &self.p.blocks[blk].phis {
                        if !sub_of_entry.contains(&ph.value) {
                            continue;
                        }
                        let hi_phi = if self.p.wave64
                            && let Reg::S(c) = ph.reg
                        {
                            self.p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                        } else {
                            None
                        };
                        let ok = ph.args.iter().enumerate().all(|(n, a)| {
                            let q = self.p.blocks[blk].preds[n];
                            if self.index[q] == usize::MAX {
                                return true;
                            }
                            if !sub_of_entry.contains(a) {
                                return false;
                            }
                            if self.p.wave64 && matches!(ph.reg, Reg::S(_)) {
                                hi_phi.is_some_and(|hp| pair_intact(*a, Some(hp.args[n])))
                            } else {
                                true
                            }
                        });
                        if !ok {
                            changed |= sub_of_entry.remove(&ph.value);
                        }
                    }
                    for inst in &self.p.blocks[blk].insts {
                        let name = inst.name();
                        let exec_in = inst.read(Reg::S(EXEC)).is_some_and(|ev| {
                            let hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                            sub_of_entry.contains(&ev) && pair_intact(ev, hi)
                        });
                        for &(r, wv) in &inst.writes {
                            if !matches!(r, Reg::S(_)) || !sub_of_entry.contains(&wv) {
                                continue;
                            }
                            let ok = if name.starts_with("v_cmpx") {
                                r == Reg::S(EXEC) && exec_in
                            } else if name.starts_with("v_cmp") {
                                exec_in
                                    && matches!(
                                        &inst.fields,
                                        Fields::Valu(v) if matches!(v.dst, Some(Operand::Scalar { code, .. }) if Reg::S(code) == r)
                                    )
                            } else if let Fields::Sop { src, .. } = &inst.fields
                                && mask_width_ok(name)
                            {
                                let is_exec = r == Reg::S(EXEC);
                                let is_exec_hi = r == Reg::S(EXEC + 1);
                                match name {
                                    "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                                        if is_exec {
                                            exec_in || src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_andn1_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                                        !is_exec_hi && exec_in
                                    }
                                    "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => {
                                        if is_exec {
                                            src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                    }
                                    "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                                        if is_exec {
                                            exec_in && src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_and_b32" | "s_and_b64" => {
                                        !is_exec_hi && src.iter().any(|op| op_in_sub(inst, op, &sub_of_entry))
                                    }
                                    "s_andn2_b32" | "s_andn2_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                    }
                                    "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                                        !is_exec_hi
                                            && src.len() >= 2
                                            && op_in_sub(inst, &src[0], &sub_of_entry)
                                            && op_in_sub(inst, &src[1], &sub_of_entry)
                                    }
                                    "s_mov_b32" | "s_mov_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in_sub(inst, op, &sub_of_entry))
                                    }
                                    _ => false,
                                }
                            } else {
                                false
                            };
                            if !ok {
                                changed |= sub_of_entry.remove(&wv);
                            }
                        }
                    }
                }
            }
            let exec_writes_ok = walk_blocks.iter().all(|&blk| {
                self.p.blocks[blk].insts.iter().all(|inst| {
                    let writes_lo = inst.write(Reg::S(EXEC)).is_some();
                    let writes_hi = self.p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some();
                    if !writes_lo && !writes_hi {
                        return true;
                    }
                    if self.p.wave64 && (!writes_lo || !writes_hi) {
                        return false;
                    }
                    inst.write(Reg::S(EXEC)).is_some_and(|wv| sub_of_entry.contains(&wv))
                })
            });
            let exec_phis_ok = walk_blocks.iter().all(|&blk| {
                let has_exec_lo = self.p.blocks[blk].phis.iter().any(|ph| ph.reg == Reg::S(EXEC));
                self.p.blocks[blk].phis.iter().all(|ph| {
                    if ph.reg == Reg::S(EXEC) {
                        sub_of_entry.contains(&ph.value)
                    } else if self.p.wave64 && ph.reg == Reg::S(EXEC + 1) {
                        has_exec_lo
                    } else {
                        true
                    }
                })
            });
            let walk_may_widen = walk_entry[k].is_none() || !exec_writes_ok || !exec_phis_ok;
            let mut any_regs = HashSet::new();
            let mut top_regs = HashSet::new();
            let mut writelane_const_cnt: HashMap<Reg, usize> = HashMap::new();
            let mut writelane_bad: HashSet<Reg> = HashSet::new();
            let mut readlane_regs: HashSet<Reg> = HashSet::new();
            for (blk, _) in w.iter().enumerate().filter(|(_, in_w)| **in_w) {
                for (idx, inst) in self.p.blocks[blk].insts.iter().enumerate() {
                    if inst.name() == "v_readlane_b32" {
                        for r in reads_of(self.p, inst) {
                            if matches!(r, Reg::V(_)) {
                                readlane_regs.insert(r);
                            }
                        }
                    }
                    if !inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))) {
                        continue;
                    }
                    if inst.name() == "v_writelane_b32" {
                        let const_lane = match &inst.fields {
                            Fields::Valu(v) => v.src.get(1).and_then(constant),
                            _ => None,
                        };
                        let writes_top = const_lane.is_none_or(|lane| (lane & top_lane) == top_lane);
                        for &(r, _) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                any_regs.insert(r);
                                if writes_top {
                                    top_regs.insert(r);
                                    writelane_bad.insert(r);
                                } else {
                                    *writelane_const_cnt.entry(r).or_insert(0) += 1;
                                }
                            }
                        }
                        continue;
                    }
                    if walk_may_widen || self.full_wave_write[blk][idx] {
                        for &(r, _) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                any_regs.insert(r);
                                top_regs.insert(r);
                                writelane_bad.insert(r);
                            }
                        }
                    }
                }
            }
            let mut walk_spills = HashSet::new();
            if !walk_may_widen {
                for (&r, &cnt) in &writelane_const_cnt {
                    if cnt >= 2 && !writelane_bad.contains(&r) && readlane_regs.contains(&r) {
                        any_regs.remove(&r);
                        walk_spills.insert(r);
                    }
                }
            }
            widens_exec.push(any_regs);
            widens_top.push(top_regs);
            spill_vgprs.push(walk_spills);
        }
        self.walk_widens_exec_regs = widens_exec;
        self.walk_widens_top_lane_regs = widens_top;
        self.walk_spill_vgprs = spill_vgprs;
        let order = crate::ir::reverse_postorder(&self.p.blocks);
        let idom = compute_idom(self.p, &order, &self.index);
        let ipdom = compute_ipdom(self.p, &self.index);
        let post_dominates = |target: usize, mut cur: usize| -> bool {
            let mut steps = 0usize;
            while cur != target {
                steps += 1;
                if steps > ipdom.len() {
                    return false;
                }
                match ipdom[cur] {
                    Some(next) if next != cur => cur = next,
                    _ => return false,
                }
            }
            true
        };
        let mut sub: Vec<Option<Bool>> = vec![None; self.p.blocks.len()];
        for &b in &order {
            if self.walk_of[b].is_some() && !walk_entry.contains(&Some(b)) {
                continue;
            }
            if b == 0 {
                sub[b] = Some(Bool::TRUE);
                continue;
            }
            if self
                .within[b]
                .iter()
                .any(|&h| self.walk_of[h].is_none() && self.exec_shrinking.contains(&h))
            {
                continue;
            }
            let mut acc = Bool::FALSE;
            let mut exact = true;
            let mut saw_fwd = false;
            for n in 0..self.incoming[b].len() {
                let (q, taken) = self.incoming[b][n];
                if self.index[q] == usize::MAX || self.index[q] >= self.index[b] {
                    continue;
                }
                saw_fwd = true;
                let contrib = if let Some(k) = self.walk_of[q] {
                    walk_entry[k].and_then(|e| sub[e])
                } else if let Some(sq) = sub[q] {
                    let e = self.edge(q, taken);
                    if self.forget_walks(e) != e {
                        None
                    } else {
                        Some(self.b.and(sq, e))
                    }
                } else {
                    None
                };
                match contrib {
                    Some(c) => acc = self.b.or(acc, c),
                    None => {
                        exact = false;
                        break;
                    }
                }
            }
            if exact && saw_fwd && !self.b.overflowed() {
                sub[b] = Some(acc);
            } else if self.walk_of[b].is_none() && !self.b.overflowed() {
                // Recover exact lower-bound reach across post-walk or inner-loop diamonds:
                // if `dom` dominates `b`, `b` post-dominates `dom` at the same loop nesting,
                // `sub[dom] == Some(sd)` (walk-atom-free), and `sd => orig_reach[b]` holds for
                // every truth assignment of walk atoms, then every lane in `sd` is guaranteed
                // to reach `b` and execute unguarded instructions in `b`.
                let mut cur = idom[b];
                let mut steps = 0usize;
                while let Some(dom) = cur {
                    steps += 1;
                    if steps > idom.len() {
                        break;
                    }
                    if self.walk_of[dom].is_none()
                        && let Some(sd) = sub[dom]
                        && self.within[dom] == self.within[b]
                        && post_dominates(b, dom)
                        && self.b.implies(sd, orig_reach[b])
                    {
                        sub[b] = Some(sd);
                        break;
                    }
                    cur = idom[dom];
                }
            }
        }
        let mut kill_reach = sub.clone();
        for &b in &order {
            if kill_reach[b].is_some()
                || self.walk_of[b].is_some()
                || self.within[b].iter().any(|h| self.exec_shrinking.contains(h))
                || self.b.overflowed()
            {
                continue;
            }
            // Universal quantification over walk and enclosing-loop atoms:
            // `∀(w, l). orig_reach[b] = !∃(w, l). !orig_reach[b]`, a sound lower bound on the
            // lanes active whenever the wave visits `b`.
            let not_r = self.b.not(orig_reach[b]);
            let mut any_not = self.forget_walks(not_r);
            if !self.within[b].is_empty() {
                let within_b = self.within[b].clone();
                any_not = self.forget_loops(any_not, &within_b);
            }
            let lb = self.b.not(any_not);
            if lb != Bool::FALSE && !self.b.overflowed() {
                kill_reach[b] = Some(lb);
            }
        }
        self.must_reach = sub;
        self.kill_reach = kill_reach;
    }

    /// Soundly narrows `Atom::Lane(cmp)` for VGPR-vs-constant equality/inequality compares
    /// (`v_cmp(x)_eq/ne_u32/i32`) via a pure syntactic Dominator-Reset + Symbolic-EXEC proof
    /// (zero reliance on `st.masks`, `reach`, or `wave_reach`):
    /// 1. Find a dominating plain reset of `vr` to a non-matching constant at `(dom_blk, dom_i)`
    ///    outside walks in the same loop nesting (`within[dom_blk] == within[cb]`).
    /// 2. Collect the pure DAG `mid_blocks` of all blocks on paths from `dom_blk` to `cb`
    ///    (requiring `dom_blk` dominates every block in `mid_blocks`, no back-edges, no walks).
    /// 3. Symbolically track both `in_init` (SSA masks provably `<= EXEC_at_reset`) and `sym`
    ///    (pure syntactic upper bound on mask bits via `v_cmp`/`v_cmpx` atoms and boolean SOPs).
    /// 4. Require `EXEC_at_cmp <= EXEC_at_reset` (or full-wave reset), union `sym[EXEC]` across
    ///    every non-reset write to `vr` strictly between `(dom_blk, dom_i)` and `(cb, ci)`, and
    ///    substitute `Atom::Lane(cmp) := Atom::Lane(cmp) & p_cond`.
    fn refine_constant_flag_compares(&mut self) {
        let mut def_of: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut phi_of: HashMap<Value, (usize, usize)> = HashMap::new();
        let mut scalar_def_site: HashMap<Value, (usize, usize, bool)> = HashMap::new();
        for (blk, block) in self.p.blocks.iter().enumerate() {
            for (pi, ph) in block.phis.iter().enumerate() {
                phi_of.insert(ph.value, (blk, pi));
                if self.p.wave64 && matches!(ph.reg, Reg::S(_)) {
                    scalar_def_site.insert(ph.value, (blk, usize::MAX, true));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let is_wide = inst.name().starts_with("v_cmp") || inst.name().ends_with("_b64");
                for &(r, w) in &inst.writes {
                    def_of.insert(w, (blk, i));
                    if self.p.wave64 && matches!(r, Reg::S(_)) {
                        scalar_def_site.insert(w, (blk, i, is_wide));
                    }
                }
            }
        }
        let order = crate::ir::reverse_postorder(&self.p.blocks);
        let idom = compute_idom(self.p, &order, &self.index);
        let dominates = |a: usize, mut b: usize| -> bool {
            while b != a {
                match idom[b] {
                    Some(d) => b = d,
                    None => return false,
                }
            }
            true
        };
        let is_plain = |v: &crate::gfx10::Valu| -> bool {
            v.abs == 0
                && v.neg == 0
                && v.opsel == 0
                && !v.clamp
                && v.omod == 0
                && v.sdwa.is_none()
                && v.dpp.is_none()
        };
        let mask_width_ok = |name: &str| -> bool {
            if self.p.wave64 {
                name.ends_with("_b64")
            } else {
                name.ends_with("_b32")
            }
        };
        let pair_intact = |lo: Value, hi: Option<Value>| -> bool {
            if !self.p.wave64 {
                return true;
            }
            let Some(hi) = hi else { return false };
            match (scalar_def_site.get(&lo), scalar_def_site.get(&hi)) {
                (Some(&(b1, i1, w1)), Some(&(b2, i2, w2))) => w1 && w2 && b1 == b2 && i1 == i2,
                (None, None) => true,
                _ => false,
            }
        };
        let is_non_matching_reset = |inst: &Inst, vr: u8, target_k: u32, eq: bool| -> bool {
            let const_matches = |c: u32| if eq { c == target_k } else { c != target_k };
            if inst.write(Reg::V(vr)).is_none() {
                return false;
            }
            let Fields::Valu(v) = &inst.fields else { return false };
            if !is_plain(v) {
                return false;
            }
            match inst.name() {
                "v_mov_b32" => v.src.first().and_then(constant).is_some_and(|c| !const_matches(c)),
                "v_cndmask_b32" => matches!(
                    (v.src.first().and_then(constant), v.src.get(1).and_then(constant)),
                    (Some(c0), Some(c1)) if !const_matches(c0) && !const_matches(c1)
                ),
                "v_xor_b32" => {
                    !const_matches(0)
                        && v.src.len() >= 2
                        && v.src[0] == v.src[1]
                        && matches!(v.src[0], Operand::Vector { dwords: 1, .. })
                }
                _ => false,
            }
        };
        // Pure syntactic upper bound on a scalar mask `sv` defined outside `mid_blocks` (uses
        // only raw `v_cmp`/`v_cmpx` lane atoms and width-matching boolean SOPs — never `st.masks`).
        fn raw_scalar_mask(
            this: &mut Lanes,
            def_of: &HashMap<Value, (usize, usize)>,
            pair_intact: &dyn Fn(Value, Option<Value>) -> bool,
            sv: Value,
            depth: usize,
            visiting: &mut HashSet<Value>,
        ) -> Bool {
            if depth > 8 || this.b.overflowed() || !visiting.insert(sv) {
                return Bool::TRUE;
            }
            let res = if let Some(&(db, di)) = def_of.get(&sv) {
                if this.walk_of[db].is_some() || this.index[db] == usize::MAX {
                    Bool::TRUE
                } else {
                    let d = &this.p.blocks[db].insts[di];
                    let name = d.name();
                    let width_ok = if this.p.wave64 {
                        name.ends_with("_b64")
                    } else {
                        name.ends_with("_b32")
                    };
                    let eval_op = |this: &mut Lanes, op: &Operand, visiting: &mut HashSet<Value>| match *op {
                        Operand::Const(128) | Operand::Literal(0) => Bool::FALSE,
                        Operand::Scalar { code, .. } => {
                            let Some(lo) = d.read(Reg::S(code)) else { return Bool::TRUE };
                            let hi = if this.p.wave64 { d.read(Reg::S(code + 1)) } else { None };
                            if !pair_intact(lo, hi) {
                                return Bool::TRUE;
                            }
                            raw_scalar_mask(this, def_of, pair_intact, lo, depth + 1, visiting)
                        }
                        _ => Bool::TRUE,
                    };
                    if name.starts_with("v_cmpx") {
                        if d.write(Reg::S(EXEC)) == Some(sv) {
                            this.b.var(Atom::Lane(sv)).unwrap_or(Bool::TRUE)
                        } else {
                            Bool::TRUE
                        }
                    } else if name.starts_with("v_cmp") {
                        let is_dst = matches!(
                            &d.fields,
                            Fields::Valu(v) if matches!(v.dst, Some(Operand::Scalar { code, .. }) if d.write(Reg::S(code)) == Some(sv))
                        );
                        if is_dst {
                            this.b.var(Atom::Lane(sv)).unwrap_or(Bool::TRUE)
                        } else {
                            Bool::TRUE
                        }
                    } else if width_ok && let Fields::Sop { src, .. } = &d.fields {
                        match name {
                            "s_mov_b32" | "s_mov_b64" | "s_andn2_b32" | "s_andn2_b64" => {
                                src.first().map_or(Bool::TRUE, |op| eval_op(this, op, visiting))
                            }
                            "s_and_b32" | "s_and_b64" if src.len() >= 2 => {
                                let a = eval_op(this, &src[0], visiting);
                                let b = eval_op(this, &src[1], visiting);
                                this.b.and(a, b)
                            }
                            "s_or_b32" | "s_or_b64" | "s_cselect_b32" | "s_cselect_b64" if src.len() >= 2 => {
                                let a = eval_op(this, &src[0], visiting);
                                let b = eval_op(this, &src[1], visiting);
                                this.b.or(a, b)
                            }
                            _ => Bool::TRUE,
                        }
                    } else {
                        Bool::TRUE
                    }
                }
            } else {
                Bool::TRUE
            };
            visiting.remove(&sv);
            res
        }

        for &cb in &order {
            if self.b.overflowed() {
                break;
            }
            if self.walk_of[cb].is_some() {
                continue;
            }
            let n_insts = self.p.blocks[cb].insts.len();
            for ci in 0..n_insts {
                if self.b.overflowed() || self.full_wave_write[cb][ci] {
                    continue;
                }
                let inst = &self.p.blocks[cb].insts[ci];
                let eq = match inst.name() {
                    "v_cmp_eq_u32" | "v_cmpx_eq_u32" | "v_cmp_eq_i32" | "v_cmpx_eq_i32" => true,
                    "v_cmp_ne_u32" | "v_cmpx_ne_u32" | "v_cmp_ne_i32" | "v_cmpx_ne_i32" => false,
                    _ => continue,
                };
                let Fields::Valu(v) = &inst.fields else { continue };
                if !is_plain(v) {
                    continue;
                }
                let (vr, target_k) = match v.src.as_slice() {
                    [a, b] if constant(a).is_some() => match (constant(a), b) {
                        (Some(k), &Operand::Vector { reg, dwords: 1 }) => (reg, k),
                        _ => continue,
                    },
                    [a, b] if constant(b).is_some() => match (a, constant(b)) {
                        (&Operand::Vector { reg, dwords: 1 }, Some(k)) => (reg, k),
                        _ => continue,
                    },
                    _ => continue,
                };
                let Some(val) = inst.read(Reg::V(vr)) else { continue };
                // Only inspect phi-carried (or copy-of-phi) flags to stay cheap and focused.
                let is_flag_phi = phi_of.contains_key(&val)
                    || def_of.get(&val).is_some_and(|&(db, di)| {
                        self.p.blocks[db].insts[di].name() == "v_mov_b32"
                    });
                if !is_flag_phi {
                    continue;
                }
                let mask_lo = if inst.name().starts_with("v_cmpx") {
                    inst.write(Reg::S(EXEC))
                } else {
                    v.dst.and_then(|d| match d {
                        Operand::Scalar { code, .. } => inst.write(Reg::S(code)),
                        _ => None,
                    })
                };
                let Some(mask_lo) = mask_lo else { continue };
                let Some(cmp_var) = self.b.var(Atom::Lane(mask_lo)) else { continue };
                let Some(ev_cmp) = inst.read(Reg::S(EXEC)) else { continue };
                let ev_cmp_hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                if !pair_intact(ev_cmp, ev_cmp_hi) {
                    continue;
                }
                // Find the nearest dominating plain reset of `Reg::V(vr)` outside walks in the
                // same loop nesting.
                let mut found_reset: Option<(usize, usize)> = None;
                let mut cur_dom = Some(cb);
                for _ in 0..16 {
                    let Some(db) = cur_dom else { break };
                    if self.walk_of[db].is_some() || self.within[db] != self.within[cb] {
                        break;
                    }
                    let limit = if db == cb { ci } else { self.p.blocks[db].insts.len() };
                    for di in (0..limit).rev() {
                        if is_non_matching_reset(&self.p.blocks[db].insts[di], vr, target_k, eq) {
                            found_reset = Some((db, di));
                            break;
                        }
                    }
                    if found_reset.is_some() {
                        break;
                    }
                    cur_dom = idom[db];
                }
                let Some((dom_blk, dom_i)) = found_reset else { continue };
                let init_full_wave = self.full_wave_write[dom_blk][dom_i];
                let ev_init = self.p.blocks[dom_blk].insts[dom_i].read(Reg::S(EXEC));
                let ev_init_hi = if self.p.wave64 {
                    self.p.blocks[dom_blk].insts[dom_i].read(Reg::S(EXEC + 1))
                } else {
                    None
                };
                if !init_full_wave {
                    let Some(ev0) = ev_init else { continue };
                    if !pair_intact(ev0, ev_init_hi) {
                        continue;
                    }
                }
                // Collect the pure DAG `mid_blocks` of all blocks on paths from `dom_blk` to `cb`.
                let mut mid_set: HashSet<usize> = HashSet::from([dom_blk, cb]);
                let mut work = if dom_blk == cb { Vec::new() } else { vec![cb] };
                let mut dag_ok = true;
                while let Some(b) = work.pop() {
                    if b == dom_blk {
                        continue;
                    }
                    if self.index[b] == usize::MAX
                        || self.walk_of[b].is_some()
                        || self.within[b] != self.within[cb]
                        || !dominates(dom_blk, b)
                    {
                        dag_ok = false;
                        break;
                    }
                    for &q in &self.p.blocks[b].preds {
                        if self.index[q] == usize::MAX {
                            continue;
                        }
                        if self.index[q] >= self.index[b] {
                            dag_ok = false;
                            break;
                        }
                        if mid_set.insert(q) && q != dom_blk {
                            work.push(q);
                        }
                    }
                    if !dag_ok {
                        break;
                    }
                }
                if !dag_ok {
                    continue;
                }
                let mut mid_blocks: Vec<usize> = mid_set.into_iter().collect();
                mid_blocks.sort_unstable_by_key(|&b| self.index[b]);
                // Forward pure-syntactic symbolic tracking of `in_init` (`<= EXEC_at_reset`) and
                // `sym` (sound upper bound on mask bits relative to `EXEC_at_reset`).
                let mut in_init: HashSet<Value> = HashSet::new();
                let mut sym: HashMap<Value, Bool> = HashMap::new();
                if let Some(ev0) = ev_init {
                    in_init.insert(ev0);
                    sym.insert(ev0, Bool::TRUE);
                    // Include direct `s_mov` aliases of `ev0` earlier in `dom_blk` (e.g.
                    // `s_mov s_saved, exec_lo; v_mov v_flag, 0` or `s_mov exec_lo, s12; v_mov v_flag, 0`).
                    if let Some(&(sb, si)) = def_of.get(&ev0)
                        && sb == dom_blk
                        && si < dom_i
                    {
                        let sinst = &self.p.blocks[sb].insts[si];
                        if mask_width_ok(sinst.name())
                            && matches!(sinst.name(), "s_mov_b32" | "s_mov_b64")
                            && let Fields::Sop { src, .. } = &sinst.fields
                            && let Some(&Operand::Scalar { code, .. }) = src.first()
                            && let Some(lo) = sinst.read(Reg::S(code))
                            && pair_intact(lo, if self.p.wave64 { sinst.read(Reg::S(code + 1)) } else { None })
                        {
                            in_init.insert(lo);
                            sym.insert(lo, Bool::TRUE);
                        }
                    }
                    for pi in 0..dom_i {
                        let pinst = &self.p.blocks[dom_blk].insts[pi];
                        if mask_width_ok(pinst.name())
                            && matches!(pinst.name(), "s_mov_b32" | "s_mov_b64")
                            && let Fields::Sop { src, .. } = &pinst.fields
                            && let Some(&Operand::Scalar { code, .. }) = src.first()
                            && let Some(lo) = pinst.read(Reg::S(code))
                            && in_init.contains(&lo)
                            && pair_intact(lo, if self.p.wave64 { pinst.read(Reg::S(code + 1)) } else { None })
                        {
                            for &(r, wv) in &pinst.writes {
                                if matches!(r, Reg::S(c) if c != EXEC + 1) {
                                    in_init.insert(wv);
                                    sym.insert(wv, Bool::TRUE);
                                }
                            }
                        }
                    }
                }
                let mut p_cond = Bool::FALSE;
                let mut aborted = false;
                for &b in &mid_blocks {
                    if b != dom_blk {
                        for ph in &self.p.blocks[b].phis {
                            let Reg::S(c) = ph.reg else { continue };
                            if self.p.wave64 && c % 2 != 0 {
                                continue;
                            }
                            let hi_ph = if self.p.wave64 {
                                self.p.blocks[b].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                            } else {
                                None
                            };
                            let mut all_in = true;
                            let mut acc = Bool::FALSE;
                            for (n, &a) in ph.args.iter().enumerate() {
                                let q = self.p.blocks[b].preds[n];
                                if self.index[q] == usize::MAX {
                                    continue;
                                }
                                // On the taken edge of `s_cbranch_execz`, `EXEC` is 0.
                                let execz_taken = ph.reg == Reg::S(EXEC)
                                    && self.incoming[b][n].1
                                    && self.p.blocks[q].insts.last().is_some_and(|t| t.name() == "s_cbranch_execz")
                                    && matches!(self.p.blocks[q].exit, Exit::Branch { taken, .. } if taken == b);
                                if execz_taken {
                                    continue;
                                }
                                let intact = !self.p.wave64
                                    || hi_ph.is_some_and(|hp| pair_intact(a, Some(hp.args[n])));
                                if !intact || !in_init.contains(&a) {
                                    all_in = false;
                                }
                                let am = if intact {
                                    sym.get(&a).copied().unwrap_or(Bool::TRUE)
                                } else {
                                    Bool::TRUE
                                };
                                acc = self.b.or(acc, am);
                            }
                            if all_in {
                                in_init.insert(ph.value);
                            }
                            sym.insert(ph.value, acc);
                        }
                    }
                    let start = if b == dom_blk { dom_i + 1 } else { 0 };
                    let end = if b == cb { ci } else { self.p.blocks[b].insts.len() };
                    for i in start..end {
                        let min_inst = &self.p.blocks[b].insts[i];
                        // First check writes to `Reg::V(vr)`.
                        if min_inst.write(Reg::V(vr)).is_some()
                            && !is_non_matching_reset(min_inst, vr, target_k, eq)
                        {
                            if self.full_wave_write[b][i] || min_inst.name() == "v_writelane_b32" {
                                aborted = true;
                                break;
                            }
                            let wm = min_inst
                                .read(Reg::S(EXEC))
                                .filter(|&ev| {
                                    pair_intact(
                                        ev,
                                        if self.p.wave64 { min_inst.read(Reg::S(EXEC + 1)) } else { None },
                                    )
                                })
                                .and_then(|ev| sym.get(&ev).copied())
                                .unwrap_or(Bool::TRUE);
                            p_cond = self.b.or(p_cond, wm);
                            if p_cond == Bool::TRUE || self.b.overflowed() {
                                aborted = true;
                                break;
                            }
                        }
                        // Update symbolic `in_init` and `sym` for scalar mask ops.
                        let name = min_inst.name();
                        let exec_read = min_inst.read(Reg::S(EXEC)).filter(|&ev| {
                            pair_intact(
                                ev,
                                if self.p.wave64 { min_inst.read(Reg::S(EXEC + 1)) } else { None },
                            )
                        });
                        let exec_in = exec_read.is_some_and(|ev| in_init.contains(&ev));
                        let exec_sym = exec_read.and_then(|ev| sym.get(&ev).copied()).unwrap_or(Bool::TRUE);
                        let op_in = |op: &Operand, set: &HashSet<Value>| -> bool {
                            match *op {
                                Operand::Const(128) | Operand::Literal(0) => true,
                                Operand::Scalar { code, .. } => {
                                    let Some(lo) = min_inst.read(Reg::S(code)) else { return false };
                                    let hi = if self.p.wave64 { min_inst.read(Reg::S(code + 1)) } else { None };
                                    set.contains(&lo) && pair_intact(lo, hi)
                                }
                                _ => false,
                            }
                        };
                        let op_sym = |this: &mut Lanes, op: &Operand| -> Bool {
                            match *op {
                                Operand::Const(128) | Operand::Literal(0) => Bool::FALSE,
                                Operand::Scalar { code, .. } => {
                                    let Some(lo) = min_inst.read(Reg::S(code)) else { return Bool::TRUE };
                                    let hi = if this.p.wave64 { min_inst.read(Reg::S(code + 1)) } else { None };
                                    if !pair_intact(lo, hi) {
                                        return Bool::TRUE;
                                    }
                                    if let Some(&m) = sym.get(&lo) {
                                        m
                                    } else {
                                        raw_scalar_mask(this, &def_of, &pair_intact, lo, 0, &mut HashSet::new())
                                    }
                                }
                                _ => Bool::TRUE,
                            }
                        };
                        if name.starts_with("v_cmpx") {
                            if let Some(wv) = min_inst.write(Reg::S(EXEC)) {
                                if exec_in {
                                    in_init.insert(wv);
                                }
                                let atom = self.b.var(Atom::Lane(wv)).unwrap_or(Bool::TRUE);
                                let m = self.b.and(exec_sym, atom);
                                sym.insert(wv, m);
                            }
                        } else if name.starts_with("v_cmp") {
                            if let Fields::Valu(fv) = &min_inst.fields
                                && let Some(Operand::Scalar { code, .. }) = fv.dst
                                && let Some(wv) = min_inst.write(Reg::S(code))
                            {
                                if exec_in {
                                    in_init.insert(wv);
                                }
                                let atom = self.b.var(Atom::Lane(wv)).unwrap_or(Bool::TRUE);
                                let m = self.b.and(exec_sym, atom);
                                sym.insert(wv, m);
                            }
                        } else if mask_width_ok(name)
                            && let Fields::Sop { src, .. } = &min_inst.fields
                        {
                            let s0_in = src.first().is_some_and(|op| op_in(op, &in_init));
                            let s1_in = src.get(1).is_some_and(|op| op_in(op, &in_init));
                            let s0_m = src.first().map_or(Bool::TRUE, |op| op_sym(self, op));
                            let s1_m = src.get(1).map_or(Bool::TRUE, |op| op_sym(self, op));
                            for &(r, wv) in &min_inst.writes {
                                let Reg::S(c) = r else { continue };
                                if self.p.wave64 && c == EXEC + 1 {
                                    continue;
                                }
                                let is_exec = c == EXEC;
                                let (res_in, res_m) = match name {
                                    "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                                        if is_exec {
                                            (exec_in || s0_in, self.b.and(exec_sym, s0_m))
                                        } else {
                                            (exec_in, exec_sym)
                                        }
                                    }
                                    "s_andn1_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                                        (exec_in, exec_sym)
                                    }
                                    "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => {
                                        if is_exec { (s0_in, s0_m) } else { (exec_in, exec_sym) }
                                    }
                                    "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => (s0_in, s0_m),
                                    "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                                        if is_exec {
                                            (exec_in && s0_in, self.b.or(exec_sym, s0_m))
                                        } else {
                                            (exec_in, exec_sym)
                                        }
                                    }
                                    "s_and_b32" | "s_and_b64" => (s0_in || s1_in, self.b.and(s0_m, s1_m)),
                                    "s_andn2_b32" | "s_andn2_b64" => (s0_in, s0_m),
                                    "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                                        (s0_in && s1_in, self.b.or(s0_m, s1_m))
                                    }
                                    "s_mov_b32" | "s_mov_b64" => (s0_in, s0_m),
                                    _ => (false, Bool::TRUE),
                                };
                                if res_in {
                                    in_init.insert(wv);
                                }
                                sym.insert(wv, res_m);
                            }
                        }
                    }
                    if aborted || self.b.overflowed() {
                        break;
                    }
                }
                if aborted || self.b.overflowed() || (!init_full_wave && !in_init.contains(&ev_cmp)) {
                    continue;
                }
                let p_cond = self.forget_walks(p_cond);
                if self.b.overflowed()
                    || p_cond == Bool::TRUE
                    || self.b.implies(cmp_var, p_cond)
                {
                    continue;
                }
                // Verify every atom in `p_cond` is non-circular, outside walks, born at or
                // before `cb`, and lives in the same or outer loop nesting as `cb`.
                let atoms_ok = self.b.support(p_cond).into_iter().all(|atom| {
                    if atom == Atom::Lane(mask_lo) {
                        return false;
                    }
                    atom.values().all(|av| match self.defs.get(&av) {
                        Some(&d) => {
                            self.index[d] != usize::MAX
                                && self.index[d] <= self.index[cb]
                                && self.walk_of[d].is_none()
                                && self.left(d, None, cb).is_empty()
                        }
                        None => true,
                    })
                });
                if !atoms_ok {
                    continue;
                }
                let narrowed = self.b.and(cmp_var, p_cond);
                if self.b.overflowed() || narrowed == cmp_var {
                    continue;
                }
                let mut cache: HashMap<Bool, Bool> = HashMap::new();
                let mut subst = |b: &mut Bools, x: Bool| -> Bool {
                    if x == Bool::FALSE || x == Bool::TRUE {
                        return x;
                    }
                    *cache.entry(x).or_insert_with(|| b.compose(x, cmp_var, narrowed))
                };
                for r in &mut self.reach {
                    *r = subst(&mut self.b, *r);
                }
                for block_g in &mut self.guards {
                    for g in block_g.iter_mut().flatten() {
                        *g = subst(&mut self.b, *g);
                    }
                }
                for w in self.when.iter_mut().flatten() {
                    *w = subst(&mut self.b, *w);
                }
                for block_j in &mut self.joins {
                    for (_, brought) in block_j {
                        for f in brought {
                            *f = subst(&mut self.b, *f);
                        }
                    }
                }
                for em in self.exec_masks.values_mut() {
                    *em = subst(&mut self.b, *em);
                }
            }
        }
    }

    fn dominates(&self, a: usize, mut b: usize) -> bool {
        while b != a {
            match self.idom[b] {
                Some(d) => b = d,
                None => return false,
            }
        }
        true
    }

    fn pair_intact_exec(&self, lo: Value, hi: Option<Value>) -> bool {
        if !self.p.wave64 {
            return true;
        }
        let Some(hi) = hi else { return false };
        match (self.scalar_def_site.get(&lo), self.scalar_def_site.get(&hi)) {
            (Some(&(b1, i1, w1)), Some(&(b2, i2, w2))) => w1 && w2 && b1 == b2 && i1 == i2,
            (None, None) => true,
            _ => false,
        }
    }

    /// Pure syntactic proof that a non-preserving write of `r` in block `b` under hardware
    /// `EXEC = ev_w` overwrites every lane active at every per-lane read of `r` in block `at`
    /// (`at != b`, `at != ANYWHERE`, `at != TOP_LANE`). Zero reliance on `st.masks` or `reach`.
    fn exec_sub_covers(
        &mut self,
        b: usize,
        ev_w: Value,
        ev_w_hi: Option<Value>,
        at: usize,
        r: Reg,
        skip: &dyn Fn(&Inst, Reg) -> bool,
    ) -> bool {
        if self.walk_of[b].is_some() || !self.pair_intact_exec(ev_w, ev_w_hi) {
            return false;
        }
        // Find the unique exact-equality SSA root of `ev_w` across `s_mov`, `*_saveexec`
        // saved-dst copies (excluding `EXEC` and `SCC`), and loop-invariant phis (e.g. a walk
        // loop that saves/restores `EXEC` on every iteration, leaving exit `EXEC == pre_walk_EXEC`).
        let ev_loops: Vec<usize> = self
            .defs
            .get(&ev_w)
            .map(|&db| self.within[db].clone())
            .unwrap_or_default();
        let mov_name = if self.p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
        let save_names: &[&str] = if self.p.wave64 {
            &["s_and_saveexec_b64", "s_or_saveexec_b64", "s_andn1_saveexec_b64", "s_andn2_saveexec_b64"]
        } else {
            &["s_and_saveexec_b32", "s_or_saveexec_b32", "s_andn1_saveexec_b32", "s_andn2_saveexec_b32"]
        };
        let eq_root: Option<Value> = {
            let mut visited: HashSet<Value> = HashSet::new();
            let mut stack: Vec<Value> = vec![ev_w];
            let mut root: Option<Value> = None;
            let mut eq_ok = true;
            while let Some(cur) = stack.pop() {
                if !visited.insert(cur) {
                    continue;
                }
                if visited.len() > 32 {
                    eq_ok = false;
                    break;
                }
                let Some(&db) = self.defs.get(&cur) else {
                    match root {
                        None => root = Some(cur),
                        Some(prev) if prev == cur => {}
                        _ => {
                            eq_ok = false;
                            break;
                        }
                    }
                    continue;
                };
                if let Some(ph) = self.p.blocks[db].phis.iter().find(|ph| ph.value == cur) {
                    let hi_ph = if self.p.wave64
                        && let Reg::S(c) = ph.reg
                    {
                        self.p.blocks[db].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                    } else {
                        None
                    };
                    let mut saw_arg = false;
                    for (n, &a) in ph.args.iter().enumerate() {
                        let q = self.p.blocks[db].preds[n];
                        if self.index[q] == usize::MAX {
                            continue;
                        }
                        saw_arg = true;
                        if self.p.wave64
                            && !hi_ph.is_some_and(|hp| self.pair_intact_exec(a, Some(hp.args[n])))
                        {
                            eq_ok = false;
                            break;
                        }
                        stack.push(a);
                    }
                    if !saw_arg || !eq_ok {
                        eq_ok = false;
                        break;
                    }
                    continue;
                }
                let step = self.p.blocks[db]
                    .insts
                    .iter()
                    .find(|inst| inst.writes.iter().any(|&(_, wv)| wv == cur))
                    .and_then(|def| {
                        if def.name() == mov_name
                            && let Fields::Sop { src, .. } = &def.fields
                            && let Some(&Operand::Scalar { code, .. }) = src.first()
                            && let Some(lo) = def.read(Reg::S(code))
                        {
                            let hi = if self.p.wave64 { def.read(Reg::S(code + 1)) } else { None };
                            self.pair_intact_exec(lo, hi).then_some(lo)
                        } else if save_names.contains(&def.name())
                            && let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } = &def.fields
                            && *code != EXEC
                            && (!self.p.wave64 || *code != EXEC + 1)
                            && def.write(Reg::S(*code)) == Some(cur)
                            && let Some(lo) = def.read(Reg::S(EXEC))
                        {
                            let hi = if self.p.wave64 { def.read(Reg::S(EXEC + 1)) } else { None };
                            self.pair_intact_exec(lo, hi).then_some(lo)
                        } else {
                            None
                        }
                    });
                if let Some(next) = step {
                    stack.push(next);
                } else {
                    match root {
                        None => root = Some(cur),
                        Some(prev) if prev == cur => {}
                        _ => {
                            eq_ok = false;
                            break;
                        }
                    }
                }
            }
            if eq_ok
                && let Some(rval) = root
                && self
                    .defs
                    .get(&rval)
                    .is_none_or(|&rb| self.within[rb].iter().all(|h| ev_loops.contains(h)))
            {
                Some(rval)
            } else {
                None
            }
        };
        // Prevent cross-iteration aliasing for EVERY loop `h` enclosing `b`: unless `at` is
        // inside `h` and `b` dominates `at` (guaranteeing same-iteration execution of `b` before
        // `at`), `ev_w` (or its exact-equality root `eq_root`) must be defined outside `h` so its
        // hardware bitmask is invariant across iterations of `h`.
        for &h in &self.within[b] {
            if !(self.within[at].contains(&h) && self.dominates(b, at)) {
                let in_h = |v: Value| {
                    self.defs
                        .get(&v)
                        .is_some_and(|&db| self.index[db] != usize::MAX && self.loops[&h][self.index[db]])
                };
                if in_h(ev_w) && eq_root.is_none_or(in_h) {
                    return false;
                }
            }
        }
        if !self.exec_sub_cache.contains_key(&(b, ev_w)) {
            let mut sub: HashSet<Value> = HashSet::new();
            let mut seeds: HashSet<Value> = HashSet::from([ev_w]);
            if let Some(rval) = eq_root {
                seeds.insert(rval);
            }
            sub.extend(seeds.iter().copied());
            let mask_width_ok = |name: &str| {
                if self.p.wave64 {
                    name.ends_with("_b64")
                } else {
                    name.ends_with("_b32")
                }
            };
            // Never trace deleted walk-internal instructions (`self.walk_of[blk].is_some()`) into
            // `sub`; walk exits preserve entry `EXEC` via `exec_kept`, checked explicitly below.
            let reached_blocks: Vec<usize> = (0..self.p.blocks.len())
                .filter(|&blk| self.index[blk] != usize::MAX && self.walk_of[blk].is_none())
                .collect();
            let walk_entry_in_sub = |wk: usize, cur_sub: &HashSet<Value>| -> bool {
                let Some(e_wk) = self.walk_entries.get(wk).copied().flatten() else {
                    return false;
                };
                let w_set = &self.walk_sets[wk];
                let in_w = |q: usize| {
                    self.index[q] != usize::MAX && w_set.get(self.index[q]).copied().unwrap_or(false)
                };
                if let Some(ph) = self.p.blocks[e_wk].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                    let hi_ph = if self.p.wave64 {
                        self.p.blocks[e_wk].phis.iter().find(|p2| p2.reg == Reg::S(EXEC + 1))
                    } else {
                        None
                    };
                    let mut saw_out = false;
                    let all_ok = ph.args.iter().enumerate().all(|(n, &a)| {
                        let q = self.p.blocks[e_wk].preds[n];
                        if in_w(q) || self.index[q] == usize::MAX {
                            return true;
                        }
                        saw_out = true;
                        cur_sub.contains(&a)
                            && (!self.p.wave64 || hi_ph.is_some_and(|hp| self.pair_intact_exec(a, Some(hp.args[n]))))
                    });
                    saw_out && all_ok
                } else {
                    self.p.blocks[e_wk]
                        .insts
                        .iter()
                        .find_map(|inst| {
                            if let Some(ev) = inst.read(Reg::S(EXEC)) {
                                let hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                                Some(cur_sub.contains(&ev) && self.pair_intact_exec(ev, hi))
                            } else if inst.write(Reg::S(EXEC)).is_some()
                                || (self.p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some())
                            {
                                Some(false)
                            } else {
                                None
                            }
                        })
                        .unwrap_or(false)
                }
            };
            // Optimistically add scalar phis (excluding headers of loops enclosing `b`) and
            // width-matching mask-preserving ops, then compute the greatest fixed point.
            for &blk in &reached_blocks {
                let enclosing_hdr = self.loops.contains_key(&blk) && self.within[b].contains(&blk);
                if !enclosing_hdr {
                    for ph in &self.p.blocks[blk].phis {
                        if matches!(ph.reg, Reg::S(_)) {
                            sub.insert(ph.value);
                        }
                    }
                }
                for inst in &self.p.blocks[blk].insts {
                    let name = inst.name();
                    let preserving = name.starts_with("v_cmpx")
                        || name.starts_with("v_cmp")
                        || (mask_width_ok(name)
                            && matches!(
                                name,
                                "s_and_saveexec_b32"
                                    | "s_and_saveexec_b64"
                                    | "s_andn1_saveexec_b32"
                                    | "s_andn1_saveexec_b64"
                                    | "s_andn2_saveexec_b32"
                                    | "s_andn2_saveexec_b64"
                                    | "s_andn1_wrexec_b32"
                                    | "s_andn1_wrexec_b64"
                                    | "s_andn2_wrexec_b32"
                                    | "s_andn2_wrexec_b64"
                                    | "s_or_saveexec_b32"
                                    | "s_or_saveexec_b64"
                                    | "s_and_b32"
                                    | "s_and_b64"
                                    | "s_andn2_b32"
                                    | "s_andn2_b64"
                                    | "s_or_b32"
                                    | "s_or_b64"
                                    | "s_xor_b32"
                                    | "s_xor_b64"
                                    | "s_cselect_b32"
                                    | "s_cselect_b64"
                                    | "s_mov_b32"
                                    | "s_mov_b64"
                            ));
                    if preserving {
                        for &(sr, wv) in &inst.writes {
                            if matches!(sr, Reg::S(_)) {
                                sub.insert(wv);
                            }
                        }
                    }
                }
            }
            let op_in = |inst: &Inst, op: &Operand, set: &HashSet<Value>| -> bool {
                match *op {
                    Operand::Const(128) | Operand::Literal(0) => true,
                    Operand::Scalar { code, .. } => {
                        let Some(lo) = inst.read(Reg::S(code)) else { return false };
                        let hi = if self.p.wave64 { inst.read(Reg::S(code + 1)) } else { None };
                        set.contains(&lo) && self.pair_intact_exec(lo, hi)
                    }
                    _ => false,
                }
            };
            let mut changed = true;
            while changed {
                changed = false;
                for &blk in &reached_blocks {
                    for ph in &self.p.blocks[blk].phis {
                        if !sub.contains(&ph.value) || seeds.contains(&ph.value) {
                            continue;
                        }
                        let hi_phi = if self.p.wave64
                            && let Reg::S(c) = ph.reg
                        {
                            self.p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                        } else {
                            None
                        };
                        let ok = !ph.args.is_empty()
                            && ph.args.iter().enumerate().all(|(n, a)| {
                                let q = self.p.blocks[blk].preds[n];
                                if self.index[q] == usize::MAX {
                                    return true;
                                }
                                let execz_taken = ph.reg == Reg::S(EXEC)
                                    && self.incoming[blk][n].1
                                    && self.p.blocks[q].insts.last().is_some_and(|t| t.name() == "s_cbranch_execz")
                                    && matches!(self.p.blocks[q].exit, Exit::Branch { taken, .. } if taken == blk);
                                if execz_taken {
                                    return true;
                                }
                                if ph.reg == Reg::S(EXEC)
                                    && let Some(wk) = self.walk_of[q]
                                {
                                    return walk_entry_in_sub(wk, &sub);
                                }
                                if !sub.contains(a) {
                                    return false;
                                }
                                if self.p.wave64 && matches!(ph.reg, Reg::S(_)) {
                                    hi_phi.is_some_and(|hp| self.pair_intact_exec(*a, Some(hp.args[n])))
                                } else {
                                    true
                                }
                            });
                        if !ok {
                            changed |= sub.remove(&ph.value);
                        }
                    }
                    for inst in &self.p.blocks[blk].insts {
                        let name = inst.name();
                        let exec_in = inst.read(Reg::S(EXEC)).is_some_and(|ev| {
                            let hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                            if !self.pair_intact_exec(ev, hi) {
                                return false;
                            }
                            if sub.contains(&ev) {
                                true
                            } else if let Some(&db) = self.defs.get(&ev)
                                && let Some(wk) = self.walk_of[db]
                            {
                                // `blk` is outside all walks; an `EXEC` exiting Walk `wk` equals `EXEC_at_E_wk` (`exec_kept`).
                                walk_entry_in_sub(wk, &sub)
                            } else {
                                false
                            }
                        });
                        for &(sr, wv) in &inst.writes {
                            if !matches!(sr, Reg::S(_)) || !sub.contains(&wv) || seeds.contains(&wv) {
                                continue;
                            }
                            let ok = if name.starts_with("v_cmpx") {
                                sr == Reg::S(EXEC) && exec_in
                            } else if name.starts_with("v_cmp") {
                                exec_in
                                    && matches!(
                                        &inst.fields,
                                        Fields::Valu(v) if matches!(v.dst, Some(Operand::Scalar { code, .. }) if Reg::S(code) == sr)
                                    )
                            } else if let Fields::Sop { src, .. } = &inst.fields
                                && mask_width_ok(name)
                            {
                                let is_exec = sr == Reg::S(EXEC);
                                let is_exec_hi = sr == Reg::S(EXEC + 1);
                                match name {
                                    "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                                        if is_exec {
                                            exec_in || src.first().is_some_and(|op| op_in(inst, op, &sub))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_andn1_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                                        !is_exec_hi && exec_in
                                    }
                                    "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => {
                                        if is_exec {
                                            src.first().is_some_and(|op| op_in(inst, op, &sub))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub))
                                    }
                                    "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                                        if is_exec {
                                            exec_in && src.first().is_some_and(|op| op_in(inst, op, &sub))
                                        } else {
                                            !is_exec_hi && exec_in
                                        }
                                    }
                                    "s_and_b32" | "s_and_b64" => {
                                        !is_exec_hi && src.iter().any(|op| op_in(inst, op, &sub))
                                    }
                                    "s_andn2_b32" | "s_andn2_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub))
                                    }
                                    "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                                        !is_exec_hi
                                            && src.len() >= 2
                                            && op_in(inst, &src[0], &sub)
                                            && op_in(inst, &src[1], &sub)
                                    }
                                    "s_mov_b32" | "s_mov_b64" => {
                                        !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub))
                                    }
                                    _ => false,
                                }
                            } else {
                                false
                            };
                            if !ok {
                                changed |= sub.remove(&wv);
                            }
                        }
                    }
                }
            }
            self.exec_sub_cache.insert((b, ev_w), sub);
        }
        let sub = &self.exec_sub_cache[&(b, ev_w)];
        let walk_entry_ok = |wk: usize| -> bool {
            let Some(e_wk) = self.walk_entries.get(wk).copied().flatten() else {
                return false;
            };
            let w_set = &self.walk_sets[wk];
            let in_w = |q: usize| {
                self.index[q] != usize::MAX && w_set.get(self.index[q]).copied().unwrap_or(false)
            };
            if let Some(ph) = self.p.blocks[e_wk].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                let hi_ph = if self.p.wave64 {
                    self.p.blocks[e_wk].phis.iter().find(|p2| p2.reg == Reg::S(EXEC + 1))
                } else {
                    None
                };
                let mut saw_out = false;
                let all_ok = ph.args.iter().enumerate().all(|(n, &a)| {
                    let q = self.p.blocks[e_wk].preds[n];
                    if in_w(q) || self.index[q] == usize::MAX {
                        return true;
                    }
                    saw_out = true;
                    sub.contains(&a)
                        && (!self.p.wave64 || hi_ph.is_some_and(|hp| self.pair_intact_exec(a, Some(hp.args[n]))))
                });
                saw_out && all_ok
            } else {
                self.p.blocks[e_wk]
                    .insts
                    .iter()
                    .find_map(|inst| {
                        if let Some(ev) = inst.read(Reg::S(EXEC)) {
                            let hi = if self.p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                            Some(sub.contains(&ev) && self.pair_intact_exec(ev, hi))
                        } else if inst.write(Reg::S(EXEC)).is_some()
                            || (self.p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some())
                        {
                            Some(false)
                        } else {
                            None
                        }
                    })
                    .unwrap_or(false)
            }
        };
        if let Some(wk) = self.walk_of[at] {
            // `at` is inside Walk `wk`: only allow killing at the walk's entry block `E_wk` when
            // `EXEC` entering `E_wk` is `<= ev_w` (never inspect deleted in-walk narrowed `EXEC`
            // on candidate body blocks `at != E_wk`).
            let Some(e_wk) = self.walk_entries.get(wk).copied().flatten() else {
                return false;
            };
            return at == e_wk && walk_entry_ok(wk);
        }
        let mut saw_inst_read = false;
        for (j, rinst) in self.p.blocks[at].insts.iter().enumerate() {
            if !reads_of(self.p, rinst).contains(&r) || skip(rinst, r) {
                continue;
            }
            if !self.active_readlanes.contains_key(&(at, j)) && cross_lane_inactive(rinst) {
                continue;
            }
            saw_inst_read = true;
            let Some(ev_r) = rinst.read(Reg::S(EXEC)) else { return false };
            let ev_r_hi = if self.p.wave64 { rinst.read(Reg::S(EXEC + 1)) } else { None };
            if !self.pair_intact_exec(ev_r, ev_r_hi) {
                return false;
            }
            let covered = sub.contains(&ev_r)
                || self
                    .defs
                    .get(&ev_r)
                    .and_then(|&db| self.walk_of[db])
                    .is_some_and(&walk_entry_ok);
            if !covered {
                return false;
            }
        }
        saw_inst_read
    }

    /// `c` with the atoms born in any walk forgotten.
    fn forget_walks(&mut self, c: Bool) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let walks = &self.walk_sets;
        self.b.forget_where(c, &|i| walks.iter().any(|w| w.get(i).copied().unwrap_or(false)))
    }

    fn or(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.or(a, c)
    }

    fn and(&mut self, a: Bool, c: Bool) -> Bool {
        self.b.and(a, c)
    }

    fn not(&mut self, a: Bool) -> Bool {
        self.b.not(a)
    }

    /// What holds in a lane that leaves block `q` over its taken edge (`taken`) or the other.
    fn edge(&mut self, q: usize, taken: bool) -> Bool {
        match (self.when[q], self.p.blocks[q].exit) {
            (Some(w), Exit::Branch { taken: t, not_taken: nt }) if t != nt => {
                if taken {
                    w
                } else {
                    self.b.not(w)
                }
            }
            _ => Bool::TRUE,
        }
    }

    /// `c` with the atoms born in the loops of `headers` forgotten.
    fn forget_loops(&mut self, c: Bool, headers: &[usize]) -> Bool {
        if headers.is_empty() || c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let loops = &self.loops;
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| headers.iter().any(|h| inside(h, i)))
    }

    /// `c` with the atoms born in site `k`'s walk, and in the loops of `headers`, forgotten.
    fn forget_walk(&mut self, c: Bool, k: usize, headers: &[usize]) -> Bool {
        if c == Bool::FALSE || c == Bool::TRUE {
            return c;
        }
        let (loops, walk) = (&self.loops, &self.walk_sets[k]);
        let inside = |h: &usize, i: usize| loops.get(h).is_some_and(|set| set.get(i).copied().unwrap_or(false));
        self.b.forget_where(c, &|i| walk.get(i).copied().unwrap_or(false) || headers.iter().any(|h| inside(h, i)))
    }

    /// The headers of the loops holding `from` or `also` and not `to`.
    fn left(&self, from: usize, also: Option<usize>, to: usize) -> Vec<usize> {
        let mut hs: Vec<usize> = self.within[from].iter().chain(also.map_or(&[][..], |d| &self.within[d][..])).copied().collect();
        hs.retain(|h| !self.within[to].contains(h));
        hs.sort_unstable();
        hs.dedup();
        hs
    }

    /// Backwards over the edge into block `s` from its `n`-th predecessor: of the lanes at
    /// that predecessor's end, those that go to `s` and for which `c` then holds at `s`.
    fn carry_back(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        let c = self.carry_back_anywhere(c, s, n);
        let e = self.edge(q, taken);
        self.b.and(c, e)
    }

    /// Backwards over edge `q -> s` for a cross-lane read ([`ANYWHERE`]): for a wave/lane
    /// branch, another lane may have taken `q -> s` while the read lane did not, so the edge
    /// predicate is NOT intersected. For a purely uniform scalar forward branch (`uniform_branch`),
    /// every lane in the wave takes the same edge, so the uniform edge predicate holds for all
    /// lanes when it has no walk or enclosing-loop atoms.
    fn carry_back_anywhere(&mut self, c: Bool, s: usize, n: usize) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        let mut c = if c == Bool::TRUE {
            c
        } else if self.index[s] <= self.index[q] {
            self.forget_loops(c, &[s])
        } else {
            let mut c = c;
            for k in 0..self.joins[s].len() {
                let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
                c = self.b.compose(c, var, f);
            }
            if self.loops.contains_key(&s) { self.forget_loops(c, &[s]) } else { c }
        };
        if self.uniform_branch[q] && self.index[s] > self.index[q] {
            let e = self.edge(q, taken);
            let within_q = self.within[q].clone();
            let clean = self.forget_walks(e) == e
                && (within_q.is_empty() || self.forget_loops(e, &within_q) == e);
            if clean {
                c = self.b.and(c, e);
            }
        }
        c
    }

    /// Forwards over the same edge: of the lanes at the predecessor's end in which `c` holds
    /// (about a value defined in block `d`), those that arrive at `s` over it.
    fn carry_fwd(&mut self, c: Bool, s: usize, n: usize, d: Option<usize>) -> Bool {
        if c == Bool::FALSE {
            return c;
        }
        let (q, taken) = self.incoming[s][n];
        // Out of a walk, which the query replaces: what the walk's code says is gone.
        if let Some(k) = self.walk_of[q].filter(|&k| self.walk_of[s] != Some(k)) {
            let out = self.left(q, d, s);
            return self.forget_walk(c, k, &out);
        }
        let e = self.edge(q, taken);
        let c = self.b.and(c, e);
        let reach = self.reach[q];
        let c = self.b.and(c, reach);
        if self.index[s] <= self.index[q] {
            // into the next pass
            return self.forget_loops(c, &[s]);
        }
        let out = self.left(q, d, s);
        let mut c = self.forget_loops(c, &out);
        for k in 0..self.joins[s].len() {
            let (var, f) = (self.joins[s][k].0, self.joins[s][k].1[n]);
            let differ = self.b.xor(var, f);
            let same = self.b.not(differ);
            c = self.b.and(c, same);
        }
        c
    }

    /// `c`, which says in which lanes value `v` is so, where block `u` reads `v`: out of the
    /// loops holding its definition and not `u`.
    fn at_use(&mut self, c: Bool, v: Value, u: usize) -> Bool {
        match self.defs.get(&v) {
            Some(&d) if c != Bool::FALSE => {
                let out = self.left(d, None, u);
                self.forget_loops(c, &out)
            }
            _ => c,
        }
    }

    /// Whether some lane can run instruction `i` of block `blk` with `c` holding.
    fn runs(&mut self, blk: usize, i: usize, c: Bool) -> bool {
        if c == Bool::FALSE {
            return false;
        }
        let mut all = vec![(self.reach[blk], true), (c, true)];
        all.extend(self.guards[blk][i].map(|g| (g, true)));
        self.b.meet(&all)
    }

    /// The lanes in which what `inst` writes to `r` (block `blk`, index `i`) carries what
    /// `of` follows, where its new value carries it in `new`: a vector write under a guard is
    /// a choice per lane, the new value in the guard's lanes and the old one in the others;
    /// a write that keeps part of the old value or adds into it ([`old_reads`]) carries the
    /// old value in every lane. Only lanes that reach the block hold what it writes.
    fn written(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, i: usize, r: Reg, new: Bool) -> Bool {
        let old = |s: &mut Self| match inst.read(r).and_then(|v| of.get(&v).map(|&c| (v, c))) {
            Some((v, c)) => s.at_use(c, v, blk),
            None => Bool::FALSE,
        };
        let c = match self.guards[blk][i] {
            _ if old_reads(inst).contains(&r) => {
                let old = old(self);
                self.b.or(new, old)
            }
            Some(g) if matches!(r, Reg::V(_)) => {
                let old = old(self);
                let ran = self.b.and(g, new);
                let ng = self.b.not(g);
                let kept = self.b.and(ng, old);
                self.b.or(ran, kept)
            }
            _ => new,
        };
        let reach = self.reach[blk];
        self.b.and(c, reach)
    }

    /// The lanes in which the registers `data` that `inst` (in block `blk`) reads carry what
    /// `of` follows. An instruction that reads other lanes' registers carries it in every
    /// lane if any lane's does.
    fn sources(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, data: &[Reg]) -> Bool {
        let mut c = Bool::FALSE;
        for &(r, v) in &inst.reads {
            if let Some(&x) = of.get(&v).filter(|_| data.contains(&r)) {
                let x = self.at_use(x, v, blk);
                c = self.b.or(c, x);
            }
        }
        if c != Bool::FALSE && other_lanes(inst, &self.own) { Bool::TRUE } else { c }
    }

    /// The registers among `operands` through which `inst` (in block `blk`) reads a value
    /// `of` gives, each with the lanes in which it does: the lanes `of` gives where `inst`
    /// reads its own lane's register, every lane where it reads other lanes' (a read
    /// across lanes is a read in any lane).
    fn used(&mut self, of: &HashMap<Value, Bool>, inst: &Inst, blk: usize, operands: &[Reg]) -> Vec<(Reg, Bool)> {
        let anywhere = other_lanes(inst, &self.own);
        let mut out = Vec::new();
        for &(r, v) in inst.reads.iter().filter(|(r, _)| operands.contains(r)) {
            if let Some(&c) = of.get(&v).filter(|&&c| c != Bool::FALSE) {
                out.push((r, if anywhere { Bool::TRUE } else { self.at_use(c, v, blk) }));
            }
        }
        out
    }

    /// The lanes in which phi `ph` of block `blk` carries what `of` follows.
    fn phi(&mut self, of: &HashMap<Value, Bool>, blk: usize, ph: &crate::ir::Phi) -> Bool {
        let skip_entry = self.dead_loop_entry_phis.contains(&ph.value);
        let mut c = Bool::FALSE;
        for (n, a) in ph.args.iter().enumerate() {
            if skip_entry {
                let q = self.incoming[blk][n].0;
                if self.index[q] < self.index[blk] {
                    continue;
                }
            }
            if let Some(&x) = of.get(a) {
                let d = self.defs.get(a).copied();
                let x = self.carry_fwd(x, blk, n, d);
                c = self.b.or(c, x);
            }
        }
        c
    }
}

/// Identifies natural-loop header VGPR phis whose pre-loop entry-edge value is provably
/// dead: a scalar induction variable initialized to a constant on every loop entry edge
/// forces a dominating `v_cndmask_b32 dst, ph, new_val, mask` with `mask == EXEC` on
/// iteration 0 before any other read of `ph`, before any back-edge latch, and before any
/// loop exit.
fn compute_dead_loop_entry_phis(
    p: &Program,
    loops: &HashMap<usize, Vec<bool>>,
    index: &[usize],
    guards: &[Vec<Option<Bool>>],
) -> HashSet<Value> {
    let mut dead = HashSet::new();
    if loops.is_empty() {
        return dead;
    }
    let n = p.blocks.len();
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; n];
    for (pos, &b) in order.iter().enumerate() {
        rpo[b] = pos;
    }
    let idom = compute_idom(p, &order, &rpo);
    let dominates = |a: usize, mut b: usize| -> bool {
        while b != a {
            match idom[b] {
                Some(d) => b = d,
                None => return false,
            }
        }
        true
    };
    let mut def_inst: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, v) in &inst.writes {
                def_inst.insert(v, (b, i));
            }
        }
    }

    for (&hdr, set) in loops {
        if index[hdr] == usize::MAX || p.blocks[hdr].phis.is_empty() {
            continue;
        }
        let in_loop = |b: usize| index[b] != usize::MAX && set[index[b]];
        // Collect all loop blocks, latches, and loop-exit blocks.
        let mut loop_blocks: Vec<usize> = order.iter().copied().filter(|&b| in_loop(b)).collect();
        if loop_blocks.is_empty() {
            continue;
        }
        let mut must_dom_targets: Vec<usize> = Vec::new();
        for &b in &loop_blocks {
            for s in p.blocks[b].exit.successors() {
                if s == hdr || !in_loop(s) {
                    must_dom_targets.push(b);
                    break;
                }
            }
        }
        if must_dom_targets.is_empty() {
            continue;
        }
        // Dominating spine: blocks in `in_loop` that dominate every latch and every exit block.
        let spine: Vec<usize> = loop_blocks
            .iter()
            .copied()
            .filter(|&b| must_dom_targets.iter().all(|&t| dominates(b, t)))
            .collect();
        if spine.is_empty() {
            continue;
        }

        // Seed iteration-0 scalar constants from SGPR phis at `hdr` whose entry-edge args
        // all resolve to the same compile-time constant, and record their back-edge args so
        // fixed-trip-count single-exit loops (e.g. `s4 = 0..7`) can be simulated across all
        // iterations `0..N` (`N <= 16`).
        let mut cur_hdr_consts: Vec<(Value, u32, Option<Value>)> = Vec::new();
        let latch_block = if must_dom_targets.len() == 1 {
            let lb = must_dom_targets[0];
            match p.blocks[lb].exit {
                Exit::Branch { taken, not_taken }
                    if (taken == hdr && !in_loop(not_taken))
                        || (not_taken == hdr && !in_loop(taken)) =>
                {
                    Some(lb)
                }
                _ => None,
            }
        } else {
            None
        };
        for ph in &p.blocks[hdr].phis {
            let Reg::S(_) = ph.reg else { continue };
            let mut val_opt: Option<u32> = None;
            let mut ok = true;
            let mut saw_entry = false;
            let mut back_arg: Option<Value> = None;
            for (&pred, &arg) in p.blocks[hdr].preds.iter().zip(&ph.args) {
                if in_loop(pred) {
                    if latch_block == Some(pred) {
                        back_arg = Some(arg);
                    }
                    continue;
                }
                saw_entry = true;
                let c = def_inst
                    .get(&arg)
                    .and_then(|&(db, di)| scalar_const_move(&p.blocks[db].insts[di]).map(|(_, c)| c));
                match (val_opt, c) {
                    (_, None) => {
                        ok = false;
                        break;
                    }
                    (None, Some(k)) => val_opt = Some(k),
                    (Some(prev), Some(k)) if prev == k => {}
                    _ => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok && saw_entry && let Some(k) = val_opt {
                cur_hdr_consts.push((ph.value, k, back_arg));
            }
        }
        if cur_hdr_consts.is_empty() {
            continue;
        }

        let eval_op = |inst: &Inst, op: &Operand, consts: &HashMap<Value, u32>| -> Option<u32> {
            if let Some(k) = constant(op) {
                return Some(k);
            }
            if let Operand::Scalar { code, dwords: 1 } = *op {
                let v = inst.read(Reg::S(code))?;
                return consts.get(&v).copied();
            }
            None
        };

        let hdr_phis_v: HashMap<Value, Reg> = p.blocks[hdr]
            .phis
            .iter()
            .filter(|ph| matches!(ph.reg, Reg::V(_)))
            .map(|ph| (ph.value, ph.reg))
            .collect();

        // (phi_v, reg, kill_block, kill_inst, kill_write_v, iteration_index)
        let mut candidate_kills: Vec<(Value, Reg, usize, usize, Value, usize)> = Vec::new();
        let mut seen_kill_phi: HashSet<Value> = HashSet::new();
        let mut finished_cleanly = false;
        const MAX_ITERS: usize = 16;

        for iter in 0..MAX_ITERS {
            let mut iter_consts: HashMap<Value, u32> = HashMap::new();
            for &(pv, val, _) in &cur_hdr_consts {
                iter_consts.insert(pv, val);
            }
            let mut iter_scc: HashMap<Value, bool> = HashMap::new();
            let mut iter_exec_masks: HashSet<Value> = HashSet::new();
            let mut exec_copies: HashSet<Value> = HashSet::new();
            let mut phi_chain: HashMap<Value, (Value, Reg)> = hdr_phis_v
                .iter()
                .map(|(&pv, &r)| (pv, (pv, r)))
                .collect();

            let hdr_exec_phi = p.blocks[hdr].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)).map(|ph| ph.value);
            let mut hdr_exec_vals: HashSet<Value> = HashSet::new();
            if let Some(pv) = hdr_exec_phi {
                hdr_exec_vals.insert(pv);
            }
            let is_hdr_exec = |ev: Value, iter: usize, vals: &HashSet<Value>| -> bool {
                if vals.contains(&ev) {
                    return iter == 0 || hdr_exec_phi.is_none();
                }
                if hdr_exec_phi.is_none()
                    && def_inst.get(&ev).is_none_or(|&(db, _)| !in_loop(db))
                    && !p.blocks.iter().enumerate().any(|(pb, bl)| {
                        in_loop(pb) && bl.phis.iter().any(|ph| ph.value == ev)
                    })
                {
                    return true;
                }
                false
            };

            for &b in &spine {
                if b != hdr {
                    if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                        let all_hdr = ph.args.iter().enumerate().all(|(n, &a)| {
                            let q = p.blocks[b].preds[n];
                            index[q] == usize::MAX || is_hdr_exec(a, iter, &hdr_exec_vals)
                        });
                        if all_hdr {
                            hdr_exec_vals.insert(ph.value);
                        }
                    }
                }
                for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                    let exec_is_hdr = inst
                        .read(Reg::S(EXEC))
                        .is_some_and(|ev| is_hdr_exec(ev, iter, &hdr_exec_vals));
                    match &inst.fields {
                        Fields::Sop { src, imm, .. } => {
                            let name = inst.name();
                            if matches!(name, "s_mov_b32")
                                && !p.wave64
                                && src.len() == 1
                                && let Some((wr, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                            {
                                let is_exec = match src[0] {
                                    Operand::Scalar { code, .. } if code == EXEC => exec_is_hdr,
                                    Operand::Scalar { code, .. } => inst
                                        .read(Reg::S(code))
                                        .is_some_and(|rv| exec_copies.contains(&rv)),
                                    _ => false,
                                };
                                if is_exec {
                                    if *wr == Reg::S(EXEC) {
                                        hdr_exec_vals.insert(*w);
                                    } else {
                                        exec_copies.insert(*w);
                                    }
                                }
                            } else if name == "s_and_saveexec_b32"
                                && !p.wave64
                                && exec_is_hdr
                                && let Some((_, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(c) if *c != EXEC))
                            {
                                exec_copies.insert(*w);
                            }
                            if let Some((reg, c)) = scalar_const_move(inst)
                                && let Some(w) = inst.write(Reg::S(reg))
                            {
                                iter_consts.insert(w, c);
                            } else if name == "s_mov_b32"
                                && src.len() == 1
                                && let Some(v) = eval_op(inst, &src[0], &iter_consts)
                                && let Some((_, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                            {
                                iter_consts.insert(*w, v);
                            } else if matches!(
                                name,
                                "s_add_i32" | "s_add_u32" | "s_sub_i32" | "s_sub_u32"
                                    | "s_lshl_b32" | "s_lshr_b32" | "s_and_b32" | "s_or_b32"
                            ) && src.len() == 2
                                && let (Some(a), Some(bv)) = (
                                    eval_op(inst, &src[0], &iter_consts),
                                    eval_op(inst, &src[1], &iter_consts),
                                )
                                && let Some((_, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                            {
                                let r = match name {
                                    "s_add_i32" | "s_add_u32" => a.wrapping_add(bv),
                                    "s_sub_i32" | "s_sub_u32" => a.wrapping_sub(bv),
                                    "s_lshl_b32" => a.wrapping_shl(bv & 31),
                                    "s_lshr_b32" => a.wrapping_shr(bv & 31),
                                    "s_and_b32" => a & bv,
                                    "s_or_b32" => a | bv,
                                    _ => unreachable!(),
                                };
                                iter_consts.insert(*w, r);
                            } else if name == "s_addk_i32"
                                && let Some(k) = imm
                                && let Some((_, rv)) = inst.reads.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                                && let Some(&a) = iter_consts.get(rv)
                                && let Some((_, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                            {
                                iter_consts.insert(*w, a.wrapping_add(i32::from(*k as i16) as u32));
                            } else if matches!(
                                name,
                                "s_cmp_eq_u32" | "s_cmp_eq_i32" | "s_cmp_lg_u32" | "s_cmp_lg_i32"
                                    | "s_cmp_lt_u32" | "s_cmp_le_u32" | "s_cmp_gt_u32" | "s_cmp_ge_u32"
                            ) && src.len() == 2
                                && let (Some(a), Some(bv)) = (
                                    eval_op(inst, &src[0], &iter_consts),
                                    eval_op(inst, &src[1], &iter_consts),
                                )
                                && let Some(w) = inst.write(Reg::Scc)
                            {
                                let res = match name {
                                    "s_cmp_eq_u32" | "s_cmp_eq_i32" => a == bv,
                                    "s_cmp_lg_u32" | "s_cmp_lg_i32" => a != bv,
                                    "s_cmp_lt_u32" => a < bv,
                                    "s_cmp_le_u32" => a <= bv,
                                    "s_cmp_gt_u32" => a > bv,
                                    "s_cmp_ge_u32" => a >= bv,
                                    _ => unreachable!(),
                                };
                                iter_scc.insert(w, res);
                            } else if name == "s_cselect_b32"
                                && !p.wave64
                                && src.len() == 2
                                && let Some(scc_v) = inst.read(Reg::Scc)
                                && let Some(&cond) = iter_scc.get(&scc_v)
                                && let Some((_, w)) = inst.writes.iter().find(|(r, _)| matches!(r, Reg::S(_)))
                            {
                                let chosen = if cond { &src[0] } else { &src[1] };
                                let chosen_is_exec = match *chosen {
                                    Operand::Scalar { code, .. } if code == EXEC => exec_is_hdr,
                                    Operand::Scalar { code, .. } => inst
                                        .read(Reg::S(code))
                                        .is_some_and(|rv| exec_copies.contains(&rv)),
                                    _ => false,
                                };
                                if chosen_is_exec {
                                    iter_exec_masks.insert(*w);
                                }
                            }
                        }
                        Fields::Valu(v)
                            if inst.name() == "v_cndmask_b32"
                                && v.abs == 0
                                && v.neg == 0
                                && v.sdwa.is_none()
                                && v.dpp.is_none()
                                && v.src.len() >= 2 =>
                        {
                            let mask_reg = match v.src.get(2) {
                                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                                _ => Reg::S(crate::ir::VCC),
                            };
                            if let Operand::Vector { reg: old_r, dwords: 1 } = v.src[0]
                                && let Some(old_v) = inst.read(Reg::V(old_r))
                                && let Some(&(root_phi, root_reg)) = phi_chain.get(&old_v)
                                && root_reg == Reg::V(old_r)
                                && let Some(write_v) = inst.write(Reg::V(old_r))
                                && !matches!(v.src[1], Operand::Vector { reg: new_r, .. } if inst.read(Reg::V(new_r)).is_some_and(|rv| phi_chain.get(&rv).is_some_and(|&(rp, _)| rp == root_phi)))
                            {
                                phi_chain.insert(write_v, (root_phi, root_reg));
                                if let Some(mv) = inst.read(mask_reg)
                                    && iter_exec_masks.contains(&mv)
                                    && exec_is_hdr
                                    && guards[b][i].is_none()
                                    && seen_kill_phi.insert(root_phi)
                                {
                                    candidate_kills.push((root_phi, root_reg, b, i, write_v, iter));
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }

            // Advance to next iteration only if this is a single-exit counted loop whose latch
            // branch evaluates cleanly from `iter_scc`.
            let Some(lb) = latch_block else {
                break;
            };
            let Some(br) = p.blocks[lb].insts.last() else {
                break;
            };
            let take_branch = match br.name() {
                "s_cbranch_scc0" => br.read(Reg::Scc).and_then(|sv| iter_scc.get(&sv).map(|&c| !c)),
                "s_cbranch_scc1" => br.read(Reg::Scc).and_then(|sv| iter_scc.get(&sv).copied()),
                _ => None,
            };
            let Some(taken) = take_branch else {
                break;
            };
            let next_block = match p.blocks[lb].exit {
                Exit::Branch { taken: t, not_taken: nt } => if taken { t } else { nt },
                _ => break,
            };
            if next_block != hdr {
                finished_cleanly = true;
                break;
            }
            let mut next_hdr: Vec<(Value, u32, Option<Value>)> = Vec::new();
            for &(pv, _, back_arg) in &cur_hdr_consts {
                if let Some(ba) = back_arg
                    && let Some(&nv) = iter_consts.get(&ba)
                {
                    next_hdr.push((pv, nv, back_arg));
                }
            }
            if next_hdr.is_empty() {
                break;
            }
            cur_hdr_consts = next_hdr;
        }

        if candidate_kills.is_empty() {
            continue;
        }
        loop_blocks.sort_unstable();
        // Verify each candidate phi value:
        // - For `iter == 0`: `phi_v` has NO other reads anywhere in the program, so its pre-loop
        //   entry value is unconditionally overwritten on iteration 0 before any observation.
        // - For `iter > 0` (when `finished_cleanly` proved all `0..N` iterations execute with no
        //   early exit): `phi_v` has NO other reads anywhere, AND the register's post-kill value
        //   chain (following only self-`v_cndmask_b32` writes to `reg` inside the loop) has NO
        //   reads inside the loop other than `phi_v`'s own back-edge at `hdr` — so no iteration
        //   prior to `iter` can observe the pre-loop entry value, and every post-loop use sees
        //   the value written on iteration `>= iter`.
        for (phi_v, reg, kb, ki, write_v, iter) in candidate_kills {
            if iter > 0 && !finished_cleanly {
                continue;
            }
            let Reg::V(vreg) = reg else { continue };
            // Build the full self-`v_cndmask_b32` chain on `reg` starting at `phi_v` inside
            // `loop_blocks`, stopping at `(kb, ki)` (for `iter == 0`, only pre-kill chain
            // writes count; for `iter > 0`, the whole loop chain must stay unobserved inside
            // the loop except by `phi_v`'s own back-edge at `hdr`).
            let mut chain: HashSet<Value> = HashSet::from([phi_v, write_v]);
            let mut chain_insts: HashSet<(usize, usize)> = HashSet::from([(kb, ki)]);
            let mut grew = true;
            while grew {
                grew = false;
                for &b in &loop_blocks {
                    for (i, inst) in p.blocks[b].insts.iter().enumerate() {
                        if chain_insts.contains(&(b, i)) {
                            continue;
                        }
                        if let Fields::Valu(v) = &inst.fields
                            && inst.name() == "v_cndmask_b32"
                            && v.abs == 0
                            && v.neg == 0
                            && v.sdwa.is_none()
                            && v.dpp.is_none()
                            && v.src.len() >= 2
                            && matches!(v.src[0], Operand::Vector { reg: r0, dwords: 1 } if r0 == vreg)
                            && inst.read(reg).is_some_and(|rv| chain.contains(&rv))
                            && !matches!(v.src[1], Operand::Vector { reg: r1, .. } if inst.read(Reg::V(r1)).is_some_and(|rv| chain.contains(&rv)))
                            && let Some(wv) = inst.write(reg)
                        {
                            chain_insts.insert((b, i));
                            grew |= chain.insert(wv);
                        }
                    }
                }
            }
            // Check that inactive lanes at `hdr` cannot be observed through `write_v` (or any
            // downstream value derived from `write_v`): no instruction reading any value derived
            // from `write_v` may be `cross_lane_inactive` or run under an `EXEC` not provably
            // `<= hdr_exec` (program-entry `EXEC_0` can still have inactive lanes on partial waves).
            let inactive_lanes_safe = |write_v: Value| -> bool {
                // Build pure-syntactic `sub_of_hdr` (wave32 only since `compute_dead_loop_entry_phis`
                // only accepts `!p.wave64` EXEC masks).
                let mut sub_of_hdr: HashSet<Value> = HashSet::new();
                if let Some(ph) = p.blocks[hdr].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
                    sub_of_hdr.insert(ph.value);
                } else {
                    for &blk in &loop_blocks {
                        for inst in &p.blocks[blk].insts {
                            if let Some(ev) = inst.read(Reg::S(EXEC))
                                && def_inst.get(&ev).is_none_or(|&(db, _)| !in_loop(db))
                                && !p.blocks.iter().enumerate().any(|(pb, bl)| {
                                    in_loop(pb) && bl.phis.iter().any(|ph| ph.value == ev)
                                })
                            {
                                sub_of_hdr.insert(ev);
                            }
                        }
                    }
                }
                if sub_of_hdr.is_empty() {
                    return false;
                }
                let mut grew = true;
                while grew {
                    grew = false;
                    for &blk in &order {
                        if blk != hdr {
                            for ph in &p.blocks[blk].phis {
                                if matches!(ph.reg, Reg::S(_))
                                    && !sub_of_hdr.contains(&ph.value)
                                    && !ph.args.is_empty()
                                    && ph.args.iter().enumerate().all(|(n, a)| {
                                        let q = p.blocks[blk].preds[n];
                                        index[q] == usize::MAX || sub_of_hdr.contains(a)
                                    })
                                {
                                    grew |= sub_of_hdr.insert(ph.value);
                                }
                            }
                        }
                        for inst in &p.blocks[blk].insts {
                            let name = inst.name();
                            let exec_in = inst.read(Reg::S(EXEC)).is_some_and(|ev| sub_of_hdr.contains(&ev));
                            let op_in = |op: &Operand| match *op {
                                Operand::Const(128) | Operand::Literal(0) => true,
                                Operand::Scalar { code, .. } => {
                                    inst.read(Reg::S(code)).is_some_and(|rv| sub_of_hdr.contains(&rv))
                                }
                                _ => false,
                            };
                            if name.starts_with("v_cmpx") {
                                if exec_in && let Some(wv) = inst.write(Reg::S(EXEC)) {
                                    grew |= sub_of_hdr.insert(wv);
                                }
                            } else if name.starts_with("v_cmp") {
                                if exec_in
                                    && let Fields::Valu(v) = &inst.fields
                                    && let Some(Operand::Scalar { code, .. }) = v.dst
                                    && let Some(wv) = inst.write(Reg::S(code))
                                {
                                    grew |= sub_of_hdr.insert(wv);
                                }
                            } else if let Fields::Sop { src, .. } = &inst.fields {
                                let s0_in = src.first().is_some_and(&op_in);
                                let s1_in = src.get(1).is_some_and(&op_in);
                                for &(r, wv) in &inst.writes {
                                    if !matches!(r, Reg::S(_)) || sub_of_hdr.contains(&wv) {
                                        continue;
                                    }
                                    let is_exec = r == Reg::S(EXEC);
                                    let ok = match name {
                                        "s_and_saveexec_b32" => {
                                            if is_exec { exec_in || s0_in } else { exec_in }
                                        }
                                        "s_andn1_saveexec_b32" | "s_andn1_wrexec_b32" => exec_in,
                                        "s_andn2_saveexec_b32" => {
                                            if is_exec { s0_in } else { exec_in }
                                        }
                                        "s_andn2_wrexec_b32" => s0_in,
                                        "s_or_saveexec_b32" => {
                                            if is_exec { exec_in && s0_in } else { exec_in }
                                        }
                                        "s_and_b32" => s0_in || s1_in,
                                        "s_andn2_b32" | "s_mov_b32" => s0_in,
                                        "s_or_b32" | "s_xor_b32" | "s_cselect_b32" => s0_in && s1_in,
                                        _ => false,
                                    };
                                    if ok {
                                        grew |= sub_of_hdr.insert(wv);
                                    }
                                }
                            }
                        }
                    }
                }
                let mut post_vals: HashSet<Value> = HashSet::from([write_v]);
                let mut changed = true;
                while changed {
                    changed = false;
                    for &blk in &order {
                        for ph in &p.blocks[blk].phis {
                            if ph.value != phi_v
                                && !post_vals.contains(&ph.value)
                                && ph.args.iter().any(|a| post_vals.contains(a))
                            {
                                changed |= post_vals.insert(ph.value);
                            }
                        }
                        for inst in &p.blocks[blk].insts {
                            if inst.reads.iter().any(|&(_, rv)| post_vals.contains(&rv)) {
                                for &(r, wv) in &inst.writes {
                                    if matches!(r, Reg::V(_)) {
                                        changed |= post_vals.insert(wv);
                                    }
                                }
                            }
                        }
                    }
                }
                for &blk in &order {
                    for inst in &p.blocks[blk].insts {
                        if inst.reads.iter().any(|&(_, rv)| post_vals.contains(&rv)) {
                            if cross_lane_inactive(inst) {
                                return false;
                            }
                            if !inst.read(Reg::S(EXEC)).is_some_and(|ev| sub_of_hdr.contains(&ev)) {
                                return false;
                            }
                        }
                    }
                }
                true
            };
            if iter == 0 {
                // Neither `phi_v` nor any intermediate value in `chain` strictly before `(kb, ki)`
                // may be read outside `chain_insts` (except the final `write_v` produced at `(kb, ki)`).
                let mut pre_kill_vals = chain.clone();
                pre_kill_vals.remove(&write_v);
                let mut only_chain = true;
                'scan0: for (b, block) in p.blocks.iter().enumerate() {
                    for ph in &block.phis {
                        if ph.value != phi_v && ph.args.iter().any(|a| pre_kill_vals.contains(a)) {
                            only_chain = false;
                            break 'scan0;
                        }
                    }
                    for (i, inst) in block.insts.iter().enumerate() {
                        if chain_insts.contains(&(b, i)) {
                            continue;
                        }
                        if inst.reads.iter().any(|&(_, rv)| pre_kill_vals.contains(&rv)) {
                            only_chain = false;
                            break 'scan0;
                        }
                    }
                }
                if only_chain && inactive_lanes_safe(write_v) {
                    dead.insert(phi_v);
                }
                continue;
            }
            // For `iter > 0` (`finished_cleanly == true`): `phi_v` has no reads anywhere
            // outside `chain_insts`, and NO value in `chain` is read inside `loop_blocks`
            // except by `chain_insts` or `phi_v`'s own back-edge at `hdr`.
            let mut safe = true;
            'scan_all: for (b, block) in p.blocks.iter().enumerate() {
                for ph in &block.phis {
                    if ph.value == phi_v {
                        continue;
                    }
                    if ph.args.contains(&phi_v)
                        || (in_loop(b) && ph.args.iter().any(|a| chain.contains(a)))
                    {
                        safe = false;
                        break 'scan_all;
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    if chain_insts.contains(&(b, i)) {
                        continue;
                    }
                    if inst.reads.iter().any(|&(_, rv)| rv == phi_v || (in_loop(b) && chain.contains(&rv))) {
                        safe = false;
                        break 'scan_all;
                    }
                }
            }
            if safe && inactive_lanes_safe(write_v) {
                dead.insert(phi_v);
            }
        }
    }
    dead
}

/// Whether `inst` reads other lanes' registers: a cross-lane read (`v_readlane`, a first-lane
/// read other than a proven per-lane resource loop's, which the lowering makes the lane's
/// own), DPP, a lane permute.
fn other_lanes(inst: &Inst, own: &HashSet<Value>) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.starts_with("v_readlane")
                || name.starts_with("v_permlane")
                || name.starts_with("v_readfirstlane") && !inst.writes.iter().any(|w| own.contains(&w.1))
        }
        Fields::Ds { .. } => matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"),
        _ => false,
    }
}

/// `of` with the lanes `c` added to value `v`'s; whether that changed it.
fn raise(lanes: &mut Lanes, of: &mut HashMap<Value, Bool>, v: Value, c: Bool) -> bool {
    if c == Bool::FALSE {
        return false;
    }
    let old = of.get(&v).copied().unwrap_or(Bool::FALSE);
    let new = lanes.or(old, c);
    if new == old {
        return false;
    }
    of.insert(v, new);
    true
}

/// `r` read in block `at` in the lanes `c`, added to `live`.
fn add_read(lanes: &mut Lanes, live: &mut Live, r: Reg, at: usize, c: Bool) {
    if c == Bool::FALSE {
        return;
    }
    let e = live.entry(r).or_default().entry(at).or_insert(Bool::FALSE);
    *e = lanes.or(*e, c);
}

/// Whether `inst` can read registers of INACTIVE lanes (cross-lane ops other than
/// `v_readfirstlane`, which only ever reads an active lane under `EXEC`).
fn cross_lane_inactive(inst: &Inst) -> bool {
    let name = inst.name();
    match &inst.fields {
        Fields::Valu(v) => {
            v.dpp.is_some()
                || name.starts_with("v_readlane")
                || name.starts_with("v_permlane")
        }
        Fields::Ds { .. } => matches!(name, "ds_swizzle_b32" | "ds_permute_b32" | "ds_bpermute_b32"),
        _ => false,
    }
}

/// Evaluates [`lane_live_in`] for `tracked` registers, batching into independent chunks on
/// fresh clones of `base_lanes` so large shaders with many sites never overflow the BDD
/// table. Returns `(live_at_x_per_site, live_at_c_per_site)` — exact registers where
/// [`may_read`] holds at each site's `X` and registers read in each site's candidate body.
fn lane_live_sets(
    p: &Program,
    base_lanes: &Lanes,
    ends: &[End],
    skip: &dyn Fn(&Inst, Reg) -> bool,
    tracked: &HashSet<Reg>,
) -> Result<(Vec<BTreeSet<Reg>>, Vec<BTreeSet<Reg>>), String> {
    let mut at_x_out: Vec<BTreeSet<Reg>> = vec![BTreeSet::new(); ends.len()];
    let mut at_c_out: Vec<BTreeSet<Reg>> = vec![BTreeSet::new(); ends.len()];
    if tracked.is_empty() {
        return Ok((at_x_out, at_c_out));
    }
    let mut regs: Vec<Reg> = tracked.iter().copied().collect();
    regs.sort_unstable();

    // Adaptive chunking: try batches of up to 16 registers on a fresh clone of `base_lanes`,
    // halving any batch that hits BDD node overflow down to a single register.
    let mut stack: Vec<&[Reg]> = regs.chunks(16).rev().collect();
    let mut work = base_lanes.clone();
    while let Some(chunk) = stack.pop() {
        if work.b.node_count() > 512_000 {
            work = base_lanes.clone();
        }
        let batch_set: HashSet<Reg> = chunk.iter().copied().collect();
        let res = lane_live_in(p, &mut work, ends, skip, Some(&batch_set));
        match res {
            Ok((live, at_c)) if !work.b.overflowed() => {
                let mut eval_overflow = false;
                let mut batch_x: Vec<Vec<Reg>> = vec![Vec::new(); ends.len()];
                let mut batch_c: Vec<Vec<Reg>> = vec![Vec::new(); ends.len()];
                for (k, end) in ends.iter().enumerate() {
                    let xr = x_reach(&mut work, k, end.x);
                    let xe_base = work.must_reach[end.x].unwrap_or(xr);
                    let walk_ub = work.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
                    let xe_exact = work.and(xe_base, walk_ub);
                    for (&r, reads) in &live[end.x] {
                        let widens_any = work
                            .walk_widens_exec_regs
                            .get(k)
                            .is_some_and(|s| s.contains(&r));
                        let spill_any = work
                            .walk_spill_vgprs
                            .get(k)
                            .is_some_and(|s| s.contains(&r));
                        let widens_top = work
                            .walk_widens_top_lane_regs
                            .get(k)
                            .is_some_and(|s| s.contains(&r));
                        // If the walk wrote `r` outside active EXEC (`full_wave_write`, widened
                        // EXEC, or non-spill `v_writelane_b32`), inactive lanes may hold walk-defined
                        // values, so both per-lane (`xr`) and `ANYWHERE` reads test against all lanes.
                        // Walk-internal `v_writelane`/`v_readlane` spill VGPRs still force `xe_any = TRUE`
                        // for `ANYWHERE` cross-lane reads while using active-lane `xr` for per-lane reads.
                        let xr_r = if widens_any { Bool::TRUE } else { xr };
                        let xe_any = if widens_any || spill_any { Bool::TRUE } else { xe_exact };
                        let xe_top = if widens_top { Bool::TRUE } else { xe_exact };
                        let x_killed = (!(widens_any || spill_any) || !widens_top)
                            && (reads.contains_key(&ANYWHERE) || reads.contains_key(&TOP_LANE))
                            && killed_on_uncond_x_path(p, &work, end.x, r);
                        if may_read(
                            &mut work,
                            xr_r,
                            xe_any,
                            xe_top,
                            !(widens_any || spill_any) && x_killed,
                            !widens_top && x_killed,
                            reads,
                        ) {
                            batch_x[k].push(r);
                        }
                    }
                    if let Some(range) = &end.body {
                        // `check_body` forbids all `cross_lane_inactive` ops inside candidate
                        // bodies, so any `ANYWHERE` / `TOP_LANE` entry at `C` propagated backward
                        // from post-`X` code (already checked above on `live[end.x]`).
                        for (&r, reads) in &at_c[k] {
                            if reads.iter().any(|(&b, &c)| {
                                c != Bool::FALSE
                                    && b != ANYWHERE
                                    && b != TOP_LANE
                                    && range.blocks[b]
                            }) {
                                batch_c[k].push(r);
                            }
                        }
                    }
                    if work.b.overflowed() {
                        eval_overflow = true;
                        break;
                    }
                }
                if eval_overflow {
                    work = base_lanes.clone();
                    if chunk.len() == 1 {
                        return Err(TOO_LARGE.into());
                    }
                    let mid = chunk.len() / 2;
                    stack.push(&chunk[mid..]);
                    stack.push(&chunk[..mid]);
                } else {
                    for k in 0..ends.len() {
                        at_x_out[k].extend(batch_x[k].iter().copied());
                        at_c_out[k].extend(batch_c[k].iter().copied());
                    }
                }
            }
            Err(e) if e != TOO_LARGE => return Err(e),
            _ => {
                work = base_lanes.clone();
                if chunk.len() == 1 {
                    // Retry the single register once if `work` wasn't already fresh.
                    let mut fresh = base_lanes.clone();
                    let (live, at_c) = lane_live_in(p, &mut fresh, ends, skip, Some(&batch_set))?;
                    if fresh.b.overflowed() {
                        return Err(TOO_LARGE.into());
                    }
                    for (k, end) in ends.iter().enumerate() {
                        let xr = x_reach(&mut fresh, k, end.x);
                        let xe_base = fresh.must_reach[end.x].unwrap_or(xr);
                        let walk_ub = fresh.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
                        let xe_exact = fresh.and(xe_base, walk_ub);
                        for (&r, reads) in &live[end.x] {
                            let widens_any = fresh
                                .walk_widens_exec_regs
                                .get(k)
                                .is_some_and(|s| s.contains(&r));
                            let spill_any = fresh
                                .walk_spill_vgprs
                                .get(k)
                                .is_some_and(|s| s.contains(&r));
                            let widens_top = fresh
                                .walk_widens_top_lane_regs
                                .get(k)
                                .is_some_and(|s| s.contains(&r));
                            let xr_r = if widens_any { Bool::TRUE } else { xr };
                            let xe_any = if widens_any || spill_any { Bool::TRUE } else { xe_exact };
                            let xe_top = if widens_top { Bool::TRUE } else { xe_exact };
                            let x_killed = (!(widens_any || spill_any) || !widens_top)
                                && (reads.contains_key(&ANYWHERE) || reads.contains_key(&TOP_LANE))
                                && killed_on_uncond_x_path(p, &fresh, end.x, r);
                            if may_read(
                                &mut fresh,
                                xr_r,
                                xe_any,
                                xe_top,
                                !(widens_any || spill_any) && x_killed,
                                !widens_top && x_killed,
                                reads,
                            ) {
                                at_x_out[k].insert(r);
                            }
                        }
                        if let Some(range) = &end.body {
                            for (&r, reads) in &at_c[k] {
                                if reads.iter().any(|(&b, &c)| {
                                    c != Bool::FALSE
                                        && b != ANYWHERE
                                        && b != TOP_LANE
                                        && range.blocks[b]
                                }) {
                                    at_c_out[k].insert(r);
                                }
                            }
                        }
                    }
                    if fresh.b.overflowed() {
                        return Err(TOO_LARGE.into());
                    }
                } else {
                    let mid = chunk.len() / 2;
                    stack.push(&chunk[mid..]);
                    stack.push(&chunk[..mid]);
                }
            }
        }
    }
    Ok((at_x_out, at_c_out))
}

/// Registers live into each block as one lane runs the program with each walk (`walks`, with
/// its E, X, site and body in `ends`) a query: E reads the query's inputs and EXEC and goes to
/// the loop head P; P goes to X', which writes the outputs and goes to X, and where the site
/// has a body, to P', which writes the candidate registers and goes to the body's first
/// instruction C; the body's instruction before J goes back to P, and J reads the decision
/// register. Each read that keeps a register live carries the lanes in
/// which it still sees the value (at first the read's guard); a vector write under a guard
/// takes the guard's lanes out of them, and the read goes when none is left; any other write
/// ends it. Carried backwards over an edge, a read keeps the lanes that take the edge
/// ([`Lanes::carry_back`]). A read for which `skip` holds does not count. Each live register
/// comes with its reads ([`may_read`] judges them). Also, per site, what is live at its
/// body's C. When `tracked` is `Some`, only registers in `tracked` are followed (each
/// register's liveness is independent).
fn lane_live_in(
    p: &Program,
    lanes: &mut Lanes,
    ends: &[End],
    skip: &dyn Fn(&Inst, Reg) -> bool,
    tracked: Option<&HashSet<Reg>>,
) -> Result<(Vec<Live>, Vec<Live>), String> {
    let want = |r: Reg| tracked.is_none_or(|t| t.contains(&r));
    let any_widened: HashSet<Reg> = lanes.walk_widens_exec_regs.iter().flatten().copied().collect();
    let successors = |lanes: &mut Lanes, live: &[Live], b: usize| -> Result<Live, String> {
        let edges = match p.blocks[b].exit {
            Exit::Jump(t) => vec![(t, true)],
            Exit::Branch { taken, not_taken } => vec![(taken, true), (not_taken, false)],
            Exit::End => Vec::new(),
            Exit::Indirect => return Err("live out: an indirect branch".into()),
        };
        let mut now = Live::new();
        for (s, taken) in edges {
            let n = lanes.incoming[s].iter().position(|&e| e == (b, taken)).expect("an edge is an incoming edge");
            for (r, reads) in &live[s] {
                for (&at, &c) in reads {
                    let c = if at == ANYWHERE || at == TOP_LANE || any_widened.contains(r) {
                        lanes.carry_back_anywhere(c, s, n)
                    } else {
                        lanes.carry_back(c, s, n)
                    };
                    add_read(lanes, &mut now, *r, at, c);
                }
            }
        }
        Ok(now)
    };
    let guarded: Vec<bool> = ends.iter().map(|end| entry_guarded(p, &lanes.guards, end.e)).collect();
    // Live at the loop head P of site `k`, as E (from before the loop) and J (over its back
    // edge) see it: what X' and P' leave live, with what the walk's atoms said forgotten.
    let head = |lanes: &mut Lanes, live: &[Live], at_c: &[Live], k: usize| -> Live {
        let end = &ends[k];
        let mut now = live[end.x].clone();
        if !guarded[k] {
            now.retain(|r, _| !end.site.output(*r));
        }
        now.retain(|r, _| !end.site.kept_scalar(*r, p.wave64));
        if end.body.is_some() {
            for (r, reads) in &at_c[k] {
                if (guarded[k] || !end.site.candidate(*r)) && !end.site.kept_scalar(*r, p.wave64) {
                    for (&at, &c) in reads {
                        add_read(lanes, &mut now, *r, at, c);
                    }
                }
            }
        }
        for reads in now.values_mut() {
            for c in reads.values_mut() {
                *c = lanes.forget_walk(*c, k, &[]);
            }
        }
        now
    };
    let mut live: Vec<Live> = vec![Default::default(); p.blocks.len()];
    let mut at_c: Vec<Live> = vec![Default::default(); ends.len()];
    let mut changed = true;
    while changed {
        // (past an overflow the conditions are wrong and the loop need not end)
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
        changed = false;
        for b in (0..p.blocks.len()).rev() {
            if let Some(k) = ends.iter().position(|end| end.e == b) {
                let mut now = head(lanes, &live, &at_c, k);
                for r in ends[k].site.inputs().into_iter().chain([Reg::S(EXEC)]) {
                    if want(r) {
                        add_read(lanes, &mut now, r, b, Bool::TRUE);
                    }
                }
                if p.wave64 && want(Reg::S(EXEC + 1)) {
                    add_read(lanes, &mut now, Reg::S(EXEC + 1), b, Bool::TRUE);
                }
                let mut provided = HashSet::new();
                for keep in &ends[k].site.scalar_keeps {
                    match keep {
                        ScalarKeep::Exec { reg } => {
                            provided.insert(Reg::S(*reg));
                            if p.wave64 {
                                provided.insert(Reg::S(reg + 1));
                            }
                        }
                        ScalarKeep::Inst { offset, regs } => {
                            if let Some((kb, ki)) = unique_inst(p, *offset) {
                                for r in reads_of(p, &p.blocks[kb].insts[ki]) {
                                    if !provided.contains(&r) && want(r) {
                                        add_read(lanes, &mut now, r, b, Bool::TRUE);
                                    }
                                }
                            }
                            for &s in regs {
                                provided.insert(Reg::S(s));
                            }
                        }
                    }
                }
                if now != live[b] {
                    live[b] = now;
                    changed = true;
                }
                continue;
            }
            if let Some((k, range)) =
                ends.iter().enumerate().find_map(|(k, end)| end.body.as_ref().filter(|r| r.blocks[b]).map(|r| (k, r)))
            {
                let from = if b == range.c.0 { range.c.1 } else { 0 };
                let (to, mut now) = if b == range.j.0 {
                    let mut after = head(lanes, &live, &at_c, k);
                    let decision = ends[k].site.body.as_ref().map_or(0, |body| body.decision);
                    if want(Reg::V(decision)) {
                        add_read(lanes, &mut after, Reg::V(decision), b, Bool::TRUE);
                    }
                    (range.j.1, after)
                } else {
                    (p.blocks[b].insts.len(), successors(lanes, &live, b)?)
                };
                backward(p, lanes, b, from..to, &mut now, skip, tracked);
                let into = if b == range.c.0 { &mut at_c[k] } else { &mut live[b] };
                if now != *into {
                    *into = now;
                    changed = true;
                }
                continue;
            }
            if lanes.walk_of[b].is_some() {
                continue;
            }
            let mut now = successors(lanes, &live, b)?;
            backward(p, lanes, b, 0..p.blocks[b].insts.len(), &mut now, skip, tracked);
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    Ok((live, at_c))
}

/// [`lane_live_in`] over the instructions `range` of block `b`, from `now` (live after them)
/// to live before them.
fn backward(
    p: &Program,
    lanes: &mut Lanes,
    b: usize,
    range: std::ops::Range<usize>,
    now: &mut Live,
    skip: &dyn Fn(&Inst, Reg) -> bool,
    tracked: Option<&HashSet<Reg>>,
) {
    let block = &p.blocks[b];
    // Any same-block (`at == b`) read already in `now` at block exit came from a loop back-edge
    // or across an `EXEC` change; never let a partial-EXEC write kill it for widened regs.
    let mut stale_same_block: HashSet<Reg> = now
        .iter()
        .filter(|(_, reads)| reads.contains_key(&b))
        .map(|(&r, _)| r)
        .collect();
    for k in range.rev() {
        let inst = &block.insts[k];
        let guard = lanes.guards[b][k];
        let old_kept = old_reads(inst);
        for (r, _) in &inst.writes {
            let Some(reads) = now.get_mut(r) else { continue };
            let reg_widened = matches!(r, Reg::V(_))
                && lanes.walk_widens_exec_regs.iter().any(|s| s.contains(r));
            match guard {
                // Under a guard, only the guard's lanes have the old value ended (for widened
                // regs, only kill a per-lane read when `EXEC` at `(b, k)` syntactically covers
                // every lane active at that read).
                Some(g) if matches!(r, Reg::V(_)) => {
                    if !reg_widened {
                        let ng = lanes.not(g);
                        for (&at, c) in reads.iter_mut() {
                            if at != ANYWHERE && at != TOP_LANE {
                                *c = lanes.and(*c, ng);
                            }
                        }
                    } else if !old_kept.contains(r) {
                        let ev_w = inst.read(Reg::S(EXEC));
                        let ev_w_hi = if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                        let same_block_ok = !stale_same_block.contains(r);
                        reads.retain(|&at, _| {
                            if at == ANYWHERE || at == TOP_LANE {
                                return true;
                            }
                            if at == b {
                                return !same_block_ok;
                            }
                            !ev_w.is_some_and(|ev| lanes.exec_sub_covers(b, ev, ev_w_hi, at, *r, skip))
                        });
                    }
                    // For `ANYWHERE` / `TOP_LANE` reads downstream of a guarded write outside
                    // walks, lanes in `kill_reach[b] & ∀(w, l). g` are guaranteed to overwrite `r`
                    // whenever the wave visits `b` (unless the instruction keeps old bits).
                    if !old_kept.contains(r)
                        && lanes.walk_of[b].is_none()
                        && let Some(kr) = lanes.kill_reach[b]
                    {
                        let ng = lanes.not(g);
                        let mut any_ng = lanes.forget_walks(ng);
                        if !lanes.within[b].is_empty() {
                            let within_b = lanes.within[b].clone();
                            any_ng = lanes.forget_loops(any_ng, &within_b);
                        }
                        let g_lb = lanes.not(any_ng);
                        let mut must_exec = lanes.and(kr, g_lb);
                        if let Some(ev) = inst.read(Reg::S(EXEC))
                            && let Some(&em) = lanes.exec_masks.get(&ev)
                        {
                            let nem = lanes.not(em);
                            let mut any_nem = lanes.forget_walks(nem);
                            if !lanes.within[b].is_empty() {
                                let within_b = lanes.within[b].clone();
                                any_nem = lanes.forget_loops(any_nem, &within_b);
                            }
                            let em_lb = lanes.not(any_nem);
                            must_exec = lanes.and(must_exec, em_lb);
                        }
                        if must_exec != Bool::FALSE {
                            let not_m = lanes.not(must_exec);
                            for key in [ANYWHERE, TOP_LANE] {
                                if let Some(c) = reads.get_mut(&key) {
                                    *c = lanes.and(*c, not_m);
                                }
                            }
                        }
                    }
                    reads.retain(|_, c| *c != Bool::FALSE);
                }
                _ => {
                    // Unguarded write ends per-lane reads — except if some walk may have widened
                    // `EXEC` (or run `v_writelane_b32`) on `r`, in which case a partial-EXEC write
                    // in block `b` may kill a per-lane read at `at` only when it preserves no old
                    // bits and `EXEC` at `(b, k)` syntactically covers every lane active at `at`.
                    if reg_widened && !lanes.full_wave_write[b][k] {
                        let ev_w = inst.read(Reg::S(EXEC));
                        let ev_w_hi = if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                        let same_block_ok = !old_kept.contains(r) && !stale_same_block.contains(r);
                        reads.retain(|&at, _| {
                            if at == ANYWHERE || at == TOP_LANE {
                                return true;
                            }
                            if old_kept.contains(r) {
                                return true;
                            }
                            if at == b {
                                return !same_block_ok;
                            }
                            !ev_w.is_some_and(|ev| lanes.exec_sub_covers(b, ev, ev_w_hi, at, *r, skip))
                        });
                    } else {
                        reads.retain(|&at, _| at == ANYWHERE || at == TOP_LANE);
                    }
                    if matches!(r, Reg::V(_)) && !old_kept.contains(r) {
                        let must_exec = if lanes.full_wave_write[b][k] {
                            Bool::TRUE
                        } else if guard.is_none()
                            && lanes.walk_of[b].is_none()
                            && let Some(kr) = lanes.kill_reach[b]
                        {
                            if let Some(ev) = inst.read(Reg::S(EXEC))
                                && let Some(&em) = lanes.exec_masks.get(&ev)
                            {
                                let nem = lanes.not(em);
                                let mut any_nem = lanes.forget_walks(nem);
                                if !lanes.within[b].is_empty() {
                                    let within_b = lanes.within[b].clone();
                                    any_nem = lanes.forget_loops(any_nem, &within_b);
                                }
                                let em_lb = lanes.not(any_nem);
                                lanes.and(kr, em_lb)
                            } else {
                                kr
                            }
                        } else {
                            Bool::FALSE
                        };
                        if must_exec != Bool::FALSE {
                            let not_m = lanes.not(must_exec);
                            for key in [ANYWHERE, TOP_LANE] {
                                if let Some(c) = reads.get_mut(&key) {
                                    *c = lanes.and(*c, not_m);
                                }
                            }
                        }
                    }
                    reads.retain(|_, c| *c != Bool::FALSE);
                }
            }
            if reads.is_empty() {
                now.remove(r);
            }
        }
        if inst.write(Reg::S(EXEC)).is_some()
            || (p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some())
        {
            for (&r, reads) in now.iter() {
                if reads.contains_key(&b) {
                    stale_same_block.insert(r);
                }
            }
        }
        // `v_readfirstlane_b32` only ever reads an ACTIVE lane (EXEC = 1), so a lane's value
        // from X can be read by it iff that lane itself reaches this instruction with its guard
        // true — normal per-lane tracking is exact. Only ops that can read INACTIVE lanes
        // (`dpp`, `v_readlane`, `v_permlane`, `ds_swizzle`/`permute`) need `ANYWHERE`.
        let active_rl = lanes.active_readlanes.get(&(b, k)).copied();
        let anywhere = active_rl.is_none() && cross_lane_inactive(inst);
        for r in reads_of(p, inst) {
            if tracked.is_some_and(|t| !t.contains(&r)) || skip(inst, r) {
                continue;
            }
            if let Some(exact_active) = active_rl
                && matches!(r, Reg::V(_))
            {
                add_read(lanes, now, r, b, guard.unwrap_or(Bool::TRUE));
                if !exact_active {
                    add_read(lanes, now, r, TOP_LANE, Bool::TRUE);
                }
            } else if anywhere && matches!(r, Reg::V(_)) {
                add_read(lanes, now, r, ANYWHERE, Bool::TRUE);
            } else {
                add_read(lanes, now, r, b, guard.unwrap_or(Bool::TRUE));
            }
        }
    }
}

/// Whether every lane active at `x_block` unconditionally overwrites `r` (without keeping old
/// bits and with `guard == None`) along the unconditional jump chain starting at `x_block`,
/// strictly before any cross-lane read of `r` occurs on that chain.
fn killed_on_uncond_x_path(p: &Program, lanes: &Lanes, x_block: usize, r: Reg) -> bool {
    if !matches!(r, Reg::V(_)) {
        return false;
    }
    let mut cur = x_block;
    let mut visited = HashSet::new();
    while visited.insert(cur) {
        let block = &p.blocks[cur];
        for (i, inst) in block.insts.iter().enumerate() {
            if reads_of(p, inst).contains(&r)
                && (lanes.active_readlanes.get(&(cur, i)) == Some(&false)
                    || (!lanes.active_readlanes.contains_key(&(cur, i)) && cross_lane_inactive(inst)))
            {
                return false;
            }
            if inst.write(r).is_some()
                && !old_reads(inst).contains(&r)
                && lanes.guards[cur][i].is_none()
            {
                return true;
            }
        }
        match block.exit {
            Exit::Jump(next) if lanes.walk_of[next].is_none() => cur = next,
            _ => return false,
        }
    }
    false
}

/// Whether one of `reads` may see a value a lane holds when it enters X: some lane can enter
/// X (`x_reach`: what holds there, with what the walk and the loops around X say forgotten)
/// and the read's block with what is left of the read's condition holding.
fn may_read(
    lanes: &mut Lanes,
    x_reach: Bool,
    x_exact_any: Bool,
    x_exact_top: Bool,
    kill_any: bool,
    kill_top: bool,
    reads: &Reads,
) -> bool {
    reads.iter().any(|(&at, &c)| {
        if at == ANYWHERE {
            !kill_any && c != Bool::FALSE && lanes.b.meet(&[(x_exact_any, true), (c, true)])
        } else if at == TOP_LANE {
            !kill_top && c != Bool::FALSE && lanes.b.meet(&[(x_exact_top, true), (c, true)])
        } else {
            let r = lanes.reach[at];
            lanes.b.meet(&[(x_reach, true), (r, true), (c, true)])
        }
    })
}

/// What holds in every lane entering site `k`'s X (block `x`), for [`may_read`].
fn x_reach(lanes: &mut Lanes, k: usize, x: usize) -> Bool {
    let r = lanes.reach[x];
    let around = lanes.within[x].clone();
    lanes.forget_walk(r, k, &around)
}

/// Whether a lane may reach block `e` outside EXEC (the query would then keep its outputs'
/// old values in that lane): the guard of E's first vector instruction, if no instruction
/// before it writes EXEC; otherwise taken as guarded.
fn entry_guarded(p: &Program, guards: &[Vec<Option<Bool>>], e: usize) -> bool {
    for (k, inst) in p.blocks[e].insts.iter().enumerate() {
        if inst.write(Reg::S(EXEC)).is_some() || guards[e][k].is_some() {
            return true;
        }
        if !matches!(inst.fields, Fields::Sop { .. } | Fields::Sopp { .. } | Fields::Smem { .. }) {
            return false;
        }
    }
    true
}

/// The registers whose values an ALU instruction's results carry as data, which the
/// derivation of [`Kept::derive`] follows: its sources, except a compare's (its result is a lane
/// mask) and a select's condition. Accumulator ops (`v_fmac_*`, `v_mac_*`, `v_dot*c_*`) also
/// include their implicit accumulator destination register, matching `v_fma_*`.
/// `None`: not an ALU instruction.
fn data_sources(inst: &Inst) -> Option<Vec<Reg>> {
    let name = inst.name();
    let src: &[Operand] = match &inst.fields {
        Fields::Valu(_) if name.starts_with("v_cmp") => return Some(Vec::new()),
        Fields::Valu(v) if name == "v_cndmask_b32" => &v.src[..v.src.len().min(2)],
        Fields::Valu(v) => &v.src,
        Fields::Sop { .. } if name.starts_with("s_cmp") || name.starts_with("s_bitcmp") => return Some(Vec::new()),
        Fields::Sop { src, .. } => src,
        _ => return None,
    };
    let mut regs: Vec<Reg> = src.iter().flat_map(regs_of).collect();
    if matches!(inst.fields, Fields::Valu(_))
        && (name.contains("mac_") || (name.starts_with("v_dot") && name.contains("c_")))
    {
        for r in old_reads(inst) {
            if !regs.contains(&r) {
                regs.push(r);
            }
        }
    }
    if matches!(name, "s_addc_u32" | "s_subb_u32") && !regs.contains(&Reg::Scc) {
        regs.push(Reg::Scc);
    }
    if matches!(name, "v_add_co_ci_u32" | "v_sub_co_ci_u32" | "v_subrev_co_ci_u32") {
        for carry in [Reg::S(crate::ir::VCC), Reg::S(crate::ir::VCC + 1)] {
            if !regs.contains(&carry) {
                regs.push(carry);
            }
        }
    }
    Some(regs)
}

/// One step of following `tainted` forward through `block` (phis, then ALU results per
/// [`data_sources`]); whether anything was added.
fn follow(block: &Block, tainted: &mut HashSet<Value>) -> bool {
    let mut changed = false;
    for ph in &block.phis {
        if !tainted.contains(&ph.value) && ph.args.iter().any(|a| tainted.contains(a)) {
            tainted.insert(ph.value);
            changed = true;
        }
    }
    for inst in &block.insts {
        let Some(data) = data_sources(inst) else { continue };
        if inst.reads.iter().any(|(r, v)| data.contains(r) && tainted.contains(v)) {
            for w in &inst.writes {
                changed |= tainted.insert(w.1);
            }
        }
    }
    changed
}

/// The values the view load at `offset` writes (its descriptor's four dwords).
fn view_words(p: &Program, offset: usize) -> Result<HashSet<Value>, String> {
    let (_, view) = inst_at(p, offset).ok_or_else(|| format!("no instruction at the view load {offset:#x}"))?;
    if view.name() != "s_load_dwordx4" {
        return Err(format!("the view load at {offset:#x} is not s_load_dwordx4"));
    }
    Ok(view.writes.iter().map(|w| w.1).collect())
}

/// A listed load: of a structure's root, or of a field of the committed hit
/// (after X) or of the candidate (inside a body).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Listed {
    Root,
    Committed(Field),
    Candidate(Field),
}

impl Listed {
    fn field(self) -> Option<Field> {
        match self {
            Listed::Root => None,
            Listed::Committed(f) | Listed::Candidate(f) => Some(f),
        }
    }
}

/// The listed loads of a program's sites: (offset, site, what).
fn listed_loads(sites: &[LiftedSite]) -> Vec<(usize, usize, Listed)> {
    let mut out = Vec::new();
    for (k, site) in sites.iter().enumerate() {
        out.extend(site.roots.iter().map(|&o| (o, k, Listed::Root)));
        out.extend(site.loads.iter().map(|&(o, f)| (o, k, Listed::Committed(f))));
        if let Some(body) = &site.body {
            out.extend(body.loads.iter().map(|&(o, f)| (o, k, Listed::Candidate(f))));
        }
    }
    out
}

/// The value of an integer constant operand.
fn constant(op: &Operand) -> Option<u32> {
    match *op {
        Operand::Const(c @ 128..=192) => Some(u32::from(c - 128)),
        Operand::Const(c @ 193..=208) => Some((192 - i32::from(c)) as u32),
        Operand::Literal(x) => Some(x),
        _ => None,
    }
}

/// The code a substitution keeps, for following values through it: everything outside the
/// walks, and the bodies; each walk taken as its query.
struct Kept<'a> {
    p: &'a Program,
    sites: &'a [LiftedSite],
    walks: &'a [Vec<bool>],
    ranges: &'a [Option<Range>],
    order: Vec<usize>,
}

impl Kept<'_> {
    fn inst(&self, b: usize, i: usize) -> bool {
        if !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.contains(b, i)) {
            return true;
        }
        let off = self.p.blocks[b].insts[i].machine.offset;
        self.sites.iter().any(|s| {
            s.scalar_keeps
                .iter()
                .any(|k| matches!(k, ScalarKeep::Inst { offset, .. } if *offset == off))
        })
    }

    fn phis(&self, b: usize) -> bool {
        !self.walks.iter().any(|w| w[b]) || self.ranges.iter().flatten().any(|r| r.phis(b))
    }

    /// The kept instructions, with block and index.
    fn insts(&self) -> impl Iterator<Item = (usize, usize, &Inst)> + '_ {
        self.order.iter().flat_map(move |&b| {
            self.p.blocks[b].insts.iter().enumerate().filter(move |(i, _)| self.inst(b, *i)).map(move |(i, inst)| (b, i, inst))
        })
    }

    /// The values a walk, taken as its query, passes on: each value entering E (from outside
    /// the walk) in a register the query does not write reaches every write of that register
    /// in the walk, and so does, where the site has a body, the value the body leaves in it at
    /// J (the query's loop takes it round to the next pass and to X). A candidate register is
    /// not passed on: the query writes it before each pass of the body, which reads the
    /// candidate there, and check 4 finds that nothing reads it after X. With each value, the
    /// lanes in which a value it passes on carries what `of` follows.
    fn through(&self, lanes: &mut Lanes, of: &HashMap<Value, Bool>) -> Vec<(Value, Bool)> {
        let mut out = Vec::new();
        for (k, (site, w)) in self.sites.iter().zip(self.walks).enumerate() {
            let Some(e) = block_at(self.p, site.entry) else { continue };
            let block = &self.p.blocks[e];
            for ph in &block.phis {
                let overwritten = !site.meaning(ph.reg).is_none_or(Meaning::reads_entry)
                    || site.candidate(ph.reg);
                let mut c = Bool::FALSE;
                for (n, (q, a)) in block.preds.iter().zip(&ph.args).enumerate() {
                    if let Some(&x) = of.get(a).filter(|_| !w[*q]) {
                        let d = lanes.defs.get(a).copied();
                        let x = lanes.carry_fwd(x, e, n, d);
                        c = lanes.or(c, x);
                    }
                }
                if overwritten {
                    if lanes.walk_entry_covers_reach.get(k).copied().unwrap_or(false) {
                        continue;
                    }
                    let walk_exec_lb = lanes.walk_entry_exec_lb.get(k).copied().unwrap_or(Bool::FALSE);
                    let outside = lanes.not(walk_exec_lb);
                    c = lanes.and(c, outside);
                } else if let Some(range) = &self.ranges[k]
                    && let Some(v) = body_value_at_j(self.p, range, ph.reg)
                    && let Some(&x) = of.get(&v)
                {
                    // (round the query's loop from J: what the body's pass said is gone)
                    let x = lanes.forget_walk(x, k, &[]);
                    c = lanes.or(c, x);
                }
                if c == Bool::FALSE {
                    continue;
                }
                // (the walk's own values: a body's are its code's, which is kept)
                for (b, wb) in self.p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
                    if !self.phis(b) {
                        out.extend(wb.phis.iter().filter(|q| q.reg == ph.reg).map(|q| (q.value, c)));
                    }
                    let walk = wb.insts.iter().enumerate().filter(|(i, _)| !self.inst(b, *i));
                    out.extend(walk.filter_map(|(_, i)| i.write(ph.reg)).map(|v| (v, c)));
                }
            }
        }
        out
    }

    /// The lanes in which each value of the kept code derives from `seeds`,
    /// followed forward until nothing changes: through phis (over each edge, the lanes
    /// that take it), the data operands of ALU instructions ([`data_sources`]), the old value
    /// of a vector register written under a guard (in the lanes outside the guard,
    /// [`Lanes::written`]) and the walks ([`Self::through`]). Each condition errs toward
    /// "derived": it is the union of what every way to the value gives.
    fn derive(&self, lanes: &mut Lanes, seeds: &HashSet<Value>) -> HashMap<Value, Bool> {
        let masked: HashMap<Value, Bool> = seeds.iter().map(|&v| (v, Bool::TRUE)).collect();
        let empty = HashSet::new();
        self.derive_masked(lanes, &masked, &empty)
    }

    fn derive_masked(
        &self,
        lanes: &mut Lanes,
        seeds: &HashMap<Value, Bool>,
        base_loads: &HashSet<(usize, usize)>,
    ) -> HashMap<Value, Bool> {
        let mut of: HashMap<Value, Bool> = seeds.clone();
        let mut changed = true;
        // (past an overflow the conditions are wrong and the loop need not end: the caller
        // fails on it)
        while changed && !lanes.b.overflowed() {
            changed = false;
            for &b in &self.order {
                let block = &self.p.blocks[b];
                if self.phis(b) {
                    for ph in &block.phis {
                        let c = lanes.phi(&of, b, ph);
                        changed |= raise(lanes, &mut of, ph.value, c);
                    }
                }
                for (i, inst) in block.insts.iter().enumerate().filter(|(i, _)| self.inst(b, *i)) {
                    let new = if base_loads.contains(&(b, i)) {
                        Bool::TRUE
                    } else {
                        match data_sources(inst) {
                            Some(data) => lanes.sources(&of, inst, b, &data),
                            None => Bool::FALSE,
                        }
                    };
                    for &(r, w) in &inst.writes {
                        let c = lanes.written(&of, inst, b, i, r, new);
                        changed |= raise(lanes, &mut of, w, c);
                    }
                }
            }
            for (v, c) in self.through(lanes, &of) {
                changed |= raise(lanes, &mut of, v, c);
            }
        }
        of
    }

    /// Whether `inst` (block `b`, index `i`) reads as an operand a value `of` gives (a
    /// load's old destination value is not its address; its address register may be its
    /// destination), where some lane can run it so: in the lanes `of` gives, or in any lane
    /// for an instruction that reads other lanes' registers.
    fn reads(&self, lanes: &mut Lanes, of: &HashMap<Value, Bool>, b: usize, i: usize) -> bool {
        let inst = &self.p.blocks[b].insts[i];
        let operands = crate::ir::operand_reads(self.p, inst);
        let c = lanes.used(of, inst, b, &operands).iter().fold(Bool::FALSE, |u, &(_, c)| lanes.or(u, c));
        lanes.runs(b, i, c)
    }
}

/// The value register `r` holds at a body's J where the body wrote it on the way from C
/// (the value of a write or of a phi of the body's); `None` where it holds what entered C.
/// (A block without a phi of `r` has the same value of it from each predecessor.)
fn body_value_at_j(p: &Program, range: &Range, r: Reg) -> Option<Value> {
    let (mut b, mut end) = range.j;
    for _ in 0..p.blocks.len() {
        let from = if b == range.c.0 { range.c.1 } else { 0 };
        if let Some(v) = p.blocks[b].insts[from..end.max(from)].iter().rev().find_map(|i| i.write(r)) {
            return Some(v);
        }
        if !range.phis(b) {
            return None;
        }
        if let Some(ph) = p.blocks[b].phis.iter().find(|ph| ph.reg == r) {
            return Some(ph.value);
        }
        b = *p.blocks[b].preds.first()?;
        end = p.blocks[b].insts.len();
    }
    None
}

/// The values the part of a walk outside its body writes to the registers `regs`.
fn walk_values(p: &Program, w: &[bool], body: Option<&Range>, regs: &[u8]) -> HashSet<Value> {
    let mut out = HashSet::new();
    let ours = |r: Reg| matches!(r, Reg::V(v) if regs.contains(&v));
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if body.is_none_or(|r| !r.phis(b)) {
            out.extend(block.phis.iter().filter(|ph| ours(ph.reg)).map(|ph| ph.value));
        }
        for (_, inst) in block.insts.iter().enumerate().filter(|(i, _)| body.is_none_or(|r| !r.contains(b, *i))) {
            out.extend(inst.writes.iter().filter(|w| ours(w.0)).map(|w| w.1));
        }
    }
    out
}

/// The values the part of a walk outside its body writes to register `reg` (VGPR or SGPR).
fn walk_values_reg(p: &Program, w: &[bool], body: Option<&Range>, reg: Reg) -> HashSet<Value> {
    let mut out = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| w[*b]) {
        if body.is_none_or(|r| !r.phis(b)) {
            out.extend(block.phis.iter().filter(|ph| ph.reg == reg).map(|ph| ph.value));
        }
        for (_, inst) in block.insts.iter().enumerate().filter(|(i, _)| body.is_none_or(|r| !r.contains(b, *i))) {
            out.extend(inst.writes.iter().filter(|w| w.0 == reg).map(|w| w.1));
        }
    }
    out
}

/// Whether `inst` reads one of `values` as an operand (a load's old destination value is
/// not its address; its address register may be its destination).
fn reads_any(p: &Program, inst: &Inst, values: &HashSet<Value>) -> bool {
    let operands = crate::ir::operand_reads(p, inst);
    inst.reads.iter().any(|&(r, v)| values.contains(&v) && operands.contains(&r))
}

/// The checks of the structure's memory:
/// - each site's walk starts from its listed view: in the 64-bit form the node test's node
///   address, in the 32-bit form its descriptor's base, derives from the view load's words;
/// - every memory access in the code kept (outside the walks, and the bodies) whose
///   address derives from a structure view, a node pointer a walk leaves, a candidate's node
///   pointer or a loaded base is a listed load: a root load, a `global_load_dword` or
///   `s_load_dword` outside the walks whose address comes from its own site's view; a
///   committed field load, a `global_load_dword` outside the walks whose address comes from
///   the committed pointers of its site or pair; a candidate field load, a
///   `global_load_dword` in its site's body whose address comes from the candidate's
///   pointers;
/// - a node pointer's value is read only by the committed-status test (the pointer itself,
///   not a value made from it), by address arithmetic, and by compares whose results only
///   choose between values (the condition of a select): what derives from it ends in
///   listed loads' addresses;
/// - a field load whose value has bits the query does not give ([`Field::unknown`]) is used
///   only by an AND with a constant, a right shift by a constant or a bit-field extract of
///   constants that drops them.
///
/// Derives: through phis and the data operands of ALU instructions (a compare's result and
/// a select's condition carry nothing), and a walk, taken as its query, passes on what
/// enters E in a register it does not give as an output.
fn memory_check(
    sites: &[LiftedSite],
    p: &Program,
    base_lanes: &Lanes,
    walks: &[Vec<bool>],
    ranges: &[Option<Range>],
) -> Result<(), String> {
    let inside = |b: usize| walks.iter().any(|w| w[b]);
    let order = crate::ir::reverse_postorder(&p.blocks);
    let kept = Kept { p, sites, walks, ranges, order: order.clone() };
    // The view each walk starts from.
    let mut views: Vec<HashSet<Value>> = Vec::new();
    for site in sites {
        if site.heap_view && site.view == 0 {
            views.push(HashSet::new());
            continue;
        }
        let words = view_words(p, site.view)?;
        let mut from = words.clone();
        while order.iter().fold(false, |c, &b| follow(&p.blocks[b], &mut from) | c) {}
        let (_, test) = inst_at(p, site.test).expect("checked in check_site");
        let feeds = match (&test.fields, site.bottom) {
            (Fields::Image { addr, .. }, None) => {
                addr.iter().flat_map(regs_of).take(2).any(|r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            (Fields::Image { rsrc, .. }, Some(_)) => {
                regs_of(rsrc).first().is_some_and(|&r| test.read(r).is_some_and(|v| from.contains(&v)))
            }
            _ => false,
        };
        if !feeds {
            return Err(format!(
                "the node test at {:#x} does not take its nodes from the view loaded at {:#x}",
                site.test, site.view
            ));
        }
        views.push(words);
    }
    // The listed loads, each where and what it must be.
    let mut at: HashMap<usize, (usize, Listed, usize, usize)> = HashMap::new();
    for (o, k, what) in listed_loads(sites) {
        let (b, i) = unique_inst(p, o).ok_or_else(|| format!("no single instruction at the listed load {o:#x}"))?;
        let load = &p.blocks[b].insts[i];
        let ok = match what {
            Listed::Root => !inside(b) && matches!(load.name(), "global_load_dword" | "s_load_dword"),
            Listed::Committed(Field::VertexPos) => {
                !inside(b)
                    && load.name() == "global_load_dwordx3"
                    && !sites[k].heap_view
                    && sites[k].needs_positions
            }
            Listed::Committed(Field::ObjToWorldRow(row)) => {
                !inside(b) && load.name() == "global_load_dwordx4" && row < 3
            }
            Listed::Committed(_) => !inside(b) && load.name() == "global_load_dword",
            Listed::Candidate(_) => {
                ranges[k].as_ref().is_some_and(|r| r.contains(b, i)) && load.name() == "global_load_dword"
            }
        };
        if !ok {
            return Err(match what {
                Listed::Root => format!("the root load at {o:#x} is not a global_load_dword or s_load_dword outside the walk"),
                Listed::Committed(Field::VertexPos) => format!("the vertex load at {o:#x} is not a global_load_dwordx3 outside the walks"),
                Listed::Committed(Field::ObjToWorldRow(_)) => format!("the transform load at {o:#x} is not a global_load_dwordx4 outside the walks"),
                Listed::Committed(_) => format!("the field load at {o:#x} is not a global_load_dword outside the walks"),
                Listed::Candidate(_) => format!("the candidate's field load at {o:#x} is not a global_load_dword in its body"),
            });
        }
        if what == Listed::Committed(Field::VertexPos) {
            let valid_dst = matches!(
                load.writes[..],
                [(Reg::V(a), _), (Reg::V(b), _), (Reg::V(c), _)]
                    if b == a.wrapping_add(1) && c == a.wrapping_add(2)
            );
            let valid_addr = matches!(
                load.fields,
                Fields::Flat { addr: Some(Operand::Vector { .. }), offset: 0, .. }
            );
            if !valid_dst || !valid_addr {
                return Err(format!("the vertex load at {o:#x} has unexpected address or destination registers"));
            }
        } else if matches!(what, Listed::Committed(Field::ObjToWorldRow(_))) {
            let valid_dst = matches!(
                load.writes[..],
                [(Reg::V(a), _), (Reg::V(b), _), (Reg::V(c), _), (Reg::V(d), _)]
                    if b == a.wrapping_add(1) && c == a.wrapping_add(2) && d == a.wrapping_add(3)
            );
            let valid_addr = matches!(
                load.fields,
                Fields::Flat { addr: Some(Operand::Vector { .. }), .. }
            );
            if !valid_dst || !valid_addr {
                return Err(format!("the transform load at {o:#x} has unexpected address or destination registers"));
            }
        } else if what != Listed::Root && !matches!(load.writes[..], [(Reg::V(_), _)]) {
            return Err(format!("the field load at {o:#x} writes other than one VGPR"));
        }
        if at.insert(o, (k, what, b, i)).is_some() {
            return Err(format!("the load at {o:#x} is listed twice"));
        }
    }
    let loaded = |pick: &dyn Fn(usize, Listed) -> bool| -> HashSet<Value> {
        at.values().filter(|&&(k, what, _, _)| pick(k, what)).map(|&(_, _, b, i)| p.blocks[b].insts[i].writes[0].1).collect()
    };
    // The node pointers: those the walk's part outside the body leaves in the committed
    // outputs, and in the candidate registers.
    let pointer_regs = |list: &[(u8, Meaning)]| -> Vec<u8> { list.iter().filter(|o| o.1.pointer()).map(|o| o.0).collect() };
    let committed: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| walk_values(p, &walks[k], ranges[k].as_ref(), &pointer_regs(&s.outputs)))
        .collect();
    let candidate: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let regs = s.body.as_ref().map_or_else(Vec::new, |b| pointer_regs(&b.candidates));
            let mut vals = walk_values(p, &walks[k], ranges[k].as_ref(), &regs);
            if let Some(body) = &s.body {
                for &sc in &body.scalar_candidates {
                    vals.extend(walk_values_reg(p, &walks[k], ranges[k].as_ref(), Reg::S(sc)));
                }
            }
            vals
        })
        .collect();
    // Kept `Field::Base` loads seed only the lanes that actually execute the load (via
    // `lanes.written(..., Bool::TRUE)`), rather than `Bool::TRUE` across inactive lanes that keep
    // their pre-load value. Any unkept base load stays conservatively seeded with `Bool::TRUE`.
    let mut base_loads: HashSet<(usize, usize)> = HashSet::new();
    let mut unkept_bases: HashSet<Value> = HashSet::new();
    for &(_, what, b, i) in at.values() {
        if what.field() == Some(Field::Base) {
            if kept.inst(b, i) {
                base_loads.insert((b, i));
            } else {
                unkept_bases.extend(p.blocks[b].insts[i].writes.iter().map(|w| w.1));
            }
        }
    }
    // Every access through an address from the structures is listed: every one some lane
    // can run with its address so derived. Walk-produced pointers only taint lanes that
    // actually enter the walk (`walk_entry_exec[k]`); inactive lanes keep their pre-walk value.
    {
        let mut lanes = base_lanes.clone();
        let mut seeds: HashMap<Value, Bool> = HashMap::new();
        for &v in views.iter().flatten().chain(unkept_bases.iter()) {
            seeds.insert(v, Bool::TRUE);
        }
        for (k, vals) in committed.iter().enumerate() {
            let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
            for &v in vals {
                raise(&mut lanes, &mut seeds, v, mask);
            }
        }
        for (k, vals) in candidate.iter().enumerate() {
            let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
            for &v in vals {
                raise(&mut lanes, &mut seeds, v, mask);
            }
        }
        let tainted = kept.derive_masked(&mut lanes, &seeds, &base_loads);
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
        let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
        for (b, i) in insts {
            let inst = &p.blocks[b].insts[i];
            if !kept.reads(&mut lanes, &tainted, b, i) {
                continue;
            }
            let memory = matches!(
                inst.fields,
                Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. } | Fields::Ds { .. }
            );
            if memory && !at.contains_key(&inst.machine.offset) {
                return Err(format!(
                    "an unlisted access at {:#x} ({}) through an address from a structure view or a node pointer",
                    inst.machine.offset,
                    inst.name()
                ));
            }
            if matches!(inst.fields, Fields::Exp { .. }) {
                return Err(format!("an export at {:#x} of a structure address", inst.machine.offset));
            }
        }
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
    }
    // Each listed load's address from its own site: a root from its view (followed outside
    // the walks), a field from its site's (or pair's) pointers and the bases loaded through
    // them. Group loads by `(group_key, is_candidate)` so `kept.derive` runs at most once
    // per site group on a fresh `base_lanes` clone rather than once per individual load.
    let group = |k: usize| -> Vec<usize> {
        std::iter::once(k).chain(sites[k].peers.iter().copied()).collect()
    };
    let mut root_cache: HashMap<usize, HashSet<Value>> = HashMap::new();
    let mut field_groups: BTreeMap<(usize, bool), Vec<(usize, usize, usize)>> = BTreeMap::new();
    for (&o, &(k, what, b, i)) in &at {
        match what {
            Listed::Root => {
                let from = root_cache.entry(k).or_insert_with(|| {
                    let mut from = views[k].clone();
                    while order.iter().filter(|&&b| !inside(b)).fold(false, |c, &b| follow(&p.blocks[b], &mut from) | c) {}
                    from
                });
                if !reads_any(p, &p.blocks[b].insts[i], from) {
                    return Err(format!("the root load at {o:#x} does not take its address from its site's view"));
                }
            }
            Listed::Committed(_) => {
                let gkey = sites[k]
                    .peers
                    .iter()
                    .copied()
                    .chain(std::iter::once(k))
                    .min()
                    .unwrap_or(k);
                field_groups.entry((gkey, false)).or_default().push((o, b, i));
            }
            Listed::Candidate(_) => {
                field_groups.entry((k, true)).or_default().push((o, b, i));
            }
        }
    }
    for ((k, is_cand), loads) in field_groups {
        let (from_seeds, whose) = if is_cand {
            let mut from = candidate[k].clone();
            from.extend(loaded(&|s, w| s == k && w == Listed::Candidate(Field::Base)));
            (from, "candidate's pointers")
        } else {
            let g = group(k);
            let mut from: HashSet<Value> = g.iter().flat_map(|&s| committed[s].iter().copied()).collect();
            from.extend(loaded(&|s, w| g.contains(&s) && w == Listed::Committed(Field::Base)));
            (from, "committed pointers")
        };
        let mut lanes = base_lanes.clone();
        let from = kept.derive(&mut lanes, &from_seeds);
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
        for (o, b, i) in loads {
            if !kept.reads(&mut lanes, &from, b, i) {
                return Err(format!("the load at {o:#x} does not take its address from its site's {whose}"));
            }
        }
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
    }
    // Values that came from an `Instance` pointer or `Field::Base` (not a `Meaning::Hit`
    // triangle pointer): `tri_type_test` `(hit & 7) < 4` is only valid for exact `Meaning::Hit`.
    let non_hit_committed: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let regs: Vec<u8> = s.outputs.iter().filter(|o| o.1 == Meaning::Instance).map(|o| o.0).collect();
            walk_values(p, &walks[k], ranges[k].as_ref(), &regs)
        })
        .collect();
    let non_hit_candidate: Vec<HashSet<Value>> = sites
        .iter()
        .enumerate()
        .map(|(k, s)| {
            let regs: Vec<u8> = s.body.as_ref().map_or_else(Vec::new, |b| {
                b.candidates.iter().filter(|c| c.1 == Meaning::Instance).map(|c| c.0).collect()
            });
            let mut vals = walk_values(p, &walks[k], ranges[k].as_ref(), &regs);
            if let Some(body) = &s.body {
                for &sc in &body.scalar_candidates {
                    vals.extend(walk_values_reg(p, &walks[k], ranges[k].as_ref(), Reg::S(sc)));
                }
            }
            vals
        })
        .collect();
    {
        let mut lanes = base_lanes.clone();
        pointer_uses(
            p,
            &kept,
            &mut lanes,
            &at,
            &committed,
            &candidate,
            &non_hit_committed,
            &non_hit_candidate,
            &base_loads,
            &unkept_bases,
        )?;
        if lanes.b.overflowed() {
            return Err(TOO_LARGE.into());
        }
    }
    unknown_bits(p, &kept, base_lanes, &at)
}

/// The uses of the node pointers' values (committed and candidate) and of the bases loaded
/// through them ([`memory_check`]). What derives from them is followed by [`Kept::derive`],
/// each value with the lanes in which it does; a use counts only if
/// some lane can run it with that condition holding.
#[allow(clippy::too_many_arguments)]
fn pointer_uses(
    p: &Program,
    kept: &Kept,
    lanes: &mut Lanes,
    at: &HashMap<usize, (usize, Listed, usize, usize)>,
    committed: &[HashSet<Value>],
    candidate: &[HashSet<Value>],
    non_hit_committed: &[HashSet<Value>],
    non_hit_candidate: &[HashSet<Value>],
    base_loads: &HashSet<(usize, usize)>,
    unkept_bases: &HashSet<Value>,
) -> Result<(), String> {
    // Values made from a pointer; those that are not the pointer itself (a copy, or a join
    // with values not made from one); compare results that only choose. Each with its lanes.
    // Scope walk-produced pointers to lanes that actually enter each walk (`walk_entry_exec[k]`),
    // and kept `Field::Base` loads to lanes executing the load, matching `memory_check`.
    let mut made: HashMap<Value, Bool> = unkept_bases.iter().map(|&v| (v, Bool::TRUE)).collect();
    for (k, vals) in committed.iter().enumerate() {
        let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
        for &v in vals {
            raise(lanes, &mut made, v, mask);
        }
    }
    for (k, vals) in candidate.iter().enumerate() {
        let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
        for &v in vals {
            raise(lanes, &mut made, v, mask);
        }
    }
    let mut inexact: HashMap<Value, Bool> = unkept_bases.iter().map(|&v| (v, Bool::TRUE)).collect();
    let mut non_hit: HashMap<Value, Bool> = unkept_bases.iter().map(|&v| (v, Bool::TRUE)).collect();
    for (k, vals) in non_hit_committed.iter().enumerate() {
        let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
        for &v in vals {
            raise(lanes, &mut non_hit, v, mask);
        }
    }
    for (k, vals) in non_hit_candidate.iter().enumerate() {
        let mask = lanes.walk_entry_exec.get(k).copied().unwrap_or(Bool::TRUE);
        for &v in vals {
            raise(lanes, &mut non_hit, v, mask);
        }
    }
    let mut chooser: HashMap<Value, Bool> = HashMap::new();
    let def_of = build_def_map(p);
    let compare = |inst: &Inst| inst.name().starts_with("v_cmp") || inst.name().starts_with("s_cmp") || inst.name().starts_with("s_bitcmp");
    // Triangle-node type check: `(hit & 7) < 4` (or `4 > (hit & 7)` / `<= 3`), which holds
    // identically for every console triangle node (types 0..=3) and host hit sentinels (`1` / `8`).
    // Returns the underlying `v_and_b32` operand `(db, di, hit_reg)` so callers can verify it is
    // an exact `Meaning::Hit` pointer (not `inexact`, not `Instance`, and not `Field::Base`).
    let tri_type_src = |inst: &Inst, r: Reg| -> Option<(usize, usize, Reg)> {
        let Reg::V(reg) = r else { return None };
        let Fields::Valu(v) = &inst.fields else { return None };
        if v.abs != 0 || v.neg != 0 || v.opsel != 0 || v.clamp || v.omod != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            return None;
        }
        let this = Operand::Vector { reg, dwords: 1 };
        let cmp_ok = match (inst.name(), v.src.as_slice()) {
            ("v_cmp_gt_u32" | "v_cmpx_gt_u32", [a, b]) => constant(a) == Some(4) && *b == this,
            ("v_cmp_lt_u32" | "v_cmpx_lt_u32", [a, b]) => *a == this && constant(b) == Some(4),
            ("v_cmp_ge_u32" | "v_cmpx_ge_u32", [a, b]) => constant(a) == Some(3) && *b == this,
            ("v_cmp_le_u32" | "v_cmpx_le_u32", [a, b]) => *a == this && constant(b) == Some(3),
            _ => false,
        };
        if !cmp_ok {
            return None;
        }
        let val = inst.read(r)?;
        let &(db, di) = def_of.get(&val)?;
        let def = &p.blocks[db].insts[di];
        if def.name() != "v_and_b32" {
            return None;
        }
        let Fields::Valu(dv) = &def.fields else { return None };
        if dv.abs != 0 || dv.neg != 0 || dv.opsel != 0 || dv.clamp || dv.omod != 0 || dv.sdwa.is_some() || dv.dpp.is_some() {
            return None;
        }
        let hit_op = match dv.src.as_slice() {
            [a, b] if constant(a) == Some(7) => b,
            [a, b] if constant(b) == Some(7) => a,
            _ => return None,
        };
        let &Operand::Vector { reg: hr, dwords: 1 } = hit_op else { return None };
        Some((db, di, Reg::V(hr)))
    };
    let tri_type_test = |lanes: &mut Lanes, inexact: &HashMap<Value, Bool>, non_hit: &HashMap<Value, Bool>, inst: &Inst, r: Reg| -> bool {
        let Some((db, di, hr)) = tri_type_src(inst, r) else {
            return false;
        };
        if !kept.inst(db, di) || lanes.guards[db][di].is_some() {
            return false;
        }
        let def = &p.blocks[db].insts[di];
        let inx = lanes.used(inexact, def, db, &[hr]).first().map_or(Bool::FALSE, |u| u.1);
        let nh = lanes.used(non_hit, def, db, &[hr]).first().map_or(Bool::FALSE, |u| u.1);
        !lanes.runs(db, di, inx) && !lanes.runs(db, di, nh)
    };
    let select_condition = |inst: &Inst, r: Reg| {
        inst.name() == "v_cndmask_b32" && data_sources(inst).is_some_and(|d| !d.contains(&r))
    };
    let union = |lanes: &mut Lanes, all: &[(Reg, Bool)]| all.iter().fold(Bool::FALSE, |u, &(_, c)| lanes.or(u, c));
    let mut changed = true;
    while changed && !lanes.b.overflowed() {
        changed = false;
        for &b in &kept.order {
            let block = &p.blocks[b];
            if kept.phis(b) {
                for ph in &block.phis {
                    let c = lanes.phi(&made, b, ph);
                    changed |= raise(lanes, &mut made, ph.value, c);
                    let c = lanes.phi(&inexact, b, ph);
                    changed |= raise(lanes, &mut inexact, ph.value, c);
                    let c = lanes.phi(&non_hit, b, ph);
                    changed |= raise(lanes, &mut non_hit, ph.value, c);
                    // (a mask joined from a chooser's lanes chooses in them)
                    let c = lanes.phi(&chooser, b, ph);
                    changed |= raise(lanes, &mut chooser, ph.value, c);
                }
            }
            for (i, inst) in block.insts.iter().enumerate().filter(|(i, _)| kept.inst(b, *i)) {
                let operands = reads_of(p, inst);
                let read = lanes.used(&made, inst, b, &operands);
                let conditions: Vec<(Reg, Bool)> =
                    lanes.used(&chooser, inst, b, &operands).into_iter().filter(|&(r, _)| select_condition(inst, r)).collect();
                let chosen = union(lanes, &conditions);
                let (mut new_made, mut new_inexact, mut new_non_hit) = if base_loads.contains(&(b, i)) {
                    (Bool::TRUE, Bool::TRUE, Bool::TRUE)
                } else {
                    (Bool::FALSE, Bool::FALSE, Bool::FALSE)
                };
                if !read.is_empty()
                    && compare(inst)
                    && !read.iter().all(|&(r, _)| status_test(inst, r) || tri_type_test(lanes, &inexact, &non_hit, inst, r))
                {
                    // (a compare's lane bit, where it runs)
                    let c = union(lanes, &read);
                    let c = match lanes.guards[b][i] {
                        Some(g) => lanes.and(g, c),
                        None => c,
                    };
                    for w in &inst.writes {
                        changed |= raise(lanes, &mut chooser, w.1, c);
                    }
                } else if read.iter().any(|&(r, _)| !status_test(inst, r) && !tri_type_test(lanes, &inexact, &non_hit, inst, r))
                    && data_sources(inst).is_some_and(|d| read.iter().any(|(r, _)| d.contains(r)))
                    || chosen != Bool::FALSE
                {
                    // (a copy of the pointer itself is the pointer)
                    let copy = inst.name() == "v_mov_b32"
                        && matches!(
                            inst.fields,
                            Fields::Valu(ref v)
                                if v.abs == 0
                                    && v.neg == 0
                                    && v.opsel == 0
                                    && !v.clamp
                                    && v.omod == 0
                                    && v.sdwa.is_none()
                                    && v.dpp.is_none()
                        );
                    let all = union(lanes, &read);
                    new_made = lanes.or(all, chosen);
                    let not_itself = if copy {
                        let from = lanes.used(&inexact, inst, b, &operands);
                        union(lanes, &from)
                    } else {
                        all
                    };
                    new_inexact = lanes.or(not_itself, chosen);
                    let from_nh = lanes.used(&non_hit, inst, b, &operands);
                    let nh_u = union(lanes, &from_nh);
                    new_non_hit = lanes.or(nh_u, chosen);
                }
                // (a guarded write keeps the old value in the other lanes, made or not)
                for &(r, w) in &inst.writes {
                    let c = lanes.written(&made, inst, b, i, r, new_made);
                    changed |= raise(lanes, &mut made, w, c);
                    let c = lanes.written(&inexact, inst, b, i, r, new_inexact);
                    changed |= raise(lanes, &mut inexact, w, c);
                    let c = lanes.written(&non_hit, inst, b, i, r, new_non_hit);
                    changed |= raise(lanes, &mut non_hit, w, c);
                }
            }
        }
        for (v, c) in kept.through(lanes, &made) {
            changed |= raise(lanes, &mut made, v, c);
        }
        for (v, c) in kept.through(lanes, &inexact) {
            changed |= raise(lanes, &mut inexact, v, c);
        }
        for (v, c) in kept.through(lanes, &non_hit) {
            changed |= raise(lanes, &mut non_hit, v, c);
        }
        for (v, c) in kept.through(lanes, &chooser) {
            changed |= raise(lanes, &mut chooser, v, c);
        }
    }
    if lanes.b.overflowed() {
        return Err(TOO_LARGE.into());
    }
    let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
    for (b, i) in insts {
        let inst = &p.blocks[b].insts[i];
        let operands = reads_of(p, inst);
        let o = inst.machine.offset;
        for (r, c) in lanes.used(&chooser, inst, b, &operands) {
            if !select_condition(inst, r) && lanes.runs(b, i, c) {
                return Err(format!(
                    "a compare of a node pointer's value chooses other than between values: {r:?} at {o:#x} ({})",
                    inst.name()
                ));
            }
        }
        for (r, c) in lanes.used(&made, inst, b, &operands) {
            if !lanes.runs(b, i, c) {
                continue;
            }
            let ok = if status_test(inst, r) {
                let c = lanes.used(&inexact, inst, b, &[r]).first().map_or(Bool::FALSE, |u| u.1);
                !lanes.runs(b, i, c)
            } else if tri_type_test(lanes, &inexact, &non_hit, inst, r) {
                true
            } else {
                compare(inst)
                    || data_sources(inst).is_some_and(|d| d.contains(&r))
                    || at.get(&o).is_some_and(|&(_, what, _, _)| what != Listed::Root)
            };
            if !ok {
                return Err(format!(
                    "a node pointer's value is used other than by the status test or as a listed load's address: {r:?} at {o:#x} ({})",
                    inst.name()
                ));
            }
        }
    }
    Ok(())
}

/// [`memory_check`]'s last item: no use of a field load keeps bits the query does not give.
///
/// The loaded value is followed as it is, with the lanes in which each value holds it (the
/// load's own value where the load runs): into phis and, in the lanes outside its guard,
/// through a vector write under a guard (the old value kept), and through the walks
/// ([`Kept::through`]); not through any instruction that computes from it, each of which is
/// a use. A use counts where some lane can run it with the value there.
fn unknown_bits(
    p: &Program,
    kept: &Kept,
    base_lanes: &Lanes,
    at: &HashMap<usize, (usize, Listed, usize, usize)>,
) -> Result<(), String> {
    let mut loads: Vec<(usize, Listed, usize, usize)> = at.iter().map(|(&o, &(_, what, b, i))| (o, what, b, i)).collect();
    loads.sort_unstable_by_key(|l| l.0);
    let insts: Vec<(usize, usize)> = kept.insts().map(|(b, i, _)| (b, i)).collect();
    let mut lanes = base_lanes.clone();
    for (o, what, b, i) in loads {
        let Some(field) = what.field() else { continue };
        let unknown = field.unknown();
        if unknown == 0 {
            continue;
        }
        let top_prefix = unknown == (!0u32).wrapping_shl(unknown.trailing_zeros());
        let preserves_unknown = |inst: &Inst| -> bool {
            let Fields::Valu(valu) = &inst.fields else {
                return false;
            };
            let plain = valu.abs == 0
                && valu.neg == 0
                && valu.opsel == 0
                && !valu.clamp
                && valu.omod == 0
                && valu.sdwa.is_none()
                && valu.dpp.is_none();
            if !plain {
                return false;
            }
            match inst.name() {
                "v_mov_b32" => true,
                // Two's-complement add/sub carries only flow upward toward more significant bits,
                // so a contiguous top-bit unknown prefix (e.g. bits 24..31 = 0xFF00_0000) stays
                // confined to those same top bits until a downstream mask/shift drops them.
                "v_add_nc_u32" | "v_sub_nc_u32" | "v_subrev_nc_u32" if top_prefix => true,
                _ => false,
            }
        };
        let mut was_fresh = false;
        let run_load = |lanes: &mut Lanes| -> Result<(), String> {
            // (the load's own value holds the field where it runs; elsewhere its old value)
            let mut holds: HashMap<Value, Bool> = HashMap::new();
            let mut changed = true;
            while changed && !lanes.b.overflowed() {
                changed = false;
                for &blk in &kept.order {
                    let block = &p.blocks[blk];
                    if kept.phis(blk) {
                        for ph in &block.phis {
                            let c = lanes.phi(&holds, blk, ph);
                            changed |= raise(lanes, &mut holds, ph.value, c);
                        }
                    }
                    for (k, inst) in block.insts.iter().enumerate().filter(|(k, _)| kept.inst(blk, *k)) {
                        let new = if (blk, k) == (b, i) {
                            Bool::TRUE
                        } else if preserves_unknown(inst) {
                            if let Some(data) = data_sources(inst) {
                                lanes.sources(&holds, inst, blk, &data)
                            } else {
                                Bool::FALSE
                            }
                        } else {
                            Bool::FALSE
                        };
                        for &(r, w) in &inst.writes {
                            let c = lanes.written(&holds, inst, blk, k, r, new);
                            changed |= raise(lanes, &mut holds, w, c);
                        }
                    }
                }
                for (v, c) in kept.through(lanes, &holds) {
                    changed |= raise(lanes, &mut holds, v, c);
                }
            }
            if lanes.b.overflowed() {
                return Err(TOO_LARGE.into());
            }
            for &(blk, k) in &insts {
                let inst = &p.blocks[blk].insts[k];
                let operands = reads_of(p, inst);
                let mut read = Vec::new();
                for (r, c) in lanes.used(&holds, inst, blk, &operands) {
                    if lanes.runs(blk, k, c) {
                        read.push(r);
                    }
                }
                if lanes.b.overflowed() {
                    return Err(TOO_LARGE.into());
                }
                for r in read {
                    let Fields::Valu(valu) = &inst.fields else {
                        return Err(format!("the field load at {o:#x} ({field:?}) is read at {:#x} other than by an ALU instruction", inst.machine.offset));
                    };
                    let this = |op: &Operand| regs_of(op).first() == Some(&r);
                    let plain = valu.abs == 0 && valu.neg == 0 && valu.opsel == 0 && valu.sdwa.is_none() && valu.dpp.is_none();
                    let k = |n: usize| valu.src.get(n).and_then(constant);
                    let drops = preserves_unknown(inst)
                        || (plain
                            && match (inst.name(), &valu.src[..]) {
                                ("v_and_b32", [a, c]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
                                ("v_and_b32", [c, a]) if this(a) => constant(c).is_some_and(|c| c & unknown == 0),
                                ("v_lshrrev_b32", [_, a]) if this(a) => k(0).is_some_and(|s| s < 32 && unknown >> s == 0),
                                ("v_bfe_u32", [a, _, _]) if this(a) => match (k(1), k(2)) {
                                    (Some(off), Some(width)) if off < 32 && width < 32 => (unknown >> off) & ((1u32 << width) - 1) == 0,
                                    _ => false,
                                },
                                _ => false,
                            });
                    if !drops {
                        return Err(format!(
                            "the field load at {o:#x} ({field:?}): its use at {:#x} ({}) may keep bits the query does not give",
                            inst.machine.offset,
                            inst.name()
                        ));
                    }
                }
            }
            Ok(())
        };
        if lanes.b.node_count() > 512_000 {
            lanes = base_lanes.clone();
            was_fresh = true;
        }
        if let Err(err) = run_load(&mut lanes) {
            if err == TOO_LARGE && !was_fresh {
                lanes = base_lanes.clone();
                run_load(&mut lanes)?;
            } else {
                return Err(err);
            }
        }
    }
    Ok(())
}

/// `p` with the substitution [`plan`] verified on it, in SSA form anew.
fn apply(plan: &Plan, p: &Program) -> Result<Program, ShaderError> {
    crate::ir::rebuilt(p, |blocks| edit(plan, blocks, p.wave64, p.vgprs))
}

/// Builds the preserved scalar instructions for `site` from `blocks` before `blocks[e]` is rewritten.
fn build_scalar_keep_insts(
    site: &LiftedSite,
    blocks: &[Block],
    wave64: bool,
    vgprs: u16,
) -> Result<Vec<Inst>, &'static str> {
    let mut out = Vec::with_capacity(site.scalar_keeps.len());
    let (op, name) = if wave64 { (4u32, "s_mov_b64") } else { (3u32, "s_mov_b32") };
    let exec = u32::from(EXEC);
    for keep in &site.scalar_keeps {
        match keep {
            ScalarKeep::Exec { reg } => {
                let inst = encoded(
                    crate::gfx10::Words::from([0xBE80_0000 | u32::from(*reg) << 16 | op << 8 | exec]),
                    Encoding::Sop1,
                    op as u16,
                    name,
                    site.entry,
                    wave64,
                    vgprs,
                )?;
                out.push(inst);
            }
            ScalarKeep::Inst { offset, .. } => {
                let mut found = blocks
                    .iter()
                    .flat_map(|b| b.insts.iter())
                    .filter(|i| i.machine.offset == *offset)
                    .cloned();
                let inst = found.next().ok_or("scalar keep instruction")?;
                out.push(inst);
            }
        }
    }
    Ok(out)
}

/// [`apply`] on the blocks without phis (registers named, values renamed afterwards).
fn edit(plan: &Plan, blocks: &mut Vec<Block>, wave64: bool, vgprs: u16) -> Result<(), &'static str> {
    let find = |blocks: &[Block], offset: usize| blocks.iter().position(|b| b.offset == offset);
    // Snapshot preserved scalar instructions before any walk block is rewritten.
    let mut all_keeps: Vec<Vec<Inst>> = Vec::with_capacity(plan.sites.len());
    for planned in &plan.sites {
        all_keeps.push(build_scalar_keep_insts(&planned.site, blocks, wave64, vgprs)?);
    }
    let mut inited_body = false;
    let mut inited_fields: HashSet<u8> = HashSet::new();
    for (planned, keeps) in plan.sites.iter().zip(all_keeps) {
        let site = &planned.site;
        let e = find(blocks, site.entry).ok_or("E")?;
        let x = find(blocks, site.exit).ok_or("X")?;
        let need_fields_init = (!site.loads.is_empty() || !site.peers.is_empty())
            && inited_fields.insert(planned.fields);
        let need_body_init = site.body.is_some() && !std::mem::replace(&mut inited_body, true);
        if let Some(range) = &planned.body {
            for &r in &site.roots {
                replace_load(blocks, r, Source::Const(1), wave64, vgprs)?;
            }
            body_loop(planned, range, keeps, blocks, wave64, vgprs)?;
            if need_body_init || need_fields_init {
                init(planned, blocks, wave64);
            }
        } else {
            for &(o, field) in &site.loads {
                replace_committed_load(planned, blocks, o, field, wave64, vgprs)?;
            }
            let q = planned.synthetic(Kind::Query);
            let mut insts = keeps;
            insts.push(q.inst_for(site, site.entry, wave64));
            blocks[e].insts = insts;
            blocks[e].exit = Exit::Jump(x);
            for &r in &site.roots {
                replace_load(blocks, r, Source::Const(1), wave64, vgprs)?;
            }
            if need_fields_init {
                init(planned, blocks, wave64);
            }
        }
    }
    drop_unreachable(blocks);
    Ok(())
}

/// The spare registers of a site 0 at the program's start.
fn init(planned: &Planned, blocks: &mut [Block], wave64: bool) {
    let i = planned.synthetic(Kind::Init);
    let start = blocks[0].offset;
    blocks[0].insts.insert(0, i.inst_for(&planned.site, start, wave64));
}

/// What a listed load becomes.
#[derive(Clone, Copy)]
enum Source {
    Const(u8),
    Reg(u8),
}

/// Replaces a listed committed field load at `offset`: scalar/field copies via [`replace_load`],
/// or a [`Field::VertexPos`] `global_load_dwordx3` with [`Kind::VertexPos`].
fn replace_committed_load(
    planned: &Planned,
    blocks: &mut [Block],
    offset: usize,
    field: Field,
    wave64: bool,
    vgprs: u16,
) -> Result<(), &'static str> {
    match field {
        Field::VertexPos => {
            let mut found = false;
            for block in blocks.iter_mut() {
                for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
                    found = true;
                    let Fields::Flat { addr: Some(Operand::Vector { reg: addr_lo, .. }), .. } = inst.fields else {
                        return Err("vertex load address");
                    };
                    let Some(&(Reg::V(dst), _)) = inst.writes.first() else {
                        return Err("vertex load destination");
                    };
                    let syn = Synthetic {
                        kind: Kind::VertexPos,
                        site: planned.ordinal,
                        spare: addr_lo,
                        fields: planned.fields,
                        extra: dst,
                    };
                    *inst = syn.inst_for(&planned.site, offset, wave64);
                }
            }
            if found { Ok(()) } else { Err("vertex load") }
        }
        Field::VertexOrder => replace_load(blocks, offset, Source::Const(9), wave64, vgprs),
        Field::Base | Field::Zero => replace_load(blocks, offset, Source::Const(0), wave64, vgprs),
        Field::ObjToWorldRow(row) => {
            let mut found = false;
            for block in blocks.iter_mut() {
                for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
                    found = true;
                    let Some(&(Reg::V(dst), _)) = inst.writes.first() else {
                        return Err("transform load destination");
                    };
                    let syn = Synthetic {
                        kind: Kind::TransformRow,
                        site: planned.ordinal,
                        spare: row,
                        fields: planned.fields,
                        extra: dst,
                    };
                    *inst = syn.inst_for(&planned.site, offset, wave64);
                }
            }
            if found { Ok(()) } else { Err("transform load") }
        }
        _ => {
            let k = field.slot().ok_or("listed load slot")?;
            replace_load(blocks, offset, Source::Reg(planned.fields + k), wave64, vgprs)
        }
    }
}

/// The listed load at `offset` (in every block holding it) replaced by a copy of `from`
/// into its destination: `v_mov_b32` or `s_mov_b32`.
fn replace_load(blocks: &mut [Block], offset: usize, from: Source, wave64: bool, vgprs: u16) -> Result<(), &'static str> {
    let mut found = false;
    for block in blocks.iter_mut() {
        for inst in block.insts.iter_mut().filter(|i| i.machine.offset == offset) {
            found = true;
            let src = match from {
                // (inline constants 0 to 64 are codes 128 to 192)
                Source::Const(k) if k <= 64 => 128 + u32::from(k),
                Source::Reg(v) => 256 + u32::from(v),
                Source::Const(_) => return Err("listed load replacement"),
            };
            let machine = match (inst.writes.first().map(|w| w.0), from) {
                // v_mov_b32 v<dst>, src
                (Some(Reg::V(dst)), _) => Instruction {
                    offset,
                    encoding: Encoding::Vop1,
                    opcode: 1,
                    words: crate::gfx10::Words::from([0x7E00_0000 | u32::from(dst) << 17 | 1 << 9 | src]),
                },
                // s_mov_b32 s<dst>, constant
                (Some(Reg::S(dst)), Source::Const(_)) if dst < 106 => Instruction {
                    offset,
                    encoding: Encoding::Sop1,
                    opcode: 3,
                    words: crate::gfx10::Words::from([0xBE80_0000 | u32::from(dst) << 16 | 3 << 8 | src]),
                },
                _ => return Err("listed load destination"),
            };
            *inst = crate::ir::inst_of(machine, wave64, vgprs)
                .map_err(|_| "listed load replacement")?
                .ok_or("listed load replacement")?;
        }
    }
    if found { Ok(()) } else { Err("listed load") }
}

/// An instruction we encode, checked to decode as `name`.
fn encoded(words: crate::gfx10::Words, encoding: Encoding, opcode: u16, name: &str, offset: usize, wave64: bool, vgprs: u16) -> Result<Inst, &'static str> {
    let machine = Instruction { offset, encoding, opcode, words };
    let inst = crate::ir::inst_of(machine, wave64, vgprs).map_err(|_| "an instruction the substitution encodes")?.ok_or("an instruction the substitution encodes")?;
    if inst.name() != name {
        return Err("an instruction the substitution encodes decodes otherwise");
    }
    Ok(inst)
}

/// The substitution of a site with a candidate body: E traces the ray and goes to
/// the loop head P; P steps the query and, where it has a candidate, goes to P' (the
/// candidate's registers) and the body from C; the body goes from J to the commit and back
/// to P; where the query is done, P goes to X' (the committed hit's registers) and X. The
/// listed field loads become copies of the field registers.
fn body_loop(
    planned: &Planned,
    range: &Range,
    keeps: Vec<Inst>,
    blocks: &mut Vec<Block>,
    wave64: bool,
    vgprs: u16,
) -> Result<(), &'static str> {
    let site = &planned.site;
    let body = site.body.as_ref().ok_or("body")?;
    let (e, x) = (planned.e, planned.x);
    let s = planned.synthetic(Kind::Candidate);
    for &(o, field) in &site.loads {
        replace_committed_load(planned, blocks, o, field, wave64, vgprs)?;
    }
    for &(o, field) in &body.loads {
        let from = field.slot().map_or(Source::Const(0), |k| Source::Reg(s.spare + CANDIDATE_FIELDS + k));
        replace_load(blocks, o, from, wave64, vgprs)?;
    }
    let n = blocks.len();
    let (head, cand, commit, out) = (n, n + 1, n + 2, n + 3);
    let block = |offset: usize, insts: Vec<Inst>, exit: Exit| Block { offset, preds: Vec::new(), phis: Vec::new(), insts, exit };
    // The body from C to J.
    let (c, j) = (range.c, range.j);
    let into = if c.1 == 0 {
        c.0
    } else {
        let end = if c.0 == j.0 { j.1 } else { blocks[c.0].insts.len() };
        let tail = blocks[c.0].insts[c.1..end].to_vec();
        let exit = if c.0 == j.0 { Exit::Jump(commit) } else { blocks[c.0].exit };
        blocks.push(block(body.c, tail, exit));
        n + 4
    };
    if c.1 == 0 || c.0 != j.0 {
        blocks[j.0].insts.truncate(j.1);
        blocks[j.0].exit = Exit::Jump(commit);
    }
    // E, P, P', the commit and X'; where the walk never writes VCC, K keeps it from E to X'
    // (s_mov_b32 / s_mov_b64 s<K>, vcc at E, and back at X').
    let (op, name) = if wave64 { (4, "s_mov_b64") } else { (3, "s_mov_b32") };
    let vcc = u32::from(crate::ir::VCC);
    let mov = |dst: u32, src: u32, offset: usize| {
        encoded(crate::gfx10::Words::from([0xBE80_0000 | dst << 16 | op << 8 | src]), Encoding::Sop1, op as u16, name, offset, wave64, vgprs)
    };
    let (save, restore) = match planned.vcc {
        Some(k) => (vec![mov(u32::from(k), vcc, site.entry)?], vec![mov(vcc, u32::from(k), site.exit)?]),
        None => (Vec::new(), Vec::new()),
    };
    let mut entry_insts = keeps;
    entry_insts.push(planned.synthetic(Kind::Trace).inst_for(site, site.entry, wave64));
    entry_insts.extend(save);
    blocks[e].insts = entry_insts;
    blocks[e].exit = Exit::Jump(head);
    let flag = u32::from(planned.synthetic(Kind::Proceed).spare + PROCEED);
    // v_cmp_ne_u32_e32 vcc, 0, v<flag>; s_cbranch_vccz (to X')
    let test = encoded(crate::gfx10::Words::from([0x7C00_0000 | 0xC5 << 17 | flag << 9 | 128]), Encoding::Vopc, 0xC5, "v_cmp_ne_u32", site.entry, wave64, vgprs)?;
    let branch = encoded(crate::gfx10::Words::from([0xBF80_0000 | 6 << 16]), Encoding::Sopp, 6, "s_cbranch_vccz", site.entry, wave64, vgprs)?;
    let proceed = planned.synthetic(Kind::Proceed).inst_for(site, site.entry, wave64);
    let mut cand_insts = vec![s.inst_for(site, body.c, wave64)];
    for &sc in &body.scalar_candidates {
        // Initialize each scalarized candidate instance register to 1 (non-zero hit sentinel;
        // every listed candidate field load is replaced by the host RayQuery field VGPR).
        let word = 0xBE80_0381 | (u32::from(sc) << 16);
        cand_insts.push(encoded(
            crate::gfx10::Words::from([word]),
            Encoding::Sop1,
            3,
            "s_mov_b32",
            body.c,
            wave64,
            vgprs,
        )?);
    }
    let mut added = vec![
        block(site.entry, vec![proceed, test, branch], Exit::Branch { taken: out, not_taken: cand }),
        block(body.c, cand_insts, Exit::Jump(into)),
        block(body.j, vec![planned.synthetic(Kind::Commit).inst_for(site, body.j, wave64)], Exit::Jump(head)),
        block(site.exit, [vec![planned.synthetic(Kind::Committed).inst_for(site, site.exit, wave64)], restore].concat(), Exit::Jump(x)),
    ];
    // (C's tail, if C was inside its block, after them)
    let tail: Vec<Block> = blocks.drain(n..).collect();
    blocks.append(&mut added);
    blocks.extend(tail);
    Ok(())
}

/// Removes the blocks no longer reached from the entry, keeping the others in order.
fn drop_unreachable(blocks: &mut Vec<Block>) {
    let mut seen = vec![false; blocks.len()];
    let mut work = vec![0];
    seen[0] = true;
    while let Some(b) = work.pop() {
        for s in blocks[b].exit.successors() {
            if !seen[s] {
                seen[s] = true;
                work.push(s);
            }
        }
    }
    let mut new = vec![usize::MAX; blocks.len()];
    let mut n = 0;
    for (b, &s) in seen.iter().enumerate() {
        if s {
            new[b] = n;
            n += 1;
        }
    }
    let old = std::mem::take(blocks);
    for (b, mut block) in old.into_iter().enumerate() {
        if !seen[b] {
            continue;
        }
        block.exit = match block.exit {
            Exit::Jump(t) => Exit::Jump(new[t]),
            Exit::Branch { taken, not_taken } => Exit::Branch { taken: new[taken], not_taken: new[not_taken] },
            other => other,
        };
        blocks.push(block);
    }
}

/// Base ordinal for dynamically lifted sites (disjoint from static `TABLE` ordinals).
const DYNAMIC_ORDINAL_BASE: u32 = 0x1000;

/// Computes immediate dominators on the reachable CFG rooted at entry block `0`
/// (Cooper–Harvey–Kennedy). Returns `None` for block `0` and unreachable blocks.
fn compute_idom(p: &Program, order: &[usize], rpo: &[usize]) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let m = order.len();
    if m == 0 {
        return vec![None; n];
    }
    let mut idom_rpo = vec![usize::MAX; m];
    idom_rpo[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom_rpo: &[usize]| -> usize {
        while a != b {
            while a > b {
                a = idom_rpo[a];
            }
            while b > a {
                b = idom_rpo[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &b in &order[1..] {
            let mut new_idom = usize::MAX;
            for &q in &p.blocks[b].preds {
                let qr = rpo[q];
                if qr != usize::MAX && idom_rpo[qr] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        qr
                    } else {
                        intersect(qr, new_idom, &idom_rpo)
                    };
                }
            }
            if new_idom != usize::MAX && idom_rpo[rpo[b]] != new_idom {
                idom_rpo[rpo[b]] = new_idom;
                changed = true;
            }
        }
    }
    let mut idom = vec![None; n];
    for &b in &order[1..] {
        let d = idom_rpo[rpo[b]];
        if d != usize::MAX {
            idom[b] = Some(order[d]);
        }
    }
    idom
}

/// Computes immediate post-dominators on the reachable CFG by running
/// Cooper–Harvey–Kennedy on the reversed graph rooted at a virtual `EXIT` node
/// connected to every reachable exit block (`Exit::End` / `Exit::Indirect`).
fn compute_ipdom(p: &Program, rpo: &[usize]) -> Vec<Option<usize>> {
    let n = p.blocks.len();
    let exit_node = n;
    let total = n + 1;

    let mut rev_succs: Vec<Vec<usize>> = vec![Vec::new(); total];
    let mut rev_preds: Vec<Vec<usize>> = vec![Vec::new(); total];
    for b in 0..n {
        if rpo[b] == usize::MAX {
            continue;
        }
        let succs = p.blocks[b].exit.successors();
        if succs.is_empty() {
            rev_succs[exit_node].push(b);
            rev_preds[b].push(exit_node);
        } else {
            for s in succs {
                if rpo[s] != usize::MAX {
                    rev_succs[s].push(b);
                    rev_preds[b].push(s);
                }
            }
        }
    }

    // Iterative postorder on the reversed graph rooted at `exit_node`.
    let mut visited = vec![false; total];
    let mut postorder = Vec::with_capacity(total);
    let mut stack: Vec<(usize, usize)> = vec![(exit_node, 0)];
    visited[exit_node] = true;
    while let Some((u, idx)) = stack.last_mut() {
        let u_val = *u;
        if *idx < rev_succs[u_val].len() {
            let v = rev_succs[u_val][*idx];
            *idx += 1;
            if !visited[v] {
                visited[v] = true;
                stack.push((v, 0));
            }
        } else {
            postorder.push(u_val);
            stack.pop();
        }
    }
    postorder.reverse();
    let rev_order = postorder;
    let m = rev_order.len();
    if m == 0 {
        return vec![None; n];
    }
    let mut rev_rpo = vec![usize::MAX; total];
    for (idx, &u) in rev_order.iter().enumerate() {
        rev_rpo[u] = idx;
    }

    let mut idom_rpo = vec![usize::MAX; m];
    idom_rpo[0] = 0;
    let intersect = |mut a: usize, mut b: usize, idom_rpo: &[usize]| -> usize {
        while a != b {
            while a > b {
                a = idom_rpo[a];
            }
            while b > a {
                b = idom_rpo[b];
            }
        }
        a
    };
    let mut changed = true;
    while changed {
        changed = false;
        for &u in &rev_order[1..] {
            let mut new_idom = usize::MAX;
            for &q in &rev_preds[u] {
                let qr = rev_rpo[q];
                if qr != usize::MAX && idom_rpo[qr] != usize::MAX {
                    new_idom = if new_idom == usize::MAX {
                        qr
                    } else {
                        intersect(qr, new_idom, &idom_rpo)
                    };
                }
            }
            if new_idom != usize::MAX && idom_rpo[rev_rpo[u]] != new_idom {
                idom_rpo[rev_rpo[u]] = new_idom;
                changed = true;
            }
        }
    }

    let mut ipdom = vec![None; n];
    for &u in &rev_order[1..] {
        if u < n {
            let d = idom_rpo[rev_rpo[u]];
            if d != usize::MAX {
                let target = rev_order[d];
                if target < n {
                    ipdom[u] = Some(target);
                }
            }
        }
    }
    ipdom
}

/// Whether `inst` has a side effect forbidden inside a lifted BVH walk (matches `check_site`).
fn inst_forbidden_in_walk(inst: &Inst) -> bool {
    let name = inst.name();
    let memory = matches!(
        inst.fields,
        Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
    );
    if matches!(inst.fields, Fields::Exp { .. })
        || memory && (name.contains("store") || name.contains("atomic"))
        || name == "s_sendmsg"
    {
        return true;
    }
    if let Fields::Ds { gds, .. } = inst.fields {
        let plain = ["ds_read", "ds_write", "ds_swizzle", "ds_permute", "ds_bpermute"]
            .iter()
            .any(|p| name.starts_with(p));
        if gds || !(plain || name == "ds_wrxchg_rtn_b32") {
            return true;
        }
    }
    false
}

/// Whether `target` lies on a non-empty directed cycle staying entirely within `w`.
fn in_cycle_within(p: &Program, w: &[bool], target: usize) -> bool {
    let mut seen = vec![false; p.blocks.len()];
    let mut work: Vec<usize> = p.blocks[target]
        .exit
        .successors()
        .into_iter()
        .filter(|&s| w[s])
        .collect();
    while let Some(b) = work.pop() {
        if b == target {
            return true;
        }
        if std::mem::replace(&mut seen[b], true) {
            continue;
        }
        for s in p.blocks[b].exit.successors() {
            if w[s] && !seen[s] {
                work.push(s);
            }
        }
    }
    false
}

/// Plain `v_mov_b32` with no modifiers (preserves exact pointer identity).
fn is_plain_v_mov(inst: &Inst) -> bool {
    inst.name() == "v_mov_b32"
        && matches!(
            inst.fields,
            Fields::Valu(ref v)
                if v.abs == 0
                    && v.neg == 0
                    && v.opsel == 0
                    && !v.clamp
                    && v.omod == 0
                    && v.sdwa.is_none()
                    && v.dpp.is_none()
        )
}

/// Backward kill/gen liveness over blocks outside `all_walks`, returning VGPRs live-in at
/// each block `b` (a fallback when `Lanes` cannot be built or overflows).
fn simple_vgpr_live_in(
    p: &Program,
    all_walks: &[bool],
    ends: &[(usize, usize, &[u8], &[(u8, Meaning)])],
    skip: &dyn Fn(&Inst, Reg) -> bool,
) -> Vec<BTreeSet<u8>> {
    let n = p.blocks.len();
    let mut live: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if let Some(&(_, x, ray, outputs)) = ends.iter().find(|&&(e, _, _, _)| e == b) {
                let mut now = live[x].clone();
                for &(r, m) in outputs {
                    if !m.reads_entry() {
                        now.remove(&r);
                    }
                }
                for &r in ray {
                    now.insert(r);
                }
                if now != live[b] {
                    live[b] = now;
                    changed = true;
                }
                continue;
            }
            if all_walks[b] {
                continue;
            }
            let mut now = BTreeSet::new();
            for s in p.blocks[b].exit.successors() {
                now.extend(&live[s]);
            }
            for inst in p.blocks[b].insts.iter().rev() {
                // Only unconditional writes kill; guarded writes preserve inactive lanes.
                for &(r, _) in &inst.writes {
                    if let Reg::V(v) = r
                        && !old_reads(inst).contains(&r)
                    {
                        now.remove(&v);
                    }
                }
                for r in reads_of(p, inst) {
                    if let Reg::V(v) = r
                        && !skip(inst, r)
                    {
                        now.insert(v);
                    }
                }
            }
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    live
}

/// Returns `true` when `a` dominates `b` in the dominator tree `idom`.
fn dominates(idom: &[Option<usize>], a: usize, mut b: usize) -> bool {
    loop {
        if a == b {
            return true;
        }
        let Some(next) = idom[b] else {
            return false;
        };
        if next == b {
            return false;
        }
        b = next;
    }
}

/// Maps every instruction-defined SSA `Value` in `p` to `(block, inst_index)`.
fn build_def_map(p: &Program) -> HashMap<Value, (usize, usize)> {
    let mut defs = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            for &(_, val) in &inst.writes {
                defs.insert(val, (b, i));
            }
        }
    }
    defs
}

/// Resolves the effective byte offset of a `global_load_dword` instruction inside a BVH
/// node/instance structure, inspecting both the instruction's immediate `Fields::Flat::offset`
/// and low-word address arithmetic (`v_or_b32`, `s_or_b32`, `v_add_*`, `s_add_*`,
/// `v_lshl_add_u32` addend, `v_cndmask_b32`, `v_mov_b32`, `s_mov_b32`) when `offset == 0`.
fn effective_flat_offset(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    inst: &Inst,
) -> Option<u32> {
    let Fields::Flat { addr, offset, .. } = &inst.fields else {
        return None;
    };
    if *offset < 0 {
        return None;
    }
    let imm = *offset as u32;
    let Some(Operand::Vector { reg, .. }) = *addr else {
        return Some(imm);
    };
    let Some(start_val) = inst.read(Reg::V(reg)) else {
        return Some(imm);
    };

    fn find_const_offset(
        p: &Program,
        def_of: &HashMap<Value, (usize, usize)>,
        val: Value,
        depth: u8,
    ) -> Option<u32> {
        if depth == 0 {
            return None;
        }
        let &(b, i) = def_of.get(&val)?;
        let def = &p.blocks[b].insts[i];
        let name = def.name();
        let is_field_const = |c: u32| c != 0 && c <= 128 && c % 4 == 0;
        let combine_two = |ops: &[Operand]| -> Option<u32> {
            let mut total = 0u32;
            let mut found_any = false;
            for op in ops.iter().take(2) {
                if let Some(c) = constant(op) {
                    if is_field_const(c) {
                        total = total.checked_add(c)?;
                        found_any = true;
                    }
                } else {
                    for r in regs_of(op) {
                        if let Some(sv) = def.read(r)
                            && let Some(sub) = find_const_offset(p, def_of, sv, depth - 1)
                        {
                            total = total.checked_add(sub)?;
                            found_any = true;
                            break;
                        }
                    }
                }
            }
            (found_any && total <= 128).then_some(total)
        };
        match (&def.fields, name) {
            (Fields::Valu(v), "v_or_b32" | "v_add_nc_u32" | "v_add_co_u32") => {
                combine_two(&v.src)
            }
            (Fields::Sop { src, .. }, "s_or_b32" | "s_add_u32" | "s_add_i32") => {
                combine_two(src)
            }
            (Fields::Valu(v), "v_lshl_add_u32") => {
                // Only inspect `src[2]` (the addend), never `src[1]` (the shift amount).
                if let Some(op) = v.src.get(2) {
                    if let Some(c) = constant(op)
                        && is_field_const(c)
                    {
                        return Some(c);
                    }
                    for r in regs_of(op) {
                        if let Some(sv) = def.read(r)
                            && let Some(found) = find_const_offset(p, def_of, sv, depth - 1)
                        {
                            return Some(found);
                        }
                    }
                }
                None
            }
            (Fields::Valu(v), "v_cndmask_b32") => {
                for op in v.src.iter().take(2) {
                    if let Some(c) = constant(op)
                        && is_field_const(c)
                    {
                        return Some(c);
                    }
                }
                for op in v.src.iter().take(2) {
                    for r in regs_of(op) {
                        if let Some(sv) = def.read(r)
                            && let Some(found) = find_const_offset(p, def_of, sv, depth - 1)
                        {
                            return Some(found);
                        }
                    }
                }
                None
            }
            (Fields::Valu(v), "v_mov_b32") => {
                let op = v.src.first()?;
                if let Some(c) = constant(op)
                    && is_field_const(c)
                {
                    return Some(c);
                }
                for r in regs_of(op) {
                    if let Some(sv) = def.read(r)
                        && let Some(found) = find_const_offset(p, def_of, sv, depth - 1)
                    {
                        return Some(found);
                    }
                }
                None
            }
            (Fields::Sop { src, .. }, "s_mov_b32") => {
                let op = src.first()?;
                if let Some(c) = constant(op)
                    && is_field_const(c)
                {
                    return Some(c);
                }
                for r in regs_of(op) {
                    if let Some(sv) = def.read(r)
                        && let Some(found) = find_const_offset(p, def_of, sv, depth - 1)
                    {
                        return Some(found);
                    }
                }
                None
            }
            _ => None,
        }
    }

    let addr_off = find_const_offset(p, def_of, start_val, 6).unwrap_or(0);
    imm.checked_add(addr_off)
}

/// Exact lane-condition backward liveness over a candidate body's `range` for registers in
/// `tracked`, using the same `backward` and `Lanes::carry_back` logic as `lane_live_sets` so
/// infeasible `if`/`else` diamond CFG paths (killed by `EXEC` masks) never produce false
/// live-ins at `C`. Returns `None` on BDD overflow so callers can fall back cleanly.
fn body_live_in_lanes<'a>(
    p: &Program,
    base_lanes: &Lanes<'a>,
    work_lanes: &mut Lanes<'a>,
    range: &Range,
    decision: u8,
    tracked: &HashSet<Reg>,
) -> Option<BTreeSet<Reg>> {
    if tracked.is_empty() {
        return Some(BTreeSet::new());
    }
    let range_blks: Vec<usize> = (0..p.blocks.len())
        .rev()
        .filter(|&b| range.blocks[b])
        .collect();
    let mut regs: Vec<Reg> = tracked.iter().copied().collect();
    regs.sort_unstable();
    let mut live_out = BTreeSet::new();
    let mut stack: Vec<&[Reg]> = regs.chunks(16).rev().collect();
    while let Some(chunk) = stack.pop() {
        if work_lanes.b.node_count() > 512_000 || work_lanes.b.overflowed() {
            *work_lanes = base_lanes.clone();
        }
        let batch: HashSet<Reg> = chunk.iter().copied().collect();
        let mut live: HashMap<usize, Live> = HashMap::with_capacity(range_blks.len());
        let mut at_c: Live = Live::new();
        let mut changed = true;
        let mut overflow = false;
        while changed {
            if work_lanes.b.overflowed() {
                overflow = true;
                break;
            }
            changed = false;
            for &b in &range_blks {
                let from = if b == range.c.0 { range.c.1 } else { 0 };
                let (to, mut now) = if b == range.j.0 {
                    let mut after = Live::new();
                    if batch.contains(&Reg::V(decision)) {
                        add_read(work_lanes, &mut after, Reg::V(decision), b, Bool::TRUE);
                    }
                    (range.j.1, after)
                } else {
                    let edges = match p.blocks[b].exit {
                        Exit::Jump(t) => vec![(t, true)],
                        Exit::Branch { taken, not_taken } => vec![(taken, true), (not_taken, false)],
                        Exit::End => Vec::new(),
                        Exit::Indirect => return None,
                    };
                    let mut acc = Live::new();
                    for (s, taken) in edges {
                        if !range.blocks[s] {
                            continue;
                        }
                        let Some(n) = work_lanes.incoming[s].iter().position(|&e| e == (b, taken)) else {
                            return None;
                        };
                        if let Some(s_live) = live.get(&s) {
                            for (r, reads) in s_live {
                                for (&at, &c) in reads {
                                    let c = if at == ANYWHERE || at == TOP_LANE {
                                        work_lanes.carry_back_anywhere(c, s, n)
                                    } else {
                                        work_lanes.carry_back(c, s, n)
                                    };
                                    add_read(work_lanes, &mut acc, *r, at, c);
                                }
                            }
                        }
                    }
                    (p.blocks[b].insts.len(), acc)
                };
                backward(p, work_lanes, b, from..to, &mut now, &|_, _| false, Some(&batch));
                let slot = if b == range.c.0 {
                    &mut at_c
                } else {
                    live.entry(b).or_default()
                };
                if now != *slot {
                    *slot = now;
                    changed = true;
                }
            }
        }
        if overflow || work_lanes.b.overflowed() {
            *work_lanes = base_lanes.clone();
            if chunk.len() == 1 {
                return None;
            }
            let mid = chunk.len() / 2;
            stack.push(&chunk[mid..]);
            stack.push(&chunk[..mid]);
            continue;
        }
        for (&r, reads) in &at_c {
            if reads.iter().any(|(&at, &c)| {
                c != Bool::FALSE && (at == ANYWHERE || at == TOP_LANE || range.blocks[at])
            }) {
                live_out.insert(r);
            }
        }
    }
    Some(live_out)
}

/// Backward kill/gen liveness over a candidate body's `range`, returning ALL registers
/// (VGPRs, SGPRs including VCC/S(106), and SCC) genuinely live-in at `C` (read in `range`
/// before being overwritten in `range`).
fn body_live_in_regs(p: &Program, range: &Range) -> BTreeSet<Reg> {
    let n = p.blocks.len();
    let mut live: Vec<BTreeSet<Reg>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if !range.blocks[b] {
                continue;
            }
            let from = if b == range.c.0 { range.c.1 } else { 0 };
            let (to, mut now) = if b == range.j.0 {
                (range.j.1, BTreeSet::new())
            } else {
                let mut s_live = BTreeSet::new();
                for s in p.blocks[b].exit.successors() {
                    if range.blocks[s] {
                        s_live.extend(&live[s]);
                    }
                }
                (p.blocks[b].insts.len(), s_live)
            };
            for inst in p.blocks[b].insts[from..to].iter().rev() {
                for &(r, _) in &inst.writes {
                    if !old_reads(inst).contains(&r) {
                        now.remove(&r);
                    }
                }
                for r in reads_of(p, inst) {
                    now.insert(r);
                }
            }
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    live[range.c.0].clone()
}

/// Backward kill/gen liveness over blocks outside `all_walks`, returning general SGPRs
/// live-in at each block `b` (fallback when `Lanes` cannot be built or overflows).
fn simple_sgpr_live_in(p: &Program, all_walks: &[bool], ends: &[(usize, usize)]) -> Vec<BTreeSet<u8>> {
    let n = p.blocks.len();
    let mut live: Vec<BTreeSet<u8>> = vec![BTreeSet::new(); n];
    let mut changed = true;
    while changed {
        changed = false;
        for b in (0..n).rev() {
            if let Some(&(_, x)) = ends.iter().find(|&&(e, _)| e == b) {
                let now = live[x].clone();
                if now != live[b] {
                    live[b] = now;
                    changed = true;
                }
                continue;
            }
            if all_walks[b] {
                continue;
            }
            let mut now = BTreeSet::new();
            for s in p.blocks[b].exit.successors() {
                now.extend(&live[s]);
            }
            for inst in p.blocks[b].insts.iter().rev() {
                for &(r, _) in &inst.writes {
                    if let Reg::S(s) = r {
                        now.remove(&s);
                    }
                }
                for r in reads_of(p, inst) {
                    if let Reg::S(s) = r {
                        now.insert(s);
                    }
                }
            }
            if now != live[b] {
                live[b] = now;
                changed = true;
            }
        }
    }
    live
}

/// Scans `p` for `image_bvh64_intersect_ray` / `image_bvh_intersect_ray` node tests
/// and dynamically lifts each enclosing single-entry / single-exit BVH traversal walk
/// into a [`LiftedSite`] ready for formal verification via [`check_all_lifted`].
fn discover_sites(native: &crate::NativeProgram, p: &Program) -> Result<Vec<LiftedSite>, String> {
    let order = crate::ir::reverse_postorder(&p.blocks);
    let mut rpo = vec![usize::MAX; p.blocks.len()];
    for (idx, &b) in order.iter().enumerate() {
        rpo[b] = idx;
    }

    let bvh_tests: Vec<(usize, usize, bool)> = p
        .blocks
        .iter()
        .enumerate()
        .filter(|(b, _)| rpo[*b] != usize::MAX)
        .flat_map(|(b, block)| {
            block.insts.iter().enumerate().filter_map(move |(i, inst)| match inst.name() {
                "image_bvh64_intersect_ray" => Some((b, i, true)),
                "image_bvh_intersect_ray" => Some((b, i, false)),
                _ => None,
            })
        })
        .collect();
    if bvh_tests.is_empty() {
        return Ok(Vec::new());
    }

    let idom = compute_idom(p, &order, &rpo);
    let ipdom = compute_ipdom(p, &rpo);

    let block_forbidden: Vec<bool> = p
        .blocks
        .iter()
        .map(|block| block.insts.iter().any(inst_forbidden_in_walk))
        .collect();
    let block_bvh64: Vec<usize> = p
        .blocks
        .iter()
        .map(|block| block.insts.iter().filter(|i| i.name() == "image_bvh64_intersect_ray").count())
        .collect();
    let block_bvh32: Vec<usize> = p
        .blocks
        .iter()
        .map(|block| block.insts.iter().filter(|i| i.name() == "image_bvh_intersect_ray").count())
        .collect();

    #[derive(Clone)]
    struct RawRegion {
        entry_block: usize,
        exit_block: usize,
        blocks: Vec<bool>,
        tests: Vec<(usize, usize, bool)>,
    }

    // Dominator / post-dominator SESE walk-loop discovery:
    // Any valid SESE region (E, X) containing `test_block` has E dominating `test_block`
    // and X strictly post-dominating E. Searching (dom_chain(test_block) x pdom_chain(E))
    // finds walks even when exit-stub blocks (e.g. abort-cap / early-hit stubs) or inner
    // sub-loops cause natural loops to have multiple outside exits, and picks the tightest
    // enclosing region with valid EXEC preservation so outer ray loops are not swallowed.
    let find_region = |test_block: usize, _test_inst: usize, is64: bool| -> Option<(usize, usize, Vec<bool>)> {
        let mut candidates: Vec<(usize, usize, usize, Vec<bool>)> = Vec::new();
        let mut cur_e = Some(test_block);
        while let Some(e) = cur_e {
            cur_e = idom[e];
            // E must be entered from outside the walk (program entry 0 has no outside pred).
            if e == 0 || block_at(p, p.blocks[e].offset) != Some(e) {
                continue;
            }
            let mut cur_x = ipdom[e];
            while let Some(x) = cur_x {
                cur_x = ipdom[x];
                if x == e || block_at(p, p.blocks[x].offset) != Some(x) {
                    continue;
                }
                // W = blocks reachable from E without passing X.
                let mut w = vec![false; p.blocks.len()];
                let mut work = vec![e];
                w[e] = true;
                let mut reaches_x = false;
                let mut bad_exit = false;
                let mut forbidden = false;
                let mut n64 = 0usize;
                let mut n32 = 0usize;
                let mut size = 0usize;
                while let Some(b) = work.pop() {
                    size += 1;
                    if block_forbidden[b] {
                        forbidden = true;
                        break;
                    }
                    n64 += block_bvh64[b];
                    n32 += block_bvh32[b];
                    if is64 && (n64 > 1 || n32 > 0) || !is64 && (n32 > 2 || n64 > 0) {
                        break;
                    }
                    let succs = p.blocks[b].exit.successors();
                    if succs.is_empty() {
                        bad_exit = true;
                        break;
                    }
                    for s in succs {
                        if s == x {
                            reaches_x = true;
                            continue;
                        }
                        if !w[s] {
                            w[s] = true;
                            work.push(s);
                        }
                    }
                }
                // Monotone prunes: moving X further up `ipdom` strictly enlarges W.
                if bad_exit || forbidden {
                    break;
                }
                if is64 && (n64 > 1 || n32 > 0) || !is64 && (n32 > 2 || n64 > 0) {
                    break;
                }
                if !reaches_x || !w[test_block] {
                    continue;
                }
                let exact_tests = if is64 { n64 == 1 && n32 == 0 } else { n32 == 2 && n64 == 0 };
                if !exact_tests {
                    continue;
                }
                if !in_cycle_within(p, &w, test_block) {
                    continue;
                }
                // Single entry (only E entered from reachable outside) and single exit (only X).
                let has_outside_pred = p.blocks[e]
                    .preds
                    .iter()
                    .any(|&q| !w[q] && rpo[q] != usize::MAX);
                if !has_outside_pred {
                    continue;
                }
                let sese_ok = p.blocks.iter().enumerate().filter(|(b, _)| w[*b]).all(|(b, block)| {
                    (b == e || !block.preds.iter().any(|&q| !w[q] && rpo[q] != usize::MAX))
                        && block.exit.successors().iter().all(|&s| w[s] || s == x)
                });
                if !sese_ok {
                    continue;
                }
                if !exec_kept(p, &w, e, x) {
                    continue;
                }
                candidates.push((size, e, x, w));
            }
        }
        if candidates.is_empty() {
            return None;
        }
        candidates.sort_by_key(|&(size, e, x, _)| (size, rpo[e], rpo[x]));
        // Start from the tightest valid SESE walk loop, but expand to an enclosing valid
        // SESE loop when the extra blocks (`outer \ inner`) still belong to the same walk:
        // - consuming raw outputs of ANY `image_bvh*` test inside `inner` (crucial for 32-bit
        //   walks where outer blocks consume the bottom-level test's outputs, not the top-level's),
        // - running LDS traversal-stack ops, or
        // - solely restoring EXEC from an SGPR defined inside `inner` (so `X` moves past the
        //   restore and that SGPR is no longer live-out at `X`).
        let mut chosen = 0usize;
        for next in 1..candidates.len() {
            let inner = &candidates[chosen].3;
            let inner_e = candidates[chosen].1;
            let inner_x = candidates[chosen].2;
            let outer = &candidates[next].3;
            let outer_e = candidates[next].1;
            let is_superset = inner.iter().zip(outer).all(|(&a, &b)| !a || b);
            if !is_superset {
                continue;
            }
            // Never expand `E` backwards into a straight-line preheader (a block with no
            // in-region predecessor): that swallows ray setup, view loads (`s_load_dwordx4`),
            // and pre-loop LDS stack initialization (`ds_write_b32 -1`), turning TLAS base
            // SGPRs into unlisted walk-defined live-outs.
            let expands_entry = outer_e != inner_e;
            if expands_entry && !p.blocks[outer_e].preds.iter().any(|&q| outer[q]) {
                continue;
            }
            if expands_entry
                && p.blocks
                    .iter()
                    .enumerate()
                    .filter(|(b, _)| outer[*b] && !inner[*b])
                    .any(|(_, block)| block.insts.iter().any(|inst| inst.name() == "s_load_dwordx4"))
            {
                continue;
            }
            let inner_bvh_out_vals: HashSet<Value> = bvh_tests
                .iter()
                .filter(|&&(b, _, _)| inner[b])
                .flat_map(|&(b, i, _)| p.blocks[b].insts[i].writes.iter().map(|w| w.1))
                .collect();
            let extra_belongs_to_walk = p
                .blocks
                .iter()
                .enumerate()
                .filter(|(b, _)| outer[*b] && !inner[*b])
                .any(|(_, block)| {
                    block.insts.iter().any(|inst| {
                        let ds_stack = matches!(inst.fields, Fields::Ds { .. })
                            && (inst.name().starts_with("ds_read")
                                || (!expands_entry && inst.name().starts_with("ds_write"))
                                || inst.name() == "ds_wrxchg_rtn_b32");
                        let reads_raw_bvh = inst.reads.iter().any(|&(r, v)| {
                            inner_bvh_out_vals.contains(&v)
                                && !status_test(inst, r)
                                && !is_plain_v_mov(inst)
                                && reads_of(p, inst).contains(&r)
                        });
                        ds_stack || reads_raw_bvh
                    })
                });
            // Also absorb a pure EXEC-restore block at `inner_x` when it reads a walk-defined SGPR.
            let absorbs_exec_restore = !expands_entry
                && outer[inner_x]
                && p.blocks
                    .iter()
                    .enumerate()
                    .filter(|(b, _)| outer[*b] && !inner[*b])
                    .all(|(b, block)| {
                        b == inner_x
                            && !block.insts.is_empty()
                            && block.insts.iter().all(|inst| {
                                matches!(
                                    inst.name(),
                                    "s_mov_b32" | "s_mov_b64" | "s_or_b32" | "s_or_b64" | "s_branch" | "s_nop"
                                )
                            })
                    })
                && {
                    let inner_defs = walk_defs(p, inner, None, false);
                    p.blocks[inner_x].insts.iter().any(|inst| {
                        inst.write(Reg::S(EXEC)).is_some()
                            && reads_of(p, inst)
                                .into_iter()
                                .any(|r| matches!(r, Reg::S(s) if s != EXEC && s != EXEC + 1) && inner_defs.contains(&r))
                    })
                };
            if extra_belongs_to_walk || absorbs_exec_restore {
                chosen = next;
            }
        }
        let (_, e, x, w) = candidates.swap_remove(chosen);
        Some((e, x, w))
    };

    let mut regions: Vec<RawRegion> = Vec::new();
    for &(tb, ti, is64) in &bvh_tests {
        let Some((e, x, w)) = find_region(tb, ti, is64) else {
            return Err(format!(
                "dynamic lifter: node test at {:#x} has no single-entry/single-exit walk loop",
                p.blocks[tb].insts[ti].machine.offset
            ));
        };
        let tests_in_w: Vec<(usize, usize, bool)> = bvh_tests
            .iter()
            .copied()
            .filter(|&(b, _, _)| w[b])
            .collect();
        if let Some(existing) = regions.iter_mut().find(|r| r.entry_block == e && r.exit_block == x) {
            existing.tests = tests_in_w;
        } else if let Some(existing) = regions.iter_mut().find(|r| {
            r.blocks.iter().zip(&w).any(|(&a, &b)| a && b)
                && (r.blocks.iter().zip(&w).all(|(&a, &b)| !a || b)
                    || w.iter().zip(&r.blocks).all(|(&a, &b)| !a || b))
        }) {
            // Keep the enclosing superset region when two tests of the same 32-bit walk
            // produced nested SESE regions covering the same pair of tests.
            let w_is_superset = existing.blocks.iter().zip(&w).all(|(&a, &b)| !a || b);
            if w_is_superset {
                existing.entry_block = e;
                existing.exit_block = x;
                existing.blocks = w;
                existing.tests = tests_in_w;
            }
        } else {
            regions.push(RawRegion {
                entry_block: e,
                exit_block: x,
                blocks: w,
                tests: tests_in_w,
            });
        }
    }

    // Sort regions deterministically in RPO order of entry block.
    regions.sort_by_key(|r| rpo[r.entry_block]);

    // Pre-collect all `s_load_dwordx4` instructions and their forward-derived value sets.
    let order_slice = order.as_slice();
    let s_loads: Vec<(usize, usize, usize, HashSet<Value>)> = p
        .blocks
        .iter()
        .enumerate()
        .flat_map(|(b, block)| {
            block.insts.iter().enumerate().filter_map(move |(i, inst)| {
                if inst.name() != "s_load_dwordx4" {
                    return None;
                }
                let mut derived: HashSet<Value> = inst.writes.iter().map(|w| w.1).collect();
                while order_slice.iter().fold(false, |c, &blk| follow(&p.blocks[blk], &mut derived) | c) {}
                Some((b, i, inst.machine.offset, derived))
            })
        })
        .collect();

    // Optional structurisation + resource tracker for exact liveness and table vs heap views.
    let st_opt = crate::structure::structure(p).ok();
    let res_opt = st_opt
        .as_ref()
        .and_then(|st| crate::resource::track(p, &native.layout, native.stage, Some(st)).ok());

    let def_of = build_def_map(p);
    let walks: Vec<Vec<bool>> = regions.iter().map(|r| r.blocks.clone()).collect();
    let all_walk_blocks: Vec<bool> = (0..p.blocks.len())
        .map(|b| regions.iter().any(|r| r.blocks[b]))
        .collect();

    struct RegionMeta {
        top_offset: usize,
        bottom: Option<usize>,
        tri_test: (usize, usize),
        ray: [u8; 7],
        view_offset: usize,
        heap_view: bool,
        heap_slot_reg: Option<u8>,
        view_seeds: HashSet<Value>,
    }

    let mut metas: Vec<RegionMeta> = Vec::with_capacity(regions.len());
    for region in &regions {
        let mut tests = region.tests.clone();
        tests.sort_by_key(|&(b, i, _)| (rpo[b], i));

        let find_view_for = |tb: usize, ti: usize, is64: bool| {
            let inst = &p.blocks[tb].insts[ti];
            let Fields::Image { addr, rsrc, .. } = &inst.fields else {
                return None;
            };
            s_loads.iter().find(|(_, _, _, derived)| {
                if is64 {
                    addr.iter()
                        .flat_map(regs_of)
                        .take(2)
                        .any(|r| inst.read(r).is_some_and(|v| derived.contains(&v)))
                } else {
                    regs_of(rsrc)
                        .first()
                        .is_some_and(|&r| inst.read(r).is_some_and(|v| derived.contains(&v)))
                }
            })
        };

        // For 32-bit pairs, pick whichever test's `rsrc` derives from the structure view
        // as the top-level test (even if RPO placed the bottom-level block earlier).
        if let [t0, t1] = tests.as_slice()
            && !t0.2
            && !t1.2
            && find_view_for(t0.0, t0.1, false).is_none()
            && find_view_for(t1.0, t1.1, false).is_some()
        {
            tests.swap(0, 1);
        }

        let (top_b, top_i, is64) = tests[0];
        let (bottom, tri_test) = match tests.as_slice() {
            [(_, _, true)] => (None, (top_b, top_i)),
            [(_, _, false), (bb, bi, false)] => (Some(p.blocks[*bb].insts[*bi].machine.offset), (*bb, *bi)),
            [(_, _, false)] => {
                return Err(format!(
                    "dynamic lifter: walk at {:#x} has only one 32-bit image_bvh_intersect_ray",
                    p.blocks[region.entry_block].offset
                ));
            }
            _ => {
                return Err(format!(
                    "dynamic lifter: walk at {:#x} has {} BVH node tests (expected 1 64-bit or 2 32-bit)",
                    p.blocks[region.entry_block].offset,
                    tests.len()
                ));
            }
        };
        let node_dwords = if is64 { 2usize } else { 1usize };
        let top_inst = &p.blocks[top_b].insts[top_i];
        let Fields::Image { addr, .. } = &top_inst.fields else {
            return Err("dynamic lifter: BVH test is not an image instruction".into());
        };
        let addr_vgprs: Vec<u8> = addr
            .iter()
            .flat_map(regs_of)
            .filter_map(|r| match r {
                Reg::V(v) => Some(v),
                _ => None,
            })
            .collect();
        if addr_vgprs.len() != node_dwords + 10 {
            return Err(format!(
                "dynamic lifter: unexpected BVH operand count ({}) at {:#x}",
                addr_vgprs.len(),
                top_inst.machine.offset
            ));
        }
        let mut ray = [0u8; 7];
        ray.copy_from_slice(&addr_vgprs[node_dwords..node_dwords + 7]);

        let view_match = find_view_for(top_b, top_i, is64);

        let (view_offset, heap_view, heap_slot_reg, view_seeds) = match view_match {
            Some(&(vb, vi, off, _)) => {
                let seeds: HashSet<Value> = p.blocks[vb].insts[vi].writes.iter().map(|w| w.1).collect();
                let is_table = res_opt.as_ref().is_none_or(|res| {
                    res.scalar.iter().any(|&(at, ref a)| {
                        at == (vb, vi)
                            && native
                                .layout
                                .get(a.param)
                                .is_some_and(|rp| rp.root == crate::RootType::Table)
                            && a.dynamic.is_none()
                            && a.offset % 32 == 0
                    })
                });
                if is_table {
                    (off, false, None, seeds)
                } else {
                    let slot_reg = p.blocks[vb].insts[vi]
                        .reads
                        .iter()
                        .find_map(|(r, _)| match *r {
                            Reg::V(v) => Some(v),
                            _ => None,
                        });
                    if slot_reg.is_none() {
                        let tracked_heap = res_opt.as_ref().is_some_and(|res| {
                            res.scalar.iter().any(|&(at, ref a)| {
                                at == (vb, vi)
                                    && native.layout.get(a.param).is_some_and(|rp| {
                                        matches!(
                                            rp.root,
                                            crate::RootType::ResourceHeap | crate::RootType::Table
                                        )
                                    })
                            })
                        });
                        if !tracked_heap
                            || all_walk_blocks[vb]
                            || vb == region.entry_block
                            || !dominates(&idom, vb, region.entry_block)
                        {
                            return Err(format!(
                                "dynamic lifter: non-table structure view at {off:#x} is not a dominating heap/table descriptor load"
                            ));
                        }
                    }
                    (off, true, slot_reg, seeds)
                }
            }
            None => {
                return Err(format!(
                    "dynamic lifter: could not trace structure view for node test at {:#x}",
                    top_inst.machine.offset
                ));
            }
        };

        metas.push(RegionMeta {
            top_offset: top_inst.machine.offset,
            bottom,
            tri_test,
            ray,
            view_offset,
            heap_view,
            heap_slot_reg,
            view_seeds,
        });
    }

    // Build `base_lanes` ONCE and reuse across all liveness queries via adaptive batched
    // `lane_live_sets` (tracking only walk-defined VGPRs or SGPRs so large shaders never overflow).
    let base_lanes_opt: Option<Lanes> = st_opt
        .as_ref()
        .and_then(|st| Lanes::new(p, st, res_opt.as_ref()).ok())
        .map(|mut l| {
            l.set_walks(&walks);
            l
        });
    let all_walk_vgprs: HashSet<Reg> = walks
        .iter()
        .flat_map(|w| walk_defs(p, w, None, false))
        .filter(|r| matches!(r, Reg::V(_)))
        .collect();
    let all_walk_sgprs: HashSet<Reg> = walks
        .iter()
        .flat_map(|w| walk_defs(p, w, None, false))
        .filter(|r| {
            matches!(
                r,
                Reg::S(s) if *s != EXEC && (!p.wave64 || *s != EXEC + 1)
            )
        })
        .collect();

    // Compute exact live-in VGPR sets at each site's exit X (using `Lanes` when available,
    // matching `lane_checks`, with backward kill/gen liveness fallback).
    let compute_site_liveness = |probe_sites: &[LiftedSite],
                                 probe_ranges: &[Option<Range>],
                                 skip: &dyn Fn(&Inst, Reg) -> bool|
     -> Vec<BTreeSet<u8>> {
        if let Some(ref base_lanes) = base_lanes_opt {
            let ends: Vec<End> = regions
                .iter()
                .zip(probe_sites)
                .zip(probe_ranges)
                .map(|((reg, site), range)| End {
                    e: reg.entry_block,
                    x: reg.exit_block,
                    site,
                    body: range.clone(),
                    vcc_kept: false,
                })
                .collect();
            if let Ok((live_x, _)) =
                lane_live_sets(p, base_lanes, &ends, skip, &all_walk_vgprs)
            {
                return live_x
                    .into_iter()
                    .map(|set| {
                        set.into_iter()
                            .filter_map(|r| match r {
                                Reg::V(v) => Some(v),
                                _ => None,
                            })
                            .collect()
                    })
                    .collect();
            }
        }
        let simple_ends: Vec<(usize, usize, &[u8], &[(u8, Meaning)])> = regions
            .iter()
            .zip(probe_sites)
            .map(|(reg, site)| (reg.entry_block, reg.exit_block, &site.ray[..], &site.outputs[..]))
            .collect();
        let live = simple_vgpr_live_in(p, &all_walk_blocks, &simple_ends, skip);
        regions.iter().map(|reg| live[reg.exit_block].clone()).collect()
    };

    // Build initial probe sites (empty outputs / no body) to get exact baseline live-outs at X.
    let make_probe_site = |k: usize, outputs: Vec<(u8, Meaning)>, body: Option<LiftedBody>| -> LiftedSite {
        let region = &regions[k];
        let meta = &metas[k];
        LiftedSite {
            entry: p.blocks[region.entry_block].offset,
            exit: p.blocks[region.exit_block].offset,
            test: meta.top_offset,
            bottom: meta.bottom,
            ray: meta.ray,
            view: meta.view_offset,
            heap_view: meta.heap_view,
            heap_slot_reg: meta.heap_slot_reg,
            roots: Vec::new(),
            flags: FORCE_OPAQUE,
            mask: InstanceMask::Const(0xFF),
            tmin: Tmin::Const(0.0),
            outputs,
            scalar_keeps: Vec::new(),
            loads: Vec::new(),
            body,
            peers: Vec::new(),
            abort_cap: None,
            needs_positions: false,
            needs_transform: false,
        }
    };

    let init_probes: Vec<LiftedSite> = (0..regions.len())
        .map(|k| make_probe_site(k, Vec::new(), None))
        .collect();
    let init_ranges: Vec<Option<Range>> = vec![None; regions.len()];
    let baseline_live = compute_site_liveness(&init_probes, &init_ranges, &|_, _| false);

    // Stage 2: Discover optional candidate bodies and exact live-out outputs per region.
    let mut lifted: Vec<LiftedSite> = Vec::with_capacity(regions.len());
    let mut body_ranges: Vec<Option<Range>> = Vec::with_capacity(regions.len());
    let mut preferred_hits: Vec<Option<u8>> = Vec::with_capacity(regions.len());

    for (k, region) in regions.iter().enumerate() {
        let meta = &metas[k];
        let walk_insts: Vec<(usize, usize, &Inst)> = order
            .iter()
            .filter(|&&b| region.blocks[b])
            .flat_map(|&b| p.blocks[b].insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
            .collect();

        let (tb, ti) = meta.tri_test;
        let tri_writes = &p.blocks[tb].insts[ti].writes;
        let tri_seeds = TriTestSeeds {
            t_num: tri_writes.first().map(|w| w.1),
            t_den: tri_writes.get(1).map(|w| w.1),
            bary_i: tri_writes.get(2).map(|w| w.1),
            bary_j: tri_writes.get(3).map(|w| w.1),
        };

        // Discover optional non-opaque candidate body C..J, validated against exact live-outs.
        let (body, body_range, body_hit_dst) = discover_candidate_body(
            p,
            &def_of,
            base_lanes_opt.as_ref(),
            &order,
            &region.blocks,
            &all_walk_blocks,
            region.entry_block,
            region.exit_block,
            &walk_insts,
            &idom,
            &meta.ray,
            &baseline_live[k],
            &make_probe_site(k, Vec::new(), None),
            tri_seeds,
        );

        let outer_insts: Vec<(usize, usize, &Inst)> = walk_insts
            .iter()
            .copied()
            .filter(|&(b, i, _)| body_range.as_ref().is_none_or(|r| !r.contains(b, i)))
            .collect();

        let Some(mask) = infer_instance_mask(p, &def_of, &region.blocks, &walk_insts, &outer_insts) else {
            return Err(format!(
                "dynamic lifter: site {k} (E {:#x}) has dynamic/unresolvable instance mask",
                p.blocks[region.entry_block].offset
            ));
        };
        let Some(cull_flags) = infer_cull_flags(p, &def_of, &region.blocks, &outer_insts, tri_seeds.t_den) else {
            return Err(format!(
                "dynamic lifter: site {k} (E {:#x}) has dynamic/unresolvable face-cull flags",
                p.blocks[region.entry_block].offset
            ));
        };
        let accept_first = infer_accept_first_hit(
            p,
            region.entry_block,
            region.exit_block,
            &region.blocks,
            &outer_insts,
            meta.ray[0],
            tri_seeds,
            body.as_ref(),
        );
        let abort_cap = infer_abort_cap(&outer_insts);
        let tmin = infer_tmin(p, &def_of, region.entry_block, &region.blocks, &outer_insts, &meta.ray, tri_seeds);

        let opacity_flags = infer_opacity_flags(
            p,
            &def_of,
            &region.blocks,
            &outer_insts,
            body.is_some(),
        );
        let flags = opacity_flags
            | cull_flags
            | if accept_first { ACCEPT_FIRST_HIT_AND_END_SEARCH } else { 0 };

        let mut site = make_probe_site(k, Vec::new(), body);
        site.flags = flags;
        site.mask = mask;
        site.tmin = tmin;
        site.abort_cap = abort_cap;
        lifted.push(site);
        body_ranges.push(body_range);
        preferred_hits.push(body_hit_dst);
    }

    // Refine liveness (with a second body-discovery pass once downstream sites have populated
    // their outputs so outputs killed unconditionally by downstream sites are dropped),
    // and compute non-status-read / non-pointer-read sets to pick the exact `Hit` and `Instance` outputs.
    let mut pass = 0usize;
    let mut retried_bodies = false;
    while pass < 2 {
        let live_all = compute_site_liveness(&lifted, &body_ranges, &|_, _| false);
        let non_status_only = compute_site_liveness(&lifted, &body_ranges, &|inst, r| {
            status_test(inst, r) || is_plain_v_mov(inst)
        });
        let non_pointer_reads = compute_site_liveness(&lifted, &body_ranges, &|inst, r| {
            status_test(inst, r)
                || is_plain_v_mov(inst)
                || matches!(inst.name(), "global_load_dword" | "global_load_dwordx4")
                || data_sources(inst).is_some_and(|d| d.contains(&r))
        });

        for (k, region) in regions.iter().enumerate() {
            let (tb, ti) = metas[k].tri_test;
            let tri_writes = &p.blocks[tb].insts[ti].writes;
            let tri_seeds = TriTestSeeds {
                t_num: tri_writes.first().map(|w| w.1),
                t_den: tri_writes.get(1).map(|w| w.1),
                bary_i: tri_writes.get(2).map(|w| w.1),
                bary_j: tri_writes.get(3).map(|w| w.1),
            };
            let vcc_kept = body_ranges[k]
                .as_ref()
                .and_then(|r| vcc_keeper(p, &region.blocks, r, &lifted[k]).ok())
                .flatten()
                .is_some();
            let outputs = infer_outputs(
                p,
                &def_of,
                &order,
                &region.blocks,
                &all_walk_blocks,
                region.entry_block,
                region.exit_block,
                body_ranges[k].as_ref(),
                vcc_kept,
                metas[k].ray[0],
                lifted[k].body.as_ref(),
                preferred_hits[k],
                &live_all[k],
                &non_status_only[k],
                &non_pointer_reads[k],
                tri_seeds,
                base_lanes_opt.as_ref().map(|l| l.guards.as_slice()),
                base_lanes_opt.as_ref().and_then(|l| l.walk_widens_exec_regs.get(k)),
            );
            lifted[k].outputs = outputs;
        }

        // After the first output pass, downstream sites now have their outputs populated, which
        // kills registers they overwrite unconditionally. Re-try body discovery for any site
        // without a body using the tightened live-out set.
        if pass == 0 && !retried_bodies && lifted.iter().any(|s| s.body.is_none()) {
            retried_bodies = true;
            let refined_live = compute_site_liveness(&lifted, &body_ranges, &|_, _| false);
            let mut found_new = false;
            for (k, region) in regions.iter().enumerate() {
                if lifted[k].body.is_some() || refined_live[k] == baseline_live[k] {
                    continue;
                }
                let meta = &metas[k];
                let walk_insts: Vec<(usize, usize, &Inst)> = order
                    .iter()
                    .filter(|&&b| region.blocks[b])
                    .flat_map(|&b| p.blocks[b].insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
                    .collect();
                let (tb, ti) = meta.tri_test;
                let tri_writes = &p.blocks[tb].insts[ti].writes;
                let tri_seeds = TriTestSeeds {
                    t_num: tri_writes.first().map(|w| w.1),
                    t_den: tri_writes.get(1).map(|w| w.1),
                    bary_i: tri_writes.get(2).map(|w| w.1),
                    bary_j: tri_writes.get(3).map(|w| w.1),
                };
                let (body, body_range, body_hit_dst) = discover_candidate_body(
                    p,
                    &def_of,
                    base_lanes_opt.as_ref(),
                    &order,
                    &region.blocks,
                    &all_walk_blocks,
                    region.entry_block,
                    region.exit_block,
                    &walk_insts,
                    &idom,
                    &meta.ray,
                    &refined_live[k],
                    &make_probe_site(k, Vec::new(), None),
                    tri_seeds,
                );
                if body.is_some() {
                    let outer_insts: Vec<(usize, usize, &Inst)> = walk_insts
                        .iter()
                        .copied()
                        .filter(|&(b, i, _)| body_range.as_ref().is_none_or(|r| !r.contains(b, i)))
                        .collect();
                    let Some(mask) = infer_instance_mask(p, &def_of, &region.blocks, &walk_insts, &outer_insts) else {
                        return Err(format!(
                            "dynamic lifter: site {k} (E {:#x}) has dynamic/unresolvable instance mask",
                            p.blocks[region.entry_block].offset
                        ));
                    };
                    let Some(cull_flags) = infer_cull_flags(p, &def_of, &region.blocks, &outer_insts, tri_seeds.t_den) else {
                        return Err(format!(
                            "dynamic lifter: site {k} (E {:#x}) has dynamic/unresolvable face-cull flags",
                            p.blocks[region.entry_block].offset
                        ));
                    };
                    let accept_first = infer_accept_first_hit(
                        p,
                        region.entry_block,
                        region.exit_block,
                        &region.blocks,
                        &outer_insts,
                        meta.ray[0],
                        tri_seeds,
                        body.as_ref(),
                    );
                    let abort_cap = infer_abort_cap(&outer_insts);
                    let tmin = infer_tmin(p, &def_of, region.entry_block, &region.blocks, &outer_insts, &meta.ray, tri_seeds);
                    let opacity_flags = infer_opacity_flags(
                        p,
                        &def_of,
                        &region.blocks,
                        &outer_insts,
                        true,
                    );
                    lifted[k].body = body;
                    lifted[k].flags = opacity_flags
                        | cull_flags
                        | if accept_first { ACCEPT_FIRST_HIT_AND_END_SEARCH } else { 0 };
                    lifted[k].mask = mask;
                    lifted[k].tmin = tmin;
                    lifted[k].abort_cap = abort_cap;
                    body_ranges[k] = body_range;
                    preferred_hits[k] = body_hit_dst;
                    found_new = true;
                }
            }
            if found_new {
                continue;
            }
        }
        pass += 1;
    }

    // Fail closed if any site with `body == None` contains non-BVH image/buffer reads inside
    // its walk (a missed alpha-test / material candidate body must NEVER be silently deleted
    // and replaced with `FORCE_OPAQUE` / `CULL_NON_OPAQUE`).
    for (k, region) in regions.iter().enumerate() {
        if lifted[k].body.is_some() {
            continue;
        }
        let has_unmatched_body_loads = order
            .iter()
            .filter(|&&b| region.blocks[b])
            .flat_map(|&b| &p.blocks[b].insts)
            .any(|inst| match inst.fields {
                Fields::Buffer { .. } => true,
                Fields::Image { .. } => !inst.name().starts_with("image_bvh"),
                _ => false,
            });
        if has_unmatched_body_loads {
            return Err(format!(
                "dynamic lifter: site {k} (E {:#x}) contains non-BVH texture/buffer reads without a matched candidate body",
                p.blocks[region.entry_block].offset
            ));
        }
    }

    // Stage 2b: Discover provably-preservable live-out and body-live-in SGPRs
    // (pure scalar defs or EXEC_at_E copies).
    let (live_sgprs_at_x, live_sgprs_at_c): (Vec<BTreeSet<u8>>, Vec<BTreeSet<u8>>) = {
        let mut exact = None;
        if let Some(ref base_lanes) = base_lanes_opt {
            let ends: Vec<End> = regions
                .iter()
                .zip(&lifted)
                .zip(&body_ranges)
                .map(|((reg, site), range)| End {
                    e: reg.entry_block,
                    x: reg.exit_block,
                    site,
                    body: range.clone(),
                    vcc_kept: false,
                })
                .collect();
            if let Ok((live_x, live_c)) =
                lane_live_sets(p, base_lanes, &ends, &|_, _| false, &all_walk_sgprs)
            {
                let to_sgprs = |sets: Vec<BTreeSet<Reg>>| -> Vec<BTreeSet<u8>> {
                    sets.into_iter()
                        .map(|set| {
                            set.into_iter()
                                .filter_map(|r| match r {
                                    Reg::S(s) => Some(s),
                                    _ => None,
                                })
                                .collect()
                        })
                        .collect()
                };
                exact = Some((to_sgprs(live_x), to_sgprs(live_c)));
            }
        }
        exact.unwrap_or_else(|| {
            let simple_ends: Vec<(usize, usize)> = regions
                .iter()
                .map(|reg| (reg.entry_block, reg.exit_block))
                .collect();
            let live = simple_sgpr_live_in(p, &all_walk_blocks, &simple_ends);
            let at_x = regions.iter().map(|reg| live[reg.exit_block].clone()).collect();
            let at_c = body_ranges
                .iter()
                .map(|r| {
                    r.as_ref()
                        .map(|rng| {
                            body_live_in_regs(p, rng)
                                .into_iter()
                                .filter_map(|reg| match reg {
                                    Reg::S(s) => Some(s),
                                    _ => None,
                                })
                                .collect()
                        })
                        .unwrap_or_default()
                })
                .collect();
            (at_x, at_c)
        })
    };
    for (k, region) in regions.iter().enumerate() {
        let vcc_kept = body_ranges[k]
            .as_ref()
            .and_then(|r| vcc_keeper(p, &region.blocks, r, &lifted[k]).ok())
            .flatten()
            .is_some();
        let wdefs = walk_defs(p, &region.blocks, body_ranges[k].as_ref(), vcc_kept);
        let need_s: BTreeSet<u8> = live_sgprs_at_x[k]
            .iter()
            .chain(&live_sgprs_at_c[k])
            .copied()
            .filter(|&s| {
                s != EXEC
                    && (!p.wave64 || s != EXEC + 1)
                    && (s < crate::ir::VCC || s >= crate::ir::PARKED)
                    && wdefs.contains(&Reg::S(s))
                    && !lifted[k].candidate(Reg::S(s))
            })
            .collect();
        if !need_s.is_empty() {
            lifted[k].scalar_keeps = infer_scalar_keeps(
                p,
                &region.blocks,
                region.entry_block,
                region.exit_block,
                body_ranges[k].as_ref(),
                &need_s,
            );
        }
    }

    // Stage 3: Discover committed field loads after X for ALL sites (both opaque and with bodies).
    let mut all_committed_load_offsets: HashSet<usize> = HashSet::new();
    let mut all_ptr_tainted: HashSet<Value> = HashSet::new();
    for (k, region) in regions.iter().enumerate() {
        let (loads, needs_positions, needs_transform, ptr_tainted) = infer_committed_loads(
            p,
            &def_of,
            &order,
            &region.blocks,
            &all_walk_blocks,
            body_ranges[k].as_ref(),
            &lifted[k].outputs,
            !lifted[k].heap_view,
        );
        for &(off, _) in &loads {
            all_committed_load_offsets.insert(off);
        }
        all_ptr_tainted.extend(ptr_tainted);
        lifted[k].loads = loads;
        lifted[k].needs_positions = needs_positions;
        lifted[k].needs_transform = needs_transform;
    }

    // Stage 4: Discover root-pointer loads outside all walks, excluding committed field loads
    // and deduplicating across sites that share the same structure view.
    let mut claimed_roots: HashSet<usize> = HashSet::new();
    for (k, meta) in metas.iter().enumerate() {
        if meta.view_seeds.is_empty() {
            continue;
        }
        let mut outside_from = meta.view_seeds.clone();
        while order
            .iter()
            .filter(|&&b| !all_walk_blocks[b])
            .fold(false, |c, &b| follow(&p.blocks[b], &mut outside_from) | c)
        {}
        for &b in order.iter().filter(|&&b| !all_walk_blocks[b]) {
            for inst in &p.blocks[b].insts {
                let off = inst.machine.offset;
                if matches!(inst.name(), "global_load_dword" | "s_load_dword")
                    && !claimed_roots.contains(&off)
                    && !all_committed_load_offsets.contains(&off)
                    && reads_any(p, inst, &outside_from)
                    && !reads_any(p, inst, &all_ptr_tainted)
                {
                    claimed_roots.insert(off);
                    lifted[k].roots.push(off);
                }
            }
        }
    }

    // Stage 5: Link connected components of sites (2 or more, opaque or with bodies) that
    // share any downstream committed field load: merge deduplicated committed loads onto the
    // lowest-indexed leader site, clear follower loads, and record group peers on every member.
    let nsites = lifted.len();
    let mut uf: Vec<usize> = (0..nsites).collect();
    let find_root = |uf: &mut [usize], mut x: usize| -> usize {
        while uf[x] != x {
            uf[x] = uf[uf[x]];
            x = uf[x];
        }
        x
    };
    let mut load_owner: HashMap<usize, usize> = HashMap::new();
    for (k, site) in lifted.iter().enumerate() {
        for &(off, _) in &site.loads {
            if let Some(&prev) = load_owner.get(&off) {
                let ra = find_root(&mut uf, prev);
                let rb = find_root(&mut uf, k);
                if ra != rb {
                    let (lo, hi) = (ra.min(rb), ra.max(rb));
                    uf[hi] = lo;
                }
            } else {
                load_owner.insert(off, k);
            }
        }
    }
    let mut groups: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for k in 0..nsites {
        let r = find_root(&mut uf, k);
        groups.entry(r).or_default().push(k);
    }
    for members in groups.into_values() {
        if members.len() < 2 {
            continue;
        }
        let leader = members[0];
        let has_positions = members.iter().any(|&m| lifted[m].needs_positions);
        let has_heap = members.iter().any(|&m| lifted[m].heap_view);
        if has_positions && has_heap {
            return Err("mixed heap and non-heap peer sites cannot share committed positions".into());
        }
        let any_positions = has_positions && !has_heap;
        let any_transform = members.iter().any(|&m| lifted[m].needs_transform);
        for &m in &members[1..] {
            let extra: Vec<(usize, Field)> = lifted[m]
                .loads
                .iter()
                .copied()
                .filter(|(o2, _)| !lifted[leader].loads.iter().any(|(o1, _)| o1 == o2))
                .collect();
            lifted[leader].loads.extend(extra);
            lifted[m].loads.clear();
        }
        for &m in &members {
            lifted[m].needs_positions = any_positions;
            lifted[m].needs_transform = any_transform;
            lifted[m].peers = members.iter().copied().filter(|&x| x != m).collect();
        }
    }

    Ok(lifted)
}

/// SSA output seeds from a walk's triangle-testing `image_bvh*_intersect_ray`:
/// `dst[0]` = `t_num`, `dst[1]` = `t_den` (determinant), `dst[2]` = `bary_i_num`,
/// `dst[3]` = `bary_j_num`.
#[derive(Debug, Clone, Copy, Default)]
struct TriTestSeeds {
    t_num: Option<Value>,
    t_den: Option<Value>,
    bary_i: Option<Value>,
    bary_j: Option<Value>,
}

/// Propagates `seeds` inside `walk` through instructions matching `allow_inst`
/// (plus block PHIs inside `walk`).
fn propagate_in_walk_filtered(
    p: &Program,
    walk: &[bool],
    seeds: impl IntoIterator<Item = Value>,
    allow_inst: impl Fn(&Inst) -> bool,
) -> HashSet<Value> {
    let mut vals: HashSet<Value> = seeds.into_iter().collect();
    if vals.is_empty() {
        return vals;
    }
    let mut changed = true;
    while changed {
        changed = false;
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
            for ph in &block.phis {
                if !vals.contains(&ph.value) && ph.args.iter().any(|a| vals.contains(a)) {
                    vals.insert(ph.value);
                    changed = true;
                }
            }
            for inst in &block.insts {
                if !allow_inst(inst) {
                    continue;
                }
                let Some(data) = data_sources(inst) else { continue };
                if inst.reads.iter().any(|(r, v)| data.contains(r) && vals.contains(v)) {
                    for w in &inst.writes {
                        changed |= vals.insert(w.1);
                    }
                }
            }
        }
    }
    vals
}

fn infer_instance_mask(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    all_walk_insts: &[(usize, usize, &Inst)],
    walk_insts: &[(usize, usize, &Inst)],
) -> Option<InstanceMask> {
    // Collect all registers written anywhere in the walk so we can verify whether a dynamic
    // instance-mask operand is an unmodified pre-walk register.
    let mut written_in_walk: HashSet<Reg> = HashSet::new();
    for &(_, _, inst) in all_walk_insts {
        for &(r, _) in &inst.writes {
            written_in_walk.insert(r);
        }
    }
    let resolve_prewalk_mask_reg = |op: &Operand, def_inst: &Inst, default_shifted_24: bool| -> Option<InstanceMask> {
        let mut r = match *op {
            Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
            Operand::Scalar { code, dwords: 1 } if code < crate::ir::VCC => Reg::S(code),
            _ => return None,
        };
        let mut shifted_24 = default_shifted_24;
        if !written_in_walk.contains(&r) {
            return Some(InstanceMask::Reg { reg: r, shift_right_24: shifted_24 });
        }
        // Follow simple in-walk copies/shifts back to a pre-walk register.
        let mut cur_val = def_inst.read(r)?;
        for _ in 0..4 {
            let &(db, di) = def_of.get(&cur_val)?;
            if !walk[db] {
                return (!written_in_walk.contains(&r))
                    .then_some(InstanceMask::Reg { reg: r, shift_right_24: shifted_24 });
            }
            let d = &p.blocks[db].insts[di];
            let next_op = match (d.name(), &d.fields) {
                ("v_mov_b32", Fields::Valu(v)) => v.src.first(),
                ("s_mov_b32", Fields::Sop { src, .. }) => src.first(),
                ("v_lshlrev_b32", Fields::Valu(v)) if shifted_24 && v.src.first().and_then(constant) == Some(24) => {
                    shifted_24 = false;
                    v.src.get(1)
                }
                ("s_lshl_b32", Fields::Sop { src, .. }) if shifted_24 && src.get(1).and_then(constant) == Some(24) => {
                    shifted_24 = false;
                    src.first()
                }
                ("v_and_b32", Fields::Valu(v)) if !shifted_24 => {
                    if v.src.first().and_then(constant) == Some(0xFF) {
                        v.src.get(1)
                    } else if v.src.get(1).and_then(constant) == Some(0xFF) {
                        v.src.first()
                    } else {
                        None
                    }
                }
                ("s_and_b32", Fields::Sop { src, .. }) if !shifted_24 => {
                    if src.first().and_then(constant) == Some(0xFF) {
                        src.get(1)
                    } else if src.get(1).and_then(constant) == Some(0xFF) {
                        src.first()
                    } else {
                        None
                    }
                }
                _ => None,
            }?;
            r = match *next_op {
                Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
                Operand::Scalar { code, dwords: 1 } if code < crate::ir::VCC => Reg::S(code),
                _ => return None,
            };
            if !written_in_walk.contains(&r) {
                return Some(InstanceMask::Reg { reg: r, shift_right_24: shifted_24 });
            }
            cur_val = d.read(r)?;
        }
        None
    };

    // Console BVH walks read `Instance +48` (InstanceID in bits 0..23, InstanceMask in bits 24..31)
    // and test `(dword & (mask << 24))` or `((dword >> 24) & mask)`.
    let load48_seeds: Vec<Value> = walk_insts
        .iter()
        .filter(|&&(_, _, inst)| {
            inst.name() == "global_load_dword" && effective_flat_offset(p, def_of, inst) == Some(48)
        })
        .flat_map(|&(_, _, inst)| inst.writes.iter().map(|w| w.1))
        .collect();

    if !load48_seeds.is_empty() {
        let raw48 = propagate_in_walk_filtered(p, walk, load48_seeds.iter().copied(), |inst| {
            matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32" | "s_mov_b32" | "v_readfirstlane_b32")
        });
        let mut saw_unresolvable_mask_and = false;

        // Direct high-byte mask on raw Instance +48 word: `v_and_b32`/`s_and_b32 dst, (mask << 24), raw48`.
        for &(_, _, inst) in walk_insts {
            let ops_opt = match (inst.name(), &inst.fields) {
                ("v_and_b32", Fields::Valu(v)) => Some(v.src.as_slice()),
                ("s_and_b32", Fields::Sop { src, .. }) => Some(src.as_slice()),
                _ => None,
            };
            let Some(ops) = ops_opt else { continue };
            if ops.len() < 2 || !inst.reads.iter().any(|(_, val)| raw48.contains(val)) {
                continue;
            }
            // Identify the non-raw48 operand.
            let is_raw48_op = |op: &Operand| {
                regs_of(op).into_iter().any(|r| inst.read(r).is_some_and(|v| raw48.contains(&v)))
            };
            let other = if is_raw48_op(&ops[0]) && !is_raw48_op(&ops[1]) {
                &ops[1]
            } else if is_raw48_op(&ops[1]) && !is_raw48_op(&ops[0]) {
                &ops[0]
            } else {
                continue;
            };
            if let Some(c) = constant(other) {
                if c != 0 && (c & 0x00FF_FFFF) == 0 {
                    return Some(InstanceMask::Const(c >> 24));
                }
                // `raw48 & 0x00FF_FFFF` (InstanceID extraction) or `& 1` (Triangle +48 opaque bit)
                // is not an instance-mask test.
                continue;
            }
            if let Some(dyn_mask) = resolve_prewalk_mask_reg(other, inst, true) {
                return Some(dyn_mask);
            }
            saw_unresolvable_mask_and = true;
        }

        // Shifted high-byte mask: `(raw48 >> 24) & mask` via `v_lshrrev_b32`/`v_bfe_u32`/`s_lshr_b32`/`s_bfe_u32`.
        let shifted_seeds: Vec<Value> = walk_insts
            .iter()
            .filter(|&&(_, _, inst)| {
                let is_hi_byte = match (inst.name(), &inst.fields) {
                    ("v_lshrrev_b32", Fields::Valu(v)) => v.src.first().and_then(constant) == Some(24),
                    ("s_lshr_b32", Fields::Sop { src, .. }) => src.get(1).and_then(constant) == Some(24),
                    ("v_bfe_u32", Fields::Valu(v)) => {
                        v.src.get(1).and_then(constant) == Some(24)
                            && v.src.get(2).and_then(constant) == Some(8)
                    }
                    ("s_bfe_u32", Fields::Sop { src, .. }) => {
                        src.get(1).and_then(constant) == Some((8 << 16) | 24)
                    }
                    _ => false,
                };
                is_hi_byte && inst.reads.iter().any(|(_, val)| raw48.contains(val))
            })
            .flat_map(|&(_, _, inst)| inst.writes.iter().map(|w| w.1))
            .collect();
        if !shifted_seeds.is_empty() {
            let shifted = propagate_in_walk_filtered(p, walk, shifted_seeds, |inst| {
                matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32" | "s_mov_b32" | "v_readfirstlane_b32")
            });
            for &(_, _, inst) in walk_insts {
                let ops_opt = match (inst.name(), &inst.fields) {
                    ("v_and_b32", Fields::Valu(v)) => Some(v.src.as_slice()),
                    ("s_and_b32", Fields::Sop { src, .. }) => Some(src.as_slice()),
                    _ => None,
                };
                let Some(ops) = ops_opt else { continue };
                if ops.len() < 2 || !inst.reads.iter().any(|(_, val)| shifted.contains(val)) {
                    continue;
                }
                let is_sh_op = |op: &Operand| {
                    regs_of(op).into_iter().any(|r| inst.read(r).is_some_and(|v| shifted.contains(&v)))
                };
                let other = if is_sh_op(&ops[0]) && !is_sh_op(&ops[1]) {
                    &ops[1]
                } else if is_sh_op(&ops[1]) && !is_sh_op(&ops[0]) {
                    &ops[0]
                } else {
                    continue;
                };
                if let Some(c) = constant(other)
                    && c != 0
                    && c <= 0xFF
                {
                    return Some(InstanceMask::Const(c));
                }
                if let Some(dyn_mask) = resolve_prewalk_mask_reg(other, inst, false) {
                    return Some(dyn_mask);
                }
                saw_unresolvable_mask_and = true;
            }
        }
        if saw_unresolvable_mask_and {
            return None;
        }
        return Some(InstanceMask::Const(0xFF));
    }

    // Fallback when a synthetic walk has no `global_load_dword +48`: only accept a non-sign-bit
    // high-byte mask (`c != 0x8000_0000`) on a non-float operand.
    for &(_, _, inst) in walk_insts {
        if matches!(inst.name(), "v_and_b32" | "s_and_b32") {
            let ops = match &inst.fields {
                Fields::Valu(v) => v.src.as_slice(),
                Fields::Sop { src, .. } => src.as_slice(),
                _ => continue,
            };
            for op in ops {
                if let Some(c) = constant(op)
                    && c != 0
                    && c != 0x8000_0000
                    && (c & 0x00FF_FFFF) == 0
                {
                    return Some(InstanceMask::Const(c >> 24));
                }
            }
        }
    }
    Some(InstanceMask::Const(0xFF))
}

fn infer_cull_flags(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    walk_insts: &[(usize, usize, &Inst)],
    t_den_seed: Option<Value>,
) -> Option<u32> {
    // Console inlined RT multiplies the triangle determinant (`bvh_test.writes[1]`, optionally
    // sign-flipped by instance winding flags via `v_xor_b32`) by a cull multiplier:
    // +1.0 (0x3f800000) culls back faces, -1.0 (0xbf800000) culls front faces, 0.0 = no culling.
    // When instance `TRIANGLE_CULL_DISABLE` is supported, console code selects between `0.0` and
    // `+1.0` / `-1.0` via `v_cndmask_b32`; DXR handles instance cull-disable automatically in the
    // TLAS, so the ray's static cull flag is the non-zero branch (`+1.0` -> back, `-1.0` -> front).
    // Fail closed (`None`) if the multiplier is a dynamic runtime register we cannot prove constant.
    let Some(seed) = t_den_seed else {
        return Some(0);
    };
    let det_vals = propagate_in_walk_filtered(p, walk, [seed], |inst| {
        matches!(inst.name(), "v_mov_b32" | "v_xor_b32" | "v_cndmask_b32")
    });
    let const_cull_kind = |op: &Operand| -> Option<i8> {
        match *op {
            Operand::Literal(0x3F80_0000) | Operand::Const(242) => Some(1),
            Operand::Literal(0xBF80_0000) | Operand::Const(243) => Some(-1),
            Operand::Literal(0) | Operand::Const(128) => Some(0),
            _ => None,
        }
    };
    fn resolve_cull_mult(
        p: &Program,
        def_of: &HashMap<Value, (usize, usize)>,
        walk: &[bool],
        val: Value,
        depth: u8,
    ) -> Option<i8> {
        if depth == 0 {
            return None;
        }
        let &(b, i) = def_of.get(&val)?;
        if !walk[b] {
            // Dynamic pre-walk register (e.g. runtime ray flags) — do not guess 0!
            return None;
        }
        let inst = &p.blocks[b].insts[i];
        let eval_op = |op: &Operand| -> Option<i8> {
            match *op {
                Operand::Literal(0x3F80_0000) | Operand::Const(242) => Some(1),
                Operand::Literal(0xBF80_0000) | Operand::Const(243) => Some(-1),
                Operand::Literal(0) | Operand::Const(128) => Some(0),
                Operand::Vector { reg, dwords: 1 } => {
                    let sv = inst.read(Reg::V(reg))?;
                    resolve_cull_mult(p, def_of, walk, sv, depth - 1)
                }
                Operand::Scalar { code, dwords: 1 } if code < crate::ir::VCC => {
                    let sv = inst.read(Reg::S(code))?;
                    resolve_cull_mult(p, def_of, walk, sv, depth - 1)
                }
                _ => None,
            }
        };
        match (inst.name(), &inst.fields) {
            ("v_mov_b32", Fields::Valu(v)) => {
                let mut k = eval_op(v.src.first()?)?;
                if v.abs & 1 != 0 {
                    k = k.abs();
                }
                if v.neg & 1 != 0 {
                    k = -k;
                }
                Some(k)
            }
            ("s_mov_b32", Fields::Sop { src, .. }) => eval_op(src.first()?),
            ("v_cndmask_b32", Fields::Valu(v)) if v.src.len() >= 2 => {
                let mut a = eval_op(&v.src[0])?;
                if v.abs & 1 != 0 {
                    a = a.abs();
                }
                if v.neg & 1 != 0 {
                    a = -a;
                }
                let mut b_val = eval_op(&v.src[1])?;
                if v.abs & 2 != 0 {
                    b_val = b_val.abs();
                }
                if v.neg & 2 != 0 {
                    b_val = -b_val;
                }
                if a == b_val {
                    Some(a)
                } else if a == 0 {
                    Some(b_val)
                } else if b_val == 0 {
                    Some(a)
                } else {
                    // Chooses dynamically between +1.0 and -1.0 -> cannot represent statically.
                    None
                }
            }
            _ => None,
        }
    }
    for &(_, _, inst) in walk_insts {
        if matches!(inst.name(), "v_mul_f32" | "v_mul_legacy_f32")
            && let Fields::Valu(v) = &inst.fields
            && v.src.len() >= 2
            && inst.reads.iter().any(|(_, val)| det_vals.contains(val))
        {
            let is_det = |op: &Operand| {
                regs_of(op).into_iter().any(|r| inst.read(r).is_some_and(|val| det_vals.contains(&val)))
            };
            let (det_idx, other_idx) = if is_det(&v.src[0]) && !is_det(&v.src[1]) {
                (0usize, 1usize)
            } else if is_det(&v.src[1]) && !is_det(&v.src[0]) {
                (1usize, 0usize)
            } else {
                continue;
            };
            let other = &v.src[other_idx];
            // Check whether this multiply feeds a float compare (`v_cmp_*_f32`) as a cull test.
            let mul_out: Vec<Value> = inst.writes.iter().map(|w| w.1).collect();
            let used_as_det_cmp = walk_insts.iter().any(|&(_, _, u)| {
                u.name().starts_with("v_cmp_")
                    && u.name().ends_with("_f32")
                    && u.reads.iter().any(|(_, val)| mul_out.contains(val))
            });
            // `abs(det)` destroys the determinant sign and cannot map to a DXR face-cull flag.
            if v.abs & (1 << det_idx) != 0 {
                if used_as_det_cmp {
                    return None;
                }
                continue;
            }
            let apply_vop3 = |mut k: i8| -> i8 {
                if v.abs & (1 << other_idx) != 0 {
                    k = k.abs();
                }
                if v.neg & (1 << other_idx) != 0 {
                    k = -k;
                }
                if v.neg & (1 << det_idx) != 0 {
                    k = -k;
                }
                k
            };
            if let Some(k) = const_cull_kind(other) {
                return Some(match apply_vop3(k) {
                    1 => CULL_BACK_FACING_TRIANGLES,
                    -1 => CULL_FRONT_FACING_TRIANGLES,
                    _ => 0,
                });
            }
            if used_as_det_cmp {
                let mult_val = regs_of(other).into_iter().find_map(|r| inst.read(r))?;
                let k = resolve_cull_mult(p, def_of, walk, mult_val, 4)?;
                return Some(match apply_vop3(k) {
                    1 => CULL_BACK_FACING_TRIANGLES,
                    -1 => CULL_FRONT_FACING_TRIANGLES,
                    _ => 0,
                });
            }
        }
    }
    Some(0)
}

#[allow(clippy::too_many_arguments)]
fn infer_accept_first_hit(
    p: &Program,
    entry: usize,
    exit: usize,
    walk: &[bool],
    outer_insts: &[(usize, usize, &Inst)],
    tmax_reg: u8,
    tri_seeds: TriTestSeeds,
    body: Option<&LiftedBody>,
) -> bool {
    // A closest-hit walk shortens `tmax` (`ray[0]`) on a committed hit and keeps searching for a
    // nearer triangle. NEVER set `ACCEPT_FIRST_HIT_AND_END_SEARCH` if `tmax_reg` is updated from
    // triangle hit math or any commit select inside the walk!
    let t_vals = propagate_in_walk_filtered(p, walk, tri_seeds.t_num, |inst| {
        float_carry(inst.name())
    });
    let shortens_tmax = outer_insts.iter().any(|&(b, _, inst)| {
        if inst.write(Reg::V(tmax_reg)).is_none() {
            return false;
        }
        // Any write to `tmax_reg` outside `entry` (or reading `t_vals` / `v_cndmask_b32` /
        // `v_min_f32` anywhere in the walk) means the walk updates `tmax` on commit (closest-hit).
        b != entry
            || matches!(inst.name(), "v_cndmask_b32" | "v_min_f32" | "v_min_legacy_f32")
            || inst.reads.iter().any(|(_, val)| t_vals.contains(val))
    });
    if shortens_tmax {
        return false;
    }

    // Prove that a triangle hit (or candidate-body commit decision) actually drives an EXEC clear
    // (`s_andn2_b32/b64 exec` or `v_cmpx_*`) with an `s_cbranch_execz` edge to `exit`, rather
    // than normal BVH stack-empty (`-1`) lane retirement (which every GFX10 BVH walk has).
    let mut hit_masks: HashSet<Value> = HashSet::new();
    for &(_, _, inst) in outer_insts {
        let from_t = inst.reads.iter().any(|(_, val)| t_vals.contains(val));
        let from_dec = body.is_some_and(|bd| inst.read(Reg::V(bd.decision)).is_some());
        if (from_t || from_dec)
            && (inst.name().starts_with("v_cmp_") || inst.name().starts_with("v_cmpx_"))
        {
            for &(_, w) in &inst.writes {
                hit_masks.insert(w);
            }
        }
    }
    if !hit_masks.is_empty() {
        let mut ch = true;
        while ch {
            ch = false;
            for &(_, _, inst) in outer_insts {
                let is_mask_comb = matches!(
                    inst.name(),
                    "s_and_b32"
                        | "s_and_b64"
                        | "s_or_b32"
                        | "s_or_b64"
                        | "s_andn2_b32"
                        | "s_andn2_b64"
                        | "s_mov_b32"
                        | "s_mov_b64"
                );
                if is_mask_comb && inst.reads.iter().any(|(_, val)| hit_masks.contains(val)) {
                    for &(r, w) in &inst.writes {
                        if !matches!(r, Reg::S(s) if s == EXEC || s == EXEC + 1) {
                            ch |= hit_masks.insert(w);
                        }
                    }
                }
            }
        }
    }

    let mut clears_exec_on_hit = false;
    let mut branches_to_exit_on_execz = false;
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
        if b == entry {
            continue;
        }
        let mut block_cleared_exec_on_hit = false;
        let mut block_restored_exec_after = false;
        for inst in &block.insts {
            if matches!(inst.name(), "s_andn2_b32" | "s_andn2_b64")
                && inst.write(Reg::S(EXEC)).is_some()
                && inst.read(Reg::S(EXEC)).is_some()
                && inst.reads.iter().any(|(_, val)| hit_masks.contains(val))
            {
                block_cleared_exec_on_hit = true;
                block_restored_exec_after = false;
            } else if inst.name().starts_with("v_cmpx_")
                && inst.write(Reg::S(EXEC)).is_some()
                && (inst.reads.iter().any(|(_, val)| t_vals.contains(val))
                    || body.is_some_and(|bd| inst.read(Reg::V(bd.decision)).is_some()))
            {
                block_cleared_exec_on_hit = true;
                block_restored_exec_after = false;
            } else if block_cleared_exec_on_hit
                && matches!(inst.name(), "s_or_b32" | "s_or_b64" | "s_mov_b32" | "s_mov_b64")
                && inst.write(Reg::S(EXEC)).is_some()
            {
                // EXEC was restored (if/else merge), not retired for loop exit.
                block_restored_exec_after = true;
            }
            if inst.name() == "s_cbranch_execz"
                && block.exit.successors().contains(&exit)
            {
                branches_to_exit_on_execz = true;
            }
        }
        if block_cleared_exec_on_hit && !block_restored_exec_after {
            clears_exec_on_hit = true;
        }
    }
    clears_exec_on_hit && branches_to_exit_on_execz
}

fn infer_abort_cap(walk_insts: &[(usize, usize, &Inst)]) -> Option<u32> {
    for &(_, _, inst) in walk_insts {
        if matches!(
            inst.name(),
            "v_cmp_gt_u32" | "v_cmp_ge_u32" | "v_cmp_lt_u32" | "v_cmp_le_u32"
        ) && let Fields::Valu(v) = &inst.fields
        {
            for op in &v.src {
                if let Some(c) = constant(op)
                    && (256..=65536).contains(&c)
                {
                    return Some(c);
                }
            }
        }
    }
    None
}

fn infer_tmin(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    entry_block: usize,
    walk: &[bool],
    walk_insts: &[(usize, usize, &Inst)],
    ray: &[u8; 7],
    tri_seeds: TriTestSeeds,
) -> Tmin {
    // Collect VGPRs and SGPRs written inside W (outside any candidate body).
    let mut written_v = HashSet::new();
    let mut written_s = HashSet::new();
    for &(_, _, inst) in walk_insts {
        for &(r, _) in &inst.writes {
            match r {
                Reg::V(v) => {
                    written_v.insert(v);
                }
                Reg::S(s) => {
                    written_s.insert(s);
                }
                _ => {}
            }
        }
    }
    // Collect registers that alias `ray[0]` (`tmax`) on entry to `E` (e.g. `v_mov_b32 ray[0], sK`
    // in a pre-walk block) so an unmodified `tmax` SGPR/VGPR is never mistaken for `tmin`.
    let mut tmax_regs: HashSet<Reg> = HashSet::from([Reg::V(ray[0])]);
    {
        let mut seed_vals: Vec<Value> = Vec::new();
        for ph in &p.blocks[entry_block].phis {
            if ph.reg == Reg::V(ray[0]) {
                for (&pred, &arg) in p.blocks[entry_block].preds.iter().zip(&ph.args) {
                    if !walk[pred] {
                        seed_vals.push(arg);
                    }
                }
            }
        }
        if seed_vals.is_empty() {
            for inst in &p.blocks[entry_block].insts {
                if let Some(v) = inst.read(Reg::V(ray[0])) {
                    seed_vals.push(v);
                    break;
                }
            }
        }
        let mut seen = HashSet::new();
        let mut work = seed_vals;
        while let Some(mut cur) = work.pop() {
            for _ in 0..4 {
                if !seen.insert(cur) {
                    break;
                }
                let Some(&(db, di)) = def_of.get(&cur) else { break };
                if walk[db] {
                    break;
                }
                let dinst = &p.blocks[db].insts[di];
                match (dinst.name(), &dinst.fields) {
                    ("v_mov_b32", Fields::Valu(v))
                        if v.abs == 0 && v.neg == 0 && v.sdwa.is_none() && v.dpp.is_none() =>
                    {
                        match v.src.first() {
                            Some(&Operand::Vector { reg, dwords: 1 }) => {
                                tmax_regs.insert(Reg::V(reg));
                                if let Some(nv) = dinst.read(Reg::V(reg)) {
                                    cur = nv;
                                    continue;
                                }
                            }
                            Some(&Operand::Scalar { code, dwords: 1 }) if code < crate::ir::VCC => {
                                tmax_regs.insert(Reg::S(code));
                                if let Some(nv) = dinst.read(Reg::S(code)) {
                                    cur = nv;
                                    continue;
                                }
                            }
                            _ => {}
                        }
                    }
                    ("s_mov_b32", Fields::Sop { src, .. }) => {
                        if let Some(&Operand::Scalar { code, dwords: 1 }) = src.first()
                            && code < crate::ir::VCC
                        {
                            tmax_regs.insert(Reg::S(code));
                            if let Some(nv) = dinst.read(Reg::S(code)) {
                                cur = nv;
                                continue;
                            }
                        }
                    }
                    _ => {}
                }
                break;
            }
        }
    }
    // Trace computed triangle `t` values strictly from `bvh_test.writes[0]` (`t_num`, NEVER
    // `t_den`) so `t_den`, `rcp(t_den)`, `t_den * cull_mult`, and `bary_i`/`bary_j` are never
    // mistaken for `t`.
    let t_vals = propagate_in_walk_filtered(p, walk, tri_seeds.t_num, |inst| {
        float_carry(inst.name())
    });

    enum BoundOp {
        Tmax,
        Zero,
        ConstPos(f32),
        VReg { reg: u8, test: usize },
        SReg { reg: u8, test: usize },
    }
    struct TCmp {
        /// `true` when `cmp == true` corresponds to a lower-bound check (`t >= x` / `t > x` /
        /// `x <= t` / `x < t`), `false` when it corresponds to an upper-bound check (`t < x` /
        /// `t <= x` / `x > t` / `x >= t`).
        is_lower_on_true: bool,
        bound: BoundOp,
    }
    let mut cmps: Vec<TCmp> = Vec::new();
    for &(_, _, inst) in walk_insts {
        let name = inst.name();
        if !matches!(
            name,
            "v_cmp_le_f32"
                | "v_cmp_ge_f32"
                | "v_cmp_lt_f32"
                | "v_cmp_gt_f32"
                | "v_cmp_nle_f32"
                | "v_cmp_nge_f32"
                | "v_cmp_nlt_f32"
                | "v_cmp_ngt_f32"
        ) {
            continue;
        }
        let Fields::Valu(v) = &inst.fields else { continue };
        if v.src.len() != 2 || v.abs != 0 || v.neg != 0 || v.sdwa.is_some() || v.dpp.is_some() {
            continue;
        }
        let is_t_op = |op: &Operand| match *op {
            Operand::Vector { reg, dwords: 1 } => {
                written_v.contains(&reg)
                    && inst.read(Reg::V(reg)).is_some_and(|val| t_vals.contains(&val))
            }
            _ => false,
        };
        let (t_on_lhs, other) = if is_t_op(&v.src[0]) && !is_t_op(&v.src[1]) {
            (true, &v.src[1])
        } else if is_t_op(&v.src[1]) && !is_t_op(&v.src[0]) {
            (false, &v.src[0])
        } else {
            continue;
        };
        let is_lower_on_true = match (name, t_on_lhs) {
            // `t >= x`, `t > x`, `!(t < x)`, `!(t <= x)`
            ("v_cmp_ge_f32" | "v_cmp_gt_f32" | "v_cmp_nlt_f32" | "v_cmp_nle_f32", true)
            // `x <= t`, `x < t`, `!(x > t)`, `!(x >= t)`
            | ("v_cmp_le_f32" | "v_cmp_lt_f32" | "v_cmp_ngt_f32" | "v_cmp_nge_f32", false) => true,
            _ => false,
        };
        let bound = match *other {
            Operand::Vector { reg, dwords: 1 } if tmax_regs.contains(&Reg::V(reg)) => BoundOp::Tmax,
            Operand::Scalar { code, dwords: 1 } if code < crate::ir::VCC && tmax_regs.contains(&Reg::S(code)) => {
                BoundOp::Tmax
            }
            Operand::Vector { reg, dwords: 1 }
                if !written_v.contains(&reg) && !ray.contains(&reg) && inst.read(Reg::V(reg)).is_some() =>
            {
                BoundOp::VReg { reg, test: inst.machine.offset }
            }
            Operand::Scalar { code, dwords: 1 }
                if code < crate::ir::VCC && !written_s.contains(&code) && inst.read(Reg::S(code)).is_some() =>
            {
                BoundOp::SReg { reg: code, test: inst.machine.offset }
            }
            _ => {
                let Some(bits) = float_const_bits(other) else { continue };
                let f = f32::from_bits(bits);
                if f == 0.0 {
                    BoundOp::Zero
                } else if f > 0.0 {
                    BoundOp::ConstPos(f)
                } else {
                    continue;
                }
            }
        };
        cmps.push(TCmp { is_lower_on_true, bound });
    }

    // Determine which compare sense (`is_lower_on_true`) corresponds to the lower bound (`tmin`):
    // 1. Any compare against `tmax` (`ray[0]` or a pre-walk alias) pins `tmin_sense = !tmax_sense`.
    // 2. Otherwise, any compare against `0.0` (which can never be `tmax`) pins `tmin_sense`.
    // 3. Otherwise default to keep-polarity (`t >= tmin` -> `true`).
    let tmin_sense = cmps
        .iter()
        .find_map(|c| matches!(c.bound, BoundOp::Tmax).then_some(!c.is_lower_on_true))
        .or_else(|| {
            cmps.iter()
                .find_map(|c| matches!(c.bound, BoundOp::Zero).then_some(c.is_lower_on_true))
        })
        .unwrap_or(true);

    let mut const_tmin: Option<f32> = None;
    let mut saw_zero = false;
    for c in cmps.iter().filter(|c| c.is_lower_on_true == tmin_sense) {
        match c.bound {
            BoundOp::VReg { reg, test } => return Tmin::Reg { reg, test },
            BoundOp::SReg { reg, test } => return Tmin::SReg { reg, test },
            BoundOp::ConstPos(f) => const_tmin = Some(f),
            BoundOp::Zero => saw_zero = true,
            BoundOp::Tmax => {}
        }
    }
    if let Some(f) = const_tmin {
        Tmin::Const(f)
    } else if saw_zero {
        Tmin::Const(0.0)
    } else {
        Tmin::Const(0.0)
    }
}

/// Returns `true` when `walk_insts` tests bit 0 (the geometry opaque flag) of a
/// `Triangle +48` load (excluding `Instance +48` `InstanceID | InstanceMask << 24` loads).
fn walk_tests_opaque_bit(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    walk_insts: &[(usize, usize, &Inst)],
) -> bool {
    // Identify instance-pointer values in the walk (captured via `(node & 7) == 6`) so
    // `Instance +48` loads (`InstanceID | InstanceMask << 24`) are never confused with
    // `Triangle +48` (`GeometryIndex << 8 | OpaqueBit`).
    let mut inst_ptr_regs: Vec<u8> = Vec::new();
    for &(_, _, wi) in walk_insts {
        if wi.name() == "v_cndmask_b32"
            && let Some((Reg::V(dst), _)) = wi.writes.first()
            && let Fields::Valu(wv) = &wi.fields
            && wv.src.len() >= 2
        {
            let mreg = match wv.src.get(2) {
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => Reg::S(crate::ir::VCC),
            };
            if let Some(mv) = wi.read(mreg)
                && let Some(&(cb2, ci2)) = def_of.get(&mv)
            {
                let cmp2 = &p.blocks[cb2].insts[ci2];
                let tests6 = matches!(
                    cmp2.name(),
                    "v_cmp_eq_u32" | "v_cmp_eq_i32" | "v_cmp_ne_u32" | "v_cmp_ne_i32"
                ) && matches!(&cmp2.fields, Fields::Valu(cv2) if cv2.src.iter().any(|op| constant(op) == Some(6)));
                if tests6 && !inst_ptr_regs.contains(dst) {
                    inst_ptr_regs.push(*dst);
                }
            }
        }
    }
    let inst_ptr_vals = if inst_ptr_regs.is_empty() {
        HashSet::new()
    } else {
        let mut s = walk_values(p, walk, None, &inst_ptr_regs);
        for _ in 0..p.blocks.len().min(8) {
            let mut ch = false;
            for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
                for ph in &block.phis {
                    if !s.contains(&ph.value) && ph.args.iter().any(|a| s.contains(a)) {
                        s.insert(ph.value);
                        ch = true;
                    }
                }
                for wi in &block.insts {
                    if let Some(data) = data_sources(wi)
                        && wi.reads.iter().any(|(r, val)| data.contains(r) && s.contains(val))
                    {
                        for w in &wi.writes {
                            ch |= s.insert(w.1);
                        }
                    }
                }
                let _ = b;
            }
            if !ch {
                break;
            }
        }
        s
    };

    // Collect the exact dword holding offset `+48` from `global_load_dword{,x2,x4}` in `walk_insts`,
    // skipping loads whose address derives from an instance pointer or whose loaded value is used
    // as `Instance +48` (instance mask in bits 24..31 or multi-bit InstanceID mask keeping bit 0).
    let mut load48_seeds: Vec<Value> = Vec::new();
    for &(_, _, inst) in walk_insts {
        let off = effective_flat_offset(p, def_of, inst);
        let dword_idx = match (inst.name(), off) {
            ("global_load_dword", Some(48)) => Some(0usize),
            ("global_load_dwordx2", Some(48)) => Some(0),
            ("global_load_dwordx2", Some(44)) => Some(1),
            ("global_load_dwordx4", Some(48)) => Some(0),
            ("global_load_dwordx4", Some(44)) => Some(1),
            ("global_load_dwordx4", Some(40)) => Some(2),
            ("global_load_dwordx4", Some(36)) => Some(3),
            _ => None,
        };
        let Some(idx) = dword_idx else { continue };
        let Some(&(_, loaded_val)) = inst.writes.get(idx) else { continue };
        if !inst_ptr_vals.is_empty() && reads_any(p, inst, &inst_ptr_vals) {
            continue;
        }
        // Reject `Instance +48` if the loaded dword is tested against instance-mask bits (24..31)
        // or masked with a multi-bit low InstanceID mask (e.g. `0x3ff`, `0x00ffffff`).
        let loaded_flow = propagate_in_walk_filtered(p, walk, [loaded_val], |u| {
            matches!(u.name(), "v_mov_b32" | "v_cndmask_b32")
        });
        let looks_like_instance_word = walk_insts.iter().any(|&(_, _, u)| {
            u.reads.iter().any(|(_, val)| loaded_flow.contains(val))
                && match (u.name(), &u.fields) {
                    ("v_and_b32", Fields::Valu(v)) => v.src.iter().any(|op| {
                        constant(op).is_some_and(|k| {
                            (k & 0xFF00_0000) != 0 || (k > 1 && (k & 1) != 0 && (k & 0xFF00_0000) == 0)
                        })
                    }),
                    ("v_lshrrev_b32", Fields::Valu(v)) => v.src.first().and_then(constant) == Some(24),
                    ("v_bfe_u32", Fields::Valu(v)) => v.src.get(1).and_then(constant) == Some(24),
                    _ => false,
                }
        });
        if looks_like_instance_word {
            continue;
        }
        load48_seeds.push(loaded_val);
    }
    if load48_seeds.is_empty() {
        return false;
    }
    let raw48 = propagate_in_walk_filtered(p, walk, load48_seeds, |inst| {
        matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32")
    });
    walk_insts.iter().any(|&(_, _, inst)| {
        inst.reads.iter().any(|(_, val)| raw48.contains(val))
            && match (inst.name(), &inst.fields) {
                ("v_and_b32", Fields::Valu(v)) => v.src.iter().any(|op| constant(op) == Some(1)),
                ("v_and_or_b32", Fields::Valu(v)) => v.src.get(..2).is_some_and(|s| s.iter().any(|op| constant(op) == Some(1))),
                ("v_bfe_u32", Fields::Valu(v)) => {
                    v.src.get(1).and_then(constant) == Some(0)
                        && v.src.get(2).and_then(constant) == Some(1)
                }
                ("v_lshlrev_b32", Fields::Valu(v)) => v.src.first().and_then(constant) == Some(31),
                _ => false,
            }
    })
}

/// Infers DXR opacity ray flags (`FORCE_OPAQUE`, `CULL_NON_OPAQUE`, `FORCE_NON_OPAQUE`, or `0`).
fn infer_opacity_flags(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    walk_insts: &[(usize, usize, &Inst)],
    has_body: bool,
) -> u32 {
    let tests_opaque = walk_tests_opaque_bit(p, def_of, walk, walk_insts);
    if has_body {
        // With a candidate body:
        // - If the walk tests bit 0 of Triangle +48, opaque hits bypass the body (`flags = 0`).
        // - Otherwise every hit enters the candidate body (`FORCE_NON_OPAQUE`).
        if tests_opaque { 0 } else { FORCE_NON_OPAQUE }
    } else {
        // Without a candidate body:
        // - If the walk tests bit 0 of Triangle +48, non-opaque triangles are culled
        //   (`CULL_NON_OPAQUE`), NEVER forced opaque!
        // - Otherwise there is no opacity test and all triangles commit (`FORCE_OPAQUE`).
        if tests_opaque { CULL_NON_OPAQUE } else { FORCE_OPAQUE }
    }
}

fn infer_force_non_opaque(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    walk_insts: &[(usize, usize, &Inst)],
) -> bool {
    !walk_tests_opaque_bit(p, def_of, walk, walk_insts)
        && walk_insts.iter().any(|&(_, _, inst)| {
            // Only treat an explicit opacity-bit setup on a triangle/instance flag word as
            // evidence for candidate body discovery (never arbitrary `v_mov_b32 v, 2`).
            matches!(inst.name(), "v_and_b32")
                && matches!(&inst.fields, Fields::Valu(v) if v.src.iter().any(|op| constant(op) == Some(3)))
        })
}

fn compute_body_range(p: &Program, c_off: usize, j_off: usize, w: &[bool]) -> Option<Range> {
    let at = |o: usize| unique_inst(p, o).or_else(|| block_at(p, o).map(|b| (b, 0)));
    let c = at(c_off)?;
    let j = at(j_off)?;
    if !w[c.0] || !w[j.0] {
        return None;
    }
    let mut blocks = vec![false; p.blocks.len()];
    blocks[c.0] = true;
    if c.0 == j.0 {
        if j.1 <= c.1 {
            return None;
        }
    } else {
        let mut work: Vec<usize> = p.blocks[c.0].exit.successors().to_vec();
        while let Some(b) = work.pop() {
            if b == c.0 {
                return None;
            }
            if !blocks[b] {
                blocks[b] = true;
                if b != j.0 {
                    work.extend(p.blocks[b].exit.successors());
                }
            }
        }
        if !blocks[j.0] {
            return None;
        }
    }
    Some(Range { c, j, blocks })
}

#[allow(clippy::too_many_arguments)]
#[allow(clippy::too_many_arguments)]
fn discover_candidate_body(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    base_lanes: Option<&Lanes>,
    order: &[usize],
    walk: &[bool],
    all_walks: &[bool],
    entry_block: usize,
    exit_block: usize,
    walk_insts: &[(usize, usize, &Inst)],
    idom: &[Option<usize>],
    ray: &[u8; 7],
    live_out_at_x: &BTreeSet<u8>,
    probe_template: &LiftedSite,
    tri_seeds: TriTestSeeds,
) -> (Option<LiftedBody>, Option<Range>, Option<u8>) {
    let bary_i_vals = propagate_in_walk_filtered(p, walk, tri_seeds.bary_i, |inst| {
        float_carry(inst.name())
    });
    let bary_j_vals = propagate_in_walk_filtered(p, walk, tri_seeds.bary_j, |inst| {
        float_carry(inst.name())
    });
    let t_vals = propagate_in_walk_filtered(p, walk, tri_seeds.t_num, |inst| {
        float_carry(inst.name())
    });
    let mut hitkind_vals: HashSet<Value> = HashSet::new();
    for &(_, _, inst) in walk_insts {
        if let Fields::Valu(valu) = &inst.fields
            && valu.src.iter().any(|op| matches!(constant(op), Some(0xFE | 0xFF)))
        {
            for &(r, val) in &inst.writes {
                if matches!(r, Reg::V(_)) {
                    hitkind_vals.insert(val);
                }
            }
        }
    }
    if !hitkind_vals.is_empty() {
        let mut ch = true;
        while ch {
            ch = false;
            for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
                for ph in &block.phis {
                    if !hitkind_vals.contains(&ph.value)
                        && ph.args.iter().any(|a| hitkind_vals.contains(a))
                    {
                        hitkind_vals.insert(ph.value);
                        ch = true;
                    }
                }
                for inst in &block.insts {
                    if !matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32" | "v_xor_b32" | "v_or_b32") {
                        continue;
                    }
                    let Some(data) = data_sources(inst) else { continue };
                    if inst.reads.iter().any(|(r, v)| data.contains(r) && hitkind_vals.contains(v)) {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                ch |= hitkind_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }
    }
    let mut status_tested_live: HashSet<u8> = HashSet::new();
    let mut instance_only_live: HashSet<u8> = HashSet::new();
    for &v in live_out_at_x {
        let vals = walk_values(p, walk, None, &[v]);
        let mut derived = vals.clone();
        while order
            .iter()
            .filter(|&&b| !all_walks[b])
            .fold(false, |c, &b| follow(&p.blocks[b], &mut derived) | c)
        {}
        for &b in order.iter().filter(|&&b| !all_walks[b]) {
            for inst in &p.blocks[b].insts {
                if inst.reads.iter().any(|&(r, val)| derived.contains(&val) && status_test(inst, r)) {
                    status_tested_live.insert(v);
                }
                if inst.name() == "global_load_dword"
                    && reads_any(p, inst, &derived)
                    && matches!(effective_flat_offset(p, def_of, inst), Some(56 | 60 | 112))
                {
                    instance_only_live.insert(v);
                }
            }
        }
    }
    let plain = |v: &crate::gfx10::Valu| {
        v.abs == 0
            && v.neg == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
    };
    let forbidden_in_body = |inst: &Inst| {
        inst.name().starts_with("image_bvh")
            || matches!(inst.fields, Fields::Ds { .. })
            || (matches!(inst.fields, Fields::Smem { .. })
                && (inst.name().contains("store") || inst.name().contains("atomic")))
            || across_lanes_in_body(inst)
    };

    // Collect all candidate commit selects `v_cndmask_b32 dst, src0, src1, mask` inside W
    // (not in E), supporting:
    // - Pointer/value commit: in-place (`dst == committed_reg`) or temp-destination selecting
    //   a candidate VGPR into a live-out non-`tmax` VGPR (`cand_kind = HitPtr(cand_reg)`).
    // - Distance-only commit (`RTDistantShadowTrace*` etc.): selecting a candidate `T` VGPR into
    //   `ray[0]` (`tmax`) (`cand_kind = Tmax(cand_t)`).
    // - Boolean hit-flag commit: selecting a non-zero constant into a live-out non-`tmax` VGPR
    //   (`cand_kind = ConstFlag`).
    #[derive(Clone, Copy)]
    enum CommitKind {
        HitPtr(u8),
        Tmax(u8),
        ConstFlag,
    }
    struct CommitCandidate {
        prio: u8,
        jb: usize,
        ji: usize,
        j_idx: usize,
        decision: u8,
        commit: Commit,
        committed_reg: u8,
        cand_kind: CommitKind,
        on_set: bool,
        mask_val: Value,
    }
    let mut commit_candidates: Vec<CommitCandidate> = Vec::new();
    for &(jb, ji, select) in walk_insts {
        if jb == entry_block || select.name() != "v_cndmask_b32" {
            continue;
        }
        let Fields::Valu(sv) = &select.fields else { continue };
        if !plain(sv) || sv.src.len() < 2 || sv.src[0] == sv.src[1] {
            continue;
        }
        let Some(dst_reg) = select.writes.iter().find_map(|(r, _)| match *r {
            Reg::V(v) => Some(v),
            _ => None,
        }) else {
            continue;
        };
        let mask_reg = match sv.src.get(2) {
            Some(&Operand::Scalar { code, .. }) => Reg::S(code),
            _ => Reg::S(crate::ir::VCC),
        };
        let Some(mask_val) = select.read(mask_reg) else { continue };
        let Some((cb, ci, cmp)) = unwrap_exec_and_mask(p, mask_val) else {
            continue;
        };
        if !walk[cb] {
            continue;
        }
        // Try both `on_set = true` and `on_set = false` via `parse_commit_cmp` once the
        // select operand orientation is determined.
        let parse_with = |on_set: bool| parse_commit_cmp(cmp, on_set);
        let Some((decision_probe, _)) = parse_with(true).or_else(|| parse_with(false)) else {
            continue;
        };

        // Determine `(committed_reg, cand_kind, on_set)`.
        let pair_choice: Option<(u8, CommitKind, bool)> = if live_out_at_x.contains(&dst_reg)
            && dst_reg != ray[0]
            && decision_probe != dst_reg
        {
            match (&sv.src[0], &sv.src[1]) {
                (Operand::Vector { reg: r0, dwords: 1 }, Operand::Vector { reg: r1, dwords: 1 })
                    if *r0 == dst_reg && *r1 != dst_reg && *r1 != decision_probe =>
                {
                    Some((dst_reg, CommitKind::HitPtr(*r1), true))
                }
                (Operand::Vector { reg: r0, dwords: 1 }, Operand::Vector { reg: r1, dwords: 1 })
                    if *r1 == dst_reg && *r0 != dst_reg && *r0 != decision_probe =>
                {
                    Some((dst_reg, CommitKind::HitPtr(*r0), false))
                }
                (Operand::Vector { reg: r0, dwords: 1 }, c1)
                    if *r0 == dst_reg && constant(c1).is_some_and(|k| k != 0) =>
                {
                    Some((dst_reg, CommitKind::ConstFlag, true))
                }
                (c0, Operand::Vector { reg: r1, dwords: 1 })
                    if *r1 == dst_reg && constant(c0).is_some_and(|k| k != 0) =>
                {
                    Some((dst_reg, CommitKind::ConstFlag, false))
                }
                _ => [1usize, 0usize].into_iter().find_map(|idx| {
                    if let Operand::Vector { reg, dwords: 1 } = sv.src[idx]
                        && reg != dst_reg
                        && reg != decision_probe
                        && !live_out_at_x.contains(&reg)
                    {
                        Some((dst_reg, CommitKind::HitPtr(reg), idx == 1))
                    } else {
                        None
                    }
                }),
            }
        } else if dst_reg == ray[0]
            && live_out_at_x.contains(&ray[0])
            && decision_probe != ray[0]
        {
            match (&sv.src[0], &sv.src[1]) {
                (Operand::Vector { reg: r0, dwords: 1 }, Operand::Vector { reg: r1, dwords: 1 })
                    if *r0 == ray[0]
                        && *r1 != ray[0]
                        && *r1 != decision_probe
                        && select.read(Reg::V(*r1)).is_some_and(|v| t_vals.contains(&v)) =>
                {
                    Some((ray[0], CommitKind::Tmax(*r1), true))
                }
                (Operand::Vector { reg: r0, dwords: 1 }, Operand::Vector { reg: r1, dwords: 1 })
                    if *r1 == ray[0]
                        && *r0 != ray[0]
                        && *r0 != decision_probe
                        && select.read(Reg::V(*r0)).is_some_and(|v| t_vals.contains(&v)) =>
                {
                    Some((ray[0], CommitKind::Tmax(*r0), false))
                }
                _ => None,
            }
        } else if let (
            Operand::Vector { reg: r0, dwords: 1 },
            Operand::Vector { reg: r1, dwords: 1 },
        ) = (&sv.src[0], &sv.src[1])
        {
            if live_out_at_x.contains(r0)
                && *r0 != ray[0]
                && *r0 != decision_probe
                && !live_out_at_x.contains(r1)
                && *r1 != decision_probe
            {
                Some((*r0, CommitKind::HitPtr(*r1), true))
            } else if live_out_at_x.contains(r1)
                && *r1 != ray[0]
                && *r1 != decision_probe
                && !live_out_at_x.contains(r0)
                && *r0 != decision_probe
            {
                Some((*r1, CommitKind::HitPtr(*r0), false))
            } else {
                None
            }
        } else {
            None
        };
        let Some((committed_reg, cand_kind, on_set)) = pair_choice else {
            continue;
        };
        let Some((decision, commit)) = parse_with(on_set) else {
            continue;
        };
        let checked_cand_reg = match cand_kind {
            CommitKind::HitPtr(r) | CommitKind::Tmax(r) => Some(r),
            CommitKind::ConstFlag => None,
        };

        // Place J right before the commit compare (or earliest sibling select) in `jb` when
        // safe for `commit_check`, so sibling commit selects (`v51, v50, v53, ...`) are NOT
        // left inside the candidate body.
        let safe_prefix = |from: usize, to: usize| {
            !p.blocks[jb].insts[from..to].iter().any(|i| {
                checked_cand_reg.is_some_and(|r| i.write(Reg::V(r)).is_some())
                    || i.write(Reg::S(EXEC)).is_some()
                    || (p.wave64 && i.write(Reg::S(EXEC + 1)).is_some())
            })
        };
        let j_idx = if cb == jb && ci < ji && safe_prefix(ci, ji) {
            ci
        } else {
            let earliest_sib = p.blocks[jb].insts[..=ji]
                .iter()
                .enumerate()
                .find(|(idx, inst)| {
                    inst.name() == "v_cndmask_b32"
                        && matches!(&inst.fields, Fields::Valu(fv) if {
                            let mr = match fv.src.get(2) {
                                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                                _ => Reg::S(crate::ir::VCC),
                            };
                            inst.read(mr) == Some(mask_val)
                        })
                        && safe_prefix(*idx, ji)
                })
                .map(|(idx, _)| idx)
                .unwrap_or(ji);
            earliest_sib
        };

        // Rank pointer-like Hit selects ahead of float (bary/t), HitKind, and distance/flag selects.
        let prio = match cand_kind {
            CommitKind::HitPtr(cand_reg) => {
                let cand_v = select.read(Reg::V(cand_reg));
                let comm_v = select.read(Reg::V(committed_reg));
                let is_non_ptr = |v: Option<Value>| {
                    v.is_some_and(|val| {
                        bary_i_vals.contains(&val)
                            || bary_j_vals.contains(&val)
                            || t_vals.contains(&val)
                            || hitkind_vals.contains(&val)
                    })
                };
                // Detect whether `cand_reg` is a TLAS instance pointer rather than a triangle leaf pointer:
                // either captured via `(node & 7) == 6` (`v_cndmask_b32 cand, old, node, eq6`) or feeding
                // an in-walk `global_load_dword` at instance-only offset (+56/+60/+112, or +48 keeping bit 0).
                let is_instance_cand = {
                    let mut inst_like = false;
                    for &(_, _, wi) in walk_insts {
                        if wi.name() == "v_cndmask_b32"
                            && wi.write(Reg::V(cand_reg)).is_some()
                            && let Fields::Valu(wv) = &wi.fields
                            && wv.src.len() >= 2
                        {
                            let mreg = match wv.src.get(2) {
                                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                                _ => Reg::S(crate::ir::VCC),
                            };
                            if let Some(mv) = wi.read(mreg)
                                && let Some(&(cb2, ci2)) = def_of.get(&mv)
                            {
                                let cmp2 = &p.blocks[cb2].insts[ci2];
                                let eq6 = matches!(cmp2.name(), "v_cmp_eq_u32" | "v_cmp_eq_i32")
                                    && matches!(&cmp2.fields, Fields::Valu(cv2) if cv2.src.iter().any(|op| constant(op) == Some(6)));
                                let ne6 = matches!(cmp2.name(), "v_cmp_ne_u32" | "v_cmp_ne_i32")
                                    && matches!(&cmp2.fields, Fields::Valu(cv2) if cv2.src.iter().any(|op| constant(op) == Some(6)));
                                let keeps_old_on_false = matches!(wv.src[0], Operand::Vector { reg, .. } if reg == cand_reg);
                                let keeps_old_on_true = matches!(wv.src[1], Operand::Vector { reg, .. } if reg == cand_reg);
                                if (eq6 && keeps_old_on_false) || (ne6 && keeps_old_on_true) {
                                    inst_like = true;
                                    break;
                                }
                            }
                        }
                    }
                    if !inst_like {
                        let mut derived = walk_values(p, walk, None, &[cand_reg]);
                        for _ in 0..p.blocks.len().min(8) {
                            let mut ch = false;
                            for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
                                for ph in &block.phis {
                                    if !derived.contains(&ph.value)
                                        && ph.args.iter().any(|a| derived.contains(a))
                                    {
                                        derived.insert(ph.value);
                                        ch = true;
                                    }
                                }
                                for wi in &block.insts {
                                    if let Some(data) = data_sources(wi)
                                        && wi.reads.iter().any(|(r, val)| data.contains(r) && derived.contains(val))
                                    {
                                        for w in &wi.writes {
                                            ch |= derived.insert(w.1);
                                        }
                                    }
                                }
                            }
                            if !ch {
                                break;
                            }
                        }
                        for &(_, _, wi) in walk_insts {
                            if wi.name() == "global_load_dword" && reads_any(p, wi, &derived) {
                                match effective_flat_offset(p, def_of, wi) {
                                    Some(56 | 60 | 112) => {
                                        if matches!(effective_flat_offset(p, def_of, wi), Some(60 | 112)) {
                                            inst_like = true;
                                            break;
                                        }
                                    }
                                    Some(48) => {
                                        if let Some(&(_, loaded_val)) = wi.writes.first() {
                                            let keeps_bit0 = walk_insts.iter().any(|&(_, _, u)| {
                                                u.name() == "v_and_b32"
                                                    && u.reads.iter().any(|&(_, rv)| rv == loaded_val)
                                                    && matches!(&u.fields, Fields::Valu(uv) if uv.src.iter().any(|op| constant(op).is_some_and(|k| (k & 1) != 0 && (k & 0xFF00_0000) == 0)))
                                            });
                                            if keeps_bit0 {
                                                inst_like = true;
                                                break;
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                    }
                    inst_like
                };
                if !is_non_ptr(cand_v)
                    && !is_non_ptr(comm_v)
                    && !is_instance_cand
                    && status_tested_live.contains(&committed_reg)
                    && !instance_only_live.contains(&committed_reg)
                {
                    0
                } else if !is_non_ptr(cand_v) && !is_non_ptr(comm_v) && !is_instance_cand {
                    1
                } else {
                    2
                }
            }
            CommitKind::ConstFlag => 3,
            CommitKind::Tmax(_) => 4,
        };

        commit_candidates.push(CommitCandidate {
            prio,
            jb,
            ji,
            j_idx,
            decision,
            commit,
            committed_reg,
            cand_kind,
            on_set,
            mask_val,
        });
    }
    commit_candidates.sort_by_key(|c| (c.prio, c.jb, c.ji));

    let mut work_lanes = base_lanes.cloned();
    for cand_info in commit_candidates {
        let CommitCandidate {
            jb,
            j_idx,
            decision,
            commit,
            committed_reg,
            cand_kind,
            on_set,
            mask_val,
            ..
        } = cand_info;
        let cand_hit_opt = match cand_kind {
            CommitKind::HitPtr(r) => Some(r),
            CommitKind::Tmax(_) | CommitKind::ConstFlag => None,
        };
        let checked_cand_reg = match cand_kind {
            CommitKind::HitPtr(r) | CommitKind::Tmax(r) => Some(r),
            CommitKind::ConstFlag => None,
        };
        let j_off = p.blocks[jb].insts[j_idx].machine.offset;

        // Collect sibling commit selects at J sharing `mask_val`: they pair committed outputs
        // with their candidate registers (e.g. tmax <- cand_t, hitkind <- cand_hitkind).
        let mut sibling_map: HashMap<u8, u8> = HashMap::new(); // cand_reg -> committed_dst
        let mut updates_tmax = matches!(cand_kind, CommitKind::Tmax(_));
        for sib in &p.blocks[jb].insts[j_idx..] {
            if sib.name() != "v_cndmask_b32" {
                continue;
            }
            let Fields::Valu(sbv) = &sib.fields else { continue };
            if sbv.src.len() < 2 {
                continue;
            }
            let smask = match sbv.src.get(2) {
                Some(&Operand::Scalar { code, .. }) => Reg::S(code),
                _ => Reg::S(crate::ir::VCC),
            };
            if sib.read(smask) != Some(mask_val) {
                continue;
            }
            let Some(sdst) = sib.writes.iter().find_map(|(r, _)| match *r {
                Reg::V(v) => Some(v),
                _ => None,
            }) else {
                continue;
            };
            let cand_idx = usize::from(on_set);
            let old_idx = 1 - cand_idx;
            let committed_target = if live_out_at_x.contains(&sdst) || sdst == ray[0] {
                sdst
            } else if let Operand::Vector { reg: sold, dwords: 1 } = sbv.src[old_idx] {
                sold
            } else {
                sdst
            };
            if let Operand::Vector { reg: scand, dwords: 1 } = sbv.src[cand_idx]
                && scand != committed_target
            {
                sibling_map.insert(scand, committed_target);
                if committed_target == ray[0] {
                    updates_tmax = true;
                }
            }
        }

        // Search dominator blocks of `jb` inside W \ {E} to find the widest valid clean body C..J.
        let mut best_body: Option<(usize, LiftedBody, Range)> = None;
        let mut cur_dom = Some(jb);
        while let Some(dom_b) = cur_dom {
            cur_dom = idom[dom_b];
            if !walk[dom_b] || dom_b == entry_block {
                break;
            }
            let start_i = if dom_b == jb { j_idx } else { p.blocks[dom_b].insts.len() };
            let mut earliest_i = start_i;
            while earliest_i > 0 {
                let prev = &p.blocks[dom_b].insts[earliest_i - 1];
                if forbidden_in_body(prev)
                    || checked_cand_reg.is_some_and(|r| prev.write(Reg::V(r)).is_some())
                    || prev.write(Reg::V(committed_reg)).is_some()
                    || prev.write(Reg::V(ray[0])).is_some()
                {
                    break;
                }
                earliest_i -= 1;
            }
            // Scan forward from `earliest_i` so walk-side setup instructions at the top of
            // `dom_b` (e.g. `v_cndmask_b32 vHitKind, 0xfe, 0xff, vcc` reading walk-defined
            // `S(106)` / VCC) are skipped cleanly to land on the true candidate body entry `C`.
            let mut tested_in_dom = 0usize;
            for try_i in earliest_i..start_i {
                if tested_in_dom >= 128 {
                    break;
                }
                let c_off = p.blocks[dom_b].insts[try_i].machine.offset;
                if c_off == j_off {
                    continue;
                }
                let Some(range) = compute_body_range(p, c_off, j_off, walk) else {
                    // `compute_body_range` depends only on the block pair `(dom_b, jb)` once
                    // `c_off != j_off`, so no later `try_i` in `dom_b` can succeed either.
                    break;
                };
                if !range_insts(p, &range).any(|i| i.write(Reg::V(decision)).is_some()) {
                    if dom_b != jb {
                        break;
                    }
                    continue;
                }
                // Check body has no forbidden instructions and does not write the candidate reg.
                if range_insts(p, &range).any(|i| {
                    forbidden_in_body(i)
                        || checked_cand_reg.is_some_and(|r| i.write(Reg::V(r)).is_some())
                }) {
                    break;
                }
                tested_in_dom += 1;
                // Check VCC preservation around the substituted body loop.
                let Ok(vcc_opt) = vcc_keeper(p, walk, &range, probe_template) else {
                    continue;
                };
                let outer_defs = walk_defs(p, walk, Some(&range), vcc_opt.is_some());
                // Live-out VGPRs defined OUTSIDE the body in W (the true committed outputs).
                let outer_outputs: BTreeSet<u8> = live_out_at_x
                    .iter()
                    .copied()
                    .filter(|&v| outer_defs.contains(&Reg::V(v)))
                    .collect();
                // Reject if the checked candidate or `decision` is a committed output, or if the body writes any output.
                if checked_cand_reg.is_some_and(|r| outer_outputs.contains(&r))
                    || outer_outputs.contains(&decision)
                {
                    continue;
                }
                if range_insts(p, &range).any(|i| {
                    i.writes
                        .iter()
                        .any(|(r, _)| matches!(*r, Reg::V(v) if outer_outputs.contains(&v)))
                }) {
                    continue;
                }

                // Compute TRUE live-in registers at C (VGPRs, SGPRs including VCC/S(106), and SCC):
                // run fast CFG liveness first, and only refine `fast_live ∩ outer_defs` with exact
                // BDD lane liveness (reusing one `work_lanes` clone instead of cloning per try_i).
                let fast_live = body_live_in_regs(p, &range);
                let fast_outer: HashSet<Reg> = fast_live
                    .iter()
                    .copied()
                    .filter(|r| outer_defs.contains(r))
                    .collect();
                let fast_needs_lanes = fast_outer.iter().any(|r| match *r {
                    Reg::S(s) if s == EXEC || (p.wave64 && s == EXEC + 1) => false,
                    Reg::S(_) | Reg::Scc => true,
                    Reg::V(v) => outer_outputs.contains(&v),
                    _ => false,
                });
                let live_in_all = if fast_needs_lanes
                    && let (Some(bl), Some(wl)) = (base_lanes, work_lanes.as_mut())
                {
                    body_live_in_lanes(p, bl, wl, &range, decision, &fast_outer)
                        .unwrap_or(fast_live)
                } else {
                    fast_live
                };
                let mut need_body_s: BTreeSet<u8> = BTreeSet::new();
                let mut dirty_scalar_in = false;
                for &r in &live_in_all {
                    match r {
                        Reg::S(s) if s == EXEC || (p.wave64 && s == EXEC + 1) => {}
                        Reg::S(s) if outer_defs.contains(&r) => {
                            if s >= crate::ir::VCC && s < crate::ir::PARKED {
                                dirty_scalar_in = true;
                                break;
                            }
                            need_body_s.insert(s);
                        }
                        Reg::Scc if outer_defs.contains(&r) => {
                            dirty_scalar_in = true;
                            break;
                        }
                        _ => {}
                    }
                }
                let mut scalar_candidates: Vec<u8> = Vec::new();
                if !dirty_scalar_in && !need_body_s.is_empty() {
                    let keeps = infer_scalar_keeps(
                        p,
                        walk,
                        entry_block,
                        exit_block,
                        Some(&range),
                        &need_body_s,
                    );
                    let mut tmp = probe_template.clone();
                    tmp.scalar_keeps = keeps;
                    let unkept: Vec<u8> = need_body_s
                        .iter()
                        .copied()
                        .filter(|&s| !tmp.kept_scalar(Reg::S(s), p.wave64))
                        .collect();
                    if !unkept.is_empty() {
                        // Allow unkept walk-defined SGPRs that carry scalarized candidate
                        // instance pointers or address terms: inside the body they may only be
                        // read by zero/non-zero status tests or address arithmetic feeding
                        // candidate `global_load_dword` field loads (+48/+52/+56/+60/+112).
                        let mut sc_ok = true;
                        for &s in &unkept {
                            if s >= crate::ir::VCC {
                                sc_ok = false;
                                break;
                            }
                            let mut sc_vals = walk_values_reg(p, walk, Some(&range), Reg::S(s));
                            propagate_in_range(p, &range, &mut sc_vals);
                            let mut saw_field_load = false;
                            for inst in range_insts(p, &range) {
                                let operands = reads_of(p, inst);
                                for &(r, val) in &inst.reads {
                                    if !sc_vals.contains(&val) || !operands.contains(&r) {
                                        continue;
                                    }
                                    if scalar_status_test(inst, r) {
                                        // Valid non-zero check on a scalarized candidate pointer;
                                        // still require a candidate field load to prove pointer provenance.
                                    } else if inst.name() == "global_load_dword"
                                        && matches!(
                                            effective_flat_offset(p, def_of, inst),
                                            Some(48 | 52 | 56 | 60 | 112)
                                        )
                                    {
                                        saw_field_load = true;
                                    } else if data_sources(inst).is_some_and(|d| d.contains(&r)) {
                                        // Address arithmetic; verified below that it reaches a
                                        // listed field load and never escapes to a bad op.
                                    } else {
                                        sc_ok = false;
                                        break;
                                    }
                                }
                                if !sc_ok {
                                    break;
                                }
                            }
                            if !sc_ok || !saw_field_load {
                                sc_ok = false;
                                break;
                            }
                            scalar_candidates.push(s);
                        }
                        if !sc_ok {
                            dirty_scalar_in = true;
                        }
                    }
                }
                if dirty_scalar_in {
                    continue;
                }
                let mut live_cand_vgprs: Vec<u8> = live_in_all
                    .into_iter()
                    .filter_map(|r| match r {
                        Reg::V(v) if outer_defs.contains(&Reg::V(v)) => Some(v),
                        _ => None,
                    })
                    .collect();
                if let Some(cr) = checked_cand_reg
                    && !live_cand_vgprs.contains(&cr)
                {
                    live_cand_vgprs.insert(0, cr);
                }
                // No candidate register may collide with an outer output.
                if live_cand_vgprs.iter().any(|v| outer_outputs.contains(v)) {
                    continue;
                }

                // Classify candidate registers using sibling commit selects and body uses.
                // Fail closed if any walk-defined live-in VGPR cannot be provably classified
                // (never guess T/BaryI/BaryJ by register order or silently zero unknown VGPRs).
                let mut candidates: Vec<(u8, Meaning)> = Vec::new();
                let mut cand_inst_regs: Vec<u8> = Vec::new();
                let mut cand_unclassified = false;
                for &v in &live_cand_vgprs {
                    if cand_hit_opt == Some(v) {
                        candidates.push((v, Meaning::Hit));
                        continue;
                    }
                    if matches!(cand_kind, CommitKind::Tmax(t) if t == v) {
                        candidates.push((v, Meaning::T));
                        continue;
                    }
                    let sib_dst = sibling_map.get(&v).copied();
                    let mut used_float = false;
                    let mut feeds_load = false;
                    let mut hitkind_like = false;
                    let mut only_xor_with_hitkind = true;
                    let mut saw_any_body_use = false;
                    {
                        let mut derived = walk_values(p, walk, Some(&range), &[v]);
                        for _ in 0..p.blocks.len().min(8) {
                            let mut ch = false;
                            for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| range.blocks[*b]) {
                                if range.phis(b) {
                                    for ph in &block.phis {
                                        if !derived.contains(&ph.value)
                                            && ph.args.iter().any(|a| derived.contains(a))
                                        {
                                            derived.insert(ph.value);
                                            ch = true;
                                        }
                                    }
                                }
                                for (_i, inst) in block.insts.iter().enumerate().filter(|(i, _)| range.contains(b, *i)) {
                                    if let Some(data) = data_sources(inst)
                                        && inst.reads.iter().any(|(r, val)| data.contains(r) && derived.contains(val))
                                    {
                                        for w in &inst.writes {
                                            ch |= derived.insert(w.1);
                                        }
                                    }
                                }
                            }
                            if !ch {
                                break;
                            }
                        }
                        for inst in range_insts(p, &range) {
                            if inst.name() == "global_load_dword"
                                && reads_any(p, inst, &derived)
                                && matches!(
                                    effective_flat_offset(p, def_of, inst),
                                    Some(48 | 52 | 56 | 60 | 112)
                                )
                            {
                                feeds_load = true;
                            }
                            if reads_of(p, inst).contains(&Reg::V(v)) {
                                saw_any_body_use = true;
                                if inst.name().contains("_f32") {
                                    used_float = true;
                                }
                                if let Fields::Valu(val) = &inst.fields
                                    && val.src.iter().any(|op| matches!(constant(op), Some(0xFE | 0xFF)))
                                {
                                    hitkind_like = true;
                                }
                                let is_hitkind_xor = inst.name() == "v_xor_b32"
                                    && inst.reads.iter().any(|(_, val)| hitkind_vals.contains(val));
                                if !is_hitkind_xor {
                                    only_xor_with_hitkind = false;
                                }
                            }
                        }
                    }
                    let cand_vals = walk_values(p, walk, Some(&range), &[v]);
                    let is_bary_i = cand_vals.iter().any(|val| bary_i_vals.contains(val));
                    let is_bary_j = cand_vals.iter().any(|val| bary_j_vals.contains(val));
                    let is_t_val = cand_vals.iter().any(|val| t_vals.contains(val));
                    let meaning = if sib_dst == Some(ray[0]) {
                        Meaning::T
                    } else if feeds_load && !used_float && !is_bary_i && !is_bary_j && !is_t_val {
                        cand_inst_regs.push(v);
                        Meaning::Instance
                    } else if hitkind_like || cand_vals.iter().any(|val| hitkind_vals.contains(val)) {
                        Meaning::HitKind
                    } else if is_bary_i && !is_bary_j && !is_t_val {
                        Meaning::BaryI
                    } else if is_bary_j && !is_bary_i && !is_t_val {
                        Meaning::BaryJ
                    } else if is_t_val && !is_bary_i && !is_bary_j {
                        Meaning::T
                    } else if saw_any_body_use && only_xor_with_hitkind {
                        // Instance front-CCW winding flag XORed into candidate HitKind
                        // (host HitKind already includes instance winding -> 0).
                        Meaning::Zero
                    } else {
                        cand_unclassified = true;
                        break;
                    };
                    candidates.push((v, meaning));
                }
                if cand_unclassified {
                    continue;
                }

                // Discover ONLY candidate field loads inside `range` whose address actually derives
                // from candidate pointers or loaded `Field::Base` values.
                let body_loads = infer_body_loads(
                    p,
                    def_of,
                    walk,
                    &range,
                    cand_hit_opt,
                    &cand_inst_regs,
                    &scalar_candidates,
                );

                // Require real candidate-body evidence so opaque walks aren't falsely given fake bodies:
                // candidate field load, title memory/texture load in body, body writes a live-out
                // title register, FORCE_NON_OPAQUE flag, or sibling tmax commit select.
                let body_has_mem_or_sample = range_insts(p, &range).any(|inst| {
                    matches!(
                        inst.fields,
                        Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. }
                    )
                });
                let body_writes_title_live_out = live_out_at_x.iter().any(|v| !outer_outputs.contains(v));
                let outer_walk_insts: Vec<(usize, usize, &Inst)> = walk_insts
                    .iter()
                    .copied()
                    .filter(|&(b, i, _)| !range.contains(b, i))
                    .collect();
                let real_body_evidence = !body_loads.is_empty()
                    || body_has_mem_or_sample
                    || body_writes_title_live_out
                    || infer_force_non_opaque(p, def_of, walk, &outer_walk_insts)
                    || updates_tmax;
                if !real_body_evidence {
                    continue;
                }

                let cand_body = LiftedBody {
                    c: c_off,
                    j: j_off,
                    decision,
                    commit,
                    candidates,
                    scalar_candidates,
                    loads: body_loads,
                };

                // Verify against the exact formal checks (`check_body`, `commit_check`, `meanings_check`).
                let mut probe = probe_template.clone();
                probe.outputs = outer_outputs
                    .iter()
                    .map(|&v| {
                        let m = if v == ray[0] {
                            Meaning::CommittedTOrEntry
                        } else if v == committed_reg {
                            Meaning::Hit
                        } else {
                            Meaning::Zero
                        };
                        (v, m)
                    })
                    .collect();
                probe.body = Some(cand_body.clone());
                if meanings_check(&probe).is_err() {
                    continue;
                }
                if check_body(&probe, &cand_body, p, walk).is_err() {
                    continue;
                }

                let inst_count = range_insts(p, &range).count();
                if best_body.as_ref().is_none_or(|b| inst_count > b.0) {
                    best_body = Some((inst_count, cand_body, range));
                }
                // First valid `try_i` in `dom_b` is the widest clean body starting in `dom_b`.
                break;
            }
        }

        if let Some((_, body, range)) = best_body {
            let pref_hit = (committed_reg != ray[0]).then_some(committed_reg);
            return (Some(body), Some(range), pref_hit);
        }
    }
    (None, None, None)
}

/// Classifies a BVH field load (`global_load_dword`) using both its effective byte offset
/// (immediate or low-word `v_or_b32`/`v_add_*`/`s_or_b32` address offset) and whether its
/// address derives from a triangle pointer / loaded `Field::Base` (`from_triangle`) or an
/// instance pointer.
fn classify_field_load(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    inst: &Inst,
    from_triangle: bool,
) -> Option<Field> {
    if let Some(offset) = effective_flat_offset(p, def_of, inst) {
        if offset == 48
            && let Some(&(_, loaded_val)) = inst.writes.first()
        {
            // Disambiguate +48 (`Field::Geometry`, unknown bit 0, shifted right `>= 1` e.g. `>> 8`,
            // vs `Field::InstanceId`, unknown bits 24..31, masked with e.g. `0x3ff` or `0x00ffffff`)
            // by inspecting immediate bit-extracting uses of the loaded value.
            let mut vals: HashSet<Value> = HashSet::from([loaded_val]);
            for _ in 0..3 {
                let mut grew = false;
                for block in &p.blocks {
                    for ph in &block.phis {
                        if !vals.contains(&ph.value) && ph.args.iter().any(|a| vals.contains(a)) {
                            vals.insert(ph.value);
                            grew = true;
                        }
                    }
                    for u in &block.insts {
                        if is_plain_v_mov(u)
                            && u.reads.iter().any(|(_, rv)| vals.contains(rv))
                            && let Some(&(_, wv)) = u.writes.first()
                        {
                            grew |= vals.insert(wv);
                        }
                    }
                }
                if !grew {
                    break;
                }
            }
            let mut saw_geom = false;
            let mut saw_inst_id = false;
            for block in &p.blocks {
                for u in &block.insts {
                    let Fields::Valu(valu) = &u.fields else { continue };
                    let plain = valu.abs == 0
                        && valu.neg == 0
                        && valu.opsel == 0
                        && valu.sdwa.is_none()
                        && valu.dpp.is_none();
                    if !plain {
                        continue;
                    }
                    let operands = reads_of(p, u);
                    let used_reg = u
                        .reads
                        .iter()
                        .find(|&&(r, rv)| operands.contains(&r) && vals.contains(&rv))
                        .map(|&(r, _)| r);
                    let Some(ur) = used_reg else { continue };
                    let this = |op: &Operand| regs_of(op).first() == Some(&ur);
                    match (u.name(), &valu.src[..]) {
                        ("v_lshrrev_b32", [sh, a]) if this(a) => {
                            if let Some(s) = constant(sh)
                                && s >= 1
                                && s < 32
                                && (0xFF00_0000u32 >> s) != 0
                            {
                                saw_geom = true;
                            }
                        }
                        ("v_bfe_u32", [a, off, width]) if this(a) => {
                            if let (Some(o), Some(w)) = (constant(off), constant(width))
                                && o >= 1
                                && o < 32
                                && w > 0
                                && w < 32
                                && ((0xFF00_0000u32 >> o) & ((1u32 << w) - 1)) != 0
                            {
                                saw_geom = true;
                            }
                        }
                        ("v_and_b32", [a, c]) if this(a) => {
                            if let Some(k) = constant(c)
                                && (k & 1) != 0
                                && (k & 0xFF00_0000) == 0
                            {
                                saw_inst_id = true;
                            }
                        }
                        ("v_and_b32", [c, a]) if this(a) => {
                            if let Some(k) = constant(c)
                                && (k & 1) != 0
                                && (k & 0xFF00_0000) == 0
                            {
                                saw_inst_id = true;
                            }
                        }
                        _ => {}
                    }
                }
            }
            if saw_geom && !saw_inst_id {
                return Some(Field::Geometry);
            }
            if saw_inst_id && !saw_geom {
                return Some(Field::InstanceId);
            }
        }
        return if from_triangle {
            match offset {
                48 => Some(Field::Geometry),
                52 | 56 => Some(Field::Primitive),
                112 => Some(Field::InstanceIndex),
                _ => None,
            }
        } else {
            match offset {
                48 => Some(Field::InstanceId),
                52 => Some(Field::Contribution),
                56 | 60 => Some(Field::Base),
                112 => Some(Field::InstanceIndex),
                _ => None,
            }
        };
    }
    None
}

/// Propagates `tainted` forward inside `range` (for candidate field loads).
fn propagate_in_range(p: &Program, range: &Range, tainted: &mut HashSet<Value>) {
    let mut changed = true;
    while changed {
        changed = false;
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| range.blocks[*b]) {
            if range.phis(b) {
                for ph in &block.phis {
                    if !tainted.contains(&ph.value) && ph.args.iter().any(|a| tainted.contains(a)) {
                        tainted.insert(ph.value);
                        changed = true;
                    }
                }
            }
            for (_i, inst) in block.insts.iter().enumerate().filter(|(i, _)| range.contains(b, *i)) {
                let Some(data) = data_sources(inst) else { continue };
                if inst.reads.iter().any(|(r, v)| data.contains(r) && tainted.contains(v)) {
                    for &(wr, wv) in &inst.writes {
                        if wr == Reg::Scc
                            && !matches!(
                                inst.name(),
                                "s_add_u32" | "s_sub_u32" | "s_addc_u32" | "s_subb_u32"
                            )
                        {
                            continue;
                        }
                        changed |= tainted.insert(wv);
                    }
                }
            }
        }
    }
}

/// Discovers candidate field loads (`global_load_dword`) inside `range` whose address
/// derives from candidate triangle/instance pointers or loaded `Field::Base` values.
fn infer_body_loads(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    walk: &[bool],
    range: &Range,
    cand_hit: Option<u8>,
    cand_inst_regs: &[u8],
    scalar_candidates: &[u8],
) -> Vec<(usize, Field)> {
    let mut tri_tainted = cand_hit.map_or_else(HashSet::new, |h| walk_values(p, walk, Some(range), &[h]));
    let mut inst_tainted = walk_values(p, walk, Some(range), cand_inst_regs);
    for &sc in scalar_candidates {
        inst_tainted.extend(walk_values_reg(p, walk, Some(range), Reg::S(sc)));
    }
    propagate_in_range(p, range, &mut tri_tainted);
    propagate_in_range(p, range, &mut inst_tainted);

    // Iteratively discover `Field::Base` loads from `inst_tainted` (effective offset 56/60) and add
    // their loaded values to `tri_tainted` so downstream triangle +48/+52/+56 loads classify
    // as Geometry/Primitive instead of InstanceId/Contribution/Base.
    let mut base_offsets: HashSet<usize> = HashSet::new();
    loop {
        let mut added = false;
        for inst in range_insts(p, range) {
            if inst.name() == "global_load_dword"
                && !base_offsets.contains(&inst.machine.offset)
                && !reads_any(p, inst, &tri_tainted)
                && reads_any(p, inst, &inst_tainted)
                && matches!(effective_flat_offset(p, def_of, inst), Some(56 | 60))
            {
                base_offsets.insert(inst.machine.offset);
                for w in &inst.writes {
                    added |= tri_tainted.insert(w.1);
                }
            }
        }
        if !added {
            break;
        }
        propagate_in_range(p, range, &mut tri_tainted);
    }

    let mut loads = Vec::new();
    for inst in range_insts(p, range) {
        if inst.name() != "global_load_dword" {
            continue;
        }
        let any_tri = reads_any(p, inst, &tri_tainted);
        let any_inst = reads_any(p, inst, &inst_tainted);
        if !any_tri && !any_inst {
            continue;
        }
        let from_tri = if let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), .. } = inst.fields
            && let Some(lo_val) = inst.read(Reg::V(reg))
        {
            if tri_tainted.contains(&lo_val) {
                true
            } else if inst_tainted.contains(&lo_val) {
                false
            } else {
                any_tri
            }
        } else {
            any_tri
        };
        let field = if base_offsets.contains(&inst.machine.offset) {
            Some(Field::Base)
        } else {
            classify_field_load(p, def_of, inst, from_tri)
        };
        if let Some(field) = field {
            loads.push((inst.machine.offset, field));
        }
    }
    loads
}

/// Discovers [`ScalarKeep`] entries for live-out general SGPRs defined in `walk`
/// (either proven equal to `EXEC` at `E`, constant across all paths to `X`, or computed
/// by a pure scalar instruction slice that executes on every path from `E` to `X`).
fn infer_scalar_keeps(
    p: &Program,
    walk: &[bool],
    entry: usize,
    exit: usize,
    body: Option<&Range>,
    need_sgprs: &BTreeSet<u8>,
) -> Vec<ScalarKeep> {
    let must_exec = must_execute_in_walk(p, walk, entry, exit);
    let exec_eq: HashSet<u8> = exec_equal_regs_at_x(p, walk, entry, exit).into_iter().collect();
    let wdefs = walk_defs(p, walk, body, true);

    // Map each SGPR `s` to all `(b, i)` instructions inside `walk` (outside body) writing `Reg::S(s)`.
    let mut writes_of: HashMap<u8, Vec<(usize, usize)>> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
        for (i, inst) in block.insts.iter().enumerate() {
            if body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            for &(r, _) in &inst.writes {
                if let Reg::S(s) = r {
                    writes_of.entry(s).or_default().push((b, i));
                }
            }
        }
    }

    let mut keeps: Vec<ScalarKeep> = Vec::new();
    let mut provided: HashSet<u8> = HashSet::new();
    let mut seen_inst: HashSet<(usize, usize)> = HashSet::new();

    // 1. Satisfy any needed SGPR proven equal to `EXEC` at `E`.
    for &s in need_sgprs {
        if provided.contains(&s) {
            continue;
        }
        let base = if p.wave64 { s & !1 } else { s };
        if exec_eq.contains(&base) {
            keeps.push(ScalarKeep::Exec { reg: base });
            provided.insert(base);
            if p.wave64 {
                provided.insert(base + 1);
            }
        }
    }

    // 2. Recursively collect pure scalar instructions (or dominating constant moves) for the rest.
    let mut inst_list: Vec<(usize, usize)> = Vec::new();
    let mut visiting: HashSet<u8> = HashSet::new();

    fn resolve(
        s: u8,
        p: &Program,
        entry: usize,
        must_exec: &[bool],
        wdefs: &HashSet<Reg>,
        writes_of: &HashMap<u8, Vec<(usize, usize)>>,
        provided: &mut HashSet<u8>,
        visiting: &mut HashSet<u8>,
        seen_inst: &mut HashSet<(usize, usize)>,
        inst_list: &mut Vec<(usize, usize)>,
    ) -> bool {
        if provided.contains(&s) {
            return true;
        }
        if !visiting.insert(s) {
            return false;
        }
        let Some(ws) = writes_of.get(&s) else {
            visiting.remove(&s);
            return true;
        };

        // Subcase A: Every write to `s` in `walk` writes the exact same compile-time constant,
        // and at least one such write executes on every path from `entry` to `exit`.
        if let Some(&first_loc) = ws.iter().find(|&&(b, _)| must_exec[b])
            && let Some((creg, cval)) = scalar_const_move(&p.blocks[first_loc.0].insts[first_loc.1])
            && creg == s
            && ws.iter().all(|&(wb, wi)| {
                scalar_const_move(&p.blocks[wb].insts[wi]) == Some((creg, cval))
            })
        {
            if seen_inst.insert(first_loc) {
                inst_list.push(first_loc);
            }
            provided.insert(s);
            visiting.remove(&s);
            return true;
        }

        // Subcase B: Single dominating pure scalar instruction writing `s` (and none of its
        // other written SGPRs are overwritten elsewhere in `walk`).
        if ws.len() != 1 {
            visiting.remove(&s);
            return false;
        }
        let (b, i) = ws[0];
        let inst = &p.blocks[b].insts[i];
        if !must_exec[b] || !is_pure_scalar_keep(inst, b == entry) {
            visiting.remove(&s);
            return false;
        }
        let written_s: Vec<u8> = inst
            .writes
            .iter()
            .filter_map(|(r, _)| match *r {
                Reg::S(sr) => Some(sr),
                _ => None,
            })
            .collect();
        if written_s.is_empty()
            || written_s
                .iter()
                .any(|sr| writes_of.get(sr).is_some_and(|list| list.len() != 1))
        {
            visiting.remove(&s);
            return false;
        }

        // Resolve dependencies (non-SCC SGPR inputs first; SCC only from immediately preceding def in `b`).
        let mut scc_dep: Option<(usize, usize)> = None;
        for r in reads_of(p, inst) {
            match r {
                Reg::Scc => {
                    let prev_scc = p.blocks[b].insts[..i]
                        .iter()
                        .enumerate()
                        .rev()
                        .find(|(_, m)| m.write(Reg::Scc).is_some());
                    let Some((pi, pinst)) = prev_scc else {
                        visiting.remove(&s);
                        return false;
                    };
                    if !is_pure_scalar_keep(pinst, b == entry) {
                        visiting.remove(&s);
                        return false;
                    }
                    scc_dep = Some((b, pi));
                }
                Reg::S(dep) => {
                    if wdefs.contains(&Reg::S(dep)) {
                        if !resolve(
                            dep, p, entry, must_exec, wdefs, writes_of, provided, visiting,
                            seen_inst, inst_list,
                        ) {
                            visiting.remove(&s);
                            return false;
                        }
                    }
                }
                _ => {
                    visiting.remove(&s);
                    return false;
                }
            }
        }
        if let Some((sb, si)) = scc_dep {
            let sinst = &p.blocks[sb].insts[si];
            for r in reads_of(p, sinst) {
                if let Reg::S(dep) = r
                    && wdefs.contains(&Reg::S(dep))
                    && !resolve(
                        dep, p, entry, must_exec, wdefs, writes_of, provided, visiting,
                        seen_inst, inst_list,
                    )
                {
                    visiting.remove(&s);
                    return false;
                }
            }
            if seen_inst.insert((sb, si)) {
                inst_list.push((sb, si));
            }
            for &(wr, _) in &sinst.writes {
                if let Reg::S(wsr) = wr {
                    provided.insert(wsr);
                }
            }
        }
        if seen_inst.insert((b, i)) {
            inst_list.push((b, i));
        }
        for sr in written_s {
            provided.insert(sr);
        }
        visiting.remove(&s);
        true
    }

    for &s in need_sgprs {
        if !provided.contains(&s) {
            let _ = resolve(
                s,
                p,
                entry,
                &must_exec,
                &wdefs,
                &writes_of,
                &mut provided,
                &mut visiting,
                &mut seen_inst,
                &mut inst_list,
            );
        }
    }

    for (b, i) in inst_list {
        let inst = &p.blocks[b].insts[i];
        let regs: Vec<u8> = inst
            .writes
            .iter()
            .filter_map(|(r, _)| match *r {
                Reg::S(s) => Some(s),
                _ => None,
            })
            .collect();
        keeps.push(ScalarKeep::Inst {
            offset: inst.machine.offset,
            regs,
        });
    }
    keeps
}

#[allow(clippy::too_many_arguments)]
/// A float operation that carries a ray-triangle test's value (t, I, J) along: the console
/// compiler's multiply and multiply-add forms, legacy (`0 * x == 0`) and accumulating ones
/// included (it scales I and J by the reciprocal of the denominator with `v_mul_legacy_f32`),
/// and plain copies and selects.
fn float_carry(name: &str) -> bool {
    matches!(
        name,
        "v_mul_f32"
            | "v_mul_legacy_f32"
            | "v_fma_f32"
            | "v_fma_legacy_f32"
            | "v_fmac_f32"
            | "v_fmac_legacy_f32"
            | "v_mad_f32"
            | "v_mad_legacy_f32"
            | "v_mac_f32"
            | "v_mac_legacy_f32"
            | "v_madak_f32"
            | "v_madmk_f32"
            | "v_fmaak_f32"
            | "v_fmamk_f32"
            | "v_mov_b32"
            | "v_cndmask_b32"
    )
}

#[allow(clippy::too_many_arguments)]
fn infer_outputs(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    order: &[usize],
    walk: &[bool],
    all_walks: &[bool],
    entry_block: usize,
    exit_block: usize,
    body: Option<&Range>,
    vcc_kept: bool,
    tmax_reg: u8,
    lifted_body: Option<&LiftedBody>,
    preferred_hit: Option<u8>,
    live_at_x: &BTreeSet<u8>,
    non_status_only_at_x: &BTreeSet<u8>,
    non_pointer_at_x: &BTreeSet<u8>,
    tri_seeds: TriTestSeeds,
    guards: Option<&[Vec<Option<Bool>>]>,
    widens_exec_regs: Option<&HashSet<Reg>>,
) -> Vec<(u8, Meaning)> {
    let bary_i_vals = propagate_in_walk_filtered(p, walk, tri_seeds.bary_i, |inst| {
        float_carry(inst.name())
    });
    let bary_j_vals = propagate_in_walk_filtered(p, walk, tri_seeds.bary_j, |inst| {
        float_carry(inst.name())
    });
    let mut t_vals: HashSet<Value> = walk_values(p, walk, body, &[tmax_reg]);
    // Do NOT insert raw `tri_seeds.t_num` directly into `t_vals`: `image_bvh*`'s `dst[0]` is
    // polymorphic (child node pointer on box hits vs `t_num` on triangle hits). Only insert
    // float values actually computed from `tri_seeds.t_num` (e.g. `v_mul*_f32 t_num, rcp_den`).
    let mut t_changed = false;
    if let Some(t_num) = tri_seeds.t_num {
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
            for inst in &block.insts {
                if !matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32")
                    && (matches!(inst.name(), "v_rcp_f32" | "v_min_f32") || float_carry(inst.name()))
                    && inst.reads.iter().any(|(_, v)| *v == t_num)
                {
                    for w in &inst.writes {
                        if matches!(w.0, Reg::V(_)) {
                            t_changed |= t_vals.insert(w.1);
                        }
                    }
                }
            }
        }
    } else {
        t_changed = !t_vals.is_empty();
    }
    if !t_vals.is_empty() {
        t_changed = true;
    }
    while t_changed {
        t_changed = false;
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
            for ph in &block.phis {
                if !t_vals.contains(&ph.value) && ph.args.iter().any(|a| t_vals.contains(a)) {
                    t_vals.insert(ph.value);
                    t_changed = true;
                }
            }
            for inst in &block.insts {
                if !(matches!(inst.name(), "v_rcp_f32" | "v_min_f32") || float_carry(inst.name())) {
                    continue;
                }
                if inst.reads.iter().any(|(_, v)| t_vals.contains(v)) {
                    for w in &inst.writes {
                        if matches!(w.0, Reg::V(_)) {
                            t_changed |= t_vals.insert(w.1);
                        }
                    }
                }
            }
        }
    }
    // Build SSA phi map and exact SSA-zero provers for pre-walk VGPR/SGPR initialization checks.
    let mut phi_of: HashMap<Value, (usize, usize)> = HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        for (pi, ph) in block.phis.iter().enumerate() {
            phi_of.insert(ph.value, (b, pi));
        }
    }
    let mut rpo_idx = vec![usize::MAX; p.blocks.len()];
    for (pos, &b) in order.iter().enumerate() {
        rpo_idx[b] = pos;
    }
    fn is_plain_valu(val: &crate::gfx10::Valu) -> bool {
        val.abs == 0
            && val.neg == 0
            && val.opsel == 0
            && !val.clamp
            && val.omod == 0
            && val.sdwa.is_none()
            && val.dpp.is_none()
    }
    fn is_ssa_zero_sgpr(
        p: &Program,
        def_of: &HashMap<Value, (usize, usize)>,
        phi_of: &HashMap<Value, (usize, usize)>,
        rpo_idx: &[usize],
        walk: &[bool],
        v: Value,
        depth: usize,
        visiting: &mut HashSet<Value>,
    ) -> bool {
        if depth > 12 || !visiting.insert(v) {
            return false;
        }
        let ok = if let Some(&(b, pi)) = phi_of.get(&v) {
            if walk[b] || rpo_idx[b] == usize::MAX {
                false
            } else {
                let ph = &p.blocks[b].phis[pi];
                ph.args.iter().enumerate().all(|(n, &arg)| {
                    let q = p.blocks[b].preds[n];
                    rpo_idx[q] == usize::MAX
                        || (rpo_idx[q] < rpo_idx[b]
                            && is_ssa_zero_sgpr(p, def_of, phi_of, rpo_idx, walk, arg, depth + 1, visiting))
                })
            }
        } else if let Some(&(b, i)) = def_of.get(&v) {
            if walk[b] {
                false
            } else {
                let inst = &p.blocks[b].insts[i];
                match (inst.name(), &inst.fields) {
                    ("s_mov_b32", Fields::Sop { src, .. }) => match src.first() {
                        Some(op) if constant(op) == Some(0) => true,
                        Some(&Operand::Scalar { code, dwords: 1 }) => inst
                            .read(Reg::S(code))
                            .is_some_and(|sv| is_ssa_zero_sgpr(p, def_of, phi_of, rpo_idx, walk, sv, depth + 1, visiting)),
                        _ => false,
                    },
                    ("s_xor_b32", Fields::Sop { src, .. }) if src.len() == 2 => src[0] == src[1],
                    ("s_and_b32", Fields::Sop { src, .. }) if src.len() == 2 => {
                        constant(&src[0]) == Some(0) || constant(&src[1]) == Some(0)
                    }
                    _ => false,
                }
            }
        } else {
            false
        };
        visiting.remove(&v);
        ok
    }
    #[allow(clippy::too_many_arguments)]
    fn is_ssa_zero_vgpr(
        p: &Program,
        def_of: &HashMap<Value, (usize, usize)>,
        phi_of: &HashMap<Value, (usize, usize)>,
        rpo_idx: &[usize],
        walk: &[bool],
        guards: Option<&[Vec<Option<Bool>>]>,
        v: Value,
        depth: usize,
        visiting: &mut HashSet<Value>,
    ) -> bool {
        if depth > 12 || !visiting.insert(v) {
            return false;
        }
        let ok = if let Some(&(b, pi)) = phi_of.get(&v) {
            if walk[b] || rpo_idx[b] == usize::MAX {
                false
            } else {
                let ph = &p.blocks[b].phis[pi];
                ph.args.iter().enumerate().all(|(n, &arg)| {
                    let q = p.blocks[b].preds[n];
                    rpo_idx[q] == usize::MAX
                        || (rpo_idx[q] < rpo_idx[b]
                            && is_ssa_zero_vgpr(p, def_of, phi_of, rpo_idx, walk, guards, arg, depth + 1, visiting))
                })
            }
        } else if let Some(&(b, i)) = def_of.get(&v) {
            if walk[b] {
                false
            } else {
                let inst = &p.blocks[b].insts[i];
                let dst_reg = inst.writes.iter().find(|&&(_, w)| w == v).map(|&(r, _)| r);
                let is_guarded = guards.is_none_or(|g| g[b][i].is_some());
                let old_ok = if !is_guarded {
                    true
                } else {
                    match dst_reg.and_then(|r| inst.read(r)) {
                        Some(ov) if ov != v => {
                            is_ssa_zero_vgpr(p, def_of, phi_of, rpo_idx, walk, guards, ov, depth + 1, visiting)
                        }
                        _ => true,
                    }
                };
                if !old_ok {
                    false
                } else {
                    match (inst.name(), &inst.fields) {
                        ("v_mov_b32", Fields::Valu(val)) if is_plain_valu(val) => match val.src.first() {
                            Some(op) if constant(op) == Some(0) => true,
                            Some(&Operand::Vector { reg: sr, dwords: 1 }) => inst
                                .read(Reg::V(sr))
                                .is_some_and(|sv| is_ssa_zero_vgpr(p, def_of, phi_of, rpo_idx, walk, guards, sv, depth + 1, visiting)),
                            Some(&Operand::Scalar { code, dwords: 1 }) => inst
                                .read(Reg::S(code))
                                .is_some_and(|sv| is_ssa_zero_sgpr(p, def_of, phi_of, rpo_idx, walk, sv, depth + 1, visiting)),
                            _ => false,
                        },
                        ("v_xor_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                            val.src[0] == val.src[1]
                        }
                        ("v_and_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                            constant(&val.src[0]) == Some(0) || constant(&val.src[1]) == Some(0)
                        }
                        ("v_cndmask_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() >= 2 => {
                            let op_zero = |op: &Operand, vis: &mut HashSet<Value>| match *op {
                                _ if constant(op) == Some(0) => true,
                                Operand::Vector { reg: sr, dwords: 1 } => inst
                                    .read(Reg::V(sr))
                                    .is_some_and(|sv| is_ssa_zero_vgpr(p, def_of, phi_of, rpo_idx, walk, guards, sv, depth + 1, vis)),
                                Operand::Scalar { code, dwords: 1 } => inst
                                    .read(Reg::S(code))
                                    .is_some_and(|sv| is_ssa_zero_sgpr(p, def_of, phi_of, rpo_idx, walk, sv, depth + 1, vis)),
                                _ => false,
                            };
                            op_zero(&val.src[0], visiting) && op_zero(&val.src[1], visiting)
                        }
                        _ => false,
                    }
                }
            }
        } else {
            false
        };
        visiting.remove(&v);
        ok
    }
    let entry_has_exec_phi = p.blocks[entry_block].phis.iter().any(|ph| {
        ph.reg == Reg::S(EXEC) || (p.wave64 && ph.reg == Reg::S(EXEC + 1))
    });
    // Pure syntactic SSA equality to `entry_block`'s iteration `EXEC` inside `walk`:
    // allows an in-walk `is_flag_op` write running under full iteration `EXEC` (e.g.
    // `s_mov s3, exec_lo; ...; s_mov exec_lo, s3; v_cndmask v42, 0, -1, vcc`) to kill earlier
    // in-walk scratch writes to `v` when `b` cuts every loop cycle back to `entry_block` and no
    // non-flag write to `v` is reachable after `(b, i)` before `entry_block`.
    let mut scalar_def_site: HashMap<Value, (usize, usize, bool)> = HashMap::new();
    if p.wave64 {
        for (blk, block) in p.blocks.iter().enumerate() {
            for ph in &block.phis {
                if matches!(ph.reg, Reg::S(_)) {
                    scalar_def_site.insert(ph.value, (blk, usize::MAX, true));
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let is_wide = inst.name().starts_with("v_cmp") || inst.name().ends_with("_b64");
                for &(r, wv) in &inst.writes {
                    if matches!(r, Reg::S(_)) {
                        scalar_def_site.insert(wv, (blk, i, is_wide));
                    }
                }
            }
        }
    }
    let pair_intact_s = |lo: Value, hi: Option<Value>| -> bool {
        if !p.wave64 {
            return true;
        }
        let Some(hi) = hi else { return false };
        match (scalar_def_site.get(&lo), scalar_def_site.get(&hi)) {
            (Some(&(b1, i1, w1)), Some(&(b2, i2, w2))) => w1 && w2 && b1 == b2 && i1 == i2,
            (None, None) => true,
            _ => false,
        }
    };
    let mut hdr_exec_eq: HashSet<Value> = HashSet::new();
    if let Some(ph) = p.blocks[entry_block].phis.iter().find(|ph| ph.reg == Reg::S(EXEC)) {
        if !p.wave64 || p.blocks[entry_block].phis.iter().any(|p2| p2.reg == Reg::S(EXEC + 1)) {
            hdr_exec_eq.insert(ph.value);
        }
    } else {
        for inst in &p.blocks[entry_block].insts {
            if let Some(ev) = inst.read(Reg::S(EXEC)) {
                let hi = if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                if pair_intact_s(ev, hi) {
                    hdr_exec_eq.insert(ev);
                }
                break;
            }
            if inst.write(Reg::S(EXEC)).is_some()
                || (p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some())
            {
                break;
            }
        }
    }
    if !hdr_exec_eq.is_empty() {
        let mov_name = if p.wave64 { "s_mov_b64" } else { "s_mov_b32" };
        let save_names: &[&str] = if p.wave64 {
            &["s_and_saveexec_b64", "s_or_saveexec_b64", "s_andn1_saveexec_b64", "s_andn2_saveexec_b64"]
        } else {
            &["s_and_saveexec_b32", "s_or_saveexec_b32", "s_andn1_saveexec_b32", "s_andn2_saveexec_b32"]
        };
        for _ in 0..4 {
            let mut added = false;
            for &blk in order.iter().filter(|&&b| walk[b]) {
                if blk != entry_block {
                    for ph in &p.blocks[blk].phis {
                        let Reg::S(c) = ph.reg else { continue };
                        if p.wave64 && c % 2 != 0 {
                            continue;
                        }
                        if hdr_exec_eq.contains(&ph.value) {
                            continue;
                        }
                        let hi_ph = if p.wave64 {
                            p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                        } else {
                            None
                        };
                        let all_eq = ph.args.iter().enumerate().all(|(n, &a)| {
                            let q = p.blocks[blk].preds[n];
                            rpo_idx[q] == usize::MAX
                                || (walk[q]
                                    && hdr_exec_eq.contains(&a)
                                    && (!p.wave64 || hi_ph.is_some_and(|hp| pair_intact_s(a, Some(hp.args[n])))))
                        });
                        if all_eq && !ph.args.is_empty() {
                            added |= hdr_exec_eq.insert(ph.value);
                        }
                    }
                }
                for inst in &p.blocks[blk].insts {
                    let name = inst.name();
                    if name == mov_name
                        && let Fields::Sop { src, .. } = &inst.fields
                        && let Some(&Operand::Scalar { code, .. }) = src.first()
                        && let Some(lo) = inst.read(Reg::S(code))
                        && hdr_exec_eq.contains(&lo)
                        && pair_intact_s(lo, if p.wave64 { inst.read(Reg::S(code + 1)) } else { None })
                    {
                        for &(r, wv) in &inst.writes {
                            if matches!(r, Reg::S(c) if !p.wave64 || c % 2 == 0) {
                                added |= hdr_exec_eq.insert(wv);
                            }
                        }
                    } else if save_names.contains(&name)
                        && let Fields::Sop { dst: Some(Operand::Scalar { code, .. }), .. } = &inst.fields
                        && *code != EXEC
                        && (!p.wave64 || (*code != EXEC + 1 && *code % 2 == 0))
                        && let Some(ev) = inst.read(Reg::S(EXEC))
                        && hdr_exec_eq.contains(&ev)
                        && pair_intact_s(ev, if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None })
                        && let Some(wv) = inst.write(Reg::S(*code))
                    {
                        added |= hdr_exec_eq.insert(wv);
                    }
                }
            }
            if !added {
                break;
            }
        }
    }
    // `walk_never_widens_above_hdr`: pure-syntactic proof that every `EXEC` inside `walk` on
    // iteration `k` is `<= exec_E(k)` (seeded ONLY with `hdr_exec_eq` — zero outside-walk copies),
    // so `exec_E(k+1) <= exec_E(k)` and every write to `v` in iteration `k` runs under `<= exec_E(k)`.
    let walk_never_widens_above_hdr = if !entry_has_exec_phi {
        true
    } else if hdr_exec_eq.is_empty() {
        false
    } else {
        let mask_width_ok = |name: &str| {
            if p.wave64 {
                name.ends_with("_b64")
            } else {
                name.ends_with("_b32")
            }
        };
        let walk_blocks: Vec<usize> = order.iter().copied().filter(|&b| walk[b]).collect();
        let mut sub_hdr: HashSet<Value> = hdr_exec_eq.clone();
        for &blk in &walk_blocks {
            if blk != entry_block {
                for ph in &p.blocks[blk].phis {
                    if matches!(ph.reg, Reg::S(_)) {
                        sub_hdr.insert(ph.value);
                    }
                }
            }
            for inst in &p.blocks[blk].insts {
                let name = inst.name();
                let preserving = name.starts_with("v_cmpx")
                    || name.starts_with("v_cmp")
                    || (mask_width_ok(name)
                        && matches!(
                            name,
                            "s_and_saveexec_b32"
                                | "s_and_saveexec_b64"
                                | "s_andn1_saveexec_b32"
                                | "s_andn1_saveexec_b64"
                                | "s_andn2_saveexec_b32"
                                | "s_andn2_saveexec_b64"
                                | "s_andn1_wrexec_b32"
                                | "s_andn1_wrexec_b64"
                                | "s_andn2_wrexec_b32"
                                | "s_andn2_wrexec_b64"
                                | "s_or_saveexec_b32"
                                | "s_or_saveexec_b64"
                                | "s_and_b32"
                                | "s_and_b64"
                                | "s_andn2_b32"
                                | "s_andn2_b64"
                                | "s_or_b32"
                                | "s_or_b64"
                                | "s_xor_b32"
                                | "s_xor_b64"
                                | "s_cselect_b32"
                                | "s_cselect_b64"
                                | "s_mov_b32"
                                | "s_mov_b64"
                        ));
                if preserving {
                    for &(r, wv) in &inst.writes {
                        if matches!(r, Reg::S(_)) {
                            sub_hdr.insert(wv);
                        }
                    }
                }
            }
        }
        let op_in = |inst: &Inst, op: &Operand, sub: &HashSet<Value>| -> bool {
            match *op {
                Operand::Const(128) | Operand::Literal(0) => true,
                Operand::Scalar { code, .. } => {
                    let Some(lo) = inst.read(Reg::S(code)) else { return false };
                    let hi = if p.wave64 { inst.read(Reg::S(code + 1)) } else { None };
                    sub.contains(&lo) && pair_intact_s(lo, hi)
                }
                _ => false,
            }
        };
        let mut gfp_changed = true;
        while gfp_changed {
            gfp_changed = false;
            for &blk in &walk_blocks {
                if blk != entry_block {
                    for ph in &p.blocks[blk].phis {
                        if !sub_hdr.contains(&ph.value) || hdr_exec_eq.contains(&ph.value) {
                            continue;
                        }
                        let hi_ph = if p.wave64
                            && let Reg::S(c) = ph.reg
                        {
                            p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(c + 1))
                        } else {
                            None
                        };
                        let ok = !ph.args.is_empty()
                            && ph.args.iter().enumerate().all(|(n, &a)| {
                                let q = p.blocks[blk].preds[n];
                                if rpo_idx[q] == usize::MAX {
                                    return true;
                                }
                                if !walk[q] || !sub_hdr.contains(&a) {
                                    return false;
                                }
                                !p.wave64 || hi_ph.is_some_and(|hp| pair_intact_s(a, Some(hp.args[n])))
                            });
                        if !ok {
                            gfp_changed |= sub_hdr.remove(&ph.value);
                        }
                    }
                }
                for inst in &p.blocks[blk].insts {
                    let name = inst.name();
                    let exec_in = inst.read(Reg::S(EXEC)).is_some_and(|ev| {
                        let hi = if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None };
                        sub_hdr.contains(&ev) && pair_intact_s(ev, hi)
                    });
                    for &(r, wv) in &inst.writes {
                        if !matches!(r, Reg::S(_)) || !sub_hdr.contains(&wv) || hdr_exec_eq.contains(&wv) {
                            continue;
                        }
                        let ok = if name.starts_with("v_cmpx") {
                            r == Reg::S(EXEC) && exec_in
                        } else if name.starts_with("v_cmp") {
                            exec_in
                                && matches!(
                                    &inst.fields,
                                    Fields::Valu(v) if matches!(v.dst, Some(Operand::Scalar { code, .. }) if Reg::S(code) == r)
                                )
                        } else if let Fields::Sop { src, .. } = &inst.fields
                            && mask_width_ok(name)
                        {
                            let is_exec = r == Reg::S(EXEC);
                            let is_exec_hi = r == Reg::S(EXEC + 1);
                            match name {
                                "s_and_saveexec_b32" | "s_and_saveexec_b64" => {
                                    if is_exec {
                                        exec_in || src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                    } else {
                                        !is_exec_hi && exec_in
                                    }
                                }
                                "s_andn1_saveexec_b32" | "s_andn1_saveexec_b64" | "s_andn1_wrexec_b32" | "s_andn1_wrexec_b64" => {
                                    !is_exec_hi && exec_in
                                }
                                "s_andn2_saveexec_b32" | "s_andn2_saveexec_b64" => {
                                    if is_exec {
                                        src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                    } else {
                                        !is_exec_hi && exec_in
                                    }
                                }
                                "s_andn2_wrexec_b32" | "s_andn2_wrexec_b64" => {
                                    !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                }
                                "s_or_saveexec_b32" | "s_or_saveexec_b64" => {
                                    if is_exec {
                                        exec_in && src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                    } else {
                                        !is_exec_hi && exec_in
                                    }
                                }
                                "s_and_b32" | "s_and_b64" => {
                                    !is_exec_hi && src.iter().any(|op| op_in(inst, op, &sub_hdr))
                                }
                                "s_andn2_b32" | "s_andn2_b64" => {
                                    !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                }
                                "s_or_b32" | "s_or_b64" | "s_xor_b32" | "s_xor_b64" | "s_cselect_b32" | "s_cselect_b64" => {
                                    !is_exec_hi
                                        && src.len() >= 2
                                        && op_in(inst, &src[0], &sub_hdr)
                                        && op_in(inst, &src[1], &sub_hdr)
                                }
                                "s_mov_b32" | "s_mov_b64" => {
                                    !is_exec_hi && src.first().is_some_and(|op| op_in(inst, op, &sub_hdr))
                                }
                                _ => false,
                            }
                        } else {
                            false
                        };
                        if !ok {
                            gfp_changed |= sub_hdr.remove(&wv);
                        }
                    }
                }
            }
        }
        let writes_ok = walk_blocks.iter().all(|&blk| {
            p.blocks[blk].insts.iter().all(|inst| {
                let writes_lo = inst.write(Reg::S(EXEC)).is_some();
                let writes_hi = p.wave64 && inst.write(Reg::S(EXEC + 1)).is_some();
                if !writes_lo && !writes_hi {
                    return true;
                }
                if p.wave64 && (!writes_lo || !writes_hi) {
                    return false;
                }
                inst.write(Reg::S(EXEC)).is_some_and(|wv| sub_hdr.contains(&wv))
            })
        });
        let phis_ok = walk_blocks.iter().all(|&blk| {
            let has_exec_lo = p.blocks[blk].phis.iter().any(|ph| ph.reg == Reg::S(EXEC));
            p.blocks[blk].phis.iter().all(|ph| {
                if ph.reg == Reg::S(EXEC) {
                    if blk == entry_block {
                        let hi_ph = if p.wave64 {
                            p.blocks[blk].phis.iter().find(|p2| p2.reg == Reg::S(EXEC + 1))
                        } else {
                            None
                        };
                        ph.args.iter().enumerate().all(|(n, &a)| {
                            let q = p.blocks[blk].preds[n];
                            !walk[q]
                                || rpo_idx[q] == usize::MAX
                                || (sub_hdr.contains(&a)
                                    && (!p.wave64 || hi_ph.is_some_and(|hp| pair_intact_s(a, Some(hp.args[n])))))
                        })
                    } else {
                        sub_hdr.contains(&ph.value)
                    }
                } else if p.wave64 && ph.reg == Reg::S(EXEC + 1) {
                    has_exec_lo
                } else {
                    true
                }
            })
        });
        writes_ok && phis_ok
    };
    let cuts_all_entry_cycles = |cut_b: usize| -> bool {
        if cut_b == entry_block {
            return true;
        }
        let mut seen = vec![false; p.blocks.len()];
        let mut stack: Vec<usize> = p.blocks[entry_block]
            .exit
            .successors()
            .into_iter()
            .filter(|&s| walk[s] && s != cut_b)
            .collect();
        while let Some(u) = stack.pop() {
            if u == entry_block {
                return false;
            }
            if std::mem::replace(&mut seen[u], true) {
                continue;
            }
            for s in p.blocks[u].exit.successors() {
                if walk[s] && s != cut_b {
                    stack.push(s);
                }
            }
        }
        true
    };
    // Pure scalar loop iteration counters inside the walk (e.g. `s_add_i32 s75, s75, 1`
    // copied into a VGPR via `v_mov_b32 v22, s75` for post-walk abort-cap comparison):
    // host queries have no node-visit cap, so 0 (< cap) is exact — provided every pre-walk
    // value of `s` entering the walk is provably initialized to 0.
    let mut scalar_counter_sgprs: HashSet<u8> = HashSet::new();
    {
        let mut s_writes: HashMap<u8, Vec<&Inst>> = HashMap::new();
        for (_b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
            for inst in &block.insts {
                for &(r, _) in &inst.writes {
                    if let Reg::S(s) = r
                        && s != EXEC
                        && (!p.wave64 || s != EXEC + 1)
                        && (s < crate::ir::VCC || s >= crate::ir::PARKED)
                    {
                        s_writes.entry(s).or_default().push(inst);
                    }
                }
            }
        }
        for (s, insts) in s_writes {
            let this_s = Operand::Scalar { code: s, dwords: 1 };
            let all_counter = insts.iter().all(|inst| match (inst.name(), &inst.fields) {
                ("s_mov_b32", Fields::Sop { src, .. }) => src
                    .first()
                    .and_then(constant)
                    .is_some_and(|c| c == 0 || c == 1 || c == u32::MAX),
                ("s_add_i32" | "s_add_u32", Fields::Sop { src, .. }) if src.len() == 2 => {
                    (src[0] == this_s && matches!(constant(&src[1]), Some(1 | u32::MAX)))
                        || (src[1] == this_s && matches!(constant(&src[0]), Some(1 | u32::MAX)))
                }
                ("s_sub_i32" | "s_sub_u32", Fields::Sop { src, .. }) if src.len() == 2 => {
                    src[0] == this_s && constant(&src[1]) == Some(1)
                }
                _ => false,
            });
            if !all_counter {
                continue;
            }
            let pre_zero_s = if let Some(ph) = p.blocks[entry_block].phis.iter().find(|ph| ph.reg == Reg::S(s)) {
                ph.args.iter().enumerate().all(|(n, &arg)| {
                    let q = p.blocks[entry_block].preds[n];
                    walk[q]
                        || rpo_idx[q] == usize::MAX
                        || is_ssa_zero_sgpr(p, def_of, &phi_of, &rpo_idx, walk, arg, 0, &mut HashSet::new())
                })
            } else {
                // No entry phi: check every in-walk phi and instruction reading an outside-walk value of `s`.
                p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]).all(|(_b, block)| {
                    let phis_ok = block.phis.iter().all(|ph| {
                        if ph.reg != Reg::S(s) {
                            return true;
                        }
                        ph.args.iter().enumerate().all(|(n, &arg)| {
                            let q = block.preds[n];
                            rpo_idx[q] == usize::MAX
                                || (def_of.get(&arg).is_some_and(|&(db, _)| walk[db])
                                    || phi_of.get(&arg).is_some_and(|&(pb, _)| walk[pb]))
                                || is_ssa_zero_sgpr(p, def_of, &phi_of, &rpo_idx, walk, arg, 0, &mut HashSet::new())
                        })
                    });
                    let insts_ok = block.insts.iter().all(|inst| match inst.read(Reg::S(s)) {
                        Some(sv)
                            if def_of.get(&sv).is_none_or(|&(db, _)| !walk[db])
                                && phi_of.get(&sv).is_none_or(|&(pb, _)| !walk[pb]) =>
                        {
                            is_ssa_zero_sgpr(p, def_of, &phi_of, &rpo_idx, walk, sv, 0, &mut HashSet::new())
                        }
                        _ => true,
                    });
                    phis_ok && insts_ok
                })
            };
            if pre_zero_s {
                scalar_counter_sgprs.insert(s);
            }
        }
    }
    // Collect mask values written by an abort-cap compare (`v_cmp_*_u32` against 256..=65536)
    // so `is_zero_flag_vgpr` only treats genuine abort-cap flags/counters as `Meaning::Zero`
    // (never arbitrary boolean hit/state flags).
    let mut abort_cap_masks: HashSet<Value> = HashSet::new();
    for &b in order.iter().filter(|&&b| walk[b]) {
        for (i, inst) in p.blocks[b].insts.iter().enumerate() {
            if body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if matches!(
                inst.name(),
                "v_cmp_gt_u32" | "v_cmp_ge_u32" | "v_cmp_lt_u32" | "v_cmp_le_u32"
            ) && let Fields::Valu(val) = &inst.fields
                && val.src.iter().any(|op| constant(op).is_some_and(|c| (256..=65536).contains(&c)))
            {
                for &(_, w) in &inst.writes {
                    abort_cap_masks.insert(w);
                }
            }
        }
    }
    let is_zero_flag_vgpr = |v: u8| -> bool {
        let is_flag_op = |inst: &Inst| -> bool {
            let this = Operand::Vector { reg: v, dwords: 1 };
            match (inst.name(), &inst.fields) {
                ("v_mov_b32", Fields::Valu(val)) if is_plain_valu(val) => match val.src.first() {
                    Some(op) if constant(op) == Some(0) => true,
                    Some(&Operand::Scalar { code, dwords: 1 }) => scalar_counter_sgprs.contains(&code),
                    _ => false,
                },
                ("v_cndmask_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() >= 3 => {
                    let flag_op = |op: &Operand| {
                        *op == this
                            || constant(op).is_some_and(|c| c == 0 || c == 1 || c == u32::MAX)
                    };
                    let mask_is_abort_cap = regs_of(&val.src[2])
                        .into_iter()
                        .any(|r| inst.read(r).is_some_and(|mv| abort_cap_masks.contains(&mv)));
                    mask_is_abort_cap && flag_op(&val.src[0]) && flag_op(&val.src[1])
                }
                // Pure +1 / -1 walk iteration counter (`v = v + 1`, `v = v - 1`, console abort-cap counter).
                ("v_add_nc_u32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                    (val.src[0] == this && matches!(constant(&val.src[1]), Some(1 | u32::MAX)))
                        || (val.src[1] == this && matches!(constant(&val.src[0]), Some(1 | u32::MAX)))
                }
                ("v_sub_nc_u32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                    val.src[0] == this && constant(&val.src[1]) == Some(1)
                }
                ("v_subrev_nc_u32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                    val.src[1] == this && constant(&val.src[0]) == Some(1)
                }
                // Self-zeroing bitwise ops (`v ^ v`, `v & 0`).
                ("v_xor_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                    val.src[0] == val.src[1]
                }
                ("v_and_b32", Fields::Valu(val)) if is_plain_valu(val) && val.src.len() == 2 => {
                    constant(&val.src[0]) == Some(0) || constant(&val.src[1]) == Some(0)
                }
                _ => false,
            }
        };
        let n = p.blocks.len();
        let mut out_defs: Vec<BTreeSet<Option<(usize, usize)>>> = vec![BTreeSet::new(); n];
        let mut changed = true;
        while changed {
            changed = false;
            for &b in order.iter().filter(|&&b| walk[b]) {
                let mut cur: BTreeSet<Option<(usize, usize)>> = BTreeSet::new();
                if b == entry_block {
                    cur.insert(None);
                }
                for &q in p.blocks[b].preds.iter().filter(|&&q| walk[q]) {
                    cur.extend(&out_defs[q]);
                }
                if cur.is_empty() {
                    continue;
                }
                let block = &p.blocks[b];
                for (i, inst) in block.insts.iter().enumerate() {
                    if body.is_some_and(|r| r.contains(b, i)) {
                        continue;
                    }
                    if inst.write(Reg::V(v)).is_none() {
                        continue;
                    }
                    // Only kill earlier reaching defs at an unconditional overwrite:
                    // - Full kill (including pre-walk `None`): in `entry_block` with no EXEC phi
                    //   and no prior EXEC write in `entry_block`.
                    // - In-walk kill (retaining `None` so `pre_zero` still verifies pre-walk 0):
                    //   an `is_flag_op` write running under full iteration `EXEC == hdr_exec_eq`
                    //   when `v` is never EXEC-widened in the walk, `b` cuts every cycle back to
                    //   `entry_block`, and no non-flag write to `v` is reachable after `(b, i)`
                    //   before `entry_block`.
                    let no_self_read = !reads_of(p, inst).contains(&Reg::V(v))
                        && !old_reads(inst).contains(&Reg::V(v));
                    let uncond_entry_kill = b == entry_block
                        && !entry_has_exec_phi
                        && no_self_read
                        && widens_exec_regs.is_some_and(|wset| !wset.contains(&Reg::V(v)))
                        && block.insts[..i].iter().all(|pr| {
                            pr.write(Reg::S(EXEC)).is_none()
                                && (!p.wave64 || pr.write(Reg::S(EXEC + 1)).is_none())
                        });
                    if uncond_entry_kill {
                        cur.clear();
                    } else if walk_never_widens_above_hdr
                        && no_self_read
                        && is_flag_op(inst)
                        && widens_exec_regs.is_some_and(|wset| !wset.contains(&Reg::V(v)))
                        && inst.read(Reg::S(EXEC)).is_some_and(|ev| {
                            hdr_exec_eq.contains(&ev)
                                && pair_intact_s(ev, if p.wave64 { inst.read(Reg::S(EXEC + 1)) } else { None })
                        })
                        && cuts_all_entry_cycles(b)
                    {
                        let mut post_ok = block.insts[i + 1..].iter().enumerate().all(|(off, ni)| {
                            let idx = i + 1 + off;
                            if ni.write(Reg::V(v)).is_none() {
                                return true;
                            }
                            body.is_none_or(|r| !r.contains(b, idx)) && is_flag_op(ni)
                        });
                        if post_ok {
                            let mut seen = vec![false; p.blocks.len()];
                            let mut stack: Vec<usize> = block
                                .exit
                                .successors()
                                .into_iter()
                                .filter(|&s| walk[s] && s != entry_block)
                                .collect();
                            while let Some(u) = stack.pop() {
                                if std::mem::replace(&mut seen[u], true) {
                                    continue;
                                }
                                for (ui, ui_inst) in p.blocks[u].insts.iter().enumerate() {
                                    if ui_inst.write(Reg::V(v)).is_some()
                                        && (body.is_some_and(|r| r.contains(u, ui)) || !is_flag_op(ui_inst))
                                    {
                                        post_ok = false;
                                        break;
                                    }
                                }
                                if !post_ok {
                                    break;
                                }
                                for s in p.blocks[u].exit.successors() {
                                    if walk[s] && s != entry_block {
                                        stack.push(s);
                                    }
                                }
                            }
                        }
                        if post_ok {
                            cur.clear();
                        }
                    }
                    cur.insert(Some((b, i)));
                }
                if cur != out_defs[b] {
                    out_defs[b] = cur;
                    changed = true;
                }
            }
        }
        let mut reaching_at_x: BTreeSet<Option<(usize, usize)>> = BTreeSet::new();
        for &q in p.blocks[exit_block].preds.iter().filter(|&&q| walk[q]) {
            reaching_at_x.extend(&out_defs[q]);
        }
        let mut saw_write = false;
        let mut saw_entry = false;
        for def in reaching_at_x {
            let Some((b, i)) = def else {
                saw_entry = true;
                continue;
            };
            saw_write = true;
            if !is_flag_op(&p.blocks[b].insts[i]) {
                return false;
            }
        }
        if saw_entry {
            // If the pre-walk value of `v` can reach X, every outside-walk SSA value of `v`
            // entering the walk (tracing across blocks and `v_mov_b32` copies from zero VGPRs/SGPRs)
            // must provably be 0 so a non-zero pre-walk value is never silently zeroed.
            let pre_zero = if let Some(ph) = p.blocks[entry_block].phis.iter().find(|ph| ph.reg == Reg::V(v)) {
                let mut saw_out = false;
                let all_ok = ph.args.iter().enumerate().all(|(n, &arg)| {
                    let q = p.blocks[entry_block].preds[n];
                    if walk[q] || rpo_idx[q] == usize::MAX {
                        return true;
                    }
                    saw_out = true;
                    is_ssa_zero_vgpr(p, def_of, &phi_of, &rpo_idx, walk, guards, arg, 0, &mut HashSet::new())
                });
                saw_out && all_ok
            } else {
                // Collect outside-walk SSA values of `Reg::V(v)` read inside the walk or entering
                // `exit_block`'s phi from walk preds.
                let mut outside_vals: Vec<Value> = Vec::new();
                let is_out_val = |val: Value| {
                    def_of.get(&val).is_none_or(|&(db, _)| !walk[db])
                        && phi_of.get(&val).is_none_or(|&(pb, _)| !walk[pb])
                };
                for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
                    for ph in &block.phis {
                        if ph.reg == Reg::V(v) {
                            for &arg in &ph.args {
                                if is_out_val(arg) {
                                    outside_vals.push(arg);
                                }
                            }
                        }
                    }
                    for (i, inst) in block.insts.iter().enumerate() {
                        if body.is_some_and(|r| r.contains(b, i)) {
                            continue;
                        }
                        if let Some(rv) = inst.read(Reg::V(v))
                            && is_out_val(rv)
                        {
                            outside_vals.push(rv);
                        }
                    }
                }
                if let Some(ph) = p.blocks[exit_block].phis.iter().find(|ph| ph.reg == Reg::V(v)) {
                    for (n, &arg) in ph.args.iter().enumerate() {
                        if walk[p.blocks[exit_block].preds[n]] && is_out_val(arg) {
                            outside_vals.push(arg);
                        }
                    }
                }
                !outside_vals.is_empty()
                    && outside_vals
                        .into_iter()
                        .all(|ov| is_ssa_zero_vgpr(p, def_of, &phi_of, &rpo_idx, walk, guards, ov, 0, &mut HashSet::new()))
            };
            if !pre_zero {
                return false;
            }
        }
        saw_write
    };
    let defined = walk_defs(p, walk, body, vcc_kept);
    let live_out: BTreeSet<u8> = live_at_x
        .iter()
        .copied()
        .filter(|&v| defined.contains(&Reg::V(v)))
        .collect();

    // Per live-out VGPR, inspect downstream uses outside all walks via SSA value tracking.
    let mut feeds_load: HashSet<u8> = HashSet::new();
    let mut feeds_instance_only_offset: HashSet<u8> = HashSet::new();
    let mut status_tested: HashSet<u8> = HashSet::new();
    let mut float_used: HashSet<u8> = HashSet::new();
    let mut hitkind_used: HashSet<u8> = HashSet::new();

    for &v in &live_out {
        let vals = walk_values(p, walk, body, &[v]);
        let mut derived = vals.clone();
        while order
            .iter()
            .filter(|&&b| !all_walks[b])
            .fold(false, |c, &b| follow(&p.blocks[b], &mut derived) | c)
        {}
        // Track exact copies/merges of `v` outside walks (phis + plain `v_mov_b32` + `v_cndmask_b32`
        // data operands) so `HitKind` tests (`0xFE`/`0xFF`) behind a phi or copy are recognized.
        let mut copy_vals = vals.clone();
        let mut copy_changed = true;
        while copy_changed {
            copy_changed = false;
            for &b in order.iter().filter(|&&b| !all_walks[b]) {
                let block = &p.blocks[b];
                for ph in &block.phis {
                    if !copy_vals.contains(&ph.value)
                        && ph.args.iter().any(|a| copy_vals.contains(a))
                    {
                        copy_vals.insert(ph.value);
                        copy_changed = true;
                    }
                }
                for inst in &block.insts {
                    if !(is_plain_v_mov(inst) || inst.name() == "v_cndmask_b32") {
                        continue;
                    }
                    let Some(data) = data_sources(inst) else { continue };
                    if inst.reads.iter().any(|(r, val)| data.contains(r) && copy_vals.contains(val)) {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                copy_changed |= copy_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }
        for &b in order.iter().filter(|&&b| !all_walks[b]) {
            for inst in &p.blocks[b].insts {
                // Direct reads of this walk's values (or plain mov copies).
                let reads_walk_val = inst
                    .reads
                    .iter()
                    .any(|&(r, val)| vals.contains(&val) && reads_of(p, inst).contains(&r));
                let reads_copy_val = reads_walk_val
                    || inst
                        .reads
                        .iter()
                        .any(|&(r, val)| copy_vals.contains(&val) && reads_of(p, inst).contains(&r));
                if reads_walk_val {
                    if status_test(inst, Reg::V(v)) {
                        status_tested.insert(v);
                    }
                } else if is_plain_v_mov(inst)
                    || inst.reads.iter().any(|&(r, val)| derived.contains(&val) && status_test(inst, r))
                {
                    if inst.reads.iter().any(|&(r, val)| derived.contains(&val) && status_test(inst, r)) {
                        status_tested.insert(v);
                    }
                }
                if reads_copy_val && inst.name().contains("_f32") {
                    float_used.insert(v);
                }
                if reads_copy_val
                    && let Fields::Valu(valu) = &inst.fields
                    && valu.src.iter().any(|op| matches!(constant(op), Some(0xFE | 0xFF)))
                {
                    hitkind_used.insert(v);
                }
                if inst.name() == "global_load_dword" && reads_any(p, inst, &derived) {
                    feeds_load.insert(v);
                    if matches!(effective_flat_offset(p, def_of, inst), Some(56 | 60 | 112)) {
                        feeds_instance_only_offset.insert(v);
                    }
                }
            }
        }
    }

    // Check which live-out VGPRs carry HitKind constants (0xFE/0xFF) inside the walk,
    // propagating through phis and mov/cndmask/xor/or (e.g. candidate temp -> commit select).
    let mut walk_hitkind_vals: HashSet<Value> = HashSet::new();
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
        for (i, inst) in block.insts.iter().enumerate() {
            if body.is_some_and(|r| r.contains(b, i)) {
                continue;
            }
            if let Fields::Valu(valu) = &inst.fields
                && valu.src.iter().any(|op| matches!(constant(op), Some(0xFE | 0xFF)))
            {
                for &(r, w) in &inst.writes {
                    if matches!(r, Reg::V(_)) {
                        walk_hitkind_vals.insert(w);
                    }
                }
            }
        }
    }
    if !walk_hitkind_vals.is_empty() {
        let mut ch = true;
        while ch {
            ch = false;
            for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| walk[*b]) {
                for ph in &block.phis {
                    if !walk_hitkind_vals.contains(&ph.value)
                        && ph.args.iter().any(|a| walk_hitkind_vals.contains(a))
                    {
                        walk_hitkind_vals.insert(ph.value);
                        ch = true;
                    }
                }
                for (i, inst) in block.insts.iter().enumerate() {
                    if body.is_some_and(|r| r.contains(b, i)) {
                        continue;
                    }
                    if !matches!(inst.name(), "v_mov_b32" | "v_cndmask_b32" | "v_xor_b32" | "v_or_b32") {
                        continue;
                    }
                    let Some(data) = data_sources(inst) else { continue };
                    if inst.reads.iter().any(|(r, val)| data.contains(r) && walk_hitkind_vals.contains(val)) {
                        for &(r, w) in &inst.writes {
                            if matches!(r, Reg::V(_)) {
                                ch |= walk_hitkind_vals.insert(w);
                            }
                        }
                    }
                }
            }
        }
        for &v in &live_out {
            let vals = walk_values(p, walk, body, &[v]);
            if vals.iter().any(|val| walk_hitkind_vals.contains(val)) {
                hitkind_used.insert(v);
            }
        }
    }

    let mut is_bary_i_set: HashSet<u8> = HashSet::new();
    let mut is_bary_j_set: HashSet<u8> = HashSet::new();
    let mut is_t_val_set: HashSet<u8> = HashSet::new();
    let mut is_zero_flag_set: HashSet<u8> = HashSet::new();
    for &v in &live_out {
        let vals = walk_values(p, walk, body, &[v]);
        if vals.iter().any(|val| bary_i_vals.contains(val)) {
            is_bary_i_set.insert(v);
        }
        if vals.iter().any(|val| bary_j_vals.contains(val)) {
            is_bary_j_set.insert(v);
        }
        if vals.iter().any(|val| t_vals.contains(val)) {
            is_t_val_set.insert(v);
        }
        if is_zero_flag_vgpr(v) {
            is_zero_flag_set.insert(v);
        }
    }

    let pointer_clean = |v: u8| !non_pointer_at_x.contains(&v);
    let status_only_clean = |v: u8| status_tested.contains(&v) && !non_status_only_at_x.contains(&v);
    let definitely_not_hit = |v: u8| {
        v == tmax_reg
            || float_used.contains(&v)
            || is_zero_flag_set.contains(&v)
            || (!feeds_load.contains(&v) && !status_tested.contains(&v) && hitkind_used.contains(&v))
    };

    // Pick the single Hit output (never tmax_reg or a non-pointer float/bary/t/zero/hitkind output),
    // strongly preferring pointer-clean registers so a lower-numbered counter/scratch/distance
    // register is never mistaken for the Hit pointer.
    let hit_reg = preferred_hit
        .filter(|&h| live_out.contains(&h) && !definitely_not_hit(h) && pointer_clean(h))
        .or_else(|| {
            live_out
                .iter()
                .copied()
                .find(|&v| !definitely_not_hit(v) && status_only_clean(v) && !feeds_instance_only_offset.contains(&v))
        })
        .or_else(|| {
            live_out
                .iter()
                .copied()
                .find(|&v| !definitely_not_hit(v) && pointer_clean(v) && status_tested.contains(&v) && !feeds_instance_only_offset.contains(&v))
        })
        .or_else(|| {
            live_out
                .iter()
                .copied()
                .find(|&v| !definitely_not_hit(v) && pointer_clean(v) && feeds_load.contains(&v) && !feeds_instance_only_offset.contains(&v))
        })
        .or_else(|| {
            live_out
                .iter()
                .copied()
                .find(|&v| !definitely_not_hit(v) && pointer_clean(v) && status_tested.contains(&v))
        })
        .or_else(|| {
            live_out
                .iter()
                .copied()
                .find(|&v| !definitely_not_hit(v) && pointer_clean(v))
        })
        .or_else(|| {
            // Distance-/flag-only walks (every live-out VGPR is non-pointer: t/bary/hitkind/zero):
            // pick a dead walk-defined VGPR disjoint from candidate/decision registers to satisfy
            // the 1-Hit invariant.
            if !live_out.iter().all(|&v| definitely_not_hit(v)) {
                return None;
            }
            let forbidden = |v: u8| {
                live_out.contains(&v)
                    || v == tmax_reg
                    || lifted_body.is_some_and(|b| {
                        b.decision == v || b.candidates.iter().any(|c| c.0 == v)
                    })
            };
            defined
                .iter()
                .filter_map(|r| match *r {
                    Reg::V(v) if !forbidden(v) => Some(v),
                    _ => None,
                })
                .min()
        })
        .or_else(|| live_out.iter().copied().find(|&v| !definitely_not_hit(v)));

    let mut outputs: Vec<(u8, Meaning)> = Vec::new();
    if let Some(h) = hit_reg {
        outputs.push((h, Meaning::Hit));
    }
    for v in live_out {
        if Some(v) == hit_reg {
            continue;
        }
        let is_bary_i = is_bary_i_set.contains(&v);
        let is_bary_j = is_bary_j_set.contains(&v);
        let is_t_val = is_t_val_set.contains(&v);
        if v == tmax_reg {
            outputs.push((v, Meaning::CommittedTOrEntry));
        } else if is_zero_flag_set.contains(&v) {
            outputs.push((v, Meaning::Zero));
        } else if pointer_clean(v) && feeds_load.contains(&v) {
            outputs.push((v, Meaning::Instance));
        } else if status_only_clean(v) && !float_used.contains(&v) {
            outputs.push((v, Meaning::Instance));
        } else if hitkind_used.contains(&v) && !float_used.contains(&v) {
            outputs.push((v, Meaning::HitKind));
        } else if is_bary_i && !is_bary_j {
            outputs.push((v, Meaning::BaryI));
        } else if is_bary_j && !is_bary_i {
            outputs.push((v, Meaning::BaryJ));
        } else if is_t_val && !is_bary_i && !is_bary_j {
            outputs.push((v, Meaning::CommittedTOrEntry));
        }
        // Any other live-out VGPR with unknown non-zero semantics is intentionally omitted
        // so `lane_checks` cleanly falls back instead of silently zeroing live title data.
    }
    outputs
}

#[allow(clippy::too_many_arguments)]
fn infer_committed_loads(
    p: &Program,
    def_of: &HashMap<Value, (usize, usize)>,
    order: &[usize],
    walk: &[bool],
    all_walks: &[bool],
    body: Option<&Range>,
    outputs: &[(u8, Meaning)],
    allow_positions: bool,
) -> (Vec<(usize, Field)>, bool, bool, HashSet<Value>) {
    let hit_regs: Vec<u8> = outputs
        .iter()
        .filter(|o| o.1 == Meaning::Hit)
        .map(|o| o.0)
        .collect();
    let inst_regs: Vec<u8> = outputs
        .iter()
        .filter(|o| o.1 == Meaning::Instance)
        .map(|o| o.0)
        .collect();
    if hit_regs.is_empty() && inst_regs.is_empty() {
        return (Vec::new(), false, false, HashSet::new());
    }

    let propagate_outside = |tainted: &mut HashSet<Value>| {
        while order
            .iter()
            .filter(|&&b| !all_walks[b])
            .fold(false, |c, &b| follow(&p.blocks[b], tainted) | c)
        {}
    };
    let shifted_left_8 = |val: Value| -> bool {
        let mut vals = HashSet::from([val]);
        for _ in 0..2 {
            let mut grew = false;
            for &b in order.iter().filter(|&&b| !all_walks[b]) {
                for u in &p.blocks[b].insts {
                    if is_plain_v_mov(u)
                        && u.reads.iter().any(|(_, rv)| vals.contains(rv))
                        && let Some(&(_, wv)) = u.writes.first()
                    {
                        grew |= vals.insert(wv);
                    }
                }
            }
            if !grew {
                break;
            }
        }
        order.iter().filter(|&&b| !all_walks[b]).any(|&b| {
            p.blocks[b].insts.iter().any(|u| {
                matches!(u.name(), "v_lshlrev_b64" | "v_lshlrev_b32")
                    && matches!(&u.fields, Fields::Valu(v) if v.src.first().and_then(constant) == Some(8))
                    && u.reads.iter().any(|(_, rv)| vals.contains(rv))
            })
        })
    };

    let mut tri_tainted = walk_values(p, walk, body, &hit_regs);
    let mut inst_tainted = walk_values(p, walk, body, &inst_regs);
    propagate_outside(&mut tri_tainted);
    propagate_outside(&mut inst_tainted);

    // Iteratively discover `Field::Base` loads (effective +56/+60 from `inst_tainted`, or any
    // +60 load whose loaded value is shifted left by 8 into a 256B-aligned BLAS base address)
    // and add their loaded values to `tri_tainted` so downstream triangle loads classify cleanly.
    let mut base_offsets: HashSet<usize> = HashSet::new();
    loop {
        let mut added = false;
        for &b in order.iter().filter(|&&b| !all_walks[b]) {
            for inst in &p.blocks[b].insts {
                if inst.name() == "global_load_dword"
                    && !base_offsets.contains(&inst.machine.offset)
                    && matches!(effective_flat_offset(p, def_of, inst), Some(56 | 60))
                {
                    let from_inst_only = !reads_any(p, inst, &tri_tainted) && reads_any(p, inst, &inst_tainted);
                    let is_base_shift = (reads_any(p, inst, &inst_tainted) || reads_any(p, inst, &tri_tainted))
                        && effective_flat_offset(p, def_of, inst) == Some(60)
                        && inst.writes.first().is_some_and(|&(_, wv)| shifted_left_8(wv));
                    if from_inst_only || is_base_shift {
                        base_offsets.insert(inst.machine.offset);
                        for w in &inst.writes {
                            added |= tri_tainted.insert(w.1);
                        }
                    }
                }
            }
        }
        if !added {
            break;
        }
        propagate_outside(&mut tri_tainted);
    }

    // Collect committed triangle vertex loads (`global_load_dwordx3` through `tri_tainted`) first
    // so triangle +60 order-byte loads vs BLAS header +60 quantization loads can be distinguished.
    let mut vertex_load_offsets: HashSet<usize> = HashSet::new();
    if allow_positions {
        for &b in order.iter().filter(|&&b| !all_walks[b]) {
            for inst in &p.blocks[b].insts {
                if inst.name() == "global_load_dwordx3"
                    && matches!(inst.fields, Fields::Flat { offset: 0, addr: Some(Operand::Vector { .. }), .. })
                    && reads_any(p, inst, &tri_tainted)
                {
                    vertex_load_offsets.insert(inst.machine.offset);
                }
            }
        }
    }

    let inst_roots: HashSet<Value> = walk_values(p, walk, body, &inst_regs);
    let phi_vals: HashSet<Value> = p.blocks.iter().flat_map(|b| b.phis.iter().map(|ph| ph.value)).collect();
    let is_plain_v = |v: &crate::gfx10::Valu| -> bool {
        v.abs == 0
            && v.neg == 0
            && v.opsel == 0
            && !v.clamp
            && v.omod == 0
            && v.sdwa.is_none()
            && v.dpp.is_none()
    };
    // Fail-closed verification that a scalar base register has no constant byte offset added to it.
    let scalar_base_clean = |mut sv: Value| -> bool {
        for _ in 0..4 {
            if phi_vals.contains(&sv) {
                return false;
            }
            let Some(&(sb, si)) = def_of.get(&sv) else { return true };
            let sd = &p.blocks[sb].insts[si];
            match (sd.name(), &sd.fields) {
                (
                    "s_load_dword"
                    | "s_load_dwordx2"
                    | "s_load_dwordx4"
                    | "s_load_dwordx8"
                    | "s_load_dwordx16"
                    | "s_buffer_load_dword"
                    | "s_buffer_load_dwordx2"
                    | "s_buffer_load_dwordx4",
                    _,
                ) => return true,
                ("s_mov_b32", Fields::Sop { src, .. }) => {
                    if let Some(&Operand::Scalar { code, .. }) = src.first()
                        && let Some(next) = sd.read(Reg::S(code))
                    {
                        sv = next;
                        continue;
                    }
                    return false;
                }
                ("s_and_b32", Fields::Sop { src, .. }) if src.len() >= 2 => {
                    let next = match (constant(&src[0]), src[0], constant(&src[1]), src[1]) {
                        (Some(c), _, _, Operand::Scalar { code, .. }) if (c & 63) == 0 => sd.read(Reg::S(code)),
                        (_, Operand::Scalar { code, .. }, Some(c), _) if (c & 63) == 0 => sd.read(Reg::S(code)),
                        _ => None,
                    };
                    if let Some(n) = next {
                        sv = n;
                        continue;
                    }
                    return false;
                }
                ("s_lshl_b32" | "s_lshl_b64", Fields::Sop { src, .. })
                    if src.get(1).and_then(constant).is_some_and(|sh| sh >= 6) =>
                {
                    if let Some(&Operand::Scalar { code, .. }) = src.first()
                        && let Some(next) = sd.read(Reg::S(code))
                    {
                        sv = next;
                        continue;
                    }
                    return false;
                }
                _ => return false,
            }
        }
        false
    };
    // Verify a shifted node index comes directly from an un-offset instance root (requiring
    // `v_lshrrev_b32 3` before `<< 6` and only allowing node-index-preserving masks, never
    // `+1` / `+64` offsets or `& 7` type-bit masks).
    let is_unoffset_inst_shift = |val: Value| -> bool {
        let Some(&(sb, si)) = def_of.get(&val) else { return false };
        let sd = &p.blocks[sb].insts[si];
        let Fields::Valu(sv) = &sd.fields else { return false };
        let shift_ok = is_plain_v(sv)
            && matches!(sd.name(), "v_lshlrev_b64" | "v_lshlrev_b32")
            && matches!(sv.dst, Some(Operand::Vector { reg: dr, .. }) if sd.write(Reg::V(dr)) == Some(val))
            && sv.src.first().and_then(constant) == Some(6);
        if !shift_ok {
            return false;
        }
        let Some(&Operand::Vector { reg: xr, .. }) = sv.src.get(1) else { return false };
        let Some(mut cur) = sd.read(Reg::V(xr)) else { return false };
        let mut saw_shr3 = false;
        for _ in 0..6 {
            if inst_roots.contains(&cur) {
                return saw_shr3;
            }
            let Some(&(db, di)) = def_of.get(&cur) else { return false };
            let d = &p.blocks[db].insts[di];
            match (d.name(), &d.fields) {
                ("v_mov_b32", Fields::Valu(v)) if is_plain_v(v) => {
                    let Some(&Operand::Vector { reg: sr, .. }) = v.src.first() else { return false };
                    cur = match d.read(Reg::V(sr)) { Some(nv) => nv, None => return false };
                }
                ("v_lshrrev_b32", Fields::Valu(v)) if !saw_shr3 && is_plain_v(v) && v.src.first().and_then(constant) == Some(3) => {
                    let Some(&Operand::Vector { reg: sr, .. }) = v.src.get(1) else { return false };
                    saw_shr3 = true;
                    cur = match d.read(Reg::V(sr)) { Some(nv) => nv, None => return false };
                }
                ("v_and_b32", Fields::Valu(v)) if is_plain_v(v) && v.src.len() >= 2 => {
                    let mask_ok = |c: u32| {
                        if saw_shr3 {
                            (c & 0x00ff_fff8) == 0x00ff_fff8
                        } else {
                            (c & 0x00ff_ffff) == 0x00ff_ffff
                        }
                    };
                    let sr = match (constant(&v.src[0]), v.src[0], constant(&v.src[1]), v.src[1]) {
                        (Some(c), _, _, Operand::Vector { reg, .. }) if mask_ok(c) => Some(reg),
                        (_, Operand::Vector { reg, .. }, Some(c), _) if mask_ok(c) => Some(reg),
                        _ => None,
                    };
                    let Some(sr) = sr else { return false };
                    cur = match d.read(Reg::V(sr)) { Some(nv) => nv, None => return false };
                }
                _ => return false,
            }
        }
        false
    };
    // Strict total byte-offset extractor for `ObjectToWorld3x4` (`global_load_dwordx4` at
    // `+0/+16/+32`): accumulates `inst.offset` plus every VGPR constant offset all the way back to
    // an un-offset instance root (rejecting `WorldToObject` at `+64/+80/+96` or dynamic offsets).
    let strict_transform_offset = |inst: &Inst| -> Option<u32> {
        let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), saddr, offset, .. } = inst.fields else {
            return None;
        };
        if offset < 0 {
            return None;
        }
        if let Some(Operand::Scalar { code, .. }) = saddr
            && let Some(sv) = inst.read(Reg::S(code))
            && !scalar_base_clean(sv)
        {
            return None;
        }
        let mut total_off = offset as u32;
        let mut saw_or = false;
        let mut cur = inst.read(Reg::V(reg))?;
        for _ in 0..6 {
            if inst_roots.contains(&cur) {
                return Some(total_off);
            }
            let &(db, di) = def_of.get(&cur)?;
            let def = &p.blocks[db].insts[di];
            match (def.name(), &def.fields) {
                ("v_or_b32" | "v_add_nc_u32" | "v_add_co_u32", Fields::Valu(v))
                    if is_plain_v(v) && v.src.len() >= 2 =>
                {
                    let is_or = def.name() == "v_or_b32";
                    let (c0, c1) = (constant(&v.src[0]), constant(&v.src[1]));
                    if let (Some(c), Operand::Vector { reg: sr, .. }) = (c0, v.src[1]) {
                        if saw_or || (is_or && (total_off != 0 || c >= 64)) {
                            return None;
                        }
                        if is_or {
                            saw_or = true;
                        }
                        total_off = total_off.checked_add(c)?;
                        cur = def.read(Reg::V(sr))?;
                        continue;
                    }
                    if let (Operand::Vector { reg: sr, .. }, Some(c)) = (v.src[0], c1) {
                        if saw_or || (is_or && (total_off != 0 || c >= 64)) {
                            return None;
                        }
                        if is_or {
                            saw_or = true;
                        }
                        total_off = total_off.checked_add(c)?;
                        cur = def.read(Reg::V(sr))?;
                        continue;
                    }
                    // `v_add_co_u32/v_add_nc_u32 v_addr, ..., v_shifted, s_base` where `v_shifted`
                    // is an un-offset 64B-aligned instance node shift and `s_base` adds no offset.
                    if is_or {
                        return None;
                    }
                    let pair = match (v.src[0], v.src[1]) {
                        (Operand::Vector { reg: vr, .. }, Operand::Scalar { code: sc, .. })
                        | (Operand::Scalar { code: sc, .. }, Operand::Vector { reg: vr, .. }) => Some((vr, sc)),
                        _ => None,
                    };
                    if let Some((vr, sc)) = pair
                        && def.read(Reg::V(vr)).is_some_and(&is_unoffset_inst_shift)
                        && def.read(Reg::S(sc)).is_some_and(&scalar_base_clean)
                    {
                        return Some(total_off);
                    }
                    return None;
                }
                ("v_mov_b32", Fields::Valu(v)) if is_plain_v(v) => {
                    let Some(&Operand::Vector { reg: sr, .. }) = v.src.first() else {
                        return None;
                    };
                    cur = def.read(Reg::V(sr))?;
                }
                _ => return None,
            }
        }
        None
    };

    let mut loads = Vec::new();
    let mut needs_positions = !vertex_load_offsets.is_empty();
    let mut needs_transform = false;
    for &b in order.iter().filter(|&&b| !all_walks[b]) {
        for inst in &p.blocks[b].insts {
            if vertex_load_offsets.contains(&inst.machine.offset) {
                loads.push((inst.machine.offset, Field::VertexPos));
                continue;
            }
            if inst.name() == "global_load_dwordx4" {
                let from_inst_only = if let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), .. } = inst.fields
                    && let Some(lo_val) = inst.read(Reg::V(reg))
                {
                    inst_tainted.contains(&lo_val) && !tri_tainted.contains(&lo_val)
                } else {
                    false
                };
                if from_inst_only {
                    let row = match strict_transform_offset(inst) {
                        Some(0) => Some(0u8),
                        Some(16) => Some(1u8),
                        Some(32) => Some(2u8),
                        _ => None,
                    };
                    if let Some(row) = row {
                        loads.push((inst.machine.offset, Field::ObjToWorldRow(row)));
                        needs_transform = true;
                        continue;
                    }
                }
            }
            if inst.name() != "global_load_dword" {
                continue;
            }
            let any_tri = reads_any(p, inst, &tri_tainted);
            let any_inst = reads_any(p, inst, &inst_tainted);
            if !any_tri && !any_inst {
                continue;
            }
            let from_tri = if let Fields::Flat { addr: Some(Operand::Vector { reg, .. }), .. } = inst.fields
                && let Some(lo_val) = inst.read(Reg::V(reg))
            {
                if tri_tainted.contains(&lo_val) {
                    true
                } else if inst_tainted.contains(&lo_val) {
                    false
                } else {
                    any_tri
                }
            } else {
                any_tri
            };
            let eff_off = effective_flat_offset(p, def_of, inst);
            if allow_positions
                && from_tri
                && let Some(offset) = eff_off
                && offset < 36
            {
                needs_positions = true;
            }
            let field = if base_offsets.contains(&inst.machine.offset) {
                Some(Field::Base)
            } else if from_tri && eff_off == Some(60) && !vertex_load_offsets.is_empty() {
                // Distinguish triangle-node +60 vertex slot order word (`Field::VertexOrder`)
                // from BLAS header +60 quantization scale word (`Field::Zero`).
                let mut derived: HashSet<Value> = inst.writes.iter().map(|w| w.1).collect();
                propagate_outside(&mut derived);
                let feeds_vtx = order.iter().filter(|&&ub| !all_walks[ub]).any(|&ub| {
                    p.blocks[ub].insts.iter().any(|u| {
                        vertex_load_offsets.contains(&u.machine.offset) && reads_any(p, u, &derived)
                    })
                });
                Some(if feeds_vtx { Field::VertexOrder } else { Field::Zero })
            } else {
                classify_field_load(p, def_of, inst, from_tri)
            };
            if let Some(field) = field {
                loads.push((inst.machine.offset, field));
            }
        }
    }

    let mut all_tainted = tri_tainted;
    all_tainted.extend(inst_tainted);
    (loads, needs_positions, needs_transform, all_tainted)
}

/// `p`, the program in `c`, with its sites substituted when listed in [`TABLE`]
/// or dynamically lifted from GFX10 BVH walks; returns both the rewritten IR
/// and its [`ActiveSites`] table plus a structured [`LiftReport`].
pub(super) fn substituted_lifted(
    hash: u64,
    native: &crate::NativeProgram,
    p: &Program,
) -> Option<LiftedProgram> {
    let _zone = cesium_tracy::zone!("shader: ray-query sites");
    // 1. Prefer curated `TABLE` entry when present.
    if let Some(res) = plan_table(hash, native, p) {
        match res {
            Ok(plan) => match apply(&plan, p) {
                Ok(q) if !loops_kept(native, p, &q) => {
                    let why = "a per-lane resource loop proven on the program is not proven with the queries";
                    note(hash, &format!("translated with its walks: {why}"));
                    record_report(LiftReport {
                        hash,
                        outcome: LiftOutcome::Fallback {
                            reason: why.into(),
                            bvh_tests: plan.len(),
                        },
                    });
                    return None;
                }
                Ok(q) => {
                    let has_bodies = plan.sites.iter().any(|s| s.site.body.is_some());
                    note(hash, &format!("{} sites as host ray queries, {}", plan.len(), plan.mode()));
                    let report = LiftReport {
                        hash,
                        outcome: LiftOutcome::LiftedTable {
                            sites: plan.len(),
                            has_bodies,
                        },
                    };
                    return Some(LiftedProgram {
                        program: q,
                        sites: plan.active_sites(),
                        report,
                    });
                }
                Err(e) => {
                    note(hash, &format!("translated with its walks: the substitution: {e}"));
                    record_report(LiftReport {
                        hash,
                        outcome: LiftOutcome::Fallback {
                            reason: format!("substitution failed: {e}"),
                            bvh_tests: plan.len(),
                        },
                    });
                    return None;
                }
            },
            Err(why) => {
                note(hash, &format!("translated with its walks: {why}"));
                record_report(LiftReport {
                    hash,
                    outcome: LiftOutcome::Fallback {
                        reason: why,
                        bvh_tests: 1,
                    },
                });
                return None;
            }
        }
    }

    // 2. Dynamic runtime lifting for any unlisted shader containing BVH node tests.
    let bvh_tests = p
        .blocks
        .iter()
        .flat_map(|b| b.insts.iter())
        .filter(|i| i.name().starts_with("image_bvh"))
        .count();
    if bvh_tests == 0 {
        record_report(LiftReport {
            hash,
            outcome: LiftOutcome::NoWalks,
        });
        return None;
    }

    let discovered = match discover_sites(native, p) {
        Ok(sites) if !sites.is_empty() => sites,
        Ok(_) => {
            record_report(LiftReport {
                hash,
                outcome: LiftOutcome::NoWalks,
            });
            return None;
        }
        Err(why) => {
            note(hash, &format!("dynamic lift fallback (kept translated walk): {why}"));
            record_report(LiftReport {
                hash,
                outcome: LiftOutcome::Fallback {
                    reason: why,
                    bvh_tests,
                },
            });
            return None;
        }
    };

    match check_all_lifted(DYNAMIC_ORDINAL_BASE, &discovered, true, native, p) {
        Err(why) => {
            note(hash, &format!("dynamic lift verification fallback: {why}"));
            record_report(LiftReport {
                hash,
                outcome: LiftOutcome::Fallback {
                    reason: why,
                    bvh_tests,
                },
            });
            None
        }
        Ok(plan) => match apply(&plan, p) {
            Ok(q) if !loops_kept(native, p, &q) => {
                let why = "a per-lane resource loop proven on the program is not proven with dynamic queries";
                note(hash, &format!("dynamic lift fallback: {why}"));
                record_report(LiftReport {
                    hash,
                    outcome: LiftOutcome::Fallback {
                        reason: why.into(),
                        bvh_tests,
                    },
                });
                None
            }
            Ok(q) => {
                let active = plan.active_sites();
                let has_bodies = plan.sites.iter().any(|s| s.site.body.is_some());
                let heap_views = active.has_heap_views();
                let positions = active.needs_positions();
                note(hash, &format!("{} sites as host ray queries, {}", plan.len(), plan.mode()));
                let report = LiftReport {
                    hash,
                    outcome: LiftOutcome::LiftedDynamic {
                        sites: plan.len(),
                        has_bodies,
                        wave64: p.wave64,
                        heap_views,
                        positions,
                    },
                };
                Some(LiftedProgram {
                    program: q,
                    sites: active,
                    report,
                })
            }
            Err(e) => {
                let why = format!("dynamic substitution failed: {e}");
                note(hash, &format!("dynamic lift fallback: {why}"));
                record_report(LiftReport {
                    hash,
                    outcome: LiftOutcome::Fallback {
                        reason: why,
                        bvh_tests,
                    },
                });
                None
            }
        },
    }
}

/// `p`, the program in `c`, with its sites substituted when listed or dynamically lifted.
#[allow(dead_code)]
pub(super) fn substituted(hash: u64, native: &crate::NativeProgram, p: &Program) -> Option<Program> {
    substituted_lifted(hash, native, p).map(|l| l.program)
}

/// Whether every per-lane resource loop whose compare resource tracking proves on `p`, as
/// [`plan`] took it, is proven on `q`, `p` with its sites substituted,
/// which is the program the lowering emits. Copies of a block share their instructions'
/// offsets and need not be proven alike, so every instruction of `q` at the offset of a
/// compare proven on `p` must be proven on `q`.
fn loops_kept(native: &crate::NativeProgram, p: &Program, q: &Program) -> bool {
    let proven = |p: &Program| -> Option<BTreeSet<(usize, usize)>> {
        let st = crate::structure::structure(p).ok()?;
        let res = crate::resource::track(p, &native.layout, native.stage, Some(&st)).ok()?;
        Some(res.waterfall.compares.iter().copied().collect())
    };
    let Some(before) = proven(p) else { return true };
    let offsets: BTreeSet<usize> = before.iter().map(|&(b, i)| p.blocks[b].insts[i].machine.offset).collect();
    let Some(after) = proven(q) else { return offsets.is_empty() };
    q.blocks.iter().enumerate().all(|(b, block)| {
        block
            .insts
            .iter()
            .enumerate()
            .all(|(i, inst)| !offsets.contains(&inst.machine.offset) || after.contains(&(b, i)))
    })
}

/// One line about program `hash` in the log.
pub(crate) fn note(hash: u64, what: &str) {
    eprintln!("RT-HOST {hash:016x}: {what}");
}

