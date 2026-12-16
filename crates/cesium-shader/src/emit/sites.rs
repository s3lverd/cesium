//! Host ray queries in place of the console compiler's inlined structure walks.
//!
//! The title's trace programs are D3D12 inline ray tracing compiled for the console: each
//! query is a walk of the console's own structure format, inlined into the program. The
//! programs listed here by hash have such a walk replaced, at decode time, by synthetic instructions that the lowering turns into a host ray query on a host
//! structure the layer builds (`cesium-gpu` `rt`). Everything else of the program is
//! translated as before; a program not listed, or one whose code does not pass every check
//! below, is translated with its walks.
//!
//! A site, in the program's console code (byte offsets):
//! - **E**, the block the walk's loop is entered at from outside it, and **X**, the block
//!   the walk leaves to; **W**, the blocks reachable from E without passing X, is the walk.
//! - the node test in W the walk starts at (`image_bvh64_intersect_ray`, or in the 32-bit
//!   form `image_bvh_intersect_ray` on the top level, with a second one on the bottom level),
//!   whose operands name the ray's registers: t max, origin, direction (the walk changes
//!   them inside W; at E they hold the ray the query was given);
//! - the scalar load of the structure view (an SRV of a ray-tracing structure in a
//!   descriptor table) the walk starts from, and the loads outside W of the structure's
//!   root pointer (header +48), which become the constant 1: a non-empty root, whose
//!   emptiness the host query decides instead;
//! - the query's flags, instance mask and t min (a constant, or a register the walk's
//!   triangle test reads), read from the walk's code;
//! - the registers the code after X reads of what W wrote, each with its meaning;
//! - the loads after X of fields of the committed hit's instance and triangle,
//!   through the node pointers the walk leaves, each with its field;
//! - where the walk runs title code for each non-opaque candidate (a candidate body):
//!   the body's first instruction C and the instruction J where the walk takes over
//!   again, the register whose value decides a commit and the value (or the value it must
//!   not have) that commits, the candidate registers the body reads with their meanings, and
//!   the body's loads of the candidate's fields;
//! - the other site of a pair: two sites whose committed hits one block after both reads.
//!
//! Checked against the code before anything is replaced ([`plan`]), each by name in the
//! reason a program is left as it was: one entry and one exit; the node tests in W are
//! exactly the listed ones, the first names the listed ray registers and takes its nodes'
//! addresses from the listed view; W stores nothing and exports nothing (LDS writes aside:
//! the walk's stack) and holds no LDS atomic but the exchange that pops that stack; EXEC at
//! X is EXEC at E; every value W defines that is read after it is in a listed register, and
//! a node pointer it leaves is read only by the committed-status test and as the address of
//! listed loads; every memory access outside W whose address comes from a structure view or
//! a node pointer is a listed load, and a field load's bits the query does not give are
//! dropped by each use. A body is entered only at C and left only to J, holds no node test,
//! LDS access, scalar load or cross-lane operation, writes no output, and reads of what the
//! walk defines only the candidate registers; the walk after J takes the candidate's node
//! pointer exactly where the decision register holds the listed commit value.
//!
//! A site without a body becomes one query at E. A site with a body
//! becomes a per-lane `Proceed` loop around the body, which stays as it is: E traces the
//! ray, the loop head steps the query, the edge into C gives the candidate registers and
//! fields, J commits where the decision says so, and the edge out to X gives the committed
//! hit's outputs and fields; each listed field load becomes a copy of its field's register.
//!
//! Diagnostics builds substitute as release builds do; a site with a body there also counts
//! its lanes, candidates, commits and hits into the counters the host reads back
//! ([`SLOT_RT_COUNTS`]), and keeps samples of the hits.
//!
//! The table holds offsets in the program's code and small constants read from it, as
//! [`crate::emit`]'s rules by hash do; the comments say in words what the code does.

use std::cell::RefCell;

use crate::gfx10::{Encoding, Instruction};
use crate::ir::{EXEC, Inst, Program, Reg};

mod plan;
pub(crate) use plan::note;

/// Monotonic version of the runtime BVH-walk lifter, fingerprinted into shader
/// cache metadata so upgrades cleanly invalidate stale caches.
pub const LIFTER_VERSION: u32 = 14;

/// `RootType::Other` marker for a translated shader that traces acceleration
/// structures picked dynamically from `ResourceDescriptorHeap` (checked via
/// `SHIFT_STRUCTURE` in `SLOT_SHIFTS`).
///
/// Must stay disjoint from `emit::shader::USER_QUAD_MASK` (`0x109`) and
/// `emit::shader::USER_ZERO` (`0x10a`); `USER_RTAS` occupies `0x105..=0x108`.
pub const USER_RTAS_HEAP: u32 = 0x10b;

const _: () = {
    assert!(USER_RTAS_HEAP != super::shader::USER_GROUP_BASE);
    assert!(USER_RTAS_HEAP != super::shader::USER_QUAD_MASK);
    assert!(USER_RTAS_HEAP != super::shader::USER_ZERO);
    assert!(USER_RTAS_HEAP >= USER_RTAS + RTAS_VIEWS as u32);
};

/// Outcome of attempting to lift inline BVH walks in a shader to DXIL RayQuery.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LiftOutcome {
    /// Shader contained no BVH node-test instructions.
    NoWalks,
    /// Lifted using a curated entry in `TABLE`.
    LiftedTable { sites: usize, has_bodies: bool },
    /// Lifted dynamically at runtime from GFX10 IR.
    LiftedDynamic {
        sites: usize,
        has_bodies: bool,
        wave64: bool,
        heap_views: bool,
        positions: bool,
    },
    /// Shader contained BVH walks that could not be safely lifted; kept translated walk.
    Fallback { reason: String, bvh_tests: usize },
}

/// Structured lifting report recorded per translated program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LiftReport {
    pub hash: u64,
    pub outcome: LiftOutcome,
}

/// Owned candidate body specification for both curated (`TABLE`) and dynamically
/// discovered BVH-walk sites.
#[derive(Debug, Clone)]
pub(crate) struct LiftedBody {
    pub c: usize,
    pub j: usize,
    pub decision: u8,
    pub commit: Commit,
    pub candidates: Vec<(u8, Meaning)>,
    /// Walk-defined SGPRs carrying a scalarized candidate instance pointer or address
    /// component whose only uses inside the body are status tests (`!= 0`) or address
    /// arithmetic feeding listed candidate `global_load_dword` field loads.
    pub scalar_candidates: Vec<u8>,
    pub loads: Vec<(usize, Field)>,
}

impl From<&Body> for LiftedBody {
    fn from(b: &Body) -> Self {
        Self {
            c: b.c,
            j: b.j,
            decision: b.decision,
            commit: b.commit,
            candidates: b.candidates.to_vec(),
            scalar_candidates: Vec::new(),
            loads: b.loads.to_vec(),
        }
    }
}

/// A pure scalar definition (or `EXEC` copy) inside a walk that is live-out at `X`
/// and preserved verbatim at `E` when substituting the walk with a host ray query.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum ScalarKeep {
    /// `s<reg>` (or `s<reg:reg+1>` in wave64) equals `EXEC` at `E` on every exit from
    /// the walk to `X`; emit `s_mov_b32`/`s_mov_b64` from `EXEC` at `E`.
    Exec { reg: u8 },
    /// A pure scalar instruction at byte offset `offset` inside the walk whose result in
    /// `regs` executes on every path from `E` to `X` and is never overwritten; keep it at `E`.
    Inst { offset: usize, regs: Vec<u8> },
}

/// Owned query-site specification used by both curated `TABLE` entries and
/// dynamically lifted runtime BVH-walk sites.
#[derive(Debug, Clone)]
pub(crate) struct LiftedSite {
    pub entry: usize,
    pub exit: usize,
    pub test: usize,
    pub bottom: Option<usize>,
    pub ray: [u8; 7],
    pub view: usize,
    pub heap_view: bool,
    pub heap_slot_reg: Option<u8>,
    pub roots: Vec<usize>,
    pub flags: u32,
    pub mask: InstanceMask,
    pub tmin: Tmin,
    pub outputs: Vec<(u8, Meaning)>,
    pub scalar_keeps: Vec<ScalarKeep>,
    pub loads: Vec<(usize, Field)>,
    pub body: Option<LiftedBody>,
    pub peers: Vec<usize>,
    #[allow(dead_code)]
    pub abort_cap: Option<u32>,
    pub needs_positions: bool,
    pub needs_transform: bool,
}

impl From<&Site> for LiftedSite {
    fn from(s: &Site) -> Self {
        Self {
            entry: s.entry,
            exit: s.exit,
            test: s.test,
            bottom: s.bottom,
            ray: s.ray,
            view: s.view,
            heap_view: false,
            heap_slot_reg: None,
            roots: s.roots.to_vec(),
            flags: s.flags,
            mask: InstanceMask::Const(s.mask),
            tmin: s.tmin,
            outputs: s.outputs.to_vec(),
            scalar_keeps: Vec::new(),
            loads: s.loads.to_vec(),
            body: s.body.as_ref().map(LiftedBody::from),
            peers: s.pair.into_iter().collect(),
            abort_cap: None,
            needs_positions: false,
            needs_transform: false,
        }
    }
}

impl LiftedSite {
    pub(crate) fn output(&self, r: Reg) -> bool {
        self.meaning(r).is_some()
    }

    pub(crate) fn kept_scalar(&self, r: Reg, wave64: bool) -> bool {
        let Reg::S(s) = r else { return false };
        self.scalar_keeps.iter().any(|k| match k {
            ScalarKeep::Exec { reg } => s == *reg || (wave64 && s == reg.saturating_add(1)),
            ScalarKeep::Inst { regs, .. } => regs.contains(&s),
        })
    }

    pub(crate) fn meaning(&self, r: Reg) -> Option<Meaning> {
        match r {
            Reg::V(v) => self.outputs.iter().find(|o| o.0 == v).map(|o| o.1),
            _ => None,
        }
    }

    pub(crate) fn candidate(&self, r: Reg) -> bool {
        match (r, &self.body) {
            (Reg::V(v), Some(body)) => body.candidates.iter().any(|c| c.0 == v),
            (Reg::S(s), Some(body)) => body.scalar_candidates.contains(&s),
            _ => false,
        }
    }

    pub(crate) fn ray_inputs(&self) -> Vec<Reg> {
        let mut regs: Vec<Reg> = self.ray.iter().map(|&r| Reg::V(r)).collect();
        match self.tmin {
            Tmin::Const(_) => {}
            Tmin::Reg { reg, .. } => regs.push(Reg::V(reg)),
            Tmin::SReg { reg, .. } => regs.push(Reg::S(reg)),
        }
        if let InstanceMask::Reg { reg, .. } = self.mask {
            regs.push(reg);
        }
        if let Some(slot_reg) = self.heap_slot_reg {
            regs.push(Reg::V(slot_reg));
        }
        dedup(regs)
    }

    pub(crate) fn entry_outputs(&self) -> Vec<Reg> {
        self.outputs.iter().filter(|o| o.1.reads_entry()).map(|o| Reg::V(o.0)).collect()
    }

    pub(crate) fn needs_t(&self) -> bool {
        self.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry)
    }

    pub(crate) fn inputs(&self) -> Vec<Reg> {
        dedup(self.ray_inputs().into_iter().chain(self.entry_outputs()).collect())
    }
}

/// Active lifted sites for the program currently being translated on this thread.
#[derive(Debug, Clone, Default)]
pub(crate) struct ActiveSites {
    pub first_ordinal: u32,
    pub sites: Vec<LiftedSite>,
    pub view_slots: Vec<u32>,
    pub dynamic: bool,
}

impl ActiveSites {
    pub(crate) fn get(&self, ordinal: u32) -> Option<&LiftedSite> {
        let idx = ordinal.checked_sub(self.first_ordinal)? as usize;
        self.sites.get(idx)
    }

    pub(crate) fn view_slot(&self, ordinal: u32) -> Option<u32> {
        let idx = ordinal.checked_sub(self.first_ordinal)? as usize;
        self.view_slots.get(idx).copied()
    }

    pub(crate) fn has_heap_views(&self) -> bool {
        self.sites.iter().any(|s| s.heap_view)
    }

    pub(crate) fn needs_positions(&self) -> bool {
        self.sites.iter().any(|s| s.needs_positions)
    }
}

thread_local! {
    static ACTIVE_SITES: RefCell<Option<ActiveSites>> = const { RefCell::new(None) };
    static LAST_REPORT: RefCell<Option<LiftReport>> = const { RefCell::new(None) };
}

/// RAII guard restoring the previous thread-local [`ActiveSites`] on drop.
pub struct EnteredSites(Option<ActiveSites>);

impl Drop for EnteredSites {
    fn drop(&mut self) {
        ACTIVE_SITES.with(|cell| {
            *cell.borrow_mut() = self.0.take();
        });
    }
}

/// Installs `sites` as the active site table on the current thread until dropped.
pub(crate) fn enter_active(sites: ActiveSites) -> EnteredSites {
    let prev = ACTIVE_SITES.with(|cell| cell.borrow_mut().replace(sites));
    EnteredSites(prev)
}

/// Records the most recent [`LiftReport`] on the current thread for diagnostics/telemetry.
pub(crate) fn record_report(report: LiftReport) {
    LAST_REPORT.with(|cell| {
        *cell.borrow_mut() = Some(report);
    });
}

/// Returns the most recent [`LiftReport`] recorded on the current thread.
pub fn last_lift_report() -> Option<LiftReport> {
    LAST_REPORT.with(|cell| cell.borrow().clone())
}

/// Returns the inferred DXR ray flags of every active lifted site on the current thread.
pub fn active_site_flags() -> Vec<u32> {
    ACTIVE_SITES.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|a| a.sites.iter().map(|s| s.flags).collect())
            .unwrap_or_default()
    })
}

/// Returns the inferred `TMin` description `(const_f32, vgpr, sgpr)` of every active
/// lifted site on the current thread.
pub fn active_site_tmins() -> Vec<(Option<f32>, Option<u8>, Option<u8>)> {
    ACTIVE_SITES.with(|cell| {
        cell.borrow()
            .as_ref()
            .map(|a| {
                a.sites
                    .iter()
                    .map(|s| match s.tmin {
                        Tmin::Const(v) => (Some(v), None, None),
                        Tmin::Reg { reg, .. } => (None, Some(reg), None),
                        Tmin::SReg { reg, .. } => (None, None, Some(reg)),
                    })
                    .collect()
            })
            .unwrap_or_default()
    })
}

/// A substituted IR program together with its active lifted site table and diagnostic report.
pub(crate) struct LiftedProgram {
    pub program: Program,
    pub sites: ActiveSites,
    pub report: LiftReport,
}

/// `p`, the program in `c`, with its sites substituted when listed in [`TABLE`]
/// or dynamically lifted from GFX10 BVH walks; returns `None` when no walks can
/// be safely substituted.
pub fn substituted(c: &crate::Container, native: &crate::NativeProgram, p: &Program) -> Option<Program> {
    substituted_hashed(super::by_hash::hash(c), native, p)
}

/// Like [`substituted`], and installs the lifted [`ActiveSites`] table on the
/// current thread until the returned [`EnteredSites`] guard is dropped.
///
/// Offline callers that run `structure`, `resource`, `io`, and `emit::emit`
/// step-by-step on the substituted IR must keep the guard alive through emission
/// so dynamic site ordinals resolve in `rayquery` lowering.
pub fn substitute_active(
    c: &crate::Container,
    native: &crate::NativeProgram,
    p: &Program,
) -> Option<(Program, EnteredSites)> {
    let lifted = substituted_hashed_lifted(super::by_hash::hash(c), native, p)?;
    let guard = enter_active(lifted.sites);
    Some((lifted.program, guard))
}

/// [`substituted`] for a container whose [`super::by_hash::hash`] is `hash`.
pub(super) fn substituted_hashed(hash: u64, native: &crate::NativeProgram, p: &Program) -> Option<Program> {
    substituted_hashed_lifted(hash, native, p).map(|l| l.program)
}

/// Full runtime lifting entry point returning the substituted IR program,
/// its [`ActiveSites`] table (required while lowering `Synthetic` instructions),
/// and a structured [`LiftReport`].
pub(super) fn substituted_hashed_lifted(
    hash: u64,
    native: &crate::NativeProgram,
    p: &Program,
) -> Option<LiftedProgram> {
    let lifted = plan::substituted_lifted(hash, native, p);
    if let Some(ref lp) = lifted {
        record_report(lp.report.clone());
    }
    lifted
}

/// Whether the sites with a candidate body count their lanes, candidates, commits and hits
/// and keep samples of the hits ([`SLOT_RT_COUNTS`]; diagnostics builds).
pub fn counted() -> bool {
    cfg!(feature = "diagnostics")
}

/// D3D12 ray flags.
const FORCE_OPAQUE: u32 = 0x1;
const FORCE_NON_OPAQUE: u32 = 0x2;
const ACCEPT_FIRST_HIT_AND_END_SEARCH: u32 = 0x4;
const CULL_BACK_FACING_TRIANGLES: u32 = 0x10;
const CULL_FRONT_FACING_TRIANGLES: u32 = 0x20;
const CULL_NON_OPAQUE: u32 = 0x80;

/// Instance inclusion mask for a lifted ray query.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InstanceMask {
    /// Static 8-bit inclusion mask.
    Const(u32),
    /// Dynamic mask held in a pre-walk register unmodified by the walk.
    /// If `shift_right_24` is true, the 8-bit mask sits in bits 24..31 (`mask << 24`).
    Reg { reg: Reg, shift_right_24: bool },
}

/// What a register holds: after X, of the committed hit; at a candidate body's first
/// instruction, of the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Meaning {
    /// The walk's committed node pointer, 0 when it enters the walk and a triangle's pointer
    /// after a commit (never 0, its type bit 2 clear): the query gives 1 on a hit, 0 on a
    /// miss. Read only by the committed-status test (`status_test`), which gives the same
    /// for both, and, where the site lists field loads, as an operand of address arithmetic
    /// that ends in listed loads (`memory_check`). A candidate's triangle pointer: 1.
    Hit,
    /// The instance's pointer: as [`Meaning::Hit`].
    Instance,
    /// The walk's iteration count, 0 when it enters the walk: 0 (the query has no cap). A
    /// candidate's: the instance's front-counter-clockwise bit, which a body XORs into a
    /// hit kind it is given before that bit ([`Meaning::HitKind`]): 0, since the query's
    /// front face already holds the instance's winding.
    Zero,
    /// The walk's t max, which each commit shortens to the committed t: the committed t on
    /// a hit, else the register's value at E.
    CommittedTOrEntry,
    /// A candidate's t.
    T,
    /// D3D12's hit kind, 0xFE for a front face and 0xFF for a back face (the console computes
    /// it from the denominator's sign and the instance's counter-clockwise flag, which the
    /// host's front face holds). Committed: the register's value at E on a miss. A
    /// candidate's may be the kind from the denominator's sign alone, where the body XORs
    /// the instance's flag in itself from a register that then has [`Meaning::Zero`].
    HitKind,
    /// The barycentrics, the console's I and J over the denominator: bary.x, bary.y.
    /// Committed: the register's value at E on a miss.
    BaryI,
    BaryJ,
}

impl Meaning {
    /// Whether the query reads the register's value at E (the value it keeps on a miss).
    fn reads_entry(self) -> bool {
        matches!(self, Meaning::CommittedTOrEntry | Meaning::HitKind | Meaning::BaryI | Meaning::BaryJ)
    }

    /// A node pointer: read only by the status test and address arithmetic.
    fn pointer(self) -> bool {
        matches!(self, Meaning::Hit | Meaning::Instance)
    }
}

/// A field of the console's structure a listed load reads, and what the query
/// gives for it: of the candidate inside a body, of the committed hit after X.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Field {
    /// Instance +48: InstanceID in bits 0-23. The mask in bits 24-31 has no ray-query
    /// getter: those bits are 0, and every use of the load must clear them.
    InstanceId,
    /// Instance +52: the contribution to the hit group index in bits 0-23. The instance
    /// flags in bits 24-31 likewise.
    Contribution,
    /// Instance +56 or +60: only a base for further listed loads; 0.
    Base,
    /// Instance +112: InstanceIndex.
    InstanceIndex,
    /// Triangle +48: GeometryIndex << 8. Bit 0 (the geometry's opaque flag on the console)
    /// is 0, and every use must clear it.
    Geometry,
    /// Triangle +52 or +56, chosen by the node pointer's kind (`& 7`): PrimitiveIndex (the
    /// query's hit is one triangle, whichever of a node's two the console's pointer named).
    Primitive,
    /// Constant 0 (e.g. BLAS header +60 quantization scale word when host triangle positions
    /// are already unquantized world/object float3s; does not taint pointer derivation).
    Zero,
    /// Triangle node +60 vertex slot order byte (`0x09` for triangle 0: vertex `k` at slot `k`,
    /// matching the host positions pool layout `[v0, v1, v2]`).
    VertexOrder,
    /// Committed triangle vertex position (`global_load_dwordx3`) loaded from the host
    /// positions pool (`u254 space1`) via the committed instance's pool offset.
    VertexPos,
    /// Committed instance `ObjectToWorld3x4` matrix row (`0..=2`, corresponding to instance
    /// node offsets `+0`, `+16`, `+32`, `global_load_dwordx4`), read via DXR
    /// `RayQuery::CommittedObjectToWorld3x4`.
    ObjToWorldRow(u8),
}

/// Field registers per query ([`Field::slot`]).
pub(crate) const FIELD_REGS: u8 = 5;
/// Extra committed field slot holding the committed instance's positions-pool byte offset
/// (allocated only when `site.needs_positions` is true).
pub(crate) const POS_BASE_SLOT: u8 = FIELD_REGS;
/// Number of committed field slots storing the 3x4 `ObjectToWorld` matrix rows
/// (allocated only when `site.needs_transform` is true).
pub(crate) const TRANSFORM_SLOTS: u8 = 12;

/// First committed field slot holding `ObjectToWorld3x4` for `site`.
pub(crate) fn transform_base_slot(site: &LiftedSite) -> u8 {
    FIELD_REGS + u8::from(site.needs_positions)
}

/// Total number of committed field VGPRs allocated for `site` (when it has loads or peers).
pub(crate) fn committed_fields_count(site: &LiftedSite) -> u8 {
    FIELD_REGS + u8::from(site.needs_positions) + TRANSFORM_SLOTS * u8::from(site.needs_transform)
}

impl Field {
    /// Its register among a query's field registers; `None`: a constant or synthetic load.
    pub(crate) fn slot(self) -> Option<u8> {
        match self {
            Field::InstanceId => Some(0),
            Field::Contribution => Some(1),
            Field::InstanceIndex => Some(2),
            Field::Geometry => Some(3),
            Field::Primitive => Some(4),
            Field::Base
            | Field::Zero
            | Field::VertexOrder
            | Field::VertexPos
            | Field::ObjToWorldRow(_) => None,
        }
    }

    /// The bits the query does not give, which no use of the load may keep.
    fn unknown(self) -> u32 {
        match self {
            Field::InstanceId | Field::Contribution => 0xFF00_0000,
            Field::Geometry => 1,
            _ => 0,
        }
    }
}

/// A candidate body: the title code the walk runs for a non-opaque candidate,
/// kept as it is inside a per-lane `Proceed` loop. Offsets are of instructions; a block is
/// split where one falls inside it.
#[derive(Debug)]
pub(crate) struct Body {
    /// The body's first instruction.
    pub c: usize,
    /// The instruction where the walk takes over again: the select that copies the
    /// candidate into the committed registers where the decision register holds the commit
    /// value. It and the walk after it go; a `CommitNonOpaqueTriangleHit` takes its place.
    pub j: usize,
    /// The decision register (a VGPR) and the values of it that commit.
    pub decision: u8,
    pub commit: Commit,
    /// The candidate registers the body reads, with their meanings.
    pub candidates: &'static [(u8, Meaning)],
    /// The loads through the candidate pointers inside the body.
    pub loads: &'static [(usize, Field)],
}

/// Which values of a body's decision register commit the candidate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Commit {
    /// This value.
    Eq(u32),
    /// Any value but this one.
    Ne(u32),
    /// Ordered float `>` against `f32::from_bits(bits)`.
    FGt(u32),
    /// Ordered float `>=` against `f32::from_bits(bits)`.
    FGe(u32),
    /// Ordered float `<` against `f32::from_bits(bits)`.
    FLt(u32),
    /// Ordered float `<=` against `f32::from_bits(bits)`.
    FLe(u32),
}

/// The query's t min.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Tmin {
    Const(f32),
    /// A VGPR the walk does not write, which the walk's triangle test (the instruction at
    /// `test`, in W) compares t against: its value at E.
    Reg { reg: u8, test: usize },
    /// An SGPR the walk does not write, which the walk's triangle test compares t against.
    SReg { reg: u8, test: usize },
}

/// One query site of a program.
#[derive(Debug)]
pub(crate) struct Site {
    pub entry: usize,
    pub exit: usize,
    /// The node test inside W the walk starts at (the top level's in the 32-bit form).
    pub test: usize,
    /// The 32-bit form: the bottom level's node test inside W. `None`: the 64-bit form, one
    /// node test for both levels.
    pub bottom: Option<usize>,
    /// The ray as the node test names it: t max, origin x y z, direction x y z (VGPRs).
    pub ray: [u8; 7],
    /// The `s_load_dwordx4` of the structure view.
    pub view: usize,
    /// The loads of the structure's root pointer outside W.
    pub roots: &'static [usize],
    pub flags: u32,
    pub mask: u32,
    pub tmin: Tmin,
    pub outputs: &'static [(u8, Meaning)],
    /// The loads of committed fields after X. For a pair, those after both
    /// sites, listed with the first.
    pub loads: &'static [(usize, Field)],
    pub body: Option<Body>,
    /// The other site of a pair (its place in the program): the two write the same field
    /// registers, each under its own lanes.
    pub pair: Option<usize>,
}

#[allow(dead_code)]
impl Site {
    /// Whether `r` is one of the listed outputs.
    fn output(&self, r: Reg) -> bool {
        self.meaning(r).is_some()
    }

    fn meaning(&self, r: Reg) -> Option<Meaning> {
        match r {
            Reg::V(v) => self.outputs.iter().find(|o| o.0 == v).map(|o| o.1),
            _ => None,
        }
    }

    /// Whether `r` is one of the body's candidate registers.
    fn candidate(&self, r: Reg) -> bool {
        match (r, &self.body) {
            (Reg::V(v), Some(body)) => body.candidates.iter().any(|c| c.0 == v),
            _ => false,
        }
    }

    /// The registers the query's trace reads besides EXEC: the ray and t min's register.
    fn ray_inputs(&self) -> Vec<Reg> {
        let mut regs: Vec<Reg> = self.ray.iter().map(|&r| Reg::V(r)).collect();
        if let Tmin::Reg { reg, .. } = self.tmin {
            regs.push(Reg::V(reg));
        }
        dedup(regs)
    }

    /// The outputs whose value at E the query keeps on a miss.
    fn entry_outputs(&self) -> Vec<Reg> {
        self.outputs.iter().filter(|o| o.1.reads_entry()).map(|o| Reg::V(o.0)).collect()
    }

    /// Whether the query's committed t is an output.
    pub(crate) fn needs_t(&self) -> bool {
        self.outputs.iter().any(|o| o.1 == Meaning::CommittedTOrEntry)
    }

    /// The registers the query reads besides EXEC: the ray, t min's register, and the
    /// outputs whose value at E it gives on a miss.
    fn inputs(&self) -> Vec<Reg> {
        dedup(self.ray_inputs().into_iter().chain(self.entry_outputs()).collect())
    }
}

/// `regs` without repeats, in order.
fn dedup(regs: Vec<Reg>) -> Vec<Reg> {
    let mut out: Vec<Reg> = Vec::with_capacity(regs.len());
    for r in regs {
        if !out.contains(&r) {
            out.push(r);
        }
    }
    out
}

struct Entry {
    hash: u64,
    sites: &'static [Site],
}

const TABLE: &[Entry] = include!("sites/table.rs");

/// Programs in the table.
pub const PROGRAMS: usize = TABLE.len();

/// Host structure views a program may query: the root SRVs [`SLOT_RTAS`]`..+RTAS_VIEWS`.
pub const RTAS_VIEWS: u8 = 4;
/// The root SRV `t<SLOT_RTAS + k>` in `ROOT_CBV_SPACE`: the host top-level structure for the
/// structure view `k` of the program (`k` the place of a site's view load among the
/// distinct view loads of the program's sites, [`view_slot`]: sites that trace one view
/// share its slot), the one whose table slot and dword the user-data dword of kind
/// [`USER_RTAS`]` + k` names (the shader does not read the dword).
pub const SLOT_RTAS: u8 = 248;
/// The root UAV `u<SLOT_RT_COUNTS>`: four dwords per site at the site's ordinal in the table
/// times 4 ([`counter_site`]), where a site with a candidate body (diagnostics builds)
/// counts the lanes that traced, the candidates, the commits and the lanes that left with a
/// hit ([`has_body`]). A site without one counts nothing.
pub const SLOT_RT_COUNTS: u8 = 252;
/// Dwords of the [`SLOT_RT_COUNTS`] buffer.
pub const RT_COUNTS: u32 = 4 * 64;
/// Body-local spare VGPRs (`PROCEED` + `CANDIDATE_FIELDS`), shared across disjoint body sites.
pub(crate) const BODY_SPARES: u8 = COMMITTED_FIELDS;
/// The samples of the committed hits, in the [`SLOT_RT_COUNTS`] buffer from this dword
/// (after the counters and the instance pass's misses): for each of the first
/// [`SAMPLE_SITES`] sites by ordinal, [`SITE_SAMPLES`] dwords: the count of lanes that left
/// a site with a candidate body with a hit, then up to [`SAMPLES_KEPT`] records of
/// [`SAMPLE_DWORDS`], the first such lanes since the host last read and cleared the count. A
/// record: origin x y z, direction x y z, t min, t max, then of the committed hit t,
/// instance index, instance ID, geometry index, primitive index, front face (1 or 0), then
/// two dwords 0 (a record is stored in fours).
pub const SAMPLES_AT: u32 = RT_COUNTS + 4;
pub const SAMPLE_SITES: u32 = 16;
pub const SAMPLE_DWORDS: u32 = 16;
pub const SAMPLES_KEPT: u32 = 16;
pub const SITE_SAMPLES: u32 = 1 + SAMPLES_KEPT * SAMPLE_DWORDS;
/// Dwords of the samples.
pub const SAMPLES: u32 = SAMPLE_SITES * SITE_SAMPLES;
/// `RootType::Other` code: see [`SLOT_RTAS`].
pub const USER_RTAS: u32 = 0x105;

/// Of the site with ordinal `n` (its counters' place), for the host's report: the program's
/// hash, the site's place among the program's sites, the program's number of sites, and the
/// site's entry offset.
pub fn counter_site(n: usize) -> Option<(u64, usize, usize, usize)> {
    TABLE
        .iter()
        .flat_map(|e| e.sites.iter().enumerate().map(move |(k, s)| (e.hash, k, e.sites.len(), s.entry)))
        .nth(n)
}

/// Whether the site with ordinal `n` has a candidate body: only such a site has counters and
/// samples in [`SLOT_RT_COUNTS`].
pub fn has_body(n: usize) -> bool {
    site(n as u32).is_some_and(|s| s.body.is_some())
}

/// Sites in the table, all programs.
pub fn sites_listed() -> usize {
    TABLE.iter().map(|e| e.sites.len()).sum()
}

/// Whether the program with this hash (as logs name it) has sites in the table.
pub fn listed(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash)
}

/// Whether the program with this hash has a site with a candidate body: its translation
/// counts in diagnostics builds ([`counted`]).
pub fn has_bodies(hash: u64) -> bool {
    TABLE.iter().any(|e| e.hash == hash && e.sites.iter().any(|s| s.body.is_some()))
}

/// The place in the table (below [`PROGRAMS`]) of the program with this hash.
pub fn program(hash: u64) -> Option<usize> {
    TABLE.iter().position(|e| e.hash == hash)
}

/// The hash of the program at place `k` in the table.
pub fn program_hash(k: usize) -> Option<u64> {
    TABLE.get(k).map(|e| e.hash)
}

/// The site with ordinal `n` from static [`TABLE`].
pub(crate) fn site(n: u32) -> Option<&'static Site> {
    TABLE.iter().flat_map(|e| e.sites.iter()).nth(n as usize)
}

/// Resolves ordinal `n` against the thread-local [`ACTIVE_SITES`] first, falling
/// back to static [`TABLE`], and passes a [`LiftedSite`] to `f`.
pub(crate) fn with_site<R>(n: u32, f: impl FnOnce(&LiftedSite) -> R) -> Option<R> {
    let active = ACTIVE_SITES.with(|cell| cell.borrow().as_ref().and_then(|a| a.get(n).cloned()));
    if let Some(s) = active {
        return Some(f(&s));
    }
    site(n).map(|s| {
        let lifted = LiftedSite::from(s);
        f(&lifted)
    })
}

/// Whether ordinal `n` came from the dynamic runtime lifter rather than static [`TABLE`].
pub(crate) fn is_dynamic_site(n: u32) -> bool {
    ACTIVE_SITES.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|a| a.dynamic && a.get(n).is_some())
    })
}

/// Whether `offset` is the scalar view load (`s_load_dwordx4`) of an active dynamic
/// heap-backed ray-tracing site (`LiftedSite::heap_view`).
pub(crate) fn is_heap_view_load(offset: usize) -> bool {
    ACTIVE_SITES.with(|cell| {
        cell.borrow()
            .as_ref()
            .is_some_and(|a| a.sites.iter().any(|s| s.heap_view && s.view == offset))
    })
}

/// The structure view of the site with ordinal `n`: the place of its view load among the
/// distinct view loads of its program's sites, in table order ([`SLOT_RTAS`]).
pub fn view_slot(n: u32) -> Option<u32> {
    if let Some(slot) = ACTIVE_SITES.with(|cell| cell.borrow().as_ref().and_then(|a| a.view_slot(n))) {
        return Some(slot);
    }
    let mut first = 0;
    for e in TABLE {
        let len = e.sites.len() as u32;
        if n < first + len {
            let views = program_views(e.sites);
            return views.iter().position(|&v| v == e.sites[(n - first) as usize].view).map(|k| k as u32);
        }
        first += len;
    }
    None
}

/// The distinct view loads of a program's sites, in table order.
fn program_views(sites: &[Site]) -> Vec<usize> {
    let mut views: Vec<usize> = Vec::new();
    for s in sites {
        if !views.contains(&s.view) {
            views.push(s.view);
        }
    }
    views
}

/// Whether root SRV `slot` is one of the host structures ([`SLOT_RTAS`]).
pub fn is_rtas_slot(slot: u8) -> bool {
    (SLOT_RTAS..SLOT_RTAS + RTAS_VIEWS).contains(&slot)
}

/// The ordinal of the first site of the program with this hash.
fn first_ordinal(hash: u64) -> u32 {
    TABLE.iter().take_while(|e| e.hash != hash).map(|e| e.sites.len() as u32).sum()
}

/// Of [`crate::emit::rules_for`]: the sites of the program with this hash as [`plan`] finds
/// them, every field, and in diagnostics builds the ordinal of its first site, which places
/// its counters and samples in the translation ([`SLOT_RT_COUNTS`]) and follows from the
/// entries before it (a release build reads an ordinal only to find the site again). Whether the
/// program is listed.
pub(super) fn feed(hash: u64, f: &mut super::by_hash::Feed) -> bool {
    let Some(Entry { hash: _, sites }) = TABLE.iter().find(|e| e.hash == hash) else {
        return false;
    };
    f.u64(7);
    f.list(sites, feed_site);
    if counted() {
        f.u32(first_ordinal(hash));
    }
    true
}

#[cfg(test)]
pub(super) fn first_table_hash() -> u64 {
    TABLE[0].hash
}

#[cfg(test)]
pub(super) fn table_hashes() -> Vec<u64> {
    TABLE.iter().map(|e| e.hash).collect()
}

fn feed_site(f: &mut super::by_hash::Feed, s: &Site) {
    let Site { entry, exit, test, bottom, ray, view, roots, flags, mask, tmin, outputs, loads, body, pair } = s;
    let at = |f: &mut super::by_hash::Feed, at: &Option<usize>| match at {
        None => f.u64(0),
        Some(at) => {
            f.u64(1);
            f.usize(*at);
        }
    };
    let meaning = |m: Meaning| match m {
        Meaning::Hit => 0,
        Meaning::Instance => 1,
        Meaning::Zero => 2,
        Meaning::CommittedTOrEntry => 3,
        Meaning::T => 4,
        Meaning::HitKind => 5,
        Meaning::BaryI => 6,
        Meaning::BaryJ => 7,
    };
    let field = |x: Field| match x {
        Field::InstanceId => 0,
        Field::Contribution => 1,
        Field::Base => 2,
        Field::InstanceIndex => 3,
        Field::Geometry => 4,
        Field::Primitive => 5,
        Field::Zero => 6,
        Field::VertexOrder => 7,
        Field::VertexPos => 8,
        Field::ObjToWorldRow(r) => 9 + u64::from(r),
    };
    f.usize(*entry);
    f.usize(*exit);
    f.usize(*test);
    at(f, bottom);
    f.list(ray, |f, &r| f.u8(r));
    f.usize(*view);
    f.list(roots, |f, &r| f.usize(r));
    f.u32(*flags);
    f.u32(*mask);
    match *tmin {
        Tmin::Const(t) => {
            f.u64(0);
            f.u32(t.to_bits());
        }
        Tmin::Reg { reg, test } => {
            f.u64(1);
            f.u8(reg);
            f.usize(test);
        }
        Tmin::SReg { reg, test } => {
            f.u64(2);
            f.u8(reg);
            f.usize(test);
        }
    }
    f.list(outputs, |f, &(r, m)| {
        f.u8(r);
        f.u64(meaning(m));
    });
    f.list(loads, |f, &(at, x)| {
        f.usize(at);
        f.u64(field(x));
    });
    match body {
        None => f.u64(0),
        Some(Body { c, j, decision, commit, candidates, loads }) => {
            f.u64(1);
            f.usize(*c);
            f.usize(*j);
            f.u8(*decision);
            match *commit {
                Commit::Eq(v) => {
                    f.u64(0);
                    f.u32(v);
                }
                Commit::Ne(v) => {
                    f.u64(1);
                    f.u32(v);
                }
                Commit::FGt(v) => {
                    f.u64(2);
                    f.u32(v);
                }
                Commit::FGe(v) => {
                    f.u64(3);
                    f.u32(v);
                }
                Commit::FLt(v) => {
                    f.u64(4);
                    f.u32(v);
                }
                Commit::FLe(v) => {
                    f.u64(5);
                    f.u32(v);
                }
            }
            f.list(candidates, |f, &(r, m)| {
                f.u8(r);
                f.u64(meaning(m));
            });
            f.list(loads, |f, &(at, x)| {
                f.usize(at);
                f.u64(field(x));
            });
        }
    }
    at(f, pair);
}

/// What a synthetic instruction does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Kind {
    /// The query, at E: writes the outputs (lanes in EXEC).
    Query,
    /// At the program's start (a site with a candidate body): the spare registers 0 in
    /// every lane.
    Init,
    /// A site with a candidate body, at E: allocates the query and traces the ray in the
    /// lanes in EXEC whose ray is valid; writes nothing.
    Trace,
    /// At the loop head P: the proceed flag ([`PROCEED`]) 1 where the query has a
    /// candidate (only in lanes that traced), else 0, in every lane.
    Proceed,
    /// At P', the edge into the body: the candidate registers and the candidate's field
    /// registers ([`CANDIDATE_FIELDS`]).
    Candidate,
    /// At J: `CommitNonOpaqueTriangleHit` where the decision register holds the commit
    /// value, under J's guard.
    Commit,
    /// At X', the edge out of the loop to X: the committed outputs and the committed
    /// field registers (from [`Synthetic::fields`]).
    Committed,
    /// In place of a committed triangle vertex `global_load_dwordx3`: reads a float3 vertex
    /// (`spare` = low address VGPR carrying `12 * slot`, `extra` = destination base VGPR,
    /// `fields` = committed field registers holding `Geometry`, `Primitive`, and `POS_BASE_SLOT`).
    VertexPos,
    /// In place of a committed instance `ObjectToWorld3x4` row `global_load_dwordx4`:
    /// copies 4 float dwords (`spare` = row `0..=2`, `extra` = destination base VGPR,
    /// `fields` = committed field registers holding the 3x4 transform slots).
    TransformRow,
}

/// The `v_nop` word and the mark after it: an instruction of ours, never decoded from code.
const VNOP: u32 = 0x7E00_0000;
const MARK: u32 = 0x5254_4851;

/// A site with a candidate body, among its body-local spare registers: the proceed flag, then
/// the candidate's field registers ([`Field::slot`] order).
pub(crate) const PROCEED: u8 = 0;
pub(crate) const CANDIDATE_FIELDS: u8 = 1;
pub(crate) const COMMITTED_FIELDS: u8 = CANDIDATE_FIELDS + FIELD_REGS;

/// A synthetic instruction ([`Kind`]) of site `site` (ordinal), with the first of its
/// body-local spare registers (`spare`, or address-lo VGPR for [`Kind::VertexPos`]), the
/// first of its committed field registers (`fields`), and optional `extra` register
/// (destination base VGPR for [`Kind::VertexPos`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Synthetic {
    pub kind: Kind,
    pub site: u32,
    pub spare: u8,
    pub fields: u8,
    pub extra: u8,
}

const KINDS: [Kind; 9] = [
    Kind::Query,
    Kind::Init,
    Kind::Trace,
    Kind::Proceed,
    Kind::Candidate,
    Kind::Commit,
    Kind::Committed,
    Kind::VertexPos,
    Kind::TransformRow,
];

impl Synthetic {
    /// The synthetic instruction `inst` is, if it is one.
    pub(crate) fn of(inst: &Instruction) -> Option<Synthetic> {
        let w = &inst.words;
        if w.len() != 6 || w[0] != VNOP || w[1] != MARK {
            return None;
        }
        let kind = *KINDS.get(w[2] as usize)?;
        Some(Synthetic {
            kind,
            site: w[3],
            spare: w[4] as u8,
            fields: (w[5] & 0xFF) as u8,
            extra: ((w[5] >> 8) & 0xFF) as u8,
        })
    }

    fn machine(self, offset: usize) -> Instruction {
        let kind = KINDS.iter().position(|&k| k == self.kind).expect("listed") as u32;
        let packed_fields = u32::from(self.fields) | (u32::from(self.extra) << 8);
        Instruction {
            offset,
            encoding: Encoding::Vop1,
            opcode: 0,
            words: crate::gfx10::Words::from([VNOP, MARK, kind, self.site, u32::from(self.spare), packed_fields]),
        }
    }

    /// The proceed flag of a site with a candidate body.
    pub(crate) fn proceed(self) -> Reg {
        Reg::V(self.spare + PROCEED)
    }

    /// The candidate's field registers.
    pub(crate) fn candidate_fields(self) -> Vec<Reg> {
        (0..FIELD_REGS).map(|k| Reg::V(self.spare + CANDIDATE_FIELDS + k)).collect()
    }

    /// The committed hit's field registers for `site` (empty when the site has neither
    /// committed field loads nor peers; includes optional positions and transform slots).
    pub(crate) fn committed_fields_of(self, site: &LiftedSite) -> Vec<Reg> {
        if site.loads.is_empty() && site.peers.is_empty() {
            return Vec::new();
        }
        let count = committed_fields_count(site);
        (0..count).map(|k| Reg::V(self.fields + k)).collect()
    }

    /// The spare registers [`Kind::Init`] zeroes: the body-local spares (`BODY_SPARES` from
    /// `self.spare`) when the site has a candidate body, plus its committed field registers
    /// (`committed_fields_of`) when it has committed loads or peers.
    pub(crate) fn spares_of(self, site: &LiftedSite) -> Vec<Reg> {
        let mut regs = Vec::new();
        if site.body.is_some() {
            regs.extend((0..BODY_SPARES).map(|k| Reg::V(self.spare + k)));
        }
        regs.extend(self.committed_fields_of(site));
        dedup(regs)
    }

    /// Registers read and written (the IR's effects; a VGPR written is read too, for the
    /// lanes that keep it).
    #[allow(dead_code)]
    pub(crate) fn effects(self, lanes: u8) -> (Vec<Reg>, Vec<Reg>) {
        with_site(self.site, |site| self.effects_of(site, lanes)).unwrap_or_default()
    }

    pub(crate) fn effects_of(self, site: &LiftedSite, lanes: u8) -> (Vec<Reg>, Vec<Reg>) {
        let outputs: Vec<Reg> = site.outputs.iter().map(|o| Reg::V(o.0)).collect();
        let spares = self.spares_of(site);
        let candidates: Vec<Reg> = site
            .body
            .iter()
            .flat_map(|b| b.candidates.iter().map(|c| Reg::V(c.0)))
            .chain(self.candidate_fields())
            .collect();
        let committed: Vec<Reg> = outputs.iter().copied().chain(self.committed_fields_of(site)).collect();
        let reads_and = |w: &[Reg]| -> Vec<Reg> {
            self.operand_reads_of(site, lanes)
                .into_iter()
                .chain(w.iter().copied())
                .collect()
        };
        let (reads, writes) = match self.kind {
            Kind::Query => (reads_and(&committed), committed),
            // (at the program's start, in every lane: nothing to keep)
            Kind::Init => (Vec::new(), spares),
            Kind::Trace | Kind::Commit => (self.operand_reads_of(site, lanes), Vec::new()),
            Kind::Proceed => (reads_and(&[self.proceed()]), vec![self.proceed()]),
            Kind::Candidate => (reads_and(&candidates), candidates),
            Kind::Committed => (reads_and(&committed), committed),
            Kind::VertexPos => {
                let dst = vec![
                    Reg::V(self.extra),
                    Reg::V(self.extra.wrapping_add(1)),
                    Reg::V(self.extra.wrapping_add(2)),
                ];
                (reads_and(&dst), dst)
            }
            Kind::TransformRow => {
                let dst = vec![
                    Reg::V(self.extra),
                    Reg::V(self.extra.wrapping_add(1)),
                    Reg::V(self.extra.wrapping_add(2)),
                    Reg::V(self.extra.wrapping_add(3)),
                ];
                (reads_and(&dst), dst)
            }
        };
        (dedup(reads), writes)
    }

    /// [`crate::ir::operand_reads`]: its reads without the old value of a register it
    /// only writes.
    pub(crate) fn operand_reads(self, lanes: u8) -> Vec<Reg> {
        with_site(self.site, |site| self.operand_reads_of(site, lanes)).unwrap_or_default()
    }

    pub(crate) fn operand_reads_of(self, site: &LiftedSite, lanes: u8) -> Vec<Reg> {
        let exec = (0..lanes).map(|i| Reg::S(EXEC + i));
        match self.kind {
            Kind::Query => dedup(site.inputs().into_iter().chain(exec).collect()),
            Kind::Init => Vec::new(),
            Kind::Trace => dedup(site.ray_inputs().into_iter().chain(exec).collect()),
            Kind::Proceed | Kind::Candidate => exec.collect(),
            Kind::Commit => {
                let decision = site.body.as_ref().map(|b| Reg::V(b.decision));
                dedup(decision.into_iter().chain(exec).collect())
            }
            Kind::Committed => dedup(site.entry_outputs().into_iter().chain(exec).collect()),
            Kind::VertexPos => dedup(
                [
                    Reg::V(self.spare),
                    Reg::V(self.fields + 3),
                    Reg::V(self.fields + 4),
                    Reg::V(self.fields + POS_BASE_SLOT),
                ]
                .into_iter()
                .chain(exec)
                .collect(),
            ),
            Kind::TransformRow => {
                let base = self.fields + transform_base_slot(site) + self.spare.wrapping_mul(4);
                dedup(
                    (0..4u8)
                        .map(|k| Reg::V(base.wrapping_add(k)))
                        .chain(exec)
                        .collect(),
                )
            }
        }
    }

    fn inst_for(self, site: &LiftedSite, offset: usize, wave64: bool) -> Inst {
        let machine = self.machine(offset);
        let fields = machine.fields(wave64);
        let (reads, writes) = self.effects_of(site, 1 + u8::from(wave64));
        Inst {
            machine,
            fields,
            reads: reads.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
            writes: writes.into_iter().map(|r| (r, crate::ir::NONE)).collect(),
        }
    }
}
