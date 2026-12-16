//! Portable Windows x64 PE static-TLS instruction analyzer and rewriter.
//!
//! Decodes executable sections using `.pdata` function boundaries (and gap
//! regions for leaf functions) via `iced-x86`, preventing false byte-pattern
//! matches inside immediates or inline jump tables.
//!
//! For each `mov r64, gs:[0x58]` load of the thread's TLS array pointer, runs
//! a sound intra-function forward dataflow analysis to prove whether the loaded
//! pointer is used:
//! - purely via scaled `_tls_index` indexing (`[rA + rIdx*8]` or
//!   `[rA + (rIdx<<3)]` where `rIdx` is loaded from `_tls_index`) ->
//!   [`SiteKind::KeepNative`] (no thunk needed when `_tls_index` keeps the OS
//!   index);
//! - purely via unscaled slot-0 indexing (`[rA]`) ->
//!   [`SiteKind::RewriteThunk`] (rewritten to `call thunks[rA]; nop4` so `[rA]`
//!   reads `&tls_array[os_index]`);
//! - dead (overwritten before any use) -> [`SiteKind::KeepNative`];
//! - mixed, escaping, or unprovable -> [`SiteKind::Ambiguous`].
//!
//! If every site in the image is provably `KeepNative` or `RewriteThunk` and no
//! structural invariant fails (no overlapping `.pdata`, no interior branch
//! targets, no unsupported `gs:[0x58]` instructions), the planner selects
//! [`PatchMode::KeepIndex`] (leaving `_tls_index = os_index` and eliding thunks
//! for all scaled sites). If ANY site or invariant fails, it falls back safely
//! to [`PatchMode::FallbackZeroIndex`] (zeroing `_tls_index` and thunking every
//! decoded `mov r64, gs:[0x58]` site).

use std::collections::{HashMap, VecDeque};

use iced_x86::{
    Code, Decoder, DecoderOptions, FlowControl, Instruction, InstructionInfoFactory, Mnemonic,
    OpAccess, OpKind, Register,
};

/// `mov r64, gs:[0x58]` is `65 REX 8B ModRM 25 58 00 00 00`.
pub(crate) const LOAD_LEN: usize = 9;
pub(crate) const THUNK_SIZE: usize = 32;

/// One executable section of the image.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ExecSection<'a> {
    pub(crate) rva: u32,
    pub(crate) bytes: &'a [u8],
}

/// Classification of one decoded `mov r64, gs:[0x58]` site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SiteKind {
    /// Provably only used via scaled `_tls_index` indexing (or dead before use).
    /// Safe to keep completely native when `_tls_index = os_index`.
    KeepNative,
    /// Provably only used via unscaled `[rA]` (slot-0 assumed) dereferences.
    /// Must be rewritten to `call thunks[rA]; nop4`.
    RewriteThunk,
    /// Escapes, mixes scaled and unscaled uses, or has an unresolvable hazard.
    /// Triggers fail-safe fallback to `_tls_index = 0` + thunk-all.
    Ambiguous,
}

/// One decoded `mov r64, gs:[0x58]` instruction site.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TlsSite {
    pub(crate) section_index: usize,
    /// Offset of the instruction within its section.
    pub(crate) section_offset: usize,
    /// Image RVA of the instruction.
    pub(crate) rva: u32,
    /// Destination GPR index `0..16` (never 4 / RSP).
    pub(crate) reg: u8,
    pub(crate) kind: SiteKind,
}

/// Reason [`PatchMode::FallbackZeroIndex`] was chosen.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum FallbackReason {
    MissingOrMalformedPdata,
    OverlappingPdata,
    UnsupportedGsAccess,
    InteriorBranchTarget,
    TooManySitesInFunction,
    AmbiguousSite,
    InvalidInstructionInFunction,
    IterationBudgetExceeded,
}

/// Whole-image patching strategy selected by [`analyze_image`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PatchMode {
    /// Keep `_tls_index = os_index`; patch only `RewriteThunk` sites and leave
    /// all `KeepNative` scaled sites untouched.
    KeepIndex,
    /// Zero `_tls_index` and thunk every decoded `mov r64, gs:[0x58]` site.
    FallbackZeroIndex(FallbackReason),
}

/// Complete analysis plan for an executable image.
#[derive(Debug, Clone)]
pub(crate) struct TlsPlan {
    pub(crate) mode: PatchMode,
    pub(crate) sites: Vec<TlsSite>,
    pub(crate) native_scaled: usize,
    pub(crate) thunked_unscaled: usize,
    pub(crate) ambiguous: usize,
}

impl TlsPlan {
    /// Number of sites that will actually be rewritten to thunk calls under `self.mode`.
    pub(crate) fn sites_to_patch(&self) -> usize {
        match self.mode {
            PatchMode::KeepIndex => self.thunked_unscaled,
            PatchMode::FallbackZeroIndex(_) => self.sites.len(),
        }
    }

    /// Whether `_tls_index` should be overwritten with 0.
    pub(crate) fn zero_tls_index(&self) -> bool {
        matches!(self.mode, PatchMode::FallbackZeroIndex(_))
    }

    /// Whether `site` should be rewritten to a thunk call under `self.mode`.
    pub(crate) fn should_patch(&self, site: &TlsSite) -> bool {
        match self.mode {
            PatchMode::KeepIndex => site.kind == SiteKind::RewriteThunk,
            PatchMode::FallbackZeroIndex(_) => true,
        }
    }
}

/// Applies the analyzed [`TlsPlan`] to one executable section's writable code
/// slice (at runtime address `section_addr`). Validates `rel32` reach for every
/// site in the section BEFORE mutating any byte in `code`.
pub(crate) fn apply_section_patches(
    plan: &TlsPlan,
    section_index: usize,
    code: &mut [u8],
    section_addr: usize,
    thunks: usize,
) -> Result<usize, String> {
    let mut to_write: Vec<(usize, [u8; LOAD_LEN])> = Vec::new();
    for site in plan
        .sites
        .iter()
        .filter(|s| s.section_index == section_index && plan.should_patch(s))
    {
        let i = site.section_offset;
        if i + LOAD_LEN > code.len() {
            return Err(format!("TLS site at section+{i:#x} out of bounds"));
        }
        let rel = (thunks + usize::from(site.reg) * THUNK_SIZE) as i64 - (section_addr + i + 5) as i64;
        let Ok(rel) = i32::try_from(rel) else {
            return Err("TLS thunk out of rel32 reach".to_owned());
        };
        let mut bytes = [0u8; LOAD_LEN];
        bytes[0] = 0xE8;
        bytes[1..5].copy_from_slice(&rel.to_le_bytes());
        bytes[5..9].copy_from_slice(&[0x0F, 0x1F, 0x40, 0x00]);
        to_write.push((i, bytes));
    }
    for (i, bytes) in &to_write {
        code[*i..*i + LOAD_LEN].copy_from_slice(bytes);
    }
    Ok(to_write.len())
}

/// Analyzes all executable sections of a PE32+ image and produces a [`TlsPlan`].
///
/// `pdata` is `Some(ranges)` when the PE Exception Directory (`.pdata`) was
/// present and validated (`(begin_rva, end_rva)`), or `None` if absent/malformed.
/// Even when `pdata` is `None`, executable sections are still decoded with
/// `iced-x86` (avoiding false byte matches inside immediates) and forced into
/// [`PatchMode::FallbackZeroIndex`].
pub(crate) fn analyze_image(
    sections: &[ExecSection<'_>],
    pdata: Option<&[(u32, u32)]>,
    tls_index_rva: Option<u32>,
) -> TlsPlan {
    let mut fallback: Option<FallbackReason> = None;
    let mut note_fallback = |reason: FallbackReason| {
        if fallback.is_none() {
            fallback = Some(reason);
        }
    };

    let sorted_pdata: Vec<(u32, u32)> = match pdata {
        Some(entries) if !entries.is_empty() => {
            if entries.iter().any(|&(b, e)| b >= e) {
                note_fallback(FallbackReason::MissingOrMalformedPdata);
                Vec::new()
            } else {
                let mut v: Vec<(u32, u32)> = entries.to_vec();
                v.sort_unstable();
                v.dedup();
                if v.windows(2).any(|win| win[0].1 > win[1].0) {
                    note_fallback(FallbackReason::OverlappingPdata);
                    Vec::new()
                } else {
                    v
                }
            }
        }
        _ => {
            note_fallback(FallbackReason::MissingOrMalformedPdata);
            Vec::new()
        }
    };

    if tls_index_rva.is_none() {
        note_fallback(FallbackReason::MissingOrMalformedPdata);
    }

    let mut sites = Vec::new();
    let mut factory = InstructionInfoFactory::new();

    for (sec_idx, sec) in sections.iter().enumerate() {
        let sec_begin = sec.rva;
        let Some(sec_end) = sec.rva.checked_add(sec.bytes.len() as u32) else {
            note_fallback(FallbackReason::MissingOrMalformedPdata);
            continue;
        };

        // Partition the section into `.pdata` functions and intervening gaps.
        let mut ranges: Vec<(u32, u32, bool)> = Vec::new();
        let mut cursor = sec_begin;
        for &(b, e) in &sorted_pdata {
            if e <= sec_begin {
                continue;
            }
            if b >= sec_end {
                break;
            }
            let cb = b.max(sec_begin);
            let ce = e.min(sec_end);
            if cb < cursor {
                // Overlapping entry; already flagged above.
                continue;
            }
            if cb > cursor {
                ranges.push((cursor, cb, false));
            }
            ranges.push((cb, ce, true));
            cursor = ce;
        }
        if cursor < sec_end {
            ranges.push((cursor, sec_end, false));
        }

        for (begin, end, from_pdata) in ranges {
            let rel_start = (begin - sec_begin) as usize;
            let rel_end = (end - sec_begin) as usize;
            let slice = &sec.bytes[rel_start..rel_end];
            analyze_range(
                sec_idx,
                sec_begin,
                begin,
                slice,
                from_pdata,
                tls_index_rva,
                &mut factory,
                &mut sites,
                &mut note_fallback,
            );
        }
    }

    let mut native_scaled = 0usize;
    let mut thunked_unscaled = 0usize;
    let mut ambiguous = 0usize;
    for s in &sites {
        match s.kind {
            SiteKind::KeepNative => native_scaled += 1,
            SiteKind::RewriteThunk => thunked_unscaled += 1,
            SiteKind::Ambiguous => {
                ambiguous += 1;
                note_fallback(FallbackReason::AmbiguousSite);
            }
        }
    }

    let mode = match fallback {
        Some(reason) => PatchMode::FallbackZeroIndex(reason),
        None => PatchMode::KeepIndex,
    };

    TlsPlan {
        mode,
        sites,
        native_scaled,
        thunked_unscaled,
        ambiguous,
    }
}

#[derive(Clone, Copy)]
struct DecodedInsn {
    rva: u32,
    ins: Instruction,
}

/// Decodes one contiguous range `[range_rva, range_rva + bytes.len())`.
/// For `.pdata` functions, decodes the whole range and analyzes its CFG if any
/// `gs:[0x58]` instruction is present.
/// For gap ranges (between `.pdata` functions, e.g., leaf functions, or whole
/// sections when `.pdata` is absent), decodes continuously with `iced-x86` and
/// splits leaf segments ONLY at decoded `Code::Int3` instruction boundaries
/// (never by scanning raw bytes, so `0xCC` inside immediates/displacements
/// cannot desynchronize decoding).
#[allow(clippy::too_many_arguments)]
fn analyze_range(
    sec_idx: usize,
    sec_rva: u32,
    range_rva: u32,
    bytes: &[u8],
    from_pdata: bool,
    tls_index_rva: Option<u32>,
    factory: &mut InstructionInfoFactory,
    out_sites: &mut Vec<TlsSite>,
    note_fallback: &mut impl FnMut(FallbackReason),
) {
    if bytes.is_empty() {
        return;
    }

    // Fast pre-scan: every canonical `mov r64, gs:[0x58]` (and any GS-prefixed
    // instruction) requires the `0x65` GS segment override prefix byte. If
    // there is no `0x65` byte anywhere in the range, no GS access can exist
    // here, skipping full decoding on >95% of functions and padding gaps.
    if !bytes.contains(&0x65) {
        return;
    }

    let mut insns: Vec<DecodedInsn> = Vec::new();
    let mut local_sites: Vec<(usize, u8)> = Vec::new(); // (insn_idx, reg)
    let mut had_invalid = false;
    let mut had_unsupported_gs = false;
    let mut seg_start_rva: Option<u32> = if from_pdata { Some(range_rva) } else { None };

    let mut base = 0usize;
    let mut ins = Instruction::default();
    while base < bytes.len() {
        let mut decoder = Decoder::with_ip(
            64,
            &bytes[base..],
            (range_rva as u64) + (base as u64),
            DecoderOptions::NONE,
        );
        let mut hit_invalid_at: Option<usize> = None;
        while decoder.can_decode() {
            let pos = decoder.position();
            decoder.decode_out(&mut ins);
            if ins.is_invalid() {
                had_invalid = true;
                hit_invalid_at = Some(base + pos);
                break;
            }
            let ins_off = base + pos;
            let ins_rva = range_rva + ins_off as u32;
            if !from_pdata && ins.code() == Code::Int3 {
                if !insns.is_empty() || had_invalid || had_unsupported_gs {
                    let fn_rva = seg_start_rva.unwrap_or(ins_rva);
                    classify_decoded_segment(
                        sec_idx,
                        sec_rva,
                        fn_rva,
                        ins_rva,
                        &insns,
                        &local_sites,
                        had_invalid,
                        had_unsupported_gs,
                        tls_index_rva,
                        factory,
                        out_sites,
                        note_fallback,
                    );
                    insns.clear();
                    local_sites.clear();
                    had_invalid = false;
                    had_unsupported_gs = false;
                    seg_start_rva = None;
                }
                continue;
            }
            seg_start_rva.get_or_insert(ins_rva);
            let ins_len = ins.len();
            let ins_idx = insns.len();
            let raw = &bytes[ins_off..ins_off + ins_len];
            if let Some(reg) = match_tls_array_load(&ins, raw) {
                local_sites.push((ins_idx, reg));
            } else if touches_gs_58(&ins) {
                had_unsupported_gs = true;
            }
            insns.push(DecodedInsn { rva: ins_rva, ins });
        }
        match hit_invalid_at {
            // Re-sync exactly 1 byte past the start of the invalid instruction
            // (never double-advance past `decoder.position()`).
            Some(bad_off) => base = bad_off + 1,
            None => break,
        }
    }

    if !insns.is_empty() || had_invalid || had_unsupported_gs {
        let range_end = range_rva + bytes.len() as u32;
        let fn_rva = seg_start_rva.unwrap_or(range_rva);
        classify_decoded_segment(
            sec_idx,
            sec_rva,
            fn_rva,
            range_end,
            &insns,
            &local_sites,
            had_invalid,
            had_unsupported_gs,
            tls_index_rva,
            factory,
            out_sites,
            note_fallback,
        );
    }
}

/// Returns `Some(gpr_0_15)` if `ins` is a canonical 9-byte `mov r64, gs:[0x58]`
/// (with `r64 != RSP`).
fn match_tls_array_load(ins: &Instruction, raw: &[u8]) -> Option<u8> {
    if ins.len() != LOAD_LEN || raw.len() < LOAD_LEN {
        return None;
    }
    if ins.code() != Code::Mov_r64_rm64 {
        return None;
    }
    if ins.op0_kind() != OpKind::Register || ins.op1_kind() != OpKind::Memory {
        return None;
    }
    if ins.segment_prefix() != Register::GS
        || ins.memory_base() != Register::None
        || ins.memory_index() != Register::None
        || ins.memory_displacement64() != 0x58
    {
        return None;
    }
    let reg = gpr_index(ins.op0_register())?;
    if reg == 4 {
        return None;
    }
    // Verify exact 9-byte encoding (`65 REX 8B ModRM 25 58 00 00 00`) so our
    // 9-byte `call rel32; nop4` patch matches byte-for-byte.
    let rex = raw[1];
    if raw[0] == 0x65
        && (rex == 0x48 || rex == 0x4C)
        && raw[2] == 0x8B
        && (raw[3] & 0xC7) == 0x04
        && raw[4..9] == [0x25, 0x58, 0, 0, 0]
    {
        Some(reg)
    } else {
        None
    }
}

/// Returns `true` if `ins` touches `gs:[0x58]` in ANY way (including non-`MOV`
/// or non-64-bit or `RSP` or non-canonical encodings).
fn touches_gs_58(ins: &Instruction) -> bool {
    if ins.segment_prefix() != Register::GS {
        return false;
    }
    let has_mem = (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory);
    if !has_mem {
        return false;
    }
    // Any GS-relative access with displacement 0x58 (or dynamic GS-indexed
    // access whose base/index could land on 0x58).
    ins.memory_displacement64() == 0x58
        || (ins.memory_base() != Register::None || ins.memory_index() != Register::None)
            && ins.memory_displacement64() <= 0x58
}

/// Classifies all decoded `mov r64, gs:[0x58]` sites in a single function or
/// leaf segment via intra-function fixpoint dataflow analysis.
#[allow(clippy::too_many_arguments)]
fn classify_decoded_segment(
    sec_idx: usize,
    sec_rva: u32,
    fn_rva: u32,
    fn_end: u32,
    insns: &[DecodedInsn],
    local_sites: &[(usize, u8)],
    had_invalid: bool,
    had_unsupported_gs: bool,
    tls_index_rva: Option<u32>,
    factory: &mut InstructionInfoFactory,
    out_sites: &mut Vec<TlsSite>,
    note_fallback: &mut impl FnMut(FallbackReason),
) {
    if had_unsupported_gs {
        note_fallback(FallbackReason::UnsupportedGsAccess);
    }

    if had_invalid {
        note_fallback(FallbackReason::InvalidInstructionInFunction);
    }

    if local_sites.is_empty() {
        return;
    }

    if local_sites.len() > 64 {
        note_fallback(FallbackReason::TooManySitesInFunction);
        for &(ins_idx, reg) in local_sites {
            let d = insns[ins_idx];
            out_sites.push(TlsSite {
                section_index: sec_idx,
                section_offset: (d.rva - sec_rva) as usize,
                rva: d.rva,
                reg,
                kind: SiteKind::Ambiguous,
            });
        }
        return;
    }

    let mut rva_to_idx: HashMap<u32, usize> = HashMap::with_capacity(insns.len());
    for (idx, d) in insns.iter().enumerate() {
        rva_to_idx.insert(d.rva, idx);
    }

    // Check for interior branch targets landing inside ANY instruction (and
    // specifically inside any TLS load instruction).
    let mut interior_hazard = false;
    for d in insns {
        if let Some(target) = direct_branch_target(&d.ins)
            && target >= fn_rva as u64
            && target < fn_end as u64
            && !rva_to_idx.contains_key(&(target as u32))
        {
            interior_hazard = true;
            break;
        }
    }
    if interior_hazard {
        note_fallback(FallbackReason::InteriorBranchTarget);
        for &(ins_idx, reg) in local_sites {
            let d = insns[ins_idx];
            out_sites.push(TlsSite {
                section_index: sec_idx,
                section_offset: (d.rva - sec_rva) as usize,
                rva: d.rva,
                reg,
                kind: SiteKind::Ambiguous,
            });
        }
        return;
    }

    // Build site lookup table: insn_idx -> local site index (0..local_sites.len()).
    let mut site_at: HashMap<usize, u8> = HashMap::with_capacity(local_sites.len());
    for (s_idx, &(ins_idx, _)) in local_sites.iter().enumerate() {
        site_at.insert(ins_idx, s_idx as u8);
    }

    // Run intra-function forward worklist fixpoint dataflow analysis.
    let (kinds, budget_exceeded) = classify_function_sites(
        insns,
        fn_rva,
        fn_end,
        &rva_to_idx,
        &site_at,
        local_sites.len(),
        tls_index_rva,
        factory,
    );
    if budget_exceeded {
        note_fallback(FallbackReason::IterationBudgetExceeded);
    }

    for (s_idx, &(ins_idx, reg)) in local_sites.iter().enumerate() {
        let d = insns[ins_idx];
        out_sites.push(TlsSite {
            section_index: sec_idx,
            section_offset: (d.rva - sec_rva) as usize,
            rva: d.rva,
            reg,
            kind: kinds[s_idx],
        });
    }
}

/// Abstract provenance of a 64-bit GPR with respect to `gs:[0x58]` loads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TlsReg {
    NonTls,
    /// Definitely holds a TLS array pointer from one of the sites in this mask (`!= 0`).
    Sites(u64),
    /// On some path holds non-TLS and on another holds TLS array pointer(s) (`!= 0`).
    Mixed(u64),
}

impl TlsReg {
    #[inline]
    fn mask(self) -> u64 {
        match self {
            TlsReg::NonTls => 0,
            TlsReg::Sites(m) | TlsReg::Mixed(m) => m,
        }
    }

    #[inline]
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (TlsReg::NonTls, TlsReg::NonTls) => TlsReg::NonTls,
            (TlsReg::Sites(a), TlsReg::Sites(b)) => TlsReg::Sites(a | b),
            (TlsReg::NonTls, TlsReg::Sites(m)) | (TlsReg::Sites(m), TlsReg::NonTls) => TlsReg::Mixed(m),
            (TlsReg::Mixed(a), TlsReg::NonTls) | (TlsReg::NonTls, TlsReg::Mixed(a)) => TlsReg::Mixed(a),
            (TlsReg::Mixed(a), TlsReg::Sites(b))
            | (TlsReg::Sites(b), TlsReg::Mixed(a))
            | (TlsReg::Mixed(a), TlsReg::Mixed(b)) => TlsReg::Mixed(a | b),
        }
    }
}

/// Abstract provenance of a 64-bit GPR with respect to `_tls_index`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum IdxReg {
    Unknown,
    /// Holds `u64::from(_tls_index)`.
    TlsIndex,
    /// Holds `u64::from(_tls_index) * 8`.
    TlsIndexScaled8,
}

impl IdxReg {
    #[inline]
    fn join(self, other: Self) -> Self {
        if self == other { self } else { IdxReg::Unknown }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct State {
    tls: [TlsReg; 16],
    idx: [IdxReg; 16],
}

impl State {
    const fn entry() -> Self {
        Self {
            tls: [TlsReg::NonTls; 16],
            idx: [IdxReg::Unknown; 16],
        }
    }

    fn join_from(&mut self, other: &Self) -> bool {
        let mut changed = false;
        for r in 0..16 {
            let nt = self.tls[r].join(other.tls[r]);
            if nt != self.tls[r] {
                self.tls[r] = nt;
                changed = true;
            }
            let ni = self.idx[r].join(other.idx[r]);
            if ni != self.idx[r] {
                self.idx[r] = ni;
                changed = true;
            }
        }
        changed
    }

    fn any_tls_mask(&self) -> u64 {
        let mut m = 0u64;
        for r in 0..16 {
            m |= self.tls[r].mask();
        }
        m
    }
}

/// Windows x64 ABI volatile (caller-saved) GPRs: RAX(0), RCX(1), RDX(2), R8(8), R9(9), R10(10), R11(11).
const VOLATILE_GPRS: [usize; 7] = [0, 1, 2, 8, 9, 10, 11];

#[allow(clippy::too_many_arguments)]
fn classify_function_sites(
    insns: &[DecodedInsn],
    fn_rva: u32,
    fn_end: u32,
    rva_to_idx: &HashMap<u32, usize>,
    site_at: &HashMap<usize, u8>,
    num_sites: usize,
    tls_index_rva: Option<u32>,
    factory: &mut InstructionInfoFactory,
) -> (Vec<SiteKind>, bool) {
    let n = insns.len();
    let mut in_state: Vec<Option<State>> = vec![None; n];
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut in_queue: Vec<bool> = vec![false; n];

    // Seed function entry (index 0) and any site instruction that might lie in
    // an unreachable/exception-handler cold block (conservative: start with
    // entry state if never reached from 0).
    in_state[0] = Some(State::entry());
    queue.push_back(0);
    in_queue[0] = true;

    let mut scaled_mask = 0u64;
    let mut unscaled_mask = 0u64;
    let mut ambiguous_mask = 0u64;

    let max_steps = n.saturating_mul(16).saturating_add(256);
    let mut steps = 0usize;

    let mut run_worklist = |in_state: &mut [Option<State>],
                            queue: &mut VecDeque<usize>,
                            in_queue: &mut [bool],
                            scaled_mask: &mut u64,
                            unscaled_mask: &mut u64,
                            ambiguous_mask: &mut u64|
     -> bool {
        while let Some(idx) = queue.pop_front() {
            in_queue[idx] = false;
            steps += 1;
            if steps > max_steps {
                return true;
            }
            let Some(mut st) = in_state[idx] else { continue };
            let ins = &insns[idx].ins;
            let info = factory.info(ins);

            // 1. Inspect reads of any register carrying TLS array provenance.
            check_reads(
                ins,
                info,
                &st,
                scaled_mask,
                unscaled_mask,
                ambiguous_mask,
            );

            // 2. Apply register writes / kills / propagations.
            let next_st = apply_transfer(
                ins,
                info,
                &mut st,
                site_at.get(&idx).copied(),
                tls_index_rva,
                ambiguous_mask,
            );

            // 3. Propagate along CFG edges and check exits/escapes.
            let mut push_succ = |target: usize, state: &State| {
                let changed = match &mut in_state[target] {
                    Some(existing) => existing.join_from(state),
                    None => {
                        in_state[target] = Some(*state);
                        true
                    }
                };
                if changed && !in_queue[target] {
                    in_queue[target] = true;
                    queue.push_back(target);
                }
            };

            match ins.flow_control() {
                FlowControl::Next => {
                    if idx + 1 < n {
                        push_succ(idx + 1, &next_st);
                    } else {
                        *ambiguous_mask |= next_st.any_tls_mask();
                    }
                }
                FlowControl::Call | FlowControl::IndirectCall => {
                    // Already checked volatile escape & cleared volatiles in `apply_transfer`.
                    if idx + 1 < n {
                        push_succ(idx + 1, &next_st);
                    } else {
                        *ambiguous_mask |= next_st.any_tls_mask();
                    }
                }
                FlowControl::UnconditionalBranch => {
                    if let Some(target) = direct_branch_target(ins)
                        && target >= fn_rva as u64
                        && target < fn_end as u64
                        && let Some(&t_idx) = rva_to_idx.get(&(target as u32))
                    {
                        push_succ(t_idx, &next_st);
                    } else {
                        // Tail call or jump outside function: any live TLS pointer escapes.
                        *ambiguous_mask |= next_st.any_tls_mask();
                    }
                }
                FlowControl::ConditionalBranch => {
                    if idx + 1 < n {
                        push_succ(idx + 1, &next_st);
                    } else {
                        *ambiguous_mask |= next_st.any_tls_mask();
                    }
                    if let Some(target) = direct_branch_target(ins)
                        && target >= fn_rva as u64
                        && target < fn_end as u64
                        && let Some(&t_idx) = rva_to_idx.get(&(target as u32))
                    {
                        push_succ(t_idx, &next_st);
                    } else {
                        *ambiguous_mask |= next_st.any_tls_mask();
                    }
                }
                FlowControl::Return => {
                    // Any TLS array pointer live at `ret` escapes to caller.
                    *ambiguous_mask |= next_st.any_tls_mask();
                }
                FlowControl::IndirectBranch => {
                    // Switch table or tail indirect jump: any live TLS pointer escapes.
                    *ambiguous_mask |= next_st.any_tls_mask();
                }
                FlowControl::Interrupt | FlowControl::Exception => {
                    // Non-returning trap (`ud2`, `int3`, `__fastfail`).
                }
                FlowControl::XbeginXabortXend => {
                    *ambiguous_mask |= next_st.any_tls_mask();
                }
            }
        }
        false
    };

    let mut budget_exceeded = run_worklist(
        &mut in_state,
        &mut queue,
        &mut in_queue,
        &mut scaled_mask,
        &mut unscaled_mask,
        &mut ambiguous_mask,
    );

    // If any site was in a cold block unreachable from index 0 (e.g., jump table
    // target or SEH catchlet), seed it directly and analyze forward from it so
    // it is NEVER silently misclassified as dead!
    if !budget_exceeded {
        let mut seeded_cold = false;
        for (&ins_idx, _) in site_at {
            if in_state[ins_idx].is_none() {
                in_state[ins_idx] = Some(State::entry());
                queue.push_back(ins_idx);
                in_queue[ins_idx] = true;
                seeded_cold = true;
            }
        }
        if seeded_cold {
            budget_exceeded = run_worklist(
                &mut in_state,
                &mut queue,
                &mut in_queue,
                &mut scaled_mask,
                &mut unscaled_mask,
                &mut ambiguous_mask,
            );
        }
    }

    let mut kinds = Vec::with_capacity(num_sites);
    for s in 0..num_sites {
        let bit = 1u64 << s;
        if budget_exceeded || (ambiguous_mask & bit) != 0 {
            kinds.push(SiteKind::Ambiguous);
        } else {
            let scaled = (scaled_mask & bit) != 0;
            let unscaled = (unscaled_mask & bit) != 0;
            match (scaled, unscaled) {
                (true, false) => kinds.push(SiteKind::KeepNative),
                (false, true) => kinds.push(SiteKind::RewriteThunk),
                (false, false) => kinds.push(SiteKind::KeepNative), // dead load, overwritten before use
                (true, true) => kinds.push(SiteKind::Ambiguous),    // mixed scaled + unscaled
            }
        }
    }
    (kinds, budget_exceeded)
}

/// Checks whether `ins` is a full-width (32- or 64-bit) zeroing idiom
/// (`xor r32/r64, r32/r64` or `sub r32/r64, r32/r64`) that unconditionally
/// clears all 64 bits of `r` without semantically depending on its prior value.
fn is_zeroing_idiom(ins: &Instruction) -> bool {
    matches!(ins.mnemonic(), Mnemonic::Xor | Mnemonic::Sub)
        && ins.op_count() == 2
        && ins.op0_kind() == OpKind::Register
        && ins.op1_kind() == OpKind::Register
        && ins.op0_register() == ins.op1_register()
        && ins.op0_register().size() >= 4
}

/// Checks whether `ins` is a pure 64-bit register copy (`mov r64, r64` or
/// `lea r64, [r64]` with disp==0, no index). Returns `Some((dst, src))`.
fn is_tls_copy(ins: &Instruction) -> Option<(usize, usize)> {
    if ins.code() == Code::Mov_r64_rm64 || ins.code() == Code::Mov_rm64_r64 {
        if ins.op0_kind() == OpKind::Register && ins.op1_kind() == OpKind::Register {
            return Some((gpr_index(ins.op0_register())? as usize, gpr_index(ins.op1_register())? as usize));
        }
    }
    if ins.mnemonic() == Mnemonic::Lea
        && ins.op0_kind() == OpKind::Register
        && ins.op0_register().size() == 8
        && ins.op1_kind() == OpKind::Memory
        && ins.memory_base() != Register::None
        && ins.memory_index() == Register::None
        && ins.memory_displacement64() == 0
    {
        return Some((gpr_index(ins.op0_register())? as usize, gpr_index(ins.memory_base())? as usize));
    }
    None
}

/// Checks all reads of registers carrying `TlsReg != NonTls` in `ins`.
fn check_reads(
    ins: &Instruction,
    info: &iced_x86::InstructionInfo,
    st: &State,
    scaled_mask: &mut u64,
    unscaled_mask: &mut u64,
    ambiguous_mask: &mut u64,
) {
    if is_zeroing_idiom(ins) {
        return;
    }
    // Pure 64-bit register copy simply propagates provenance (checked at consumer).
    if is_tls_copy(ins).is_some() {
        return;
    }

    // Collect which GPRs are read as memory base vs memory index vs other (value/implicit).
    let has_mem = (0..ins.op_count()).any(|k| ins.op_kind(k) == OpKind::Memory);
    let mem_base = if has_mem {
        gpr_index(ins.memory_base()).map(usize::from)
    } else {
        None
    };
    let mem_index = if has_mem {
        gpr_index(ins.memory_index()).map(usize::from)
    } else {
        None
    };

    let mut read_regs_mask = 0u16;
    for ur in info.used_registers() {
        if is_read_access(ur.access())
            && let Some(r) = gpr_index(ur.register())
        {
            read_regs_mask |= 1u16 << r;
        }
    }

    // Check if any register is read as a non-memory-base operand (register operand
    // read or implicit read other than `mem_base`).
    let mut non_base_read_mask = 0u16;
    for k in 0..ins.op_count() {
        if ins.op_kind(k) == OpKind::Register && is_read_access(info.op_access(k)) {
            if let Some(r) = gpr_index(ins.op_register(k)) {
                non_base_read_mask |= 1u16 << r;
            }
        }
    }
    if let Some(mi) = mem_index {
        non_base_read_mask |= 1u16 << mi;
    }
    // Also catch implicit reads (e.g., `cmpxchg`, `stosq`, `mul`, `div`, `push`).
    let mut explicit_mem_only = 0u16;
    if let Some(mb) = mem_base {
        explicit_mem_only |= 1u16 << mb;
    }
    if let Some(mi) = mem_index {
        explicit_mem_only |= 1u16 << mi;
    }
    for k in 0..ins.op_count() {
        if ins.op_kind(k) == OpKind::Register
            && let Some(r) = gpr_index(ins.op_register(k))
        {
            explicit_mem_only |= 1u16 << r;
        }
    }
    let implicit_reads = read_regs_mask & !explicit_mem_only;
    non_base_read_mask |= implicit_reads;

    for r in 0..16usize {
        if (read_regs_mask & (1u16 << r)) == 0 {
            continue;
        }
        let tls_val = st.tls[r];
        let mask = tls_val.mask();
        if mask == 0 {
            continue;
        }
        // If this register is Mixed (holds non-TLS on another path), conservatively
        // mark ambiguous on any read.
        if matches!(tls_val, TlsReg::Mixed(_)) {
            *ambiguous_mask |= mask;
            continue;
        }
        // If `r` is read as a value, index, or implicit register -> escapes / unsupported.
        if (non_base_read_mask & (1u16 << r)) != 0 || mem_base != Some(r) {
            *ambiguous_mask |= mask;
            continue;
        }
        // Must be plain DS-segment memory access with zero displacement.
        let default_seg = ins.segment_prefix() == Register::None || ins.segment_prefix() == Register::DS;
        if !default_seg || ins.memory_displacement64() != 0 {
            *ambiguous_mask |= mask;
            continue;
        }
        match mem_index {
            None => {
                // Unscaled `[rA]`: `LEA` with disp==0 was already handled as a copy above.
                if ins.mnemonic() == Mnemonic::Lea {
                    *ambiguous_mask |= mask;
                } else {
                    *unscaled_mask |= mask;
                }
            }
            Some(idx_reg) => {
                let scale = ins.memory_index_scale();
                let is_scaled_tls_idx = (scale == 8 && st.idx[idx_reg] == IdxReg::TlsIndex)
                    || (scale == 1 && st.idx[idx_reg] == IdxReg::TlsIndexScaled8);
                if is_scaled_tls_idx {
                    *scaled_mask |= mask;
                } else {
                    *ambiguous_mask |= mask;
                }
            }
        }
    }
}

/// Applies the abstract transfer function of `ins` to `st`, returning the
/// post-instruction state.
fn apply_transfer(
    ins: &Instruction,
    info: &iced_x86::InstructionInfo,
    st: &mut State,
    site_here: Option<u8>,
    tls_index_rva: Option<u32>,
    ambiguous_mask: &mut u64,
) -> State {
    let mut next = *st;

    // Calls: any TLS pointer in a volatile (caller-saved / arg) register could be
    // passed to the callee -> mark ambiguous, and clobber all volatile regs.
    if matches!(ins.flow_control(), FlowControl::Call | FlowControl::IndirectCall) {
        for &vr in &VOLATILE_GPRS {
            *ambiguous_mask |= next.tls[vr].mask();
            next.tls[vr] = TlsReg::NonTls;
            next.idx[vr] = IdxReg::Unknown;
        }
        return next;
    }

    // 1. This instruction is a `mov rA, gs:[0x58]` site.
    if let Some(s) = site_here {
        if let Some(dst) = gpr_index(ins.op0_register()) {
            let d = dst as usize;
            next.tls[d] = TlsReg::Sites(1u64 << s);
            next.idx[d] = IdxReg::Unknown;
        }
        return next;
    }

    // 2. Full-width zeroing idiom (`xor r32/r64, r32/r64` or `sub r32/r64, r32/r64`).
    if is_zeroing_idiom(ins) {
        if let Some(dst) = gpr_index(ins.op0_register()) {
            let d = dst as usize;
            next.tls[d] = TlsReg::NonTls;
            next.idx[d] = IdxReg::Unknown;
        }
        return next;
    }

    // 3. Pure 64-bit register copy (`mov r64, r64` or `lea r64, [r64]`).
    if let Some((dst, src)) = is_tls_copy(ins) {
        next.tls[dst] = st.tls[src];
        next.idx[dst] = st.idx[src];
        return next;
    }

    // 4. Load of `_tls_index` via RIP-relative memory operand (`mov`/`movsxd`/`movzx`).
    if let Some(target_rva) = tls_index_rva
        && ins.op_count() == 2
        && ins.op0_kind() == OpKind::Register
        && ins.op0_register().size() >= 4
        && ins.op1_kind() == OpKind::Memory
        && ins.is_ip_rel_memory_operand()
        && ins.ip_rel_memory_address() == target_rva as u64
        && matches!(ins.mnemonic(), Mnemonic::Mov | Mnemonic::Movsxd | Mnemonic::Movzx)
        && ins.memory_size().size() == 4
        && let Some(dst) = gpr_index(ins.op0_register())
    {
        let d = dst as usize;
        next.tls[d] = TlsReg::NonTls;
        next.idx[d] = IdxReg::TlsIndex;
        return next;
    }

    // 5. `_tls_index` propagation (`mov r32, r32`, `movsxd`, `movzx`, `cdqe`, `shl r, 3`, `lea r, [idx*8]`).
    if let Some((dst, new_idx)) = match_idx_transform(ins, st) {
        next.tls[dst] = TlsReg::NonTls;
        next.idx[dst] = new_idx;
        return next;
    }

    // 6. Generic write handling for every register written (explicitly or implicitly) by `ins`.
    //    Only an unconditional 32-bit (zero-extending) or 64-bit `OpAccess::Write`
    //    cleanly overwrites all 64 bits and kills `TlsReg` to `NonTls`.
    //    Any conditional write (`CondWrite`, `ReadCondWrite`), partial 8/16-bit write
    //    (`size < 4`), or in-place RMW (`ReadWrite`) does NOT unconditionally kill a
    //    live TLS pointer: record it as ambiguous so the site never degenerates to
    //    dead `KeepNative`, and invalidate `IdxReg`.
    for ur in info.used_registers() {
        let access = ur.access();
        if !is_write_access(access) {
            continue;
        }
        let Some(r) = gpr_index(ur.register()) else {
            continue;
        };
        let r = r as usize;
        if is_unconditional_full_write(access, ur.register()) {
            next.tls[r] = TlsReg::NonTls;
            next.idx[r] = IdxReg::Unknown;
        } else {
            let mask = st.tls[r].mask();
            if mask != 0 {
                *ambiguous_mask |= mask;
                next.tls[r] = TlsReg::Mixed(mask);
            }
            next.idx[r] = IdxReg::Unknown;
        }
    }
    next
}

/// Detects simple transformations preserving or scaling `IdxReg::TlsIndex`.
fn match_idx_transform(ins: &Instruction, st: &State) -> Option<(usize, IdxReg)> {
    match ins.mnemonic() {
        Mnemonic::Cdqe => {
            if st.idx[0] == IdxReg::TlsIndex {
                return Some((0, IdxReg::TlsIndex));
            }
        }
        Mnemonic::Mov | Mnemonic::Movsxd | Mnemonic::Movzx
            if ins.op_count() == 2
                && ins.op0_kind() == OpKind::Register
                && ins.op1_kind() == OpKind::Register
                && ins.op0_register().size() >= 4
                && ins.op1_register().size() >= 4 =>
        {
            let dst = gpr_index(ins.op0_register())? as usize;
            let src = gpr_index(ins.op1_register())? as usize;
            if st.idx[src] == IdxReg::TlsIndex {
                return Some((dst, IdxReg::TlsIndex));
            }
            if st.idx[src] == IdxReg::TlsIndexScaled8 && ins.op0_register().size() == 8 && ins.op1_register().size() == 8 {
                return Some((dst, IdxReg::TlsIndexScaled8));
            }
        }
        Mnemonic::Shl
            if ins.op_count() == 2
                && ins.op0_kind() == OpKind::Register
                && ins.op0_register().size() == 8
                && matches!(ins.op1_kind(), OpKind::Immediate8 | OpKind::Immediate8to64)
                && ins.immediate8() == 3 =>
        {
            let dst = gpr_index(ins.op0_register())? as usize;
            if st.idx[dst] == IdxReg::TlsIndex {
                return Some((dst, IdxReg::TlsIndexScaled8));
            }
        }
        Mnemonic::Lea
            if ins.op_count() == 2
                && ins.op0_kind() == OpKind::Register
                && ins.op0_register().size() == 8
                && ins.op1_kind() == OpKind::Memory
                && ins.memory_base() == Register::None
                && ins.memory_index() != Register::None
                && ins.memory_index_scale() == 8
                && ins.memory_displacement64() == 0 =>
        {
            let dst = gpr_index(ins.op0_register())? as usize;
            let src = gpr_index(ins.memory_index())? as usize;
            if st.idx[src] == IdxReg::TlsIndex {
                return Some((dst, IdxReg::TlsIndexScaled8));
            }
        }
        _ => {}
    }
    None
}

#[inline]
fn is_read_access(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Read | OpAccess::CondRead | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

#[inline]
fn is_write_access(a: OpAccess) -> bool {
    matches!(
        a,
        OpAccess::Write | OpAccess::CondWrite | OpAccess::ReadWrite | OpAccess::ReadCondWrite
    )
}

/// Returns `true` only when `access` unconditionally overwrites all 64 bits of
/// `reg` (a 64-bit `Write`, or a 32-bit `Write` which zero-extends to 64 bits
/// on x86-64). Excludes conditional writes (`cmovcc`, `cmpxchg`), in-place
/// read-modify-writes, and 8/16-bit partial sub-register writes.
#[inline]
fn is_unconditional_full_write(a: OpAccess, reg: Register) -> bool {
    a == OpAccess::Write && reg.size() >= 4
}

#[inline]
fn direct_branch_target(ins: &Instruction) -> Option<u64> {
    if matches!(
        ins.flow_control(),
        FlowControl::UnconditionalBranch | FlowControl::ConditionalBranch
    ) && matches!(
        ins.op0_kind(),
        OpKind::NearBranch16 | OpKind::NearBranch32 | OpKind::NearBranch64
    ) {
        Some(ins.near_branch_target())
    } else {
        None
    }
}

/// Maps any x86-64 GPR (8/16/32/64-bit sub-register) to its canonical `0..16` index.
#[inline]
fn gpr_index(reg: Register) -> Option<u8> {
    match reg.full_register() {
        Register::RAX => Some(0),
        Register::RCX => Some(1),
        Register::RDX => Some(2),
        Register::RBX => Some(3),
        Register::RSP => Some(4),
        Register::RBP => Some(5),
        Register::RSI => Some(6),
        Register::RDI => Some(7),
        Register::R8 => Some(8),
        Register::R9 => Some(9),
        Register::R10 => Some(10),
        Register::R11 => Some(11),
        Register::R12 => Some(12),
        Register::R13 => Some(13),
        Register::R14 => Some(14),
        Register::R15 => Some(15),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TLS_IDX_RVA: u32 = 0x0002_0000;
    const TEXT_RVA: u32 = 0x0000_1000;

    /// Helper: emits `mov eax, dword ptr [rip + disp32]` targeting `TLS_IDX_RVA`
    /// when placed at `ins_rva`.
    fn mov_eax_tls_index(ins_rva: u32) -> [u8; 6] {
        let disp = (TLS_IDX_RVA as i64 - (ins_rva as i64 + 6)) as i32;
        let d = disp.to_le_bytes();
        [0x8B, 0x05, d[0], d[1], d[2], d[3]]
    }

    /// Helper: emits `mov ecx, dword ptr [rip + disp32]` targeting `TLS_IDX_RVA`.
    fn mov_ecx_tls_index(ins_rva: u32) -> [u8; 6] {
        let disp = (TLS_IDX_RVA as i64 - (ins_rva as i64 + 6)) as i32;
        let d = disp.to_le_bytes();
        [0x8B, 0x0D, d[0], d[1], d[2], d[3]]
    }

    /// `mov rax, gs:[0x58]`
    const MOV_RAX_GS58: [u8; 9] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];
    /// `mov rcx, gs:[0x58]`
    const MOV_RCX_GS58: [u8; 9] = [0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0];
    /// `mov rbx, gs:[0x58]`
    const MOV_RBX_GS58: [u8; 9] = [0x65, 0x48, 0x8B, 0x1C, 0x25, 0x58, 0, 0, 0];
    /// `mov r8, gs:[0x58]`
    const MOV_R8_GS58: [u8; 9] = [0x65, 0x4C, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];

    #[test]
    fn scaled_only_function_stays_native_and_keeps_tls_index() {
        // mov eax, [_tls_index]       (6 bytes)
        // mov rcx, gs:[0x58]          (9 bytes)
        // mov rax, [rcx + rax*8]      (4 bytes: 48 8B 04 C1)
        // mov rcx, [rax + 0x10]       (4 bytes: 48 8B 48 10)
        // ret                         (1 byte:  C3)
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]); // mov rax, [rcx + rax*8]
        code.extend_from_slice(&[0x48, 0x8B, 0x48, 0x10]); // mov rcx, [rax + 0x10]
        code.push(0xC3); // ret

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.sites.len(), 1);
        assert_eq!(plan.native_scaled, 1);
        assert_eq!(plan.thunked_unscaled, 0);
        assert_eq!(plan.sites_to_patch(), 0);
        assert!(!plan.zero_tls_index());
    }

    #[test]
    fn unscaled_only_function_rewrites_site_while_keeping_index() {
        // mov rax, gs:[0x58]
        // mov rax, [rax]         (48 8B 00)
        // mov eax, [rax + 0x20]  (8B 40 20)
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&MOV_RAX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
        code.extend_from_slice(&[0x8B, 0x40, 0x20]);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, 0);
        assert_eq!(plan.thunked_unscaled, 1);
        assert_eq!(plan.sites[0].kind, SiteKind::RewriteThunk);
        assert_eq!(plan.sites_to_patch(), 1);
    }

    #[test]
    fn separate_scaled_and_unscaled_functions_coexist_in_keep_index_mode() {
        let mut code = Vec::new();
        // Function 1: scaled
        let f1_start = TEXT_RVA;
        code.extend_from_slice(&mov_ecx_tls_index(f1_start));
        code.extend_from_slice(&MOV_R8_GS58);
        code.extend_from_slice(&[0x49, 0x8B, 0x04, 0xC8]); // mov rax, [r8 + rcx*8]
        code.extend_from_slice(&[0x45, 0x31, 0xC0]);       // xor r8d, r8d (kills r8)
        code.push(0xC3);
        let f1_end = TEXT_RVA + code.len() as u32;

        // Padding
        code.extend_from_slice(&[0xCC; 4]);

        // Function 2: unscaled
        let f2_start = TEXT_RVA + code.len() as u32;
        code.extend_from_slice(&MOV_RAX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
        code.push(0xC3);
        let f2_end = TEXT_RVA + code.len() as u32;

        let pdata = [(f1_start, f1_end), (f2_start, f2_end)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, 1);
        assert_eq!(plan.thunked_unscaled, 1);
        assert_eq!(plan.sites_to_patch(), 1);

        let before_f1 = code[..(f1_end - TEXT_RVA) as usize].to_vec();
        let patched = apply_section_patches(&plan, 0, &mut code, 0x7FF6_0000_1000, 0x7FF6_0010_0000).unwrap();
        assert_eq!(patched, 1);
        // Function 1 untouched!
        assert_eq!(&code[..(f1_end - TEXT_RVA) as usize], &before_f1[..]);
        // Function 2 patched to `call rel32; nop4`!
        let f2_off = (f2_start - TEXT_RVA) as usize;
        assert_eq!(code[f2_off], 0xE8);
        assert_eq!(&code[f2_off + 5..f2_off + 9], &[0x0F, 0x1F, 0x40, 0x00]);
    }

    #[test]
    fn mixed_scaled_and_unscaled_from_same_load_falls_back_safely() {
        // mov eax, [_tls_index]
        // mov rcx, gs:[0x58]
        // mov rdx, [rcx + rax*8]  (scaled!)
        // mov rax, [rcx]          (unscaled from SAME rcx!)
        // xor ecx, ecx
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x14, 0xC1]); // mov rdx, [rcx + rax*8]
        code.extend_from_slice(&[0x48, 0x8B, 0x01]);       // mov rax, [rcx]
        code.extend_from_slice(&[0x31, 0xC9]);             // xor ecx, ecx
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);
    }

    #[test]
    fn escaping_tls_pointer_returned_to_caller_falls_back_safely() {
        // mov rax, gs:[0x58]; ret
        let mut code = Vec::new();
        code.extend_from_slice(&MOV_RAX_GS58);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);
    }

    #[test]
    fn live_volatile_across_call_falls_back_but_callee_saved_survives() {
        // Case A: volatile `rcx` live across `call +0` -> escapes as arg -> fallback
        let mut code_a = Vec::new();
        code_a.extend_from_slice(&MOV_RCX_GS58);
        code_a.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call next
        code_a.extend_from_slice(&[0x48, 0x8B, 0x01]); // mov rax, [rcx]
        code_a.push(0xC3);
        let pdata_a = [(TEXT_RVA, TEXT_RVA + code_a.len() as u32)];
        let plan_a = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_a }],
            Some(&pdata_a),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_a.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));

        // Case B: callee-saved `rbx` survives `call`, then scaled via fresh `_tls_index` load, then popped
        let mut code_b = Vec::new();
        code_b.push(0x53); // push rbx
        code_b.extend_from_slice(&MOV_RBX_GS58);
        code_b.extend_from_slice(&[0xE8, 0, 0, 0, 0]); // call helper
        let idx_rva = TEXT_RVA + code_b.len() as u32;
        code_b.extend_from_slice(&mov_eax_tls_index(idx_rva));
        code_b.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC3]); // mov rax, [rbx + rax*8]
        code_b.push(0x5B); // pop rbx (kills rbx!)
        code_b.push(0xC3);
        let pdata_b = [(TEXT_RVA, TEXT_RVA + code_b.len() as u32)];
        let plan_b = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_b }],
            Some(&pdata_b),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_b.mode, PatchMode::KeepIndex);
        assert_eq!(plan_b.native_scaled, 1);
    }

    #[test]
    fn false_byte_pattern_inside_immediate_is_never_patched() {
        // Construct an instruction whose immediate contains `65 48 8B 04 25 58 00 00 00`
        // Split across two `movabs` immediates:
        //   movabs rax, 0x00005825048B4865  (48 B8 65 48 8B 04 25 58 00 00)
        //   add al, 0                       (04 00)  <-- byte 0 completes 00!
        // A naive byte scanner matches `code[2..11]` and corrupts `movabs`!
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0xB8, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00]);
        code.extend_from_slice(&[0x00, 0xC0]); // add al, al (starts with 0x00!)
        code.push(0xC3);

        // Sanity: the raw 9-byte pattern IS literally inside `code[2..11]`!
        assert_eq!(&code[2..11], &MOV_RAX_GS58);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.sites.len(), 0, "immediate bytes must never be mistaken for mov r, gs:[0x58]");
    }

    #[test]
    fn interior_branch_target_into_tls_load_triggers_fallback() {
        // jmp +3 (EB 01) -> jumps into byte 1 of MOV_RAX_GS58!
        let mut code = Vec::new();
        code.extend_from_slice(&[0xEB, 0x01]); // jmp $+3 (lands at offset 3, inside MOV_RAX_GS58 at offset 2!)
        code.extend_from_slice(&MOV_RAX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x00]);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::InteriorBranchTarget));
    }

    #[test]
    fn scaled_with_zeroed_index_is_rejected_not_treated_as_keep_native() {
        // xor eax, eax            (31 C0) -- NOT _tls_index!
        // mov rcx, gs:[0x58]
        // mov rax, [rcx + rax*8]  -- effectively slot 0, NOT _tls_index!
        // xor ecx, ecx
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&[0x31, 0xC0]);
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]);
        code.extend_from_slice(&[0x31, 0xC9]);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
    }

    #[test]
    fn leaf_function_in_pdata_gap_is_decoded_and_classified() {
        let mut code = Vec::new();
        // Normal .pdata function (empty ret)
        let f1_start = TEXT_RVA;
        code.push(0xC3);
        let f1_end = TEXT_RVA + code.len() as u32;
        code.extend_from_slice(&[0xCC; 3]);
        // Leaf function NOT in .pdata: scaled TLS load
        let leaf_rva = TEXT_RVA + code.len() as u32;
        code.extend_from_slice(&mov_eax_tls_index(leaf_rva));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]); // mov rax, [rcx + rax*8]
        code.extend_from_slice(&[0x31, 0xC9]);             // xor ecx, ecx
        code.push(0xC3);

        let pdata = [(f1_start, f1_end)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, 1);
    }

    #[test]
    fn shl_3_scaled_index_form_is_recognized() {
        // mov eax, [_tls_index]
        // shl rax, 3                 (48 C1 E0 03)
        // mov rcx, gs:[0x58]
        // mov rax, [rcx + rax]       (48 8B 04 01)
        // xor ecx, ecx
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&[0x48, 0xC1, 0xE0, 0x03]); // shl rax, 3
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0x01]); // mov rax, [rcx + rax]
        code.extend_from_slice(&[0x31, 0xC9]);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, 1);
    }

    #[test]
    fn missing_pdata_forces_safe_fallback_still_decoding_instructions() {
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]);
        code.extend_from_slice(&[0x31, 0xC9]);
        code.push(0xC3);

        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            None,
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::MissingOrMalformedPdata));
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);
    }

    #[test]
    fn register_copy_preserves_scaled_and_unscaled_classification() {
        // Scaled via register copy:
        // mov eax, [_tls_index]
        // mov rcx, gs:[0x58]
        // mov rdx, rcx            (48 89 CA)
        // xor ecx, ecx            (31 C9)
        // mov rax, [rdx + rax*8]  (48 8B 04 C2)
        // xor edx, edx            (31 D2)
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x89, 0xCA]);       // mov rdx, rcx
        code.extend_from_slice(&[0x31, 0xC9]);             // xor ecx, ecx
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC2]); // mov rax, [rdx + rax*8]
        code.extend_from_slice(&[0x31, 0xD2]);             // xor edx, edx
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, 1);
        assert_eq!(plan.thunked_unscaled, 0);
    }

    #[test]
    fn diamond_cfg_merging_tls_and_non_tls_pointer_triggers_safe_fallback() {
        // test rdx, rdx        (48 85 D2)
        // jnz +11              (75 0B) -> skips mov rax, gs:[0x58] + jmp +2
        // mov rax, gs:[0x58]   (9 bytes)
        // jmp +2               (EB 02)
        // mov rax, rdx         (48 89 D0) -- wait 3 bytes -> jnz +11 lands at offset 16
        // merge: mov rax, [rax] (48 8B 00) -- rax is Mixed(NonTls, Site(0))!
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&[0x48, 0x85, 0xD2]); // 0..3: test rdx, rdx
        code.extend_from_slice(&[0x75, 0x0B]);       // 3..5: jnz +11 -> 16
        code.extend_from_slice(&MOV_RAX_GS58);       // 5..14: mov rax, gs:[0x58]
        code.extend_from_slice(&[0xEB, 0x03]);       // 14..16: jmp +3 -> 19
        code.extend_from_slice(&[0x48, 0x89, 0xD0]); // 16..19: mov rax, rdx
        code.extend_from_slice(&[0x48, 0x8B, 0x00]); // 19..22: mov rax, [rax]
        code.push(0xC3);                             // 22..23: ret

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
    }

    #[test]
    fn overlapping_pdata_forces_safe_fallback() {
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]);
        code.extend_from_slice(&[0x31, 0xC9]);
        code.push(0xC3);

        let end = TEXT_RVA + code.len() as u32;
        let pdata = [(TEXT_RVA, end), (TEXT_RVA + 6, end)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::OverlappingPdata));
    }

    #[test]
    fn apply_section_patches_bails_without_partial_writes_when_out_of_reach() {
        let mut code = Vec::new();
        code.extend_from_slice(&MOV_RAX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x00]);
        code.push(0xC3);
        let before = code.clone();

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.sites_to_patch(), 1);
        let err = apply_section_patches(&plan, 0, &mut code, 0x7FF6_8000_0000, 0x01A0_0000_0000).unwrap_err();
        assert!(err.contains("rel32"), "{err}");
        assert_eq!(code, before, "no bytes may be modified on bail");
    }

    #[test]
    fn synthetic_corpus_benchmark_measures_thunk_elision_and_speed() {
        use std::time::Instant;

        // Build a realistic 12,000-function x86-64 `.text` corpus:
        // - 50% non-TLS functions (including false-REX immediate traps)
        // - 45% MSVC-style scaled TLS functions (`mov eax, [_tls_index]; mov rcx, gs:[0x58]; mov rax, [rcx + rax*8]`)
        // -  5% console-style unscaled TLS functions (`mov rax, gs:[0x58]; mov rax, [rax]`)
        let mut code = Vec::with_capacity(512 * 1024);
        let mut pdata = Vec::with_capacity(12_000);
        let mut expected_scaled = 0usize;
        let mut expected_unscaled = 0usize;

        for i in 0..12_000usize {
            let f_start = TEXT_RVA + code.len() as u32;
            match i % 20 {
                0..=9 => {
                    // Non-TLS function with embedded false byte pattern every 5th function.
                    if i % 10 == 0 {
                        code.extend_from_slice(&[0x48, 0xB8, 0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0x00, 0x00]);
                        code.extend_from_slice(&[0x00, 0xC0, 0xC3]);
                    } else {
                        code.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28, 0x31, 0xC0, 0x48, 0x83, 0xC4, 0x28, 0xC3]);
                    }
                }
                10..=18 => {
                    // Scaled TLS function
                    code.extend_from_slice(&mov_eax_tls_index(f_start));
                    code.extend_from_slice(&MOV_RCX_GS58);
                    code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]); // mov rax, [rcx + rax*8]
                    code.extend_from_slice(&[0x31, 0xC9]);             // xor ecx, ecx
                    code.push(0xC3);
                    expected_scaled += 1;
                }
                _ => {
                    // Unscaled TLS function
                    code.extend_from_slice(&MOV_RAX_GS58);
                    code.extend_from_slice(&[0x48, 0x8B, 0x00]); // mov rax, [rax]
                    code.push(0xC3);
                    expected_unscaled += 1;
                }
            }
            let f_end = TEXT_RVA + code.len() as u32;
            pdata.push((f_start, f_end));
            code.push(0xCC);
        }

        let t0 = Instant::now();
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        let elapsed = t0.elapsed();

        assert_eq!(plan.mode, PatchMode::KeepIndex);
        assert_eq!(plan.native_scaled, expected_scaled);
        assert_eq!(plan.thunked_unscaled, expected_unscaled);
        assert_eq!(plan.ambiguous, 0);
        let total = expected_scaled + expected_unscaled;
        let elided_pct = (plan.native_scaled as f64) * 100.0 / (total as f64);
        assert!((elided_pct - 90.0).abs() < 0.1, "expected 90% elision, got {elided_pct:.2}%");
        eprintln!(
            "[TLS BENCH] 12,000 funcs ({} KiB .text): analyzed in {:.2} ms | total_sites={} | native_scaled={} ({:.1}% thunks elided) | thunked_unscaled={} | false_pattern_hits=0",
            code.len() / 1024,
            elapsed.as_secs_f64() * 1000.0,
            total,
            plan.native_scaled,
            elided_pct,
            plan.thunked_unscaled,
        );
    }

    #[test]
    fn cmovcc_on_tls_base_triggers_fallback_never_keep_native() {
        // mov rcx, gs:[0x58]
        // cmovnz rcx, r8         (49 0F 45 C8) -- CondWrite does NOT kill rcx!
        // mov rax, [rcx]         (48 8B 01)
        // ret
        let mut code = Vec::new();
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x49, 0x0F, 0x45, 0xC8]); // cmovnz rcx, r8
        code.extend_from_slice(&[0x48, 0x8B, 0x01]);       // mov rax, [rcx]
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
        assert_eq!(plan.sites.len(), 1);
        assert_eq!(plan.sites[0].kind, SiteKind::Ambiguous);
        assert_eq!(plan.native_scaled, 0);
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);

        // Even if `rcx` is immediately killed after `cmovnz` (no later use),
        // `cmovnz` itself must still mark the TLS site ambiguous, never dead `KeepNative`.
        let mut code_dead = Vec::new();
        code_dead.extend_from_slice(&MOV_RCX_GS58);
        code_dead.extend_from_slice(&[0x49, 0x0F, 0x45, 0xC8]); // cmovnz rcx, r8
        code_dead.extend_from_slice(&[0x31, 0xC9]);             // xor ecx, ecx
        code_dead.push(0xC3);

        let pdata_dead = [(TEXT_RVA, TEXT_RVA + code_dead.len() as u32)];
        let plan_dead = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_dead }],
            Some(&pdata_dead),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_dead.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
        assert_eq!(plan_dead.sites[0].kind, SiteKind::Ambiguous);
    }

    #[test]
    fn partial_8_and_16_bit_writes_on_tls_base_trigger_fallback_never_keep_native() {
        let cases: &[(&str, &[u8])] = &[
            ("mov cl, 0", &[0xB1, 0x00]),
            ("mov ch, 0", &[0xB5, 0x00]),
            ("mov cx, 0", &[0x66, 0xB9, 0x00, 0x00]),
            ("setz cl", &[0x0F, 0x94, 0xC1]),
            ("xor cl, cl", &[0x30, 0xC9]),
        ];
        for &(name, partial_write) in cases {
            // mov rcx, gs:[0x58]
            // <partial_write>      -- leaves upper 48/56 bits of rcx intact!
            // mov rax, [rcx]
            // ret
            let mut code = Vec::new();
            code.extend_from_slice(&MOV_RCX_GS58);
            code.extend_from_slice(partial_write);
            code.extend_from_slice(&[0x48, 0x8B, 0x01]);
            code.push(0xC3);

            let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
            let plan = analyze_image(
                &[ExecSection { rva: TEXT_RVA, bytes: &code }],
                Some(&pdata),
                Some(TLS_IDX_RVA),
            );
            assert_eq!(
                plan.mode,
                PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite),
                "case `{name}` must trigger FallbackZeroIndex, not KeepNative"
            );
            assert_eq!(plan.sites.len(), 1, "case `{name}`");
            assert_eq!(plan.sites[0].kind, SiteKind::Ambiguous, "case `{name}`");
            assert_eq!(plan.native_scaled, 0, "case `{name}`");
            assert!(plan.zero_tls_index(), "case `{name}`");
            assert_eq!(plan.sites_to_patch(), 1, "case `{name}`");
        }
    }

    #[test]
    fn cmovcc_and_partial_write_invalidate_tls_index_provenance() {
        let cases: &[(&str, &[u8])] = &[
            ("cmovnz eax, r8d", &[0x41, 0x0F, 0x45, 0xC0]),
            ("mov al, 0", &[0xB0, 0x00]),
        ];
        for &(name, corrupt_idx) in cases {
            // mov eax, [_tls_index]
            // <corrupt_idx>
            // mov rcx, gs:[0x58]
            // mov rax, [rcx + rax*8]  -- rax is NO LONGER provably `_tls_index`!
            // xor ecx, ecx
            // ret
            let mut code = Vec::new();
            code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
            code.extend_from_slice(corrupt_idx);
            code.extend_from_slice(&MOV_RCX_GS58);
            code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]);
            code.extend_from_slice(&[0x31, 0xC9]);
            code.push(0xC3);

            let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
            let plan = analyze_image(
                &[ExecSection { rva: TEXT_RVA, bytes: &code }],
                Some(&pdata),
                Some(TLS_IDX_RVA),
            );
            assert_eq!(
                plan.mode,
                PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite),
                "case `{name}` must invalidate IdxReg"
            );
        }
    }

    #[test]
    fn rmw_and_implicit_write_instructions_never_falsely_kill_tls_base() {
        // xchg rcx, r8 (49 87 C8)
        let mut code_xchg = Vec::new();
        code_xchg.extend_from_slice(&MOV_RCX_GS58);
        code_xchg.extend_from_slice(&[0x49, 0x87, 0xC8]); // xchg rcx, r8
        code_xchg.extend_from_slice(&[0x31, 0xC9]);       // xor ecx, ecx
        code_xchg.extend_from_slice(&[0x45, 0x31, 0xC0]); // xor r8d, r8d
        code_xchg.push(0xC3);
        let pdata_xchg = [(TEXT_RVA, TEXT_RVA + code_xchg.len() as u32)];
        let plan_xchg = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_xchg }],
            Some(&pdata_xchg),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_xchg.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));

        // cmpxchg rdx, r8 (4C 0F B1 C2) implicitly ReadCondWrites rax
        let mut code_cmpxchg = Vec::new();
        code_cmpxchg.extend_from_slice(&MOV_RAX_GS58);
        code_cmpxchg.extend_from_slice(&[0x4C, 0x0F, 0xB1, 0xC2]); // cmpxchg rdx, r8
        code_cmpxchg.extend_from_slice(&[0x31, 0xC0]);             // xor eax, eax
        code_cmpxchg.push(0xC3);
        let pdata_cmpxchg = [(TEXT_RVA, TEXT_RVA + code_cmpxchg.len() as u32)];
        let plan_cmpxchg = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_cmpxchg }],
            Some(&pdata_cmpxchg),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_cmpxchg.mode, PatchMode::FallbackZeroIndex(FallbackReason::AmbiguousSite));
    }

    #[test]
    fn immediate_containing_0xcc_does_not_desync_decoder_in_gap_or_missing_pdata() {
        // movabs rdx, 0x0000_0000_00CC_0000  (48 BA 00 00 CC 00 00 00 00 00)
        // mov rax, gs:[0x58]                 (9 bytes at offset +10)
        // mov rax, [rax]                     (48 8B 00)
        // ret                                (C3)
        let movabs_with_cc = [0x48, 0xBA, 0x00, 0x00, 0xCC, 0x00, 0x00, 0x00, 0x00, 0x00];

        // Case A: pdata = None (whole section decoded via gap path).
        let mut code_a = Vec::new();
        code_a.extend_from_slice(&movabs_with_cc);
        let site_off_a = code_a.len();
        code_a.extend_from_slice(&MOV_RAX_GS58);
        code_a.extend_from_slice(&[0x48, 0x8B, 0x00]);
        code_a.push(0xC3);

        let plan_a = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_a }],
            None,
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_a.mode, PatchMode::FallbackZeroIndex(FallbackReason::MissingOrMalformedPdata));
        assert_eq!(plan_a.sites.len(), 1, "0xCC inside movabs immediate must not desync decoder");
        assert_eq!(plan_a.sites[0].rva, TEXT_RVA + site_off_a as u32);
        assert_eq!(plan_a.sites_to_patch(), 1);

        // Case B: inside a `.pdata` gap after a normal `.pdata` function + `0xCC` padding.
        let mut code_b = Vec::new();
        let f1_start = TEXT_RVA;
        code_b.push(0xC3); // ret
        let f1_end = TEXT_RVA + code_b.len() as u32;
        code_b.extend_from_slice(&[0xCC; 3]); // real int3 padding
        code_b.extend_from_slice(&movabs_with_cc);
        let site_off_b = code_b.len();
        code_b.extend_from_slice(&MOV_RAX_GS58);
        code_b.extend_from_slice(&[0x48, 0x8B, 0x00]);
        code_b.push(0xC3);

        let pdata_b = [(f1_start, f1_end)];
        let plan_b = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code_b }],
            Some(&pdata_b),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(plan_b.mode, PatchMode::KeepIndex);
        assert_eq!(plan_b.sites.len(), 1, "0xCC inside movabs immediate in gap must not desync decoder");
        assert_eq!(plan_b.sites[0].rva, TEXT_RVA + site_off_b as u32);
        assert_eq!(plan_b.sites[0].kind, SiteKind::RewriteThunk);
        assert_eq!(plan_b.sites_to_patch(), 1);
    }

    #[test]
    fn invalid_instruction_before_tls_load_resyncs_by_one_byte_and_triggers_fallback() {
        // nop                    (90)
        // 0x06                   (invalid in 64-bit mode)
        // mov rax, gs:[0x58]     (9 bytes starting right at offset 2!)
        // mov rax, [rax]         (48 8B 00)
        // ret                    (C3)
        let mut code = Vec::new();
        code.push(0x90);
        code.push(0x06);
        let site_off = code.len();
        code.extend_from_slice(&MOV_RAX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x00]);
        code.push(0xC3);

        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(
            plan.mode,
            PatchMode::FallbackZeroIndex(FallbackReason::InvalidInstructionInFunction)
        );
        assert_eq!(plan.sites.len(), 1, "1-byte resync must find mov rax, gs:[0x58] right after invalid byte");
        assert_eq!(plan.sites[0].rva, TEXT_RVA + site_off as u32);
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);
    }

    #[test]
    fn invalid_instruction_with_empty_local_sites_still_triggers_fallback() {
        // 0x06 (invalid in 64-bit mode) followed by `mov eax, 0x00000065` (B8 65 00 00 00) + ret.
        // Contains `0x65` (so function is decoded), has an invalid byte, and finds 0 local sites.
        // `had_invalid` must be checked BEFORE returning early on `local_sites.is_empty()`.
        let code = [0x06, 0xB8, 0x65, 0x00, 0x00, 0x00, 0xC3];
        let pdata = [(TEXT_RVA, TEXT_RVA + code.len() as u32)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(
            plan.mode,
            PatchMode::FallbackZeroIndex(FallbackReason::InvalidInstructionInFunction)
        );
        assert!(plan.zero_tls_index());
    }

    #[test]
    fn malformed_pdata_entry_triggers_safe_fallback_and_still_finds_sites() {
        let mut code = Vec::new();
        code.extend_from_slice(&mov_eax_tls_index(TEXT_RVA));
        code.extend_from_slice(&MOV_RCX_GS58);
        code.extend_from_slice(&[0x48, 0x8B, 0x04, 0xC1]);
        code.extend_from_slice(&[0x31, 0xC9]);
        code.push(0xC3);

        let end = TEXT_RVA + code.len() as u32;
        // One valid entry plus one malformed entry (begin >= end).
        let pdata = [(TEXT_RVA, end), (end, end)];
        let plan = analyze_image(
            &[ExecSection { rva: TEXT_RVA, bytes: &code }],
            Some(&pdata),
            Some(TLS_IDX_RVA),
        );
        assert_eq!(
            plan.mode,
            PatchMode::FallbackZeroIndex(FallbackReason::MissingOrMalformedPdata)
        );
        assert_eq!(plan.sites.len(), 1);
        assert!(plan.zero_tls_index());
        assert_eq!(plan.sites_to_patch(), 1);
    }
}
