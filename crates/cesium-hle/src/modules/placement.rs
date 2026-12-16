//! Which of the host's processors the title runs on.
//!
//! The console is uniform: eight cores of one kind with two hardware
//! threads each, seven of them the title's, which are the fourteen
//! processors its masks count. The title places its threads by those
//! numbers with `SetThreadGroupAffinity`, its only placement call (the five
//! recording threads share 8 to 12). On the console that only keeps groups
//! of threads apart; it says nothing about which of a host's cores are the
//! better ones, and a host has kinds: cores with a larger shared cache, or
//! cores of a faster class.
//!
//! `CESIUM_CORES` says what is done:
//! - `fast`, the default: the threads that run the title are bound to the
//!   host's better cores ([`better`]), with the layer's threads that do a
//!   frame's work beside them, and the title's masks are not passed on: the
//!   host's scheduler spreads those threads over those cores. Other threads
//!   normally keep the process mask, including writers, watchers, storage,
//!   XMA and the host libraries' threads. During native NVIDIA startup
//!   warmup, background pipeline workers temporarily use separate physical
//!   cores on the larger-L3 X3D cache domain first (spilling onto the
//!   smaller-L3 domain's physical cores only if the pool exceeds the larger
//!   domain) and restore their mask immediately after each warmup compile.
//!   The process itself is not bound: a thread's mask must lie inside its
//!   process's. A new thread starts with its process's mask, not its
//!   creator's (on Windows; Wine's server does the same), so
//!   each thread is bound by itself, before it runs anything of its own:
//!   - the title's main thread first thing (`spawn_main`'s start, [`title_thread`]);
//!   - every thread a title image creates: the title's `CreateThread` is
//!     this module's, which creates it suspended and binds it ([`CreateThread`]);
//!   - the layer's threads that run title code (the task queues' workers,
//!     delayed deliveries and completions, input callbacks, suspend
//!     routines) as each starts ([`title_thread`]);
//!   - the layer's frame threads as each starts (`cesium_gpu::on_frame_thread`).
//!
//!   A mask a title image gives a thread with `SetThreadAffinityMask` (the
//!   video library's, for its own threads: one console processor) is not
//!   passed on either ([`SetThreadAffinityMask`]): it would take the thread
//!   off those cores, or put it on one processor of them.
//!
//!   A thread the card driver starts from the host's own side under Proton
//!   is not a Windows thread: it takes its creator's mask (Linux), which is
//!   all of the process's processors unless a bound thread created it. A host
//!   whose cores are all alike under one cache binds nothing. A CPU whose
//!   fastest cores sit under several third-level caches of one size (a
//!   symmetric multi-CCD part) is not hard-bound by default (binding the title
//!   to one CCD gave more long frames while streaming, #1802, and a 6-core CCD
//!   has fewer than the console's fourteen processors); instead each title and
//!   frame thread gets a soft ideal-processor hint (`SetThreadIdealProcessorEx`,
//!   primary CCD physical cores first, spilling cleanly onto secondary CCDs
//!   without hard oversubscription), and background workers may call
//!   [`background_thread`] to prefer secondary CCDs.
//! - `ccd`: as `fast`, but on a symmetric multi-CCD CPU the title's threads
//!   are hard-bound to the first CCD that holds all of the console's
//!   processors (the placement of #1223, for CPU-bound runs that gain from one
//!   shared cache), falling back to soft ideal-processor locality if no single
//!   CCD holds all fourteen processors.
//! - `title`: the process is not bound, and a mask of console processors is
//!   translated: each console processor is one host core, taken in the
//!   host's order, and the thread may run on every hardware thread of the
//!   cores its mask names. (The call as it was put the five recording
//!   threads on two cores and a half on Windows, which numbers a core's two
//!   hardware threads next to each other: the other hardware thread of a
//!   recording thread's core busy for 76 to 84% of its running time, kernel
//!   traces.) A host that cannot give each console processor
//!   a core of its own gets no placement.
//! - `free`: nothing is bound and no mask is passed on.
#![allow(non_snake_case)]
// Title code calls this through its import table, passing pointers the real
// API would trust.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::cmp::Reverse;
use std::ffi::c_void;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::atomic::{AtomicU64, AtomicUsize};
use std::sync::{Mutex, OnceLock};

use crate::modules::files::host;
use crate::{HleModule, hle_export};

/// `GROUP_AFFINITY`.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct GroupAffinity {
    mask: usize,
    group: u16,
    reserved: [u16; 3],
}

/// `PROCESSOR_NUMBER`.
#[repr(C)]
#[derive(Clone, Copy)]
struct ProcessorNumber {
    group: u16,
    number: u8,
    reserved: u8,
}

/// Processors the console gives a title, numbered from 0.
const CONSOLE_PROCESSORS: usize = 14;

/// Why the host has no core for each console processor.
#[derive(Clone, Copy)]
enum NoCores {
    /// The host would not describe its cores.
    NotTold,
    /// Its processors are in more than one group: a thread's mask names
    /// processors of one group only.
    Groups,
    /// It has this many cores of its fastest kind, fewer than the console
    /// has processors.
    Few(usize),
}

/// The host's cores of its fastest kind in the host's order, as the mask of
/// each core's processors: the first [`CONSOLE_PROCESSORS`] of them, one
/// for each console processor.
fn cores() -> &'static Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    static CORES: OnceLock<Result<[u64; CONSOLE_PROCESSORS], NoCores>> = OnceLock::new();
    CORES.get_or_init(|| {
        let cores = host_cores();
        match &cores {
            Ok(cores) => tracing::info!(
                "thread placement: a console processor is a host core; console processors 0 to {} are the host's \
                 processors {}",
                CONSOLE_PROCESSORS - 1,
                cores.iter().map(|&core| listed(core)).collect::<Vec<_>>().join(", ")
            ),
            Err(why) => tracing::info!(
                "thread placement: the host has no core for each of the console's {CONSOLE_PROCESSORS} processors \
                 ({}); the title's placement of its threads is not passed on",
                match why {
                    NoCores::NotTold => "it would not describe its cores".to_owned(),
                    NoCores::Groups => "its processors are in more than one group".to_owned(),
                    NoCores::Few(cores) => format!("it has {cores} cores of its fastest kind"),
                }
            ),
        }
        cores
    })
}

/// `RelationProcessorCore`.
const CORE: u32 = 0;
/// `RelationCache`.
const CACHE: u32 = 2;

/// The host's description of itself by `relation`
/// (`GetLogicalProcessorInformationEx`): of each entry, its bytes.
fn described(relation: u32) -> Option<Vec<Vec<u8>>> {
    let describe = host!("kernel32.dll", "GetLogicalProcessorInformationEx": extern "system" fn(u32, *mut u8, *mut u32) -> i32);
    let mut len = 0u32;
    describe(relation, std::ptr::null_mut(), &mut len);
    // (In 8-byte words: the entries hold 8-byte masks.)
    let mut words = vec![0u64; (len as usize).div_ceil(8)];
    if len == 0 || describe(relation, words.as_mut_ptr().cast(), &mut len) == 0 {
        return None;
    }
    let bytes: Vec<u8> = words.iter().flat_map(|w| w.to_le_bytes()).take(len as usize).collect();
    let mut entries = Vec::new();
    let mut at = 0;
    while at + 8 <= bytes.len() {
        let size = word(&bytes, at + 4, 4) as usize;
        if size < 8 || at + size > bytes.len() {
            return None;
        }
        if word(&bytes, at, 4) as u32 == relation {
            entries.push(bytes[at..at + size].to_vec());
        }
        at += size;
    }
    Some(entries)
}

/// The `n` bytes of `bytes` at `at` as a number.
fn word(bytes: &[u8], at: usize, n: usize) -> u64 {
    bytes[at..at + n].iter().rev().fold(0u64, |v, &b| v << 8 | u64::from(b))
}

/// The host's cores: of each, its efficiency class and its processors.
fn classed_cores() -> Result<Vec<(u8, u64)>, NoCores> {
    /// A `SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX` of a core with one group:
    /// relationship and size, flags, efficiency class, 20 reserved bytes,
    /// the group count at 30, the group's mask at 32 and its number at 40.
    const ENTRY: usize = 48;
    let mut found = Vec::new();
    for entry in described(CORE).ok_or(NoCores::NotTold)? {
        if entry.len() < ENTRY {
            return Err(NoCores::NotTold);
        }
        if word(&entry, 30, 2) != 1 || word(&entry, 40, 2) != 0 {
            return Err(NoCores::Groups);
        }
        found.push((entry[9], word(&entry, 32, 8)));
    }
    Ok(found)
}

/// The processors under the largest L3 cache(s), restricted to the fastest core class.
///
/// On symmetric multi-CCD CPUs the equally sized L3 domains are unioned (the
/// cores are all alike), unless `one_domain` (`CESIUM_CORES=ccd`): then the
/// lowest-numbered domain is picked when it can provide all console
/// processors; otherwise the union is kept.
fn largest_cache_mask(caches: &[(u64, u64)], fast: u64, one_domain: bool) -> u64 {
    let largest = caches
        .iter()
        .filter(|(_, mask)| *mask & fast != 0)
        .map(|(size, _)| *size)
        .max();
    let Some(largest) = largest else {
        return 0;
    };
    let mut masks: Vec<u64> = caches
        .iter()
        .filter(|(size, mask)| *size == largest && *mask & fast != 0)
        .map(|(_, mask)| *mask & fast)
        .collect();
    masks.sort_unstable();
    masks.dedup();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if one_domain
        && masks.len() > 1
        && let Some(mask) = masks
            .iter()
            .copied()
            .find(|mask| mask.count_ones() >= CONSOLE_PROCESSORS as u32)
    {
        return mask;
    }
    masks.into_iter().fold(0, |all, mask| all | mask)
}

struct Placement {
    title: u64,
    // One sibling per physical core on the larger-L3 X3D domain, then the smaller-L3 domain.
    preload_large: u64,
    preload_small: u64,
}

fn select(cores: &[(u8, u64)], caches: &[(u64, u64)], mode: Mode) -> Option<Placement> {
    if !matches!(mode, Mode::Fast | Mode::Ccd) {
        return None;
    }
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores.iter().filter(|core| core.0 == fastest).fold(0, |all, core| all | core.1);
    let under = largest_cache_mask(caches, fast, mode == Mode::Ccd);
    let title = if under != 0 { under } else { fast };
    let (preload_large, preload_small) = preload_cores(cores, caches).unwrap_or_default();
    Some(Placement { title, preload_large, preload_small })
}

// Only asymmetric two-domain L3 layouts (dual-CCD X3D). During startup warmup
// the title is waiting on pipeline compilation, so nvgpucomp64.dll workers
// benefit from the larger L3 (3D V-Cache) physical cores first and restore
// their affinity mask immediately after each compile.
fn preload_cores(cores: &[(u8, u64)], caches: &[(u64, u64)]) -> Option<(u64, u64)> {
    let &[(a, first), (b, second)] = caches else { return None };
    if a == b || a == 0 || b == 0 || first & second != 0 || first == 0 || second == 0 {
        return None;
    }
    let (large, small) = if a > b { (first, second) } else { (second, first) };
    let mut seen = 0;
    let mut large_cpus = 0;
    let mut small_cpus = 0;
    for &(_, core) in cores {
        let in_large = core & large != 0;
        let in_small = core & small != 0;
        if core == 0
            || core & seen != 0
            || (in_large && core & large != core)
            || (in_small && core & small != core)
            || (in_large && in_small)
        {
            return None;
        }
        seen |= core;
        let first_sibling = core & core.wrapping_neg();
        if in_large {
            large_cpus |= first_sibling;
        } else if in_small {
            small_cpus |= first_sibling;
        }
    }
    (seen == (first | second) && large_cpus != 0).then_some((large_cpus, small_cpus))
}

// GroupCount occupies two formerly reserved bytes. The older layout
// has one GroupMask at the same offset and reports zero in those bytes.
fn single_group_cache(entry: &[u8]) -> bool {
    word(entry, 16, 4) == 0 && word(entry, 38, 2) <= 1
}

/// Summary of the host's L3 cache domains and core classes intersected with
/// the process's allowed processor mask.
#[derive(Clone, Debug, PartialEq, Eq)]
struct CacheTopology {
    /// Hard affinity mask for title/frame threads when strictly narrower than
    /// `allowed` (hybrid faster cores, asymmetric V-Cache CCD, or a symmetric
    /// CCD selected by `CESIUM_CORES=ccd` that covers [`CONSOLE_PROCESSORS`]).
    hard_mask: Option<u64>,
    /// Primary L3 cache domain mask within `allowed` (or `hard_mask` when hard
    /// binding applies).
    primary_mask: u64,
    /// Secondary L3 cache domains within `allowed` outside `primary_mask`, if
    /// the host exposes multiple L3 domains to this process.
    secondary_mask: Option<u64>,
    /// Logical processors ordered domain-by-domain (primary CCD first, then
    /// secondary CCDs) and physical-core-first within each domain (first
    /// hardware thread of every core, then SMT siblings). Populated when
    /// `hard_mask` is `None` and multiple L3 domains exist so title/frame
    /// threads get soft L3 locality without hard oversubscription.
    soft_order: Vec<u8>,
    /// Logical processors in `primary_mask` only (primary L3/CCD physical cores
    /// first, then SMT siblings of that same CCD). Populated only when
    /// `hard_mask` is `None`, multiple L3 domains exist, and at least 8 logical
    /// CPUs are available, so [`hint_primary_domain_thread`] is a no-op on
    /// single-CCD hosts, Intel hybrid hosts with hard P-core affinity, or
    /// `<8`-CPU hosts.
    primary_order: Vec<u8>,
    /// Logical processors in `secondary_mask`, ordered physical-core-first, for
    /// background and isolated audio threads to prefer non-primary L3 domains.
    /// Populated only when multiple L3 domains exist and at least 8 logical
    /// CPUs are available.
    secondary_order: Vec<u8>,
}

/// Distinct non-empty L3 cache domains intersecting `allowed`, ordered by
/// descending cache size then ascending lowest processor index (CCD0 first).
fn l3_domains(caches: &[(u64, u64)], allowed: u64) -> Vec<(u64, u64)> {
    let mut domains: Vec<(u64, u64)> = Vec::new();
    for &(size, mask) in caches {
        let masked = mask & allowed;
        if masked == 0 {
            continue;
        }
        if let Some(existing) = domains.iter_mut().find(|(_, m)| *m == masked) {
            existing.0 = existing.0.max(size);
        } else {
            domains.push((size, masked));
        }
    }
    domains.sort_unstable_by_key(|&(size, mask)| (Reverse(size), mask.trailing_zeros()));
    domains
}

/// Orders logical processors across `domains` in domain order, emitting one
/// hardware thread per physical core before SMT siblings inside each domain.
fn order_processors(domains: &[u64], cores: &[(u8, u64)]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut seen = 0u64;
    for &domain in domains {
        let mut remaining = domain & !seen;
        if remaining == 0 {
            continue;
        }
        let mut core_masks: Vec<u64> = cores
            .iter()
            .filter_map(|&(_, mask)| {
                let m = mask & remaining;
                (m != 0).then_some(m)
            })
            .collect();
        core_masks.sort_unstable_by_key(|m| m.trailing_zeros());
        core_masks.dedup();
        let mut progress = true;
        while progress {
            progress = false;
            for mask in &mut core_masks {
                let avail = *mask & !seen;
                if avail != 0 {
                    let bit = avail.trailing_zeros() as u8;
                    out.push(bit);
                    let flag = 1u64 << bit;
                    seen |= flag;
                    remaining &= !flag;
                    *mask &= !flag;
                    progress = true;
                }
            }
        }
        while remaining != 0 {
            let bit = remaining.trailing_zeros() as u8;
            out.push(bit);
            let flag = 1u64 << bit;
            seen |= flag;
            remaining &= !flag;
        }
    }
    out
}

/// Computes hard/soft placement and primary/secondary L3 masks from core and
/// L3 cache descriptions within `allowed`.
fn build_topology(
    cores: &[(u8, u64)],
    caches: &[(u64, u64)],
    allowed: u64,
    mode: Mode,
) -> Option<CacheTopology> {
    if allowed == 0 || cores.is_empty() {
        return None;
    }
    let placement = select(cores, caches, mode)?;
    let fastest = cores.iter().map(|core| core.0).max()?;
    let fast = cores
        .iter()
        .filter(|core| core.0 == fastest)
        .fold(0u64, |all, core| all | core.1);
    let wanted = placement.title & allowed;
    let hard_mask = (wanted != 0 && wanted != allowed).then_some(wanted);

    let all_domains = l3_domains(caches, allowed);
    let fast_domains: Vec<u64> = l3_domains(caches, fast & allowed)
        .into_iter()
        .map(|(_, mask)| mask)
        .collect();

    let (primary_mask, secondary_mask, secondary_domains) = if let Some(hm) = hard_mask {
        let sec_domains: Vec<u64> = all_domains
            .iter()
            .filter_map(|&(_, mask)| {
                let rem = mask & !hm;
                (rem != 0).then_some(rem)
            })
            .collect();
        let sec = sec_domains.iter().copied().fold(0u64, |all, m| all | m);
        // Only expose `secondary_mask` when multiple distinct L3 domains exist.
        let has_multi_l3 = all_domains.len() > 1 && sec != 0;
        (hm, has_multi_l3.then_some(sec), if has_multi_l3 { sec_domains } else { Vec::new() })
    } else if fast_domains.len() > 1 {
        let primary = fast_domains[0];
        let sec_domains: Vec<u64> = all_domains
            .iter()
            .filter_map(|&(_, mask)| {
                let rem = mask & !primary;
                (rem != 0).then_some(rem)
            })
            .collect();
        let sec = sec_domains.iter().copied().fold(0u64, |all, m| all | m);
        (primary, (sec != 0).then_some(sec), sec_domains)
    } else {
        (allowed, None, Vec::new())
    };

    let soft_order = if hard_mask.is_none() && fast_domains.len() > 1 {
        order_processors(&fast_domains, cores)
    } else {
        Vec::new()
    };
    let primary_order =
        if hard_mask.is_none() && fast_domains.len() > 1 && allowed.count_ones() >= 8 {
            order_processors(&[primary_mask], cores)
        } else {
            Vec::new()
        };
    let secondary_order = if !secondary_domains.is_empty() && allowed.count_ones() >= 8 {
        order_processors(&secondary_domains, cores)
    } else {
        Vec::new()
    };

    Some(CacheTopology {
        hard_mask,
        primary_mask,
        secondary_mask,
        soft_order,
        primary_order,
        secondary_order,
    })
}

/// Read the topology once for both the title and background compiles.
/// Incomplete cache records still allow the title's class-based fallback.
fn better(system: u64, allowed: u64) -> Option<(CacheTopology, Placement)> {
    let cores = classed_cores().ok()?;
    let entries = described(CACHE).unwrap_or_default();
    let mut complete = true;
    let mut caches = Vec::new();
    for entry in entries {
        // Level, size, type and group count precede the first GROUP_AFFINITY.
        if entry.len() < 56 || entry[8] > 3 {
            complete = false;
            continue;
        }
        if entry[8] == 3 {
            if word(&entry, 48, 2) != 0 {
                complete = false;
                continue;
            }
            complete &= single_group_cache(&entry);
            caches.push((word(&entry, 12, 4), word(&entry, 40, 8)));
        }
    }
    let current_mode = mode();
    let mut placement = select(&cores, &caches, current_mode)?;
    if !complete || cores.iter().fold(0, |all, core| all | core.1) != system {
        placement.preload_large = 0;
        placement.preload_small = 0;
    }
    let topo = build_topology(&cores, &caches, allowed, current_mode)?;
    Some((topo, placement))
}

/// What `CESIUM_CORES` asks for (the module's text).
#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Fast,
    /// `fast`, with one CCD picked on a symmetric multi-CCD CPU.
    Ccd,
    Title,
    Free,
}

/// The mode, read when first asked ([`start`]).
fn mode() -> Mode {
    static MODE: OnceLock<Mode> = OnceLock::new();
    *MODE.get_or_init(|| {
        let mode = parse_mode(std::env::var_os("CESIUM_CORES").as_deref());
        if mode == Mode::Free {
            tracing::info!("thread placement: CESIUM_CORES=free; nothing is bound");
        }
        mode
    })
}

/// `CESIUM_CORES` (`fast`, `title` or `free`), as [`cesium_core::switch::word`]
/// reads it: anything else is [`Mode::Fast`].
fn parse_mode(value: Option<&std::ffi::OsStr>) -> Mode {
    match cesium_core::switch::word_in("CESIUM_CORES", value, &["fast", "ccd", "title", "free"]) {
        Some("ccd") => Mode::Ccd,
        Some("title") => Mode::Title,
        Some("free") => Mode::Free,
        _ => Mode::Fast,
    }
}

/// Reads the mode and, in [`Mode::Fast`] / [`Mode::Ccd`], which processors
/// threads are placed on, and has the layer's frame threads placed as they
/// start. Called once, before any title code runs.
pub fn start() {
    if placement_active() {
        cesium_gpu::on_frame_thread(frame_thread);
        cesium_gpu::queue::on_primary_domain_thread(hint_primary_domain_thread);
        cesium_gpu::queue::on_secondary_domain_thread(hint_secondary_domain_thread);
        #[cfg(feature = "diagnostics")]
        cesium_gpu::on_report(report);
    }
}

/// The host's placement topology in [`Mode::Fast`] and [`Mode::Ccd`]; `None`
/// in other modes or when the host does not describe its cores in one group.
fn topology() -> Option<&'static CacheTopology> {
    static TOPOLOGY: OnceLock<Option<CacheTopology>> = OnceLock::new();
    TOPOLOGY
        .get_or_init(|| {
            if matches!(mode(), Mode::Fast | Mode::Ccd) {
                chosen_topology()
            } else {
                None
            }
        })
        .as_ref()
}

/// Whether active placement is enabled (either hard affinity or soft
/// multi-CCD ideal-processor locality).
fn placement_active() -> bool {
    topology().is_some_and(|t| t.hard_mask.is_some() || !t.soft_order.is_empty())
}

/// The processors the title's threads and the layer's frame threads are
/// hard-bound to (the module's text): in [`Mode::Fast`] / [`Mode::Ccd`] the
/// host's better cores within the process's processors, where they are fewer
/// than those; otherwise none, and no hard affinity mask is set.
fn bound_to() -> Option<usize> {
    topology().and_then(|t| t.hard_mask).map(|m| m as usize)
}

/// The primary L3 cache domain mask (within the process's allowed processors)
/// when [`Mode::Fast`] / [`Mode::Ccd`] detects a preferred core/L3 domain, or
/// `None` if all cores share one uniform domain.
pub fn primary_cache_mask() -> Option<usize> {
    let topo = topology()?;
    (topo.hard_mask.is_some() || topo.secondary_mask.is_some()).then_some(topo.primary_mask as usize)
}

/// The secondary L3 cache domain mask (non-primary CCDs within the process's
/// allowed processors) in [`Mode::Fast`] / [`Mode::Ccd`], or `None` on
/// single-L3 hosts. Callers and background pools can prefer these processors
/// to avoid thrashing the primary CCD's L3 cache.
pub fn secondary_cache_mask() -> Option<usize> {
    topology().and_then(|t| t.secondary_mask).map(|m| m as usize)
}

fn chosen_topology() -> Option<CacheTopology> {
    let process = host!("kernel32.dll", "GetCurrentProcess": extern "system" fn() -> *mut c_void)();
    let get = host!("kernel32.dll", "GetProcessAffinityMask": extern "system" fn(*mut c_void, *mut usize, *mut usize) -> i32);
    let (mut allowed, mut system) = (0usize, 0usize);
    if get(process, &mut allowed, &mut system) == 0 {
        tracing::warn!("thread placement: the host would not say the process's processors; nothing is bound");
        return None;
    }
    let Some((topo, placement)) = better(system as u64, allowed as u64) else {
        tracing::info!("thread placement: the host does not describe its cores in one group; nothing is bound");
        return None;
    };
    #[cfg(all(windows, target_arch = "x86_64"))]
    if let Some(sec) = topo.secondary_mask
        && !topo.secondary_order.is_empty()
    {
        cesium_gpu::set_background_cores(sec as usize);
    }
    if let Some(wanted) = topo.hard_mask {
        #[cfg(all(windows, target_arch = "x86_64"))]
        if allowed == system && placement.preload_large != 0 {
            cesium_gpu::set_preload_cores(
                system,
                placement.preload_large as usize,
                placement.preload_small as usize,
            );
        }
        tracing::info!(
            bound = listed(wanted),
            secondary = topo.secondary_mask.map(listed).unwrap_or_default(),
            free = listed(allowed as u64),
            "thread placement: the title's threads and the layer's frame threads are bound to the host's better cores \
             as each starts; the process mask is unchanged"
        );
    } else if !topo.soft_order.is_empty() {
        tracing::info!(
            primary = listed(topo.primary_mask),
            secondary = topo.secondary_mask.map(listed).unwrap_or_default(),
            free = listed(allowed as u64),
            "thread placement: symmetric multi-L3 host without single-CCD hard binding; \
             using soft ideal-processor placement (primary L3 first, spilling cleanly without hard oversubscription)"
        );
    } else {
        tracing::info!(
            processors = listed(allowed as u64),
            "thread placement: the host's cores are all alike to the process; nothing is bound"
        );
    }
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let _ = placement;
    Some(topo)
}

/// Whose a placed thread is.
#[derive(Clone, Copy)]
enum Side {
    Title,
    Layer,
}

/// Threads placed so far: the title's, the layer's frame threads; and
/// placements the host refused.
static BOUND_THREADS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
/// Round-robin cursor for soft ideal-processor placement of title/frame threads.
static SOFT_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Round-robin cursor for soft ideal-processor hints on the primary L3/CCD domain.
static PRIMARY_HINT_NEXT: AtomicUsize = AtomicUsize::new(0);
/// Round-robin cursor for soft ideal-processor placement of background threads.
static SECONDARY_NEXT: AtomicUsize = AtomicUsize::new(0);

/// `THREAD_PRIORITY_TIME_CRITICAL`.
const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;

/// Sets a soft ideal processor hint (`SetThreadIdealProcessorEx`) on `thread`
/// in processor group 0. Returns `false` if the API is unavailable or fails.
fn set_ideal_processor(thread: *mut c_void, cpu: u8) -> bool {
    type SetIdealEx = extern "system" fn(*mut c_void, *const ProcessorNumber, *mut ProcessorNumber) -> i32;
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(addr) = *FN.get_or_init(|| crate::host::function("kernel32.dll", "SetThreadIdealProcessorEx")) else {
        return false;
    };
    // SAFETY: resolved `kernel32.dll!SetThreadIdealProcessorEx`.
    let set: SetIdealEx = unsafe { std::mem::transmute::<usize, SetIdealEx>(addr) };
    let ideal = ProcessorNumber { group: 0, number: cpu, reserved: 0 };
    set(thread, &ideal, std::ptr::null_mut()) != 0
}

/// Sets `thread`'s group-0 affinity mask (`SetThreadGroupAffinity`). Returns
/// `false` if the API is unavailable or fails.
fn set_group_affinity(thread: *mut c_void, mask: u64) -> bool {
    type SetGroupAff = extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32;
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(addr) = *FN.get_or_init(|| crate::host::function("kernel32.dll", "SetThreadGroupAffinity")) else {
        return false;
    };
    // SAFETY: resolved `kernel32.dll!SetThreadGroupAffinity`.
    let set: SetGroupAff = unsafe { std::mem::transmute::<usize, SetGroupAff>(addr) };
    let affinity = GroupAffinity { mask: mask as usize, group: 0, reserved: [0; 3] };
    set(thread, &affinity, std::ptr::null_mut()) != 0
}

/// Queries `thread`'s Win32 priority (`GetThreadPriority`), returning `None`
/// if unavailable or `THREAD_PRIORITY_ERROR_RETURN` (`i32::MAX`).
fn get_thread_priority(thread: *mut c_void) -> Option<i32> {
    type GetPrio = extern "system" fn(*mut c_void) -> i32;
    static FN: OnceLock<Option<usize>> = OnceLock::new();
    let Some(addr) = *FN.get_or_init(|| crate::host::function("kernel32.dll", "GetThreadPriority")) else {
        return None;
    };
    // SAFETY: resolved `kernel32.dll!GetThreadPriority`.
    let get: GetPrio = unsafe { std::mem::transmute::<usize, GetPrio>(addr) };
    let prio = get(thread);
    (prio != i32::MAX).then_some(prio)
}

/// Places `thread` according to [`topology`]: hard affinity when `hard_mask`
/// is set, or soft L3-ordered ideal-processor hint on symmetric multi-CCD
/// hosts without single-CCD hard binding.
fn bind(thread: *mut c_void, side: Side) {
    let Some(topo) = topology() else { return };
    if let Some(mask) = topo.hard_mask {
        let set = host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize);
        if set(thread, mask as usize) == 0 {
            if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    "thread placement: the host refused to bind a thread; it runs on all of the process's processors"
                );
            }
            return;
        }
        BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
    } else if !topo.soft_order.is_empty() {
        let slot = SOFT_NEXT.fetch_add(1, Relaxed);
        let cpu = topo.soft_order[slot % topo.soft_order.len()];
        if !set_ideal_processor(thread, cpu) {
            if BOUND_THREADS[2].fetch_add(1, Relaxed) == 0 {
                tracing::warn!(
                    error = %std::io::Error::last_os_error(),
                    "thread placement: the host refused to set a thread's ideal processor; it runs free"
                );
            }
            return;
        }
        BOUND_THREADS[side as usize].fetch_add(1, Relaxed);
    }
}

/// Picks the round-robin primary-domain logical processor for `slot` when soft
/// primary-L3 locality applies (`Mode::Fast` on symmetric multi-CCD hosts with
/// `>= 8` logical CPUs), or `None` when the hint should be a no-op.
fn pick_primary_hint(topo: Option<&CacheTopology>, slot: usize) -> Option<u8> {
    let topo = topo?;
    (!topo.primary_order.is_empty()).then(|| topo.primary_order[slot % topo.primary_order.len()])
}

/// Picks the round-robin secondary-domain logical processor for `slot` when
/// the host exposes multiple L3 cache domains in [`Mode::Fast`] / [`Mode::Ccd`],
/// or `None` when the hint should be a no-op (single-L3 hosts, hybrid single-L3
/// hosts, `<8`-CPU hosts, or `CESIUM_CORES=title|free`).
fn pick_secondary_hint(topo: Option<&CacheTopology>, slot: usize) -> Option<u8> {
    let topo = topo?;
    (!topo.secondary_order.is_empty()).then(|| topo.secondary_order[slot % topo.secondary_order.len()])
}

/// Computes `(secondary_group_mask, secondary_ideal_cpu)` for isolating a
/// `TIME_CRITICAL` / `Pro Audio` thread onto the entire secondary L3 cache
/// domain (e.g. all 12-16 logical CPUs of CCD1 on dual-CCD Ryzen) so it keeps
/// full real-time priority without preempting primary-CCD render/submit threads.
///
/// Strict no-op (`None`) on single-CCD, Intel hybrid, `<8`-CPU, `>64T`
/// multi-group, `CESIUM_CORES=free|title`, or `<2`-CPU secondary domains.
fn secondary_audio_plan(topo: Option<&CacheTopology>, slot: usize) -> Option<(u64, u8)> {
    let topo = topo?;
    let mask = topo.secondary_mask?;
    if topo.secondary_order.is_empty() || mask.count_ones() < 2 {
        return None;
    }
    let cpu = topo.secondary_order[slot % topo.secondary_order.len()];
    Some((mask, cpu))
}

/// Steers `thread` onto the secondary L3 domain (`SetThreadGroupAffinity` to
/// `secondary_mask`, then `SetThreadIdealProcessorEx` on `secondary_order`)
/// while leaving its priority untouched.
fn isolate_audio_thread_handle(thread: *mut c_void) -> bool {
    let Some(topo) = topology() else { return false };
    if topo.secondary_order.is_empty() {
        return false;
    }
    let slot = SECONDARY_NEXT.fetch_add(1, Relaxed);
    let Some((mask, cpu)) = secondary_audio_plan(Some(topo), slot) else {
        return false;
    };
    // Set group affinity first so `SetThreadIdealProcessorEx` succeeds even if
    // `CreateThread` previously hard-bound the thread to `primary_mask`
    // (asymmetric dual-CCD X3D / `CESIUM_CORES=ccd`).
    let grouped = set_group_affinity(thread, mask);
    let ideal = set_ideal_processor(thread, cpu);
    if grouped || ideal {
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Relaxed) < 8 {
            tracing::info!(
                secondary = listed(mask),
                ideal_cpu = cpu,
                grouped,
                ideal,
                "thread placement: isolated TIME_CRITICAL / audio thread onto secondary L3 domain"
            );
        }
        true
    } else {
        false
    }
}

/// One-time (TLS-guarded) isolation of an audio/Opus/XMA thread onto the
/// secondary L3 cache domain (`secondary_mask` + `secondary_order` ideal CPU)
/// on multi-CCD hosts, preserving full real-time / `Pro Audio` priority while
/// preventing preemption of primary-CCD render, recording, and submit threads.
/// Strict no-op on single-CCD, Intel hybrid, `<8`-CPU, `>64T` multi-group, and
/// `CESIUM_CORES=free|title`.
pub fn isolate_audio_thread() {
    thread_local! {
        static ISOLATED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if ISOLATED.with(|done| done.replace(true)) {
        return;
    }
    let _ = isolate_audio_thread_handle(current_thread());
}

/// One-time (TLS-guarded) check for audio mixer threads calling into HLE audio
/// modules: isolates the calling thread onto the secondary L3 domain ONLY when
/// it runs at `THREAD_PRIORITY_TIME_CRITICAL` (`15`) on a multi-CCD host.
pub fn isolate_time_critical_audio_thread() {
    thread_local! {
        static CHECKED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if CHECKED.with(|done| done.replace(true)) {
        return;
    }
    let Some(topo) = topology() else { return };
    if topo.secondary_order.is_empty() {
        return;
    }
    let thread = current_thread();
    if get_thread_priority(thread) == Some(THREAD_PRIORITY_TIME_CRITICAL) {
        let _ = isolate_audio_thread_handle(thread);
    }
}

/// Gives a hot GPU submit/recording/render/update thread a one-time soft
/// ideal-processor hint (`SetThreadIdealProcessorEx`) preferring the primary
/// L3/CCD domain's physical cores first, then SMT siblings of that same CCD.
///
/// Never sets a hard affinity mask, so burst loads still spill freely to
/// secondary CCDs. No-op on single-CCD hosts, hosts where hard affinity
/// already applies (e.g. Intel hybrid P-cores, asymmetric X3D, or
/// `CESIUM_CORES=ccd`), `<8` logical CPUs, or `CESIUM_CORES=title|free`.
pub fn hint_primary_domain_thread() {
    thread_local! {
        static HINTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if HINTED.with(|done| done.replace(true)) {
        return;
    }
    let Some(topo) = topology() else { return };
    if topo.primary_order.is_empty() {
        return;
    }
    let slot = PRIMARY_HINT_NEXT.fetch_add(1, Relaxed);
    if let Some(cpu) = pick_primary_hint(Some(topo), slot) {
        let _ = set_ideal_processor(current_thread(), cpu);
    }
}

/// Gives a background or housekeeping thread a one-time soft ideal-processor
/// hint (`SetThreadIdealProcessorEx`) on a secondary L3 cache domain (CCD1+)
/// when the host exposes multiple L3 domains in [`Mode::Fast`] / [`Mode::Ccd`],
/// keeping background work off the primary L3 cache without hard-restricting
/// it if the secondary CCD is busy. No-op on single-L3 hosts or when placement
/// is disabled (`CESIUM_CORES=title|free`).
pub fn hint_secondary_domain_thread() {
    thread_local! {
        static HINTED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    if HINTED.with(|done| done.replace(true)) {
        return;
    }
    let Some(topo) = topology() else { return };
    if topo.secondary_order.is_empty() {
        return;
    }
    let slot = SECONDARY_NEXT.fetch_add(1, Relaxed);
    if let Some(cpu) = pick_secondary_hint(Some(topo), slot) {
        let _ = set_ideal_processor(current_thread(), cpu);
    }
}

/// Gives a background worker thread a soft ideal-processor hint on a secondary
/// L3 cache domain (CCD1+) when the host has multiple L3 domains in
/// [`Mode::Fast`] / [`Mode::Ccd`], keeping background work from thrashing the
/// primary CCD's L3 cache without hard-restricting it if the secondary CCD is
/// busy.
pub fn background_thread() {
    hint_secondary_domain_thread();
}

fn current_thread() -> *mut c_void {
    host!("kernel32.dll", "GetCurrentThread": extern "system" fn() -> *mut c_void)()
}

/// Binds the calling thread, one that runs title code, where the title's
/// threads run (the module's text). Called first by such a thread.
pub fn title_thread() {
    bind(current_thread(), Side::Title);
}

/// [`title_thread`] for a thread of the layer's that does a frame's work
/// (`cesium_gpu::on_frame_thread`).
fn frame_thread() {
    bind(current_thread(), Side::Layer);
}

/// The report's line, when threads were bound since the last one.
#[cfg(feature = "diagnostics")]
fn report() {
    static SAID: Mutex<[u64; 3]> = Mutex::new([0; 3]);
    let now: [u64; 3] = std::array::from_fn(|i| BOUND_THREADS[i].load(Relaxed));
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if *said == now {
        return;
    }
    *said = now;
    tracing::debug!(
        "thread placement: placed so far: {} title threads, {} of the layer's frame threads; \
         {} placements refused",
        now[0],
        now[1],
        now[2]
    );
}

/// `CREATE_SUSPENDED`.
const CREATE_SUSPENDED: u32 = 4;

fn resume_created_thread(
    thread: *mut c_void,
    flags: u32,
    resume: impl FnOnce(*mut c_void) -> u32,
    close: impl FnOnce(*mut c_void),
) -> bool {
    if flags & CREATE_SUSPENDED != 0 {
        return true;
    }
    if resume(thread) == u32::MAX {
        close(thread);
        false
    } else {
        true
    }
}

/// A title image's new thread, bound where the title's threads run (the
/// module's text) before it runs: created suspended, bound, then let go
/// unless the title asked for it suspended.
pub extern "system" fn CreateThread(
    attributes: *const c_void,
    stack: usize,
    start: *const c_void,
    parameter: *mut c_void,
    flags: u32,
    id: *mut u32,
) -> *mut c_void {
    let create = host!("kernel32.dll", "CreateThread": extern "system" fn(*const c_void, usize, *const c_void, *mut c_void, u32, *mut u32) -> *mut c_void);
    if !placement_active() {
        return create(attributes, stack, start, parameter, flags, id);
    }
    let thread = create(attributes, stack, start, parameter, flags | CREATE_SUSPENDED, id);
    if thread.is_null() {
        return thread;
    }
    bind(thread, Side::Title);
    if !resume_created_thread(
        thread,
        flags,
        |thread| host!("kernel32.dll", "ResumeThread": extern "system" fn(*mut c_void) -> u32)(thread),
        |thread| {
            host!("kernel32.dll", "CloseHandle": extern "system" fn(*mut c_void) -> i32)(thread);
        },
    ) {
        tracing::warn!("thread placement: ResumeThread failed; closing the suspended title thread");
        return std::ptr::null_mut();
    }
    thread
}

/// A title image's mask for a thread: in [`Mode::Fast`] not passed on (the
/// module's text; the answer is the mask the thread is taken to have, the
/// better cores); in the other modes the host's call as it is.
pub extern "system" fn SetThreadAffinityMask(thread: *mut c_void, mask: usize) -> usize {
    static SAID: std::sync::Once = std::sync::Once::new();
    match bound_to() {
        Some(bound) => {
            SAID.call_once(|| {
                tracing::debug!(
                    asked = listed(mask as u64),
                    "thread placement: a title image places a thread with SetThreadAffinityMask; not passed on"
                )
            });
            bound
        }
        None => host!("kernel32.dll", "SetThreadAffinityMask": extern "system" fn(*mut c_void, usize) -> usize)(thread, mask),
    }
}

fn host_cores() -> Result<[u64; CONSOLE_PROCESSORS], NoCores> {
    // (efficiency class, the core's processors)
    let found = classed_cores()?;
    // On a host with two kinds of core, the faster kind (the higher class).
    let fastest = found.iter().map(|core| core.0).max().ok_or(NoCores::NotTold)?;
    let mut masks: Vec<u64> = found.iter().filter(|core| core.0 == fastest && core.1 != 0).map(|core| core.1).collect();
    masks.sort_unstable_by_key(|mask| mask.trailing_zeros());
    if masks.len() < CONSOLE_PROCESSORS {
        return Err(NoCores::Few(masks.len()));
    }
    Ok(std::array::from_fn(|k| masks[k]))
}

/// The processors of `mask` as text: "8-12", "0-7, 13".
fn listed(mask: u64) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut n = 0;
    while n < 64 {
        if mask >> n & 1 == 0 {
            n += 1;
            continue;
        }
        let first = n;
        while n < 64 && mask >> n & 1 == 1 {
            n += 1;
        }
        out.push(if n - 1 == first { format!("{first}") } else { format!("{first}-{}", n - 1) });
    }
    out.join(", ")
}

/// What the layer does with a mask the title places a thread with, in
/// [`Mode::Title`].
enum Placed {
    /// A mask of console processors: these host processors.
    Host(u64),
    /// A mask of console processors on a host with no core for each: the
    /// thread is not placed.
    Dropped,
    /// Not console processors (no processor, or one past the console's:
    /// the title's mask of "all", which it makes from the host's own
    /// count): to the host as it is.
    AsItIs,
}

fn placed(mask: u64) -> Placed {
    if mask == 0 || mask >> CONSOLE_PROCESSORS != 0 {
        return Placed::AsItIs;
    }
    match cores() {
        Ok(cores) => Placed::Host(
            (0..CONSOLE_PROCESSORS).filter(|k| mask >> k & 1 == 1).fold(0, |host, k| host | cores[k]),
        ),
        Err(_) => Placed::Dropped,
    }
}

/// Says each mask of console processors the title places threads with once,
/// with what became of it.
fn said(mask: u64, host: Option<u64>, done: bool) {
    static SAID: Mutex<Vec<u64>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    if said.contains(&mask) {
        return;
    }
    said.push(mask);
    match host {
        Some(host) => tracing::debug!(
            console = listed(mask),
            host = listed(host),
            accepted = done,
            "thread placement: the title places a thread on console processors; it runs on the host's"
        ),
        None => tracing::debug!(console = listed(mask), "thread placement: the title places a thread on console processors; not passed on"),
    }
}

/// The title's placement of a thread: not passed on, or translated from the
/// console's processors to the host's, by the mode (the module's text).
pub extern "system" fn SetThreadGroupAffinity(
    thread: *mut c_void,
    affinity: *const GroupAffinity,
    previous: *mut GroupAffinity,
) -> i32 {
    let set = host!("kernel32.dll", "SetThreadGroupAffinity": extern "system" fn(*mut c_void, *const GroupAffinity, *mut GroupAffinity) -> i32);
    if affinity.is_null() {
        return set(thread, affinity, previous);
    }
    // SAFETY: the title passes a `GROUP_AFFINITY`.
    let asked = unsafe { affinity.read_unaligned() };
    let placed = if mode() == Mode::Title { placed(asked.mask as u64) } else { Placed::Dropped };
    match placed {
        Placed::AsItIs => set(thread, affinity, previous),
        Placed::Host(mask) => {
            // (The group as the title has it: it reads the thread's own
            // first, and the cores are all of group 0.)
            let host = GroupAffinity { mask: mask as usize, ..asked };
            let done = set(thread, &host, previous);
            said(asked.mask as u64, Some(mask), done != 0);
            done
        }
        Placed::Dropped => {
            said(asked.mask as u64, None, true);
            if previous.is_null() {
                return 1;
            }
            // What the thread has, as the call would have told it.
            let get = host!("kernel32.dll", "GetThreadGroupAffinity": extern "system" fn(*mut c_void, *mut GroupAffinity) -> i32);
            get(thread, previous)
        }
    }
}

/// Forwards `SetThreadPriority` untouched, and when the title elevates a thread
/// to `THREAD_PRIORITY_TIME_CRITICAL` (`15`, e.g. audio/Opus/FMOD mixer) on a
/// multi-CCD host, isolates it onto the secondary L3 domain (`secondary_mask` +
/// `secondary_order` ideal CPU) while keeping full `TIME_CRITICAL` priority.
/// Strict no-op on single-CCD, Intel hybrid, `<8`-CPU, `>64T` multi-group, and
/// `CESIUM_CORES=free|title`.
#[cfg(test)]
pub extern "system" fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32 {
    let set = host!("kernel32.dll", "SetThreadPriority": extern "system" fn(*mut c_void, i32) -> i32);
    let ok = set(thread, priority);
    if ok != 0 && priority == THREAD_PRIORITY_TIME_CRITICAL {
        let _ = isolate_audio_thread_handle(thread);
    }
    ok
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "placement",
        dlls: &[
            "kernel32.dll",
            "kernelbase.dll",
            "api-ms-win-core-processtopology-*",
            "api-ms-win-core-processthreads-*",
        ],
        exports: vec![
            hle_export!(SetThreadGroupAffinity),
            hle_export!(SetThreadAffinityMask),
            hle_export!(CreateThread),
        ],
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CONSOLE_PROCESSORS, CREATE_SUSPENDED, Mode, build_topology, largest_cache_mask,
        order_processors, parse_mode, resume_created_thread,
    };
    use std::ffi::c_void;
    use std::ffi::OsStr;

    /// A 5950X / 7950X / 9950X: two CCDs of 8 cores (16 processors) under
    /// two 32 MiB caches.
    const FIRST: u64 = 0xffff;
    const SECOND: u64 = 0xffff_0000;

    #[test]
    fn cores_mode_reads_each_word_whatever_its_case() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        assert_eq!(parse_mode(None), Mode::Fast, "unset");
        assert_eq!(mode("fast"), Mode::Fast);
        assert_eq!(mode("title"), Mode::Title);
        assert_eq!(mode("free"), Mode::Free);
        assert_eq!(mode("FREE"), Mode::Free);
        assert_eq!(mode(" Title\r"), Mode::Title);
        assert_eq!(mode("ccd"), Mode::Ccd);
        assert_eq!(mode(" CCD\r"), Mode::Ccd);
    }

    #[test]
    fn cores_mode_reads_empty_and_other_values_as_fast() {
        let mode = |v: &str| parse_mode(Some(OsStr::new(v)));
        for value in ["", " ", "fre", "freely", "1"] {
            assert_eq!(mode(value), Mode::Fast, "{value:?}");
        }
    }

    #[test]
    fn failed_resume_closes_the_new_thread() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        let mut closed = std::ptr::null_mut();
        assert!(!resume_created_thread(
            thread,
            0,
            |_| u32::MAX,
            |handle| closed = handle,
        ));
        assert_eq!(closed, thread);
    }

    #[test]
    fn caller_suspended_threads_are_not_resumed_or_closed() {
        let thread = std::ptr::NonNull::<c_void>::dangling().as_ptr();
        assert!(resume_created_thread(
            thread,
            CREATE_SUSPENDED,
            |_| panic!("a caller-suspended thread must stay suspended"),
            |_| panic!("a caller-suspended thread must stay open"),
        ));
    }

    #[test]
    fn legacy_and_current_single_group_cache_records_are_usable() {
        let mut entry = [0u8; 56];
        entry[8] = 3;
        entry[40..48].copy_from_slice(&FIRST.to_le_bytes());
        for groups in [1u16, 2, 0] {
            entry[38..40].copy_from_slice(&groups.to_le_bytes());
            assert_eq!(super::single_group_cache(&entry), groups < 2, "{groups}");
        }
        entry[16] = 1;
        assert!(!super::single_group_cache(&entry));
    }

    #[test]
    fn both_cache_orders_and_both_chiplet_layouts_pick_large_l3_first_with_one_sibling_per_core() {
        let cores: Vec<_> = (0..16).rev().map(|i| (0, 3 << (2 * i))).collect();
        for (big, small, large_cpus, small_cpus) in [
            (FIRST, SECOND, 0x5555, 0x5555_0000),
            (SECOND, FIRST, 0x5555_0000, 0x5555),
        ] {
            let a = (96 << 20, big);
            let b = (32 << 20, small);
            for caches in [[a, b], [b, a]] {
                for mode in [parse_mode(None), Mode::Fast, Mode::Ccd] {
                    let p = super::select(&cores, &caches, mode).unwrap();
                    assert_eq!(p.title, big);
                    assert_eq!(p.preload_large, large_cpus);
                    assert_eq!(p.preload_small, small_cpus);
                }
                for mode in [Mode::Title, Mode::Free] {
                    assert!(super::select(&cores, &caches, mode).is_none());
                }
            }
        }
    }

    #[test]
    fn preload_still_prefers_larger_l3_domain_when_fastest_class_is_on_smaller_cache() {
        let caches = [(96 << 20, FIRST), (32 << 20, SECOND)];
        let mut cores: Vec<_> = (0..8)
            .flat_map(|i| [(0, 0x101 << i), (0, 0x101_0000 << i)])
            .collect();
        cores[1].0 = 1;
        let p = super::select(&cores, &caches, Mode::Fast).unwrap();
        assert_eq!(p.title, 0x101_0000);
        assert_eq!(p.preload_large, 0xff);
        assert_eq!(p.preload_small, 0xff_0000);
    }

    #[test]
    fn incomplete_overlapping_or_uniform_topology_has_no_preload_processors() {
        let cores = [(0, FIRST), (0, SECOND)];
        let a = (96 << 20, FIRST);
        let b = (32 << 20, SECOND);
        let preload = |cores: &[(u8, u64)], caches: &[(u64, u64)]| {
            let p = super::select(cores, caches, Mode::Fast).unwrap();
            (p.preload_large, p.preload_small)
        };
        assert_eq!(preload(&cores, &[a, b]), (1, 1 << 16));
        for caches in [
            &[a][..], &[a, b, b], &[a, (a.0, SECOND)], &[a, (0, SECOND)],
            &[a, (b.0, SECOND | 1)], &[a, (b.0, SECOND & !(1 << 16))],
        ] {
            assert_eq!(preload(&cores, caches), (0, 0));
        }
        assert_eq!(preload(&cores[..1], &[a, b]), (0, 0));
        assert_eq!(preload(&[(0, FIRST | SECOND)], &[a, b]), (0, 0));
        assert_eq!(preload(&[(0, FIRST), (0, SECOND), (0, 1)], &[a, b]), (0, 0));
    }

    #[test]
    fn symmetric_l3_domains_are_all_alike_by_default() {
        // #1802: binding the title to one CCD gave more long frames.
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, false),
            FIRST | SECOND
        );
    }

    #[test]
    fn symmetric_l3_domains_choose_one_console_sized_domain_with_ccd() {
        assert_eq!(
            largest_cache_mask(&[(32, SECOND), (32, FIRST)], FIRST | SECOND, true),
            FIRST
        );
    }

    #[test]
    fn symmetric_l3_domains_smaller_than_console_keep_the_union() {
        let first = 0x0fff;
        let second = 0x0fff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, first), (32, second)], first | second, one_domain),
                first | second
            );
        }
    }

    #[test]
    fn symmetric_l3_tie_uses_the_exact_console_processor_threshold() {
        let fourteen = (1u64 << CONSOLE_PROCESSORS) - 1;
        let second_fourteen = fourteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_fourteen), (32, fourteen)], fourteen | second_fourteen, true),
            fourteen
        );

        let thirteen = (1u64 << (CONSOLE_PROCESSORS - 1)) - 1;
        let second_thirteen = thirteen << 16;
        assert_eq!(
            largest_cache_mask(&[(32, second_thirteen), (32, thirteen)], thirteen | second_thirteen, true),
            thirteen | second_thirteen
        );
    }

    #[test]
    fn unequal_l3_sizes_keep_the_largest_domain() {
        // An X3D part: the stacked-cache CCD, in either mode.
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(32, FIRST), (96, SECOND)], FIRST | SECOND, one_domain),
                SECOND
            );
        }
    }

    #[test]
    fn a_single_largest_l3_domain_keeps_existing_selection() {
        let larger_cache = 0x0fff;
        let smaller_cache = 0xffff_0000;
        for one_domain in [false, true] {
            assert_eq!(
                largest_cache_mask(&[(96, larger_cache), (32, smaller_cache)], larger_cache | smaller_cache, one_domain),
                larger_cache
            );
        }
    }

    #[test]
    fn selected_l3_mask_is_limited_to_the_fastest_class() {
        let first = 0xffff;
        let fastest = 0x00ff;
        assert_eq!(largest_cache_mask(&[(96, first)], fastest, false), fastest);
    }

    #[test]
    fn no_l3_cache_data_returns_an_empty_mask() {
        assert_eq!(largest_cache_mask(&[], u64::MAX, false), 0);
    }

    #[test]
    fn dual_ccd_6c12t_uses_soft_l3_locality_without_hard_oversubscription() {
        // Ryzen 9 5900X / 7900X / 9900X: two 6C/12T CCDs = 24 threads (12 < 14).
        let cores: Vec<(u8, u64)> = (0..12).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let ccd0 = 0x0000_0fffu64;
        let ccd1 = 0x00ff_f000u64;
        let allowed = ccd0 | ccd1;
        for mode in [Mode::Fast, Mode::Ccd] {
            let topo =
                build_topology(&cores, &[(32 << 20, ccd1), (32 << 20, ccd0)], allowed, mode)
                    .expect("topology");

            // Never hard-restrict 14+ title threads onto 12 logical CPUs!
            assert_eq!(topo.hard_mask, None);
            assert_eq!(topo.primary_mask, ccd0);
            assert_eq!(topo.secondary_mask, Some(ccd1));
            // Soft order packs CCD0 physical cores first, then CCD0 SMT siblings,
            // then spills to CCD1 physical cores, then CCD1 SMT siblings.
            assert_eq!(
                topo.soft_order,
                vec![
                    0, 2, 4, 6, 8, 10, // CCD0 physical cores
                    1, 3, 5, 7, 9, 11, // CCD0 SMT siblings
                    12, 14, 16, 18, 20, 22, // CCD1 physical cores
                    13, 15, 17, 19, 21, 23, // CCD1 SMT siblings
                ]
            );
            assert_eq!(
                topo.primary_order,
                vec![0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11]
            );
            assert_eq!(
                topo.secondary_order,
                vec![12, 14, 16, 18, 20, 22, 13, 15, 17, 19, 21, 23]
            );
        }
        for mode in [Mode::Title, Mode::Free] {
            assert!(
                build_topology(&cores, &[(32 << 20, ccd1), (32 << 20, ccd0)], allowed, mode)
                    .is_none()
            );
        }
    }

    #[test]
    fn dual_ccd_8c16t_uses_soft_locality_in_fast_and_hard_binds_in_ccd() {
        // Ryzen 9 5950X / 7950X / 9950X: two 8C/16T CCDs = 32 threads (16 >= 14).
        let cores: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo_fast =
            build_topology(&cores, &[(32 << 20, FIRST), (32 << 20, SECOND)], FIRST | SECOND, Mode::Fast)
                .expect("topology");
        assert_eq!(topo_fast.hard_mask, None);
        assert_eq!(topo_fast.primary_mask, FIRST);
        assert_eq!(topo_fast.secondary_mask, Some(SECOND));
        assert_eq!(topo_fast.soft_order.len(), 32);
        assert_eq!(&topo_fast.soft_order[..8], &[0, 2, 4, 6, 8, 10, 12, 14]);
        assert_eq!(
            topo_fast.primary_order,
            vec![0, 2, 4, 6, 8, 10, 12, 14, 1, 3, 5, 7, 9, 11, 13, 15]
        );
        assert_eq!(&topo_fast.secondary_order[..8], &[16, 18, 20, 22, 24, 26, 28, 30]);

        let topo_ccd =
            build_topology(&cores, &[(32 << 20, FIRST), (32 << 20, SECOND)], FIRST | SECOND, Mode::Ccd)
                .expect("topology");
        assert_eq!(topo_ccd.hard_mask, Some(FIRST));
        assert_eq!(topo_ccd.primary_mask, FIRST);
        assert_eq!(topo_ccd.secondary_mask, Some(SECOND));
        assert!(topo_ccd.soft_order.is_empty());
        assert!(topo_ccd.primary_order.is_empty());
        assert_eq!(topo_ccd.secondary_order.len(), 16);
        assert_eq!(&topo_ccd.secondary_order[..8], &[16, 18, 20, 22, 24, 26, 28, 30]);
    }

    #[test]
    fn asymmetric_x3d_hard_binds_vcache_ccd_and_exposes_non_vcache_as_secondary() {
        // Asymmetric V-Cache (e.g. 7950X3D / 9950X3D) with 96 MiB on CCD1, 32 MiB on CCD0.
        let cores: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        for mode in [Mode::Fast, Mode::Ccd] {
            let topo =
                build_topology(&cores, &[(32 << 20, FIRST), (96 << 20, SECOND)], FIRST | SECOND, mode)
                    .expect("topology");
            assert_eq!(topo.hard_mask, Some(SECOND));
            assert_eq!(topo.primary_mask, SECOND);
            assert_eq!(topo.secondary_mask, Some(FIRST));
            assert!(topo.soft_order.is_empty());
            assert_eq!(&topo.secondary_order[..8], &[0, 2, 4, 6, 8, 10, 12, 14]);
        }
    }

    #[test]
    fn single_l3_uniform_and_hybrid_hosts_have_no_secondary_l3_domain() {
        // Uniform single-CCD 8C/16T (e.g. 7800X3D).
        let uniform_cores: Vec<(u8, u64)> = (0..8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo =
            build_topology(&uniform_cores, &[(96 << 20, FIRST)], FIRST, Mode::Fast).expect("topology");
        assert_eq!(topo.hard_mask, None);
        assert_eq!(topo.secondary_mask, None);
        assert!(topo.soft_order.is_empty());

        // Hybrid Intel: 8 P-cores (class 1) + 8 E-cores (class 0) sharing one unified L3.
        let mut hybrid_cores: Vec<(u8, u64)> = (0..8).map(|c| (1u8, 0b11u64 << (c * 2))).collect();
        for e in 0..8 {
            hybrid_cores.push((0u8, 1u64 << (16 + e)));
        }
        let all24 = 0x00ff_ffffu64;
        let p_mask = 0x0000_ffffu64;
        let topo =
            build_topology(&hybrid_cores, &[(36 << 20, all24)], all24, Mode::Fast).expect("topology");
        assert_eq!(topo.hard_mask, Some(p_mask));
        assert_eq!(topo.primary_mask, p_mask);
        assert_eq!(topo.secondary_mask, None);
        assert!(topo.soft_order.is_empty());
    }

    #[test]
    fn allowed_restricted_to_single_ccd_disables_multi_ccd_placement() {
        let cores: Vec<(u8, u64)> = (0..12).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let ccd0 = 0x0000_0fffu64;
        let ccd1 = 0x00ff_f000u64;
        let topo =
            build_topology(&cores, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0, Mode::Fast)
                .expect("topology");
        assert_eq!(topo.hard_mask, None);
        assert_eq!(topo.secondary_mask, None);
        assert!(topo.soft_order.is_empty());
        assert!(topo.secondary_order.is_empty());

        // Defensive check: order_processors handles unmapped stray bits without duplicates.
        assert_eq!(order_processors(&[0b1011, 0b1100], &[(0, 0b0011)]), vec![0, 1, 3, 2]);
    }

    #[test]
    fn primary_domain_hint_is_noop_on_single_ccd_hybrid_x3d_and_low_core_hosts() {
        // Single-CCD 8C/16T: no-op.
        let single_cores: Vec<(u8, u64)> = (0..8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo =
            build_topology(&single_cores, &[(96 << 20, FIRST)], FIRST, Mode::Fast).unwrap();
        assert!(topo.primary_order.is_empty());

        // Intel hybrid (8P + 8E, hard P-core affinity already applies): no-op.
        let mut hybrid_cores: Vec<(u8, u64)> = (0..8).map(|c| (1u8, 0b11u64 << (c * 2))).collect();
        for e in 0..8 {
            hybrid_cores.push((0u8, 1u64 << (16 + e)));
        }
        let all24 = 0x00ff_ffffu64;
        let topo =
            build_topology(&hybrid_cores, &[(36 << 20, all24)], all24, Mode::Fast).unwrap();
        assert!(topo.primary_order.is_empty());

        // Asymmetric dual-CCD X3D (hard V-Cache affinity already applies): no-op.
        let dual_cores: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo = build_topology(
            &dual_cores,
            &[(32 << 20, FIRST), (96 << 20, SECOND)],
            FIRST | SECOND,
            Mode::Fast,
        )
        .unwrap();
        assert!(topo.primary_order.is_empty());

        // Multi-L3 host with <8 logical CPUs (two 3-CPU CCXs = 6 CPUs): no-op.
        let small_cores: Vec<(u8, u64)> = (0..6).map(|c| (0u8, 1u64 << c)).collect();
        let ccx0 = 0b000_111u64;
        let ccx1 = 0b111_000u64;
        let topo = build_topology(
            &small_cores,
            &[(16 << 20, ccx0), (16 << 20, ccx1)],
            ccx0 | ccx1,
            Mode::Fast,
        )
        .unwrap();
        assert!(topo.primary_order.is_empty());
        assert!(topo.secondary_order.is_empty());
    }

    #[test]
    fn primary_and_secondary_hints_pack_ccds_and_respect_free_and_single_domain() {
        use super::{pick_primary_hint, pick_secondary_hint};

        // Dual-CCD 6C/12T (5900X / 7900X): primary hints stay on CCD0 physical cores first,
        // then CCD0 SMT; secondary hints stay on CCD1 physical cores first, then CCD1 SMT.
        let cores_12: Vec<(u8, u64)> = (0..12).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let ccd0 = 0x0000_0fffu64;
        let ccd1 = 0x00ff_f000u64;
        let topo_fast = build_topology(&cores_12, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0 | ccd1, Mode::Fast);
        let prim: Vec<u8> = (0..14).map(|s| pick_primary_hint(topo_fast.as_ref(), s).unwrap()).collect();
        assert_eq!(prim, vec![0, 2, 4, 6, 8, 10, 1, 3, 5, 7, 9, 11, 0, 2]);
        let sec: Vec<u8> = (0..8).map(|s| pick_secondary_hint(topo_fast.as_ref(), s).unwrap()).collect();
        assert_eq!(sec, vec![12, 14, 16, 18, 20, 22, 13, 15]);

        // CESIUM_CORES=free and CESIUM_CORES=title disable topology -> both hints are no-ops.
        for disabled in [Mode::Free, Mode::Title] {
            let topo = build_topology(&cores_12, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0 | ccd1, disabled);
            assert!(topo.is_none());
            assert_eq!(pick_primary_hint(topo.as_ref(), 0), None);
            assert_eq!(pick_secondary_hint(topo.as_ref(), 0), None);
        }

        // Single-CCD 8C/16T: both primary and secondary hints are no-ops.
        let single_cores: Vec<(u8, u64)> = (0..8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo_single = build_topology(&single_cores, &[(96 << 20, FIRST)], FIRST, Mode::Fast);
        assert_eq!(pick_primary_hint(topo_single.as_ref(), 0), None);
        assert_eq!(pick_secondary_hint(topo_single.as_ref(), 0), None);

        // Asymmetric X3D (96 MiB on CCD1, 32 MiB on CCD0): primary is already hard-bound
        // (primary hint no-op), while secondary hint steers housekeeping to CCD0.
        let cores_16: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo_x3d = build_topology(&cores_16, &[(32 << 20, FIRST), (96 << 20, SECOND)], FIRST | SECOND, Mode::Fast);
        assert_eq!(pick_primary_hint(topo_x3d.as_ref(), 0), None);
        assert_eq!(pick_secondary_hint(topo_x3d.as_ref(), 0), Some(0));
        assert_eq!(pick_secondary_hint(topo_x3d.as_ref(), 1), Some(2));
    }

    #[test]
    fn secondary_audio_isolation_targets_ccd1_only_on_multi_ccd_hosts() {
        use super::secondary_audio_plan;

        // Dual-CCD 6C/12T (Ryzen 9 5900X: CCD0 = 0-11, CCD1 = 12-23):
        // isolates TIME_CRITICAL audio onto full CCD1 mask + CCD1 physical cores first.
        let cores_12: Vec<(u8, u64)> = (0..12).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let ccd0 = 0x0000_0fffu64;
        let ccd1 = 0x00ff_f000u64;
        let topo_5900x = build_topology(&cores_12, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0 | ccd1, Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_5900x.as_ref(), 0), Some((ccd1, 12)));
        assert_eq!(secondary_audio_plan(topo_5900x.as_ref(), 1), Some((ccd1, 14)));
        assert_eq!(secondary_audio_plan(topo_5900x.as_ref(), 6), Some((ccd1, 13)));

        // Dual-CCD 8C/16T (5950X / 7950X / 9950X) in both Fast and Ccd modes:
        // isolates TIME_CRITICAL audio onto full CCD1 mask (16 logical CPUs).
        let cores_16: Vec<(u8, u64)> = (0..16).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        for mode in [Mode::Fast, Mode::Ccd] {
            let topo = build_topology(&cores_16, &[(32 << 20, FIRST), (32 << 20, SECOND)], FIRST | SECOND, mode);
            assert_eq!(secondary_audio_plan(topo.as_ref(), 0), Some((SECOND, 16)));
            assert_eq!(secondary_audio_plan(topo.as_ref(), 1), Some((SECOND, 18)));
        }

        // Asymmetric dual-CCD X3D (96 MiB on CCD1, 32 MiB on CCD0):
        // isolates TIME_CRITICAL audio onto the non-V-Cache CCD (FIRST).
        let topo_x3d = build_topology(&cores_16, &[(32 << 20, FIRST), (96 << 20, SECOND)], FIRST | SECOND, Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_x3d.as_ref(), 0), Some((FIRST, 0)));
        assert_eq!(secondary_audio_plan(topo_x3d.as_ref(), 1), Some((FIRST, 2)));

        // Single-CCD 8C/16T (7800X3D): strict no-op.
        let single_cores: Vec<(u8, u64)> = (0..8).map(|c| (0u8, 0b11u64 << (c * 2))).collect();
        let topo_single = build_topology(&single_cores, &[(96 << 20, FIRST)], FIRST, Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_single.as_ref(), 0), None);

        // Intel hybrid (8P + 8E under unified L3): strict no-op.
        let mut hybrid_cores: Vec<(u8, u64)> = (0..8).map(|c| (1u8, 0b11u64 << (c * 2))).collect();
        for e in 0..8 {
            hybrid_cores.push((0u8, 1u64 << (16 + e)));
        }
        let all24 = 0x00ff_ffffu64;
        let topo_hybrid = build_topology(&hybrid_cores, &[(36 << 20, all24)], all24, Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_hybrid.as_ref(), 0), None);

        // <8-CPU multi-L3 host (two 3-CPU CCXs = 6 CPUs): strict no-op.
        let small_cores: Vec<(u8, u64)> = (0..6).map(|c| (0u8, 1u64 << c)).collect();
        let topo_small = build_topology(&small_cores, &[(16 << 20, 0b000_111), (16 << 20, 0b111_000)], 0b111_111, Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_small.as_ref(), 0), None);

        // Restricted process affinity with only 1 CPU on secondary CCD: never trap RT audio on 1 CPU.
        let topo_one_sec = build_topology(&cores_12, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0 | (1u64 << 12), Mode::Fast);
        assert_eq!(secondary_audio_plan(topo_one_sec.as_ref(), 0), None);

        // CESIUM_CORES=free / CESIUM_CORES=title / >64T multi-group (`None` topology): strict no-op.
        for disabled in [Mode::Free, Mode::Title] {
            let topo = build_topology(&cores_12, &[(32 << 20, ccd0), (32 << 20, ccd1)], ccd0 | ccd1, disabled);
            assert_eq!(secondary_audio_plan(topo.as_ref(), 0), None);
        }
        assert_eq!(secondary_audio_plan(None, 0), None);
    }
}
