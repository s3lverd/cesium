//! The offline batch: every shader found goes through the translator, and
//! what it cannot handle yet is tallied (decision 0003).

use std::collections::{BTreeMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Condvar, Mutex};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

use anyhow::Result;
use cesium_shader::emit::host::{self, Host};
use cesium_shader::emit::{self, validator::Validator};
use cesium_shader::structure::{self, Atom, LaneExit};
use cesium_shader::{
    Container, FourCC, HwStage, NativeProgram, RootType, ShaderError, ir, native_programs,
};
use cesium_shader::{io, resource};

use crate::shader::{MAX_FILE, Source, sources};
use cesium_hle::modules::d3d12x::shader_replace;

#[derive(Default)]
struct Tally {
    containers: usize,
    duplicates: usize,
    programs: usize,
    translated: usize,
    instructions: usize,
    structured: usize,
    vector: usize,
    guarded: usize,
    /// Guards that read a mask the pass cannot see into.
    opaque: usize,
    lane_branches: usize,
    uniform_branches: usize,
    tracked: usize,
    loaded: usize,
    built: usize,
    constant: usize,
    /// Descriptors and scalar accesses with a computed address term.
    dynamic: usize,
    scalar: usize,
    used: usize,
    /// Used-resource entries whose root parameter no descriptor traces
    /// to, by resource and root type.
    untraced_used: BTreeMap<String, usize>,
    /// Root parameters descriptors trace to that no used entry names.
    unlisted: usize,
    /// Vertex and pixel programs, and those whose I/O was raised.
    io_programs: usize,
    io_raised: usize,
    interpolated: usize,
    vertex_values: usize,
    /// Exports by target kind.
    exports: BTreeMap<&'static str, usize>,
    /// Exports still packed as f16 pairs after the export patch.
    compressed: usize,
    /// Vertex and pixel programs every earlier stage handled, and how far
    /// emission got with them.
    emit_programs: usize,
    emitted: usize,
    validated: usize,
    pipelines: usize,
    /// The same for compute programs.
    cs_programs: usize,
    cs_emitted: usize,
    cs_validated: usize,
    cs_pipelines: usize,
    /// The same for mesh programs.
    ms_programs: usize,
    ms_emitted: usize,
    ms_validated: usize,
    ms_pipelines: usize,
    /// Programs whose code was replaced by our own (`shader_replace`).
    replaced: usize,
    /// RT BVH-walk programs lifted dynamically/via table into DXIL RayQuery.
    lifted: usize,
    /// RT BVH-walk programs that safely fell back to translated walks.
    fallbacks: usize,
    /// Up to 64 fallback diagnostics (`"<hash>: <reason>"`).
    fallback_notes: Vec<String>,
    /// Pixel programs emitted whose killed lanes go on with their quad, their kills (a quad
    /// without a live lane leaves there; every lane goes on), and those translated with
    /// killed lanes leaving at the kill, as before (`structure::without_live_quads`).
    live_quads: usize,
    live_quad_kills: [usize; 2],
    live_quads_before: usize,
    /// Compute programs emitted as console waves in two host waves that meet around their LDS
    /// accesses (`emit::HostShader::lds_meetings`), and their meetings made and left out.
    lds_split: usize,
    lds_meetings: [usize; 2],
    /// Reason → programs stopped by it, and the first one.
    failed: BTreeMap<String, (usize, String)>,
    /// With `--list`: one line per program and outcome.
    list: bool,
    lines: Vec<String>,
}

impl Tally {
    fn fail(&mut self, reason: String, example: impl FnOnce() -> String) {
        if self.list {
            let e = example();
            self.lines.push(format!("{e}  {reason}"));
            self.failed.entry(reason).or_insert((0, e)).0 += 1;
            return;
        }
        self.failed
            .entry(reason)
            .or_insert_with(|| (0, example()))
            .0 += 1;
    }

    fn merge(&mut self, other: Tally) {
        self.containers += other.containers;
        self.duplicates += other.duplicates;
        self.programs += other.programs;
        self.translated += other.translated;
        self.instructions += other.instructions;
        self.structured += other.structured;
        self.vector += other.vector;
        self.guarded += other.guarded;
        self.opaque += other.opaque;
        self.lane_branches += other.lane_branches;
        self.uniform_branches += other.uniform_branches;
        self.tracked += other.tracked;
        self.loaded += other.loaded;
        self.built += other.built;
        self.constant += other.constant;
        self.dynamic += other.dynamic;
        self.scalar += other.scalar;
        self.used += other.used;
        for (k, n) in other.untraced_used {
            *self.untraced_used.entry(k).or_default() += n;
        }
        self.unlisted += other.unlisted;
        self.io_programs += other.io_programs;
        self.io_raised += other.io_raised;
        self.interpolated += other.interpolated;
        self.vertex_values += other.vertex_values;
        self.compressed += other.compressed;
        self.emit_programs += other.emit_programs;
        self.emitted += other.emitted;
        self.validated += other.validated;
        self.pipelines += other.pipelines;
        self.cs_programs += other.cs_programs;
        self.cs_emitted += other.cs_emitted;
        self.cs_validated += other.cs_validated;
        self.cs_pipelines += other.cs_pipelines;
        self.ms_programs += other.ms_programs;
        self.ms_emitted += other.ms_emitted;
        self.ms_validated += other.ms_validated;
        self.ms_pipelines += other.ms_pipelines;
        self.replaced += other.replaced;
        self.lifted += other.lifted;
        self.fallbacks += other.fallbacks;
        for note in other.fallback_notes {
            if self.fallback_notes.len() < 64 {
                self.fallback_notes.push(note);
            }
        }
        self.live_quads += other.live_quads;
        self.live_quad_kills[0] += other.live_quad_kills[0];
        self.live_quad_kills[1] += other.live_quad_kills[1];
        self.live_quads_before += other.live_quads_before;
        self.lds_split += other.lds_split;
        self.lds_meetings[0] += other.lds_meetings[0];
        self.lds_meetings[1] += other.lds_meetings[1];
        for (k, n) in other.exports {
            *self.exports.entry(k).or_default() += n;
        }
        self.lines.extend(other.lines);
        for (reason, (n, example)) in other.failed {
            self.failed.entry(reason).or_insert((0, example)).0 += n;
        }
    }
}

/// The optional checks after emission, one set per thread.
struct Checks {
    validator: Option<Validator>,
    host: Option<(Host, emit::HostShader)>,
}

/// Dynamic worker concurrency gate allowing `--progress-json` callers to adjust
/// CPU thread usage live over stdin (`jobs <N>\n`) without restarting.
struct LiveLimit {
    /// `(active_worker_limit, finished_epoch)`.
    state: Mutex<(usize, u64)>,
    cv: Condvar,
}

impl LiveLimit {
    fn new(initial: usize) -> Self {
        Self {
            state: Mutex::new((initial.max(1), 0)),
            cv: Condvar::new(),
        }
    }

    fn set_limit(&self, limit: usize) {
        let mut st = lock(&self.state);
        st.0 = limit.max(1);
        self.cv.notify_all();
    }

    fn mark_epoch_done(&self, epoch: u64) {
        let mut st = lock(&self.state);
        if st.1 < epoch {
            st.1 = epoch;
        }
        self.cv.notify_all();
    }

    /// Waits until `worker_id` is within the active limit or `epoch` is done.
    /// Returns `false` if `epoch` has already finished.
    fn wait_turn(&self, worker_id: usize, epoch: u64) -> bool {
        if worker_id == 0 {
            return true;
        }
        let mut st = lock(&self.state);
        while st.1 < epoch && worker_id >= st.0 {
            st = self
                .cv
                .wait(st)
                .unwrap_or_else(|e| e.into_inner());
        }
        st.1 < epoch
    }
}

fn parse_limit_command(line: &str) -> Option<usize> {
    let mut parts = line.split_whitespace();
    let cmd = parts.next()?;
    if !cmd.eq_ignore_ascii_case("jobs") {
        return None;
    }
    let n = parts.next()?.parse::<usize>().ok()?;
    if parts.next().is_some() || n == 0 {
        return None;
    }
    Some(n)
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
    out
}

fn emit_progress_json(
    phase: &str,
    done: usize,
    total: usize,
    lifted: usize,
    fallbacks: usize,
    elapsed_ms: u128,
    current: &str,
) {
    let escaped = escape_json_str(current);
    println!(
        "{{\"type\":\"progress\",\"phase\":\"{phase}\",\"done\":{done},\"total\":{total},\"lifted\":{lifted},\"fallbacks\":{fallbacks},\"elapsedMs\":{elapsed_ms},\"current\":\"{escaped}\"}}"
    );
}

fn file_display_label(path: &Path) -> String {
    path.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default()
}

pub fn run(
    paths: Vec<PathBuf>,
    validate: bool,
    pipelines: bool,
    list: bool,
    jobs: Option<usize>,
    prepare_cache: bool,
    progress_json: bool,
) -> Result<()> {
    let started = std::time::Instant::now();
    let paths = crate::default_paths(paths)?;
    // Optional developer overrides (`CESIUM_SHADER_REPLACE`); empty with runtime lifting.
    crate::open_shader_replacements()?;
    let cache_dir = if prepare_cache {
        let cfg = cesium_core::Config::load()?;
        let shaders_dir = cfg.cache_subdir("shaders")?;
        let pipes_dir = cfg.cache_subdir("pipelines")?;
        cesium_hle::modules::d3d12x::use_shader_cache(shaders_dir.clone(), pipes_dir);
        Some(shaders_dir)
    } else {
        None
    };
    let probed_host = if prepare_cache {
        match cesium_gpu::probe_shader_host() {
            Ok(()) => true,
            Err(why) => {
                tracing::warn!(why, "prepare-cache: could not probe D3D12 host; falling back to env flags");
                false
            }
        }
    } else {
        false
    };
    if !probed_host {
        // `CESIUM_HOST_MAX_WAVE=32`: translate as for a host whose waves have
        // at most 32 lanes (as the runtime does on such a card).
        if let Some(n) = host_max_wave_from_env(std::env::var("CESIUM_HOST_MAX_WAVE").ok().as_deref()) {
            cesium_shader::emit::set_host_max_wave(n);
        }
        let nvidia = std::env::var("CESIUM_HOST_NVIDIA").ok().is_some_and(|v| {
            let s = v.trim();
            s == "1" || s.eq_ignore_ascii_case("on") || s.eq_ignore_ascii_case("true")
        });
        cesium_shader::emit::set_host_nvidia(nvidia);
    }
    let dll = validate.then(Validator::default_path).flatten();
    if validate {
        Validator::load(dll.as_deref()).map_err(anyhow::Error::msg)?;
        if !progress_json {
            println!(
                "validator    {}",
                dll.as_ref()
                    .map_or("dxil.dll".into(), |p| p.display().to_string())
            );
        }
    }
    if pipelines {
        Host::new().map_err(anyhow::Error::msg)?;
    }
    if progress_json {
        emit_progress_json(
            "scanning",
            0,
            0,
            0,
            0,
            started.elapsed().as_millis(),
            "Scanning game archives",
        );
    }
    // Collect candidate files so we can scan for shaders and compute exact totals.
    let mut candidate_files: Vec<PathBuf> = Vec::new();
    for root in &paths {
        for entry in walkdir::WalkDir::new(root)
            .into_iter()
            .filter_map(Result::ok)
        {
            if entry.file_type().is_file() && entry.metadata().map_or(0, |m| m.len()) <= MAX_FILE {
                candidate_files.push(entry.into_path());
            }
        }
    }
    let host_threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let initial_threads = jobs.unwrap_or(host_threads).max(1);
    // In progress-json mode, keep a worker pool sized to the host so live
    // `jobs <N>` commands on stdin can both throttle down and scale back up.
    let max_threads = if progress_json {
        host_threads.max(initial_threads)
    } else {
        initial_threads
    };
    let live_limit = Arc::new(LiveLimit::new(initial_threads));
    if progress_json {
        let limit_rx = Arc::clone(&live_limit);
        let _ = std::thread::Builder::new()
            .name("cesium-translate-ctl".into())
            .spawn(move || {
                use std::io::BufRead;
                let stdin = std::io::stdin();
                for line in stdin.lock().lines().map_while(Result::ok) {
                    if let Some(n) = parse_limit_command(&line) {
                        limit_rx.set_limit(n.min(max_threads));
                    }
                }
            });
    }

    // In `--progress-json` mode, run a fast marker scan pass first (no zlib
    // decompression) so `translating` reports exact shader totals (`done` of
    // `total_shaders`) and skips non-shader files in the heavy pass.
    let (work_files, total_shaders): (Vec<PathBuf>, usize) = if progress_json {
        let total_files = candidate_files.len();
        let mut shader_files = Vec::new();
        let mut counted = 0usize;
        let mut last_scan_emit_ms = 0u64;
        for (file_idx, file_path) in candidate_files.into_iter().enumerate() {
            if let Ok(data) = std::fs::read(&file_path) {
                let n = sources(&data).len();
                if n > 0 {
                    counted += n;
                    shader_files.push(file_path.clone());
                }
            }
            let now_ms = started.elapsed().as_millis() as u64;
            let done_files = file_idx + 1;
            if done_files == total_files || now_ms.saturating_sub(last_scan_emit_ms) >= 120 {
                last_scan_emit_ms = now_ms;
                emit_progress_json(
                    "scanning",
                    done_files,
                    total_files,
                    0,
                    0,
                    now_ms as u128,
                    &file_display_label(&file_path),
                );
            }
        }
        (shader_files, counted)
    } else {
        (candidate_files, 0)
    };

    if progress_json && total_shaders > 0 {
        emit_progress_json(
            "translating",
            0,
            total_shaders,
            0,
            0,
            started.elapsed().as_millis(),
            "",
        );
    }

    let seen = Mutex::new(HashSet::new());
    let total = Mutex::new(Tally::default());
    let done_shaders = AtomicUsize::new(0);
    let lifted_shaders = AtomicUsize::new(0);
    let fallback_shaders = AtomicUsize::new(0);
    let last_emit_ms = AtomicU64::new(0);
    let total_work_files = work_files.len();
    for (file_idx, file_path) in work_files.iter().enumerate() {
        let Ok(data) = std::fs::read(file_path) else {
            continue;
        };
        let jobs_list = sources(&data);
        if jobs_list.is_empty() {
            continue;
        }
        let epoch = (file_idx as u64) + 1;
        let next = AtomicUsize::new(0);
        let named = AtomicUsize::new(0);
        let label = file_display_label(file_path);
        let spawn_count = max_threads.min(jobs_list.len()).max(1);
        std::thread::scope(|s| {
            for worker_id in 0..spawn_count {
                let live_limit = &live_limit;
                let label = &label;
                let seen = &seen;
                let total = &total;
                let done_shaders = &done_shaders;
                let lifted_shaders = &lifted_shaders;
                let fallback_shaders = &fallback_shaders;
                let last_emit_ms = &last_emit_ms;
                let next = &next;
                let named = &named;
                let jobs_list = &jobs_list;
                let dll = &dll;
                s.spawn(move || {
                    if cesium_tracy::ON {
                        let n = named.fetch_add(1, Ordering::Relaxed);
                        cesium_tracy::thread_name(&format!("cesium-translate-{n}"));
                    }
                    let mut t = Tally {
                        list,
                        ..Tally::default()
                    };
                    let mut checks: Option<Checks> = None;
                    loop {
                        if !live_limit.wait_turn(worker_id, epoch) {
                            break;
                        }
                        let Some(job) = jobs_list.get(next.fetch_add(1, Ordering::Relaxed)) else {
                            live_limit.mark_epoch_done(epoch);
                            break;
                        };
                        let checks_ref = checks.get_or_insert_with(|| Checks {
                            validator: validate
                                .then(|| Validator::load(dll.as_deref()).ok())
                                .flatten(),
                            host: pipelines
                                .then(|| Host::new().ok().map(|h| (h, host::stub_ps())))
                                .flatten(),
                        });
                        let before_lifted = t.lifted;
                        let before_fb = t.fallbacks;
                        translate(job, file_path, seen, &mut t, checks_ref, prepare_cache);
                        let d = done_shaders.fetch_add(1, Ordering::Relaxed) + 1;
                        if t.lifted > before_lifted {
                            lifted_shaders.fetch_add(t.lifted - before_lifted, Ordering::Relaxed);
                        }
                        if t.fallbacks > before_fb {
                            fallback_shaders.fetch_add(t.fallbacks - before_fb, Ordering::Relaxed);
                        }
                        if progress_json && total_shaders > 0 {
                            let now_ms = started.elapsed().as_millis() as u64;
                            let prev_ms = last_emit_ms.load(Ordering::Relaxed);
                            let should_emit = now_ms.saturating_sub(prev_ms) >= 150
                                || (d % 32 == 0 && now_ms.saturating_sub(prev_ms) >= 60);
                            if should_emit
                                && last_emit_ms
                                    .compare_exchange(
                                        prev_ms,
                                        now_ms,
                                        Ordering::Relaxed,
                                        Ordering::Relaxed,
                                    )
                                    .is_ok()
                            {
                                emit_progress_json(
                                    "translating",
                                    d.min(total_shaders),
                                    total_shaders,
                                    lifted_shaders.load(Ordering::Relaxed),
                                    fallback_shaders.load(Ordering::Relaxed),
                                    now_ms as u128,
                                    label,
                                );
                            }
                        }
                    }
                    lock(total).merge(t);
                });
            }
        });
        if progress_json && total_shaders > 0 && (file_idx + 1 == total_work_files || file_idx % 4 == 0) {
            let now_ms = started.elapsed().as_millis() as u64;
            last_emit_ms.store(now_ms, Ordering::Relaxed);
            emit_progress_json(
                "translating",
                done_shaders.load(Ordering::Relaxed).min(total_shaders),
                total_shaders,
                lifted_shaders.load(Ordering::Relaxed),
                fallback_shaders.load(Ordering::Relaxed),
                now_ms as u128,
                &label,
            );
        }
    }
    let t = total.into_inner().unwrap_or_else(|e| e.into_inner());
    if progress_json {
        let final_done = done_shaders.load(Ordering::Relaxed).max(total_shaders);
        emit_progress_json(
            "finalizing",
            final_done,
            final_done,
            lifted_shaders.load(Ordering::Relaxed),
            fallback_shaders.load(Ordering::Relaxed),
            started.elapsed().as_millis(),
            "Saving shader cache",
        );
    }
    if let Some(ref dir) = cache_dir {
        cesium_gpu::shader_cache::flush();
        let meta = cesium_gpu::shader_cache::CacheMeta {
            schema_version: 1,
            lifter_version: cesium_shader::LIFTER_VERSION,
            translator_digest: cesium_gpu::shader_cache::cache_fingerprint_hex(),
            gpu_name: std::env::var("CESIUM_GPU_NAME").unwrap_or_default(),
            driver_version: std::env::var("CESIUM_DRIVER_VERSION").unwrap_or_default(),
            game_build: std::env::var("CESIUM_GAME_BUILD").unwrap_or_default(),
            shader_count: (t.emitted + t.cs_emitted + t.ms_emitted) as u64,
            lifted_count: t.lifted as u64,
            fallback_count: t.fallbacks as u64,
            fallbacks: t.fallback_notes.clone(),
            completed: true,
            updated_at_secs: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_secs()),
        };
        cesium_gpu::shader_cache::write_cache_meta_atomic(dir, &meta)?;
    }
    if progress_json {
        println!(
            "{{\"type\":\"done\",\"ok\":true,\"shaderCount\":{},\"lifted\":{},\"fallbacks\":{},\"elapsedMs\":{},\"lifterVersion\":{}}}",
            t.emitted + t.cs_emitted + t.ms_emitted,
            t.lifted,
            t.fallbacks,
            started.elapsed().as_millis(),
            cesium_shader::LIFTER_VERSION,
        );
        return Ok(());
    }
    println!(
        "containers   {} ({} duplicates skipped)",
        t.containers, t.duplicates
    );
    println!(
        "programs     {} translated of {} ({} IR instructions)",
        t.translated, t.programs, t.instructions
    );
    println!(
        "structured   {} of {} ({} vector instructions, {} guarded, {} on opaque masks; \
         branches {} per lane, {} uniform)",
        t.structured,
        t.translated,
        t.vector,
        t.guarded,
        t.opaque,
        t.lane_branches,
        t.uniform_branches
    );
    println!(
        "resources    {} of {} tracked (descriptors {} loaded, {} built, {} constant; \
         {} scalar accesses; {} with a computed term)",
        t.tracked, t.translated, t.loaded, t.built, t.constant, t.scalar, t.dynamic
    );
    println!(
        "  used-resource entries {}: {} not traced {:?}; {} traced parameters not listed",
        t.used,
        t.untraced_used.values().sum::<usize>(),
        t.untraced_used,
        t.unlisted
    );
    println!(
        "I/O          {} of {} vertex and pixel programs raised ({} interpolations, \
         {} vertex values; exports {:?}, {} still f16 pairs)",
        t.io_raised, t.io_programs, t.interpolated, t.vertex_values, t.exports, t.compressed
    );
    println!(
        "DXIL         {} emitted of {} vertex and pixel programs; {} validated, {} pipelines",
        t.emitted, t.emit_programs, t.validated, t.pipelines
    );
    println!(
        "             {} emitted of {} compute programs; {} validated, {} pipelines",
        t.cs_emitted, t.cs_programs, t.cs_validated, t.cs_pipelines
    );
    println!(
        "             {} emitted of {} mesh programs; {} validated, {} pipelines",
        t.ms_emitted, t.ms_programs, t.ms_validated, t.ms_pipelines
    );
    println!(
        "live quads   {} pixel programs whose killed lanes go on with their quad ({} kills a quad \
         without a live lane leaves at, {} every lane goes on past; listed with --list); {} \
         translated with them leaving at the kill, as before",
        t.live_quads, t.live_quad_kills[0], t.live_quad_kills[1], t.live_quads_before
    );
    println!(
        "LDS meetings {} compute programs whose console waves are two host waves meeting around their \
         LDS accesses: {} meetings made, {} left out where no LDS write lies since they met (listed with --list)",
        t.lds_split, t.lds_meetings[0], t.lds_meetings[1]
    );
    println!(
        "lifted       {} RT programs lifted to DXIL RayQuery; {} safe fallbacks",
        t.lifted, t.fallbacks
    );
    let [_, refused, untranslated] = shader_replace::counts();
    println!(
        "replaced     {} programs by external overrides; {refused} refused, {untranslated} untranslated",
        t.replaced
    );
    let mut lines = t.lines;
    lines.sort();
    for l in lines {
        println!("{l}");
    }
    let mut failed: Vec<_> = t.failed.into_iter().collect();
    failed.sort_by_key(|(_, (n, _))| std::cmp::Reverse(*n));
    for (reason, (n, example)) in failed {
        println!("  {n:>7}  {reason}  (e.g. {example})");
    }
    Ok(())
}

fn translate(
    source: &Source,
    path: &Path,
    seen: &Mutex<HashSet<blake3::Hash>>,
    t: &mut Tally,
    checks: &mut Checks,
    prepare_cache: bool,
) {
    let example = || format!("{}{}", path.display(), source.label());
    let Some(bytes) = source.bytes() else {
        return t.fail("corrupt record".into(), example);
    };
    // The hash a run's log names the shader by (`hash=` in "first bind",
    // "shader does not translate", "host pipeline refused").
    let hash = blake3::hash(&bytes).to_hex()[..16].to_owned();
    let _zone = cesium_tracy::zone!("translate (offline)", "{hash}");
    let example = || format!("{}{} #{hash}", path.display(), source.label());
    t.containers += 1;
    let Ok(container) = Container::parse(&bytes) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    let Some(dxil) = container.part(FourCC::DXIL).map(|p| p.data) else {
        return t.fail("no DXIL part (SM5 or older)".into(), example);
    };
    // `~`: the hash of the code alone; containers that differ only around
    // it are translated once, the others listed as duplicates of it.
    let code = blake3::hash(dxil);
    let code8 = code.to_hex()[..8].to_owned();
    let example = || format!("{} ~{code8}", example());
    if !lock(seen).insert(code) {
        t.duplicates += 1;
        if t.list {
            t.lines.push(format!("{}  duplicate", example()));
        }
        return;
    }
    if prepare_cache {
        // Populate the disk-backed content-addressed shader cache atomically.
        match cesium_gpu::shader_cache::prewarm_container(&bytes) {
            Ok(shader) => {
                *counter(t, shader.stage, 0) += 1;
                *counter(t, shader.stage, 1) += 1;
                if let Some(report) = cesium_shader::emit::sites::last_lift_report() {
                    match report.outcome {
                        cesium_shader::LiftOutcome::LiftedTable { .. }
                        | cesium_shader::LiftOutcome::LiftedDynamic { .. } => t.lifted += 1,
                        cesium_shader::LiftOutcome::Fallback { ref reason, .. } => {
                            t.fallbacks += 1;
                            if t.fallback_notes.len() < 64 {
                                t.fallback_notes.push(format!("{hash}: {reason}"));
                            }
                        }
                        cesium_shader::LiftOutcome::NoWalks => {}
                    }
                }
            }
            Err(why) => t.fail(format!("prepare: {why}"), example),
        }
        return;
    }
    let programs = match native_programs(dxil) {
        Ok(p) => p,
        Err(e) => return t.fail(e.to_string(), example),
    };
    translate_programs(&container, &hash, programs, &example, t, checks, prepare_cache);
}

fn translate_programs(
    container: &Container,
    hash: &str,
    programs: Vec<NativeProgram>,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &mut Checks,
    prepare_cache: bool,
) {
    for p in programs {
        // A pixel program whose killed lanes go on with their quad and does not translate so:
        // once more with them leaving at the kill, as `emit::translate` does
        // (`structure::without_live_quads`).
        let mut first = Tally { list: t.list, ..Tally::default() };
        let emitted = translate_program(container, hash, &p, example, &mut first, checks, prepare_cache);
        let quads = || {
            cesium_shader::spill::build(&p).is_ok_and(|q| !structure::live_quad_sources(&q).is_empty())
        };
        if emitted || !quads() {
            t.merge(first);
            continue;
        }
        let mut again = Tally { list: t.list, ..Tally::default() };
        if structure::without_live_quads(|| {
            translate_program(container, hash, &p, example, &mut again, checks, prepare_cache)
        }) {
            again.live_quads_before += 1;
            if again.list {
                // (the reason, and where: the example's offset)
                let why = first.failed.iter().next().map_or(String::new(), |(why, (_, e))| {
                    format!("{why}{}", e.rfind(" at 0x").map_or("", |at| &e[at..]))
                });
                again.lines.push(format!(
                    "{} {:?}  killed lanes leave at the kill, as before (going on with their quad: {why})",
                    example(),
                    p.stage
                ));
            }
        }
        t.merge(again);
    }
}

/// [`translate_programs`] of one program: whether it was emitted.
fn translate_program(
    container: &Container,
    hash: &str,
    p: &NativeProgram,
    example: &dyn Fn() -> String,
    t: &mut Tally,
    checks: &mut Checks,
    prepare_cache: bool,
) -> bool {
    let _zone = cesium_tracy::zone!("translate program", "{:?}", p.stage);
    t.programs += 1;
    let mut emitted = false;
    match cesium_shader::spill::build(p) {
        Ok(program) => {
            // Listed or dynamically lifted structure walks as host ray queries, keeping the
            // active site table installed through structurisation, tracking, and DXIL emit.
            let (program, _active_sites) = match emit::sites::substitute_active(container, p, &program) {
                Some((lifted, guard)) => (lifted, Some(guard)),
                None => (program, None),
            };
            t.translated += 1;
            t.instructions += program.blocks.iter().map(|b| b.insts.len()).sum::<usize>();
            // Per-lane descriptors are traced on the per-lane form; its
            // failure is listed after the resources' and I/O's.
            let structured = structure::structure(&program);
            let lanes = structured.as_ref().ok();
            let res = match resource::track(&program, &p.layout, p.stage, lanes) {
                Ok(r) => {
                    tally_resources(p, &r, t);
                    Some(r)
                }
                Err(ShaderError::Unsupported { offset, what }) => {
                    t.fail(format!("resources: {what}"), || {
                        format!("{} {:?} at {offset:#x}", example(), p.stage)
                    });
                    None
                }
                Err(e) => {
                    t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage));
                    None
                }
            };
            let graphics = matches!(p.stage, HwStage::Vs | HwStage::Ps);
            let compute = p.stage == HwStage::Cs;
            let mut raised = None;
            if graphics || compute || p.stage == HwStage::Ms {
                t.io_programs += usize::from(graphics);
                match io::raise(&program, p) {
                    Ok(r) => {
                        if graphics {
                            tally_io(&r, t);
                        }
                        raised = Some(r);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => t
                        .fail(format!("I/O: {what}"), || {
                            format!("{} {:?} at {offset:#x}", example(), p.stage)
                        }),
                    Err(e) => t.fail(e.to_string(), || format!("{} {:?}", example(), p.stage)),
                }
            }
            let structured = match structured {
                Ok(s) => {
                    tally_structured(&program, &s, t);
                    Some(s)
                }
                Err(e) => {
                    let reason = match e {
                        ShaderError::Unsupported { what, .. } => format!("structure: {what}"),
                        ShaderError::Isa { reason, .. } => format!("structure: {reason}"),
                        e => e.to_string(),
                    };
                    t.fail(reason, || format!("{} {:?}", example(), p.stage));
                    None
                }
            };
            if let (Some(r), Some(i), Some(s)) = (res, raised, structured) {
                let label = || format!("{} {:?}", example(), p.stage);
                *counter(t, p.stage, 0) += 1;
                let emitted_res = if prepare_cache {
                    let h = emit::container_hash(container);
                    emit::translate_native(container, h, p, false, false).map(|(sh, _)| sh)
                } else {
                    emit::emit(container, p, &program, &s, &i, &r)
                };
                if let Some(report) = cesium_shader::emit::sites::last_lift_report() {
                    match report.outcome {
                        cesium_shader::LiftOutcome::LiftedTable { .. }
                        | cesium_shader::LiftOutcome::LiftedDynamic { .. } => {
                            t.lifted += 1;
                        }
                        cesium_shader::LiftOutcome::Fallback { ref reason, .. } => {
                            t.fallbacks += 1;
                            if t.fallback_notes.len() < 64 {
                                t.fallback_notes.push(format!("{hash}: {reason}"));
                            }
                        }
                        cesium_shader::LiftOutcome::NoWalks => {}
                    }
                }
                match emitted_res {
                    Ok(mut shader) => {
                        *counter(t, p.stage, 1) += 1;
                        emitted = true;
                        // Kills whose killed lanes go on with their quad.
                        let [by_quad, on] = emit::live_quads_lowered();
                        if by_quad + on > 0 {
                            t.live_quads += 1;
                            t.live_quad_kills[0] += by_quad as usize;
                            t.live_quad_kills[1] += on as usize;
                            if t.list {
                                t.lines.push(format!(
                                    "{}  killed lanes go on with their quad: {by_quad} kills a quad without a live lane leaves at, {on} every lane goes on past",
                                    label()
                                ));
                            }
                        }
                        let [made, left] = shader.lds_meetings;
                        if made + left > 0 {
                            t.lds_split += 1;
                            t.lds_meetings[0] += made as usize;
                            t.lds_meetings[1] += left as usize;
                            if t.list {
                                t.lines.push(format!("{}  LDS meetings: {made} made, {left} left out", label()));
                            }
                        }
                        // As the layer does, our own code in place of
                        // the translation's; the checks below are then of it.
                        let replaced = shader_replace::stage_name(shader.stage)
                            .and_then(|stage| shader_replace::apply(hash, stage, &mut shader));
                        if let Some(file) = replaced {
                            t.replaced += 1;
                            if t.list {
                                t.lines.push(format!("{}  replaced by {}", label(), file.display()));
                            }
                        }
                        check(shader, t, checks, label);
                    }
                    Err(ShaderError::Unsupported { offset, what }) => t
                        .fail(format!("emit: {what}"), || {
                            format!("{} at {offset:#x}", label())
                        }),
                    Err(e) => t.fail(format!("emit: {e}"), label),
                }
            }
        }
        Err(e) => {
            let reason = match e {
                ShaderError::Unsupported { what, .. } => format!("unsupported: {what}"),
                e => e.to_string(),
            };
            t.fail(reason, || format!("{} {:?}", example(), p.stage));
        }
    }
    if !emitted && let Some(stage) = shader_replace::stage_name(p.stage) {
        // As the layer does: a replacement with an interface of its own made from the layout.
        let replaced = shader_replace::without_translation(hash, stage, p).and_then(|mut shader| {
            shader_replace::apply(hash, stage, &mut shader).map(|file| (shader, file))
        });
        match replaced {
            Some((shader, file)) => {
                t.replaced += 1;
                let label = || format!("{} {:?}", example(), p.stage);
                if t.list {
                    t.lines.push(format!("{}  replaced without a translation by {}", label(), file.display()));
                }
                check(shader, t, checks, label);
            }
            None => shader_replace::untranslated(hash, stage),
        }
    }
    emitted
}

/// Validates an emitted shader if asked to.
fn check(
    mut shader: emit::HostShader,
    t: &mut Tally,
    checks: &mut Checks,
    label: impl Fn() -> String,
) {
    if t.list && !shader.half_views.is_empty() {
        t.lines.push(format!(
            "{}  moves halves as unsigned integers through table places {:?} ({} accesses)",
            label(),
            shader.half_views,
            shader.half_accesses
        ));
    }
    if t.list && !shader.slot_views.is_empty() {
        t.lines.push(format!(
            "{}  takes as a view's slot alone the table entries (table, entry) {:?}",
            label(),
            shader.slot_views
        ));
    }
    if t.list && shader.root_srvs.contains(&emit::SLOT_SHIFTS) {
        t.lines.push(format!("{}  adds raw view shifts (t253)", label()));
    }
    // `CESIUM_EMIT_DUMP` with `--list`: every emitted shader as a file.
    if t.list
        && let Ok(dir) = std::env::var("CESIUM_EMIT_DUMP")
    {
        let name: String = label()
            .chars()
            .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
            .collect();
        let _ = std::fs::write(
            format!("{dir}/{}.dxil", &name[name.len().saturating_sub(100)..]),
            &shader.dxil,
        );
    }
    if let Some((h, stub_ps)) = &checks.host {
        let made = match shader.stage {
            HwStage::Vs => h.pipeline(&shader, stub_ps).map(drop),
            HwStage::Cs => h.compute_pipeline(&shader).map(drop),
            HwStage::Ms => h.mesh_pipeline(&shader, stub_ps).map(drop),
            _ => host::stub_vs(&shader).and_then(|vs| h.pipeline(&vs, &shader).map(drop)),
        };
        match made {
            Ok(()) => {
                *counter(t, shader.stage, 3) += 1;
                if t.list {
                    t.lines.push(format!("{}  pipeline created", label()));
                }
            }
            Err(e) => t.fail(format!("pipeline: {e}"), &label),
        }
    }
    let Some(v) = checks.validator.as_mut() else {
        return;
    };
    match v.validate(&mut shader.dxil) {
        Ok(()) => {
            *counter(t, shader.stage, 2) += 1;
            if t.list {
                t.lines.push(format!("{}  validated", label()));
            }
        }
        Err(text) => {
            let first = text
                .lines()
                .find(|l| l.contains("error"))
                .unwrap_or(text.lines().next().unwrap_or(""))
                .to_owned();
            if let Ok(dir) = std::env::var("CESIUM_EMIT_DUMP") {
                let n = t
                    .failed
                    .get(&format!("validator: {first}"))
                    .map_or(0, |f| f.0);
                if n < 3 {
                    let name = format!(
                        "{dir}/{}_{n}",
                        first
                            .chars()
                            .filter(char::is_ascii_alphanumeric)
                            .take(40)
                            .collect::<String>()
                    );
                    let _ = std::fs::write(format!("{name}.dxil"), &shader.dxil);
                    let _ = std::fs::write(format!("{name}.txt"), format!("{}\n{text}", label()));
                }
            }
            t.fail(format!("validator: {first}"), label);
        }
    }
}

/// Emission counts of `stage`'s kind: 0 programs, 1 emitted, 2 validated,
/// 3 pipelines.
fn counter(t: &mut Tally, stage: HwStage, k: usize) -> &mut usize {
    let [a, b, c, d] = match stage {
        HwStage::Cs => [
            &mut t.cs_programs,
            &mut t.cs_emitted,
            &mut t.cs_validated,
            &mut t.cs_pipelines,
        ],
        HwStage::Ms => [
            &mut t.ms_programs,
            &mut t.ms_emitted,
            &mut t.ms_validated,
            &mut t.ms_pipelines,
        ],
        _ => [
            &mut t.emit_programs,
            &mut t.emitted,
            &mut t.validated,
            &mut t.pipelines,
        ],
    };
    [a, b, c, d].into_iter().nth(k).expect("0 to 3")
}

fn tally_io(r: &io::Io, t: &mut Tally) {
    t.io_raised += 1;
    for (_, i) in &r.interps {
        match i {
            io::Interp::Interpolated { .. } => t.interpolated += 1,
            io::Interp::Vertex { .. } => t.vertex_values += 1,
            io::Interp::Weighted { .. } => t.interpolated += 1,
        }
    }
    for e in &r.exports {
        let kind = match e.target {
            io::Target::Color(_) => "color",
            io::Target::Depth => "depth",
            io::Target::Null => "null",
            io::Target::Position(_) => "position",
            io::Target::Param { .. } => "param",
            io::Target::Unread => "unread param",
            io::Target::Primitive => "primitive",
            io::Target::PrimitiveParam { .. } => "primitive param",
        };
        *t.exports.entry(kind).or_default() += 1;
        t.compressed += usize::from(e.compressed);
    }
}

fn tally_resources(p: &NativeProgram, r: &resource::Resources, t: &mut Tally) {
    t.tracked += 1;
    t.scalar += r.scalar.len();
    t.dynamic += r.scalar.iter().filter(|s| s.1.dynamic.is_some()).count();
    let address = |load| r.scalar.iter().find(|s| s.0 == load).map(|s| s.1);
    let mut traced = HashSet::new();
    for leaf in r.descriptors.iter().flat_map(|d| d.source.leaves()) {
        let a = match *leaf {
            resource::Source::Loaded { load, .. } | resource::Source::Fetched { load, .. } => {
                t.loaded += 1;
                address(load)
            }
            resource::Source::Built { address, .. } => {
                t.built += 1;
                t.dynamic += usize::from(address.dynamic.is_some());
                Some(address)
            }
            resource::Source::Constant(_) => {
                t.constant += 1;
                None
            }
            resource::Source::Phi { .. }
            | resource::Source::Select { .. }
            | resource::Source::Lanes { .. }
            | resource::Source::LanePhi { .. } => {
                unreachable!("leaves are no phis, selects or per-lane choices")
            }
        };
        // Heaps hold dynamic resources, which no used entry lists; code
        // tables are no root parameter.
        if let Some(a) = a
            && a.param != resource::CODE
            && !matches!(
                p.layout[a.param].root,
                RootType::ResourceHeap | RootType::SamplerHeap
            )
        {
            traced.insert(p.layout[a.param].user_data);
        }
    }
    // Root constants are listed as a CBV, read straight from the SGPRs.
    traced.extend(
        r.params
            .iter()
            .map(|&(_, param, _)| &p.layout[param])
            .filter(|l| l.root == RootType::Constants)
            .map(|l| l.user_data),
    );
    let listed: HashSet<u8> = p.used.iter().map(|u| u.user_data).collect();
    t.used += p.used.len();
    // Immediate samplers are literals in the code: the distinct sampler
    // values (decoded) are matched against the listed entries, which do not
    // say which value is whose.
    let mut values: Vec<emit::StaticSampler> = Vec::new();
    for d in r
        .descriptors
        .iter()
        .filter(|d| d.role == resource::Role::Sampler)
    {
        for leaf in d.source.leaves() {
            if let resource::Source::Constant(words) = leaf
                && let Ok(w) = <[u32; 4]>::try_from(&words[..words.len().min(4)])
            {
                let s = emit::StaticSampler::from_words(w);
                if !values.contains(&s) {
                    values.push(s);
                }
            }
        }
    }
    // Engines often declare equal samplers at several registers, so equal
    // values may stand for several entries, but never more values than
    // entries.
    let immediate = p
        .used
        .iter()
        .filter(|u| u.root == RootType::ImmediateSampler)
        .count();
    let samplers_match = !values.is_empty() && values.len() <= immediate;
    let matched = |u: &&cesium_shader::UsedResource| {
        if u.root == RootType::ImmediateSampler {
            samplers_match
        } else {
            traced.contains(&u.user_data)
        }
    };
    for u in p.used.iter().filter(|u| !matched(u)) {
        *t.untraced_used
            .entry(format!("{:?} via {:?}", u.kind, u.root))
            .or_default() += 1;
    }
    t.unlisted += traced.difference(&listed).count();
}

fn tally_structured(program: &ir::Program, s: &structure::Structured, t: &mut Tally) {
    t.structured += 1;
    for (block, guards) in program.blocks.iter().zip(&s.guards) {
        t.vector += block
            .insts
            .iter()
            .filter(|i| i.read(ir::Reg::S(ir::EXEC)).is_some())
            .count();
        for &g in guards.iter().flatten() {
            t.guarded += 1;
            let support = s.bools.support(g);
            t.opaque += usize::from(support.iter().any(|a| matches!(a, Atom::Opaque(..))));
        }
    }
    for exit in &s.exits {
        if let LaneExit::Branch { when, .. } = *exit {
            if s.bools
                .support(when)
                .iter()
                .all(|a| matches!(a, Atom::Uniform(_)))
            {
                t.uniform_branches += 1;
            } else {
                t.lane_branches += 1;
            }
        }
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

/// Parses the `CESIUM_HOST_MAX_WAVE` override. Trim shell-added whitespace,
/// as other CESIUM switches do.
fn host_max_wave_from_env(value: Option<&str>) -> Option<u32> {
    value.and_then(|value| value.trim().parse().ok())
}

#[cfg(test)]
mod host_max_wave_tests {
    use super::{LiveLimit, escape_json_str, host_max_wave_from_env, parse_limit_command};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn host_max_wave_accepts_shell_whitespace() {
        assert_eq!(host_max_wave_from_env(Some("32 ")), Some(32));
        assert_eq!(host_max_wave_from_env(Some(" 64\n")), Some(64));
        assert_eq!(host_max_wave_from_env(Some("\t32\r\n")), Some(32));
    }

    #[test]
    fn host_max_wave_ignores_missing_or_invalid_values() {
        for value in [None, Some(""), Some("   "), Some("abc"), Some("4294967296")] {
            assert_eq!(host_max_wave_from_env(value), None, "{value:?}");
        }
    }

    #[test]
    fn limit_command_parses_positive_jobs_and_rejects_invalid() {
        assert_eq!(parse_limit_command("jobs 4"), Some(4));
        assert_eq!(parse_limit_command("  JOBS   12 \r\n"), Some(12));
        for bad in ["", "jobs", "jobs 0", "jobs -2", "jobs 4 extra", "threads 4"] {
            assert_eq!(parse_limit_command(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn escape_json_str_handles_quotes_backslashes_and_controls() {
        assert_eq!(
            escape_json_str("a\\b\"c\n\t\x01d"),
            "a\\\\b\\\"c\\n\\td"
        );
    }

    #[test]
    fn live_limit_parks_extra_workers_and_wakes_on_raise_or_finish() {
        let gate = Arc::new(LiveLimit::new(1));
        let woken = Arc::new(AtomicUsize::new(0));
        let mut handles = Vec::new();
        for id in 1..4 {
            let g = Arc::clone(&gate);
            let w = Arc::clone(&woken);
            handles.push(std::thread::spawn(move || {
                if g.wait_turn(id, 1) {
                    w.fetch_add(1, Ordering::SeqCst);
                }
            }));
        }
        // Raise limit to 2 -> worker 1 wakes up, workers 2 and 3 stay parked until epoch finishes.
        gate.set_limit(2);
        let start = std::time::Instant::now();
        while woken.load(Ordering::SeqCst) < 1 && start.elapsed().as_secs() < 2 {
            std::thread::yield_now();
        }
        assert_eq!(woken.load(Ordering::SeqCst), 1);
        // Marking epoch done wakes workers 2 and 3 cleanly with false.
        gate.mark_epoch_done(1);
        for h in handles {
            h.join().unwrap();
        }
        assert_eq!(woken.load(Ordering::SeqCst), 1);
    }
}
