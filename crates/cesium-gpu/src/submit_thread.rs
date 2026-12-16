//! Dedicated FIFO async submitter thread (`cesium-submit`).
//!
//! Decouples the title's synchronous `Queue::ExecuteCommandLists`,
//! `Queue::Signal`, `Queue::Wait`, queued PIX markers, and `Queue::PresentX`
//! from host GPU submission preparation (`Host::submit_locked`,
//! `queue::drain_held`, `Host::present`) onto a single `THREAD_PRIORITY_HIGHEST`,
//! primary-CCD-hinted worker thread.
//!
//! Safety invariants:
//! - Zero raw title stack pointers or un-retained COM pointers cross into
//!   `cesium-submit`: command lists are detached synchronously (`DetachedBatch` /
//!   `Parts`), `Queue` and `Fence` are COM-retained (`QueueRef` / `FenceRef`),
//!   `Present` textures are resolved to `Arc<HostTexture>`, Reflex frame IDs
//!   are popped synchronously via `reflex::take_submitting_frame()`, and
//!   DLSS-FG upscaler inputs are extracted from `PENDING` synchronously before
//!   `list::reset` can discard them.
//! - `cesium-submit` is the sole executor of `drain_held`, `host.submitted`
//!   submissions, and `Host::present` while active; `fence::signal`,
//!   `relay_land`, and `watch_values` coalesce wakeups via `NEEDS_RELEASE_HELD`.
//! - `drain_submit_queue()` is an immediate no-op when called from
//!   `cesium-submit` itself (`is_submit_thread()`) so internal settles
//!   (`late_met`, swap-chain resize/recreate, synchronous capture) can never
//!   self-deadlock.
//! - Present backpressure bounds in-flight async presents to at most 1 via
//!   `PresentGate` + RAII `PresentPermit` drop guard.

use std::cell::Cell;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, mpsc};
use std::time::{Duration, Instant};

/// Brief busy-spin window before parking `cesium-submit` on its condvar so
/// title-thread wakeup latency stays below ~2 us during active frames while
/// idling at 0% CPU during loading screens or frame caps.
const IDLE_SPIN: Duration = Duration::from_micros(20);

/// Maximum number of async `Present` handoffs allowed in flight at once.
const MAX_PENDING_PRESENTS: usize = 1;

thread_local! {
    /// True only while executing on the dedicated `cesium-submit` worker thread.
    static IN_SUBMIT_THREAD: Cell<bool> = const { Cell::new(false) };
}

/// Whether the calling thread is the dedicated `cesium-submit` worker.
#[inline]
pub(crate) fn is_submit_thread() -> bool {
    IN_SUBMIT_THREAD.with(Cell::get)
}

/// Pure activation resolver: async submission requires both `host::late()`
/// (`!CESIUM_GPU_TIMING=1`) and `CESIUM_ASYNC_SUBMIT` enabled (default on).
#[cfg(test)]
#[inline]
pub(crate) fn should_activate(late: bool, env_value: Option<&std::ffi::OsStr>) -> bool {
    late && crate::perf_flags::flag_on(env_value)
}

/// Whether the dedicated `cesium-submit` async submitter path is active.
///
/// In normal builds, defaults ON whenever `crate::host::late()` is true and
/// `CESIUM_ASYNC_SUBMIT` is not `0` / `off`, logging once at `INFO`.
/// In unit tests (`#[cfg(test)]`), defaults OFF so existing synchronous
/// `queue` / `fence` / `host` tests remain deterministic and race-free;
/// `submit_thread`'s own tests exercise `SubmitChannel` and `should_activate`
/// directly.
#[cfg(not(test))]
#[inline]
pub(crate) fn active() -> bool {
    static ACTIVE: OnceLock<bool> = OnceLock::new();
    *ACTIVE.get_or_init(|| {
        let late = crate::host::late();
        let flag = crate::perf_flags::async_submit();
        let on = late && flag;
        tracing::info!(
            on,
            late,
            flag,
            "cesium-submit: dedicated FIFO async submitter {}",
            if on { "active" } else { "disabled" }
        );
        on
    })
}

#[cfg(test)]
#[inline]
pub(crate) fn active() -> bool {
    false
}

/// Resolved owned target textures for an async `Present` command (zero raw
/// title stack or COM resource pointers).
pub(crate) struct PresentTarget {
    pub(crate) texture: Arc<crate::resource::HostTexture>,
    pub(crate) over: Vec<Arc<crate::resource::HostTexture>>,
    /// Raw address value retained strictly for diagnostic log formatting (never
    /// dereferenced on `cesium-submit`).
    #[cfg(feature = "diagnostics")]
    pub(crate) resource_addr: usize,
}

/// One FIFO command handed from the title Submit thread to `cesium-submit`.
pub(crate) enum SubmitCmd {
    Execute {
        queue: crate::queue::QueueRef,
        prefix: Option<crate::list::DetachedBatch>,
        suffix: crate::list::Parts,
        fg_inputs: Option<crate::dlssfg::SubmittedInputs>,
    },
    Signal {
        queue: Option<crate::queue::QueueRef>,
        fence: crate::fence::FenceRef,
        value: u64,
    },
    Wait {
        queue: crate::queue::QueueRef,
        fence: crate::fence::FenceRef,
        value: u64,
    },
    Pix {
        queue: crate::queue::QueueRef,
        op: crate::queue::PixOp,
    },
    Present {
        queue: Option<crate::queue::QueueRef>,
        frame: u64,
        target: Option<PresentTarget>,
        reflex_frame: Option<crate::reflex::Frame>,
        done: Option<mpsc::Sender<()>>,
        permit: PresentPermit,
    },
}

/// Bounded in-flight Present semaphore (`PENDING_PRESENTS < max_in_flight`).
struct PresentGate {
    pending: Mutex<usize>,
    cv: Condvar,
    pending_atomic: AtomicUsize,
    max_in_flight: usize,
}

impl PresentGate {
    fn new(max_in_flight: usize) -> Arc<Self> {
        Arc::new(Self {
            pending: Mutex::new(0),
            cv: Condvar::new(),
            pending_atomic: AtomicUsize::new(0),
            max_in_flight,
        })
    }

    fn acquire(self: &Arc<Self>) -> PresentPermit {
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        while *pending >= self.max_in_flight {
            pending = self.cv.wait(pending).unwrap_or_else(|e| e.into_inner());
        }
        *pending += 1;
        self.pending_atomic.store(*pending, Ordering::Release);
        drop(pending);
        PresentPermit { gate: Arc::clone(self) }
    }

    #[cfg(test)]
    fn pending(&self) -> usize {
        self.pending_atomic.load(Ordering::Acquire)
    }
}

/// RAII drop guard guaranteeing `PENDING_PRESENTS` is decremented and waiters
/// notified even on early returns or panics.
pub(crate) struct PresentPermit {
    gate: Arc<PresentGate>,
}

impl Drop for PresentPermit {
    fn drop(&mut self) {
        let mut pending = self.gate.pending.lock().unwrap_or_else(|e| e.into_inner());
        *pending = pending.saturating_sub(1);
        self.gate.pending_atomic.store(*pending, Ordering::Release);
        drop(pending);
        self.gate.cv.notify_all();
    }
}

enum WorkerItem<C> {
    Cmd(C),
    Drain,
}

struct QueueState<C> {
    queue: VecDeque<(u64, WorkerItem<C>)>,
    enqueued: u64,
    completed: u64,
    drain_waiters: usize,
    shutdown: bool,
}

/// Reusable single-worker FIFO channel backing both the global `cesium-submit`
/// thread and isolated unit-test workers.
struct SubmitChannel<C> {
    state: Mutex<QueueState<C>>,
    work_cv: Condvar,
    done_cv: Condvar,
    enqueued_atomic: AtomicU64,
    completed_atomic: AtomicU64,
    needs_release_held: AtomicBool,
    releasing_held: AtomicBool,
    worker_parked: AtomicBool,
    shutdown_atomic: AtomicBool,
    present_gate: Arc<PresentGate>,
}

impl<C: Send + 'static> SubmitChannel<C> {
    fn new(max_pending_presents: usize) -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(QueueState {
                queue: VecDeque::with_capacity(64),
                enqueued: 0,
                completed: 0,
                drain_waiters: 0,
                shutdown: false,
            }),
            work_cv: Condvar::new(),
            done_cv: Condvar::new(),
            enqueued_atomic: AtomicU64::new(0),
            completed_atomic: AtomicU64::new(0),
            needs_release_held: AtomicBool::new(false),
            releasing_held: AtomicBool::new(false),
            worker_parked: AtomicBool::new(false),
            shutdown_atomic: AtomicBool::new(false),
            present_gate: PresentGate::new(max_pending_presents),
        })
    }

    fn spawn(
        self: &Arc<Self>,
        name: &str,
        on_start: impl FnOnce() + Send + 'static,
        mut on_cmd: impl FnMut(C) + Send + 'static,
        mut on_release_held: impl FnMut() + Send + 'static,
    ) -> std::io::Result<std::thread::JoinHandle<()>> {
        let core = Arc::clone(self);
        std::thread::Builder::new().name(name.into()).spawn(move || {
            struct WorkerExitGuard<C> {
                core: Arc<SubmitChannel<C>>,
            }
            impl<C> Drop for WorkerExitGuard<C> {
                fn drop(&mut self) {
                    IN_SUBMIT_THREAD.with(|flag| flag.set(false));
                    self.core.releasing_held.store(false, Ordering::Release);
                    self.core.worker_parked.store(false, Ordering::Release);
                    self.core.shutdown_atomic.store(true, Ordering::Release);
                    let dropped = {
                        let mut state = self.core.state.lock().unwrap_or_else(|e| e.into_inner());
                        state.shutdown = true;
                        std::mem::take(&mut state.queue)
                    };
                    self.core.done_cv.notify_all();
                    self.core.work_cv.notify_all();
                    drop(dropped);
                }
            }
            IN_SUBMIT_THREAD.with(|flag| flag.set(true));
            let _reset = WorkerExitGuard { core: Arc::clone(&core) };
            on_start();
            core.run_loop(&mut on_cmd, &mut on_release_held);
        })
    }

    fn enqueue(&self, cmd: C) -> u64 {
        let (seq, wake) = {
            let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if state.shutdown {
                drop(state);
                drop(cmd);
                return 0;
            }
            state.enqueued += 1;
            let seq = state.enqueued;
            state.queue.push_back((seq, WorkerItem::Cmd(cmd)));
            self.enqueued_atomic.store(seq, Ordering::Release);
            let wake = self.worker_parked.load(Ordering::Relaxed);
            (seq, wake)
        };
        if wake {
            self.work_cv.notify_one();
        }
        seq
    }

    /// Coalesced lock-free wakeup asking the worker to run `release_held`.
    /// Uses a Dekker `SeqCst` handshake against `worker_parked` so wakeups are
    /// never lost while remaining lock-free whenever the worker is active or
    /// spinning.
    fn notify_release_held(&self) {
        self.needs_release_held.store(true, Ordering::SeqCst);
        if self.worker_parked.load(Ordering::SeqCst) {
            let _guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            self.work_cv.notify_one();
        }
    }

    /// Blocks until every command enqueued (and every `notify_release_held`
    /// flagged) before this call has finished executing on the worker.
    /// Immediate no-op when called from the worker thread itself.
    fn drain(&self) {
        if is_submit_thread() {
            return;
        }
        let enq = self.enqueued_atomic.load(Ordering::Acquire);
        let comp = self.completed_atomic.load(Ordering::Acquire);
        if comp >= enq
            && !self.needs_release_held.load(Ordering::SeqCst)
            && !self.releasing_held.load(Ordering::Acquire)
        {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.completed >= state.enqueued
            && !self.needs_release_held.load(Ordering::SeqCst)
            && !self.releasing_held.load(Ordering::Acquire)
        {
            return;
        }
        if state.shutdown {
            return;
        }
        state.enqueued += 1;
        let target = state.enqueued;
        state.queue.push_back((target, WorkerItem::Drain));
        self.enqueued_atomic.store(target, Ordering::Release);
        state.drain_waiters += 1;
        self.work_cv.notify_one();
        state = self
            .done_cv
            .wait_while(state, |s| s.completed < target && !s.shutdown)
            .unwrap_or_else(|e| e.into_inner());
        state.drain_waiters -= 1;
    }

    fn acquire_present_permit(&self) -> PresentPermit {
        self.present_gate.acquire()
    }

    fn run_release_held(&self, on_release_held: &mut impl FnMut()) {
        if !self.needs_release_held.load(Ordering::Acquire) {
            return;
        }
        self.releasing_held.store(true, Ordering::SeqCst);
        while self.needs_release_held.swap(false, Ordering::SeqCst) {
            on_release_held();
        }
        self.releasing_held.store(false, Ordering::Release);
    }

    fn run_loop(&self, on_cmd: &mut impl FnMut(C), on_release_held: &mut impl FnMut()) {
        let mut last_completed = 0u64;
        loop {
            self.run_release_held(on_release_held);

            let mut next = {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                if state.shutdown && state.queue.is_empty() {
                    break;
                }
                state.queue.pop_front()
            };

            if next.is_none() {
                let spin_start = Instant::now();
                while self.enqueued_atomic.load(Ordering::Acquire) <= last_completed
                    && !self.needs_release_held.load(Ordering::Acquire)
                    && !self.shutdown_atomic.load(Ordering::Acquire)
                    && spin_start.elapsed() < IDLE_SPIN
                {
                    for _ in 0..16 {
                        std::hint::spin_loop();
                    }
                }

                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                loop {
                    if let Some(item) = state.queue.pop_front() {
                        next = Some(item);
                        break;
                    }
                    if self.needs_release_held.load(Ordering::SeqCst) {
                        break;
                    }
                    if state.shutdown {
                        return;
                    }
                    self.worker_parked.store(true, Ordering::SeqCst);
                    if !state.queue.is_empty()
                        || self.needs_release_held.load(Ordering::SeqCst)
                        || state.shutdown
                    {
                        self.worker_parked.store(false, Ordering::Relaxed);
                        continue;
                    }
                    let _noted = crate::stall::doing(crate::stall::Doing::Idle, 0);
                    state = self.work_cv.wait(state).unwrap_or_else(|e| e.into_inner());
                    self.worker_parked.store(false, Ordering::Relaxed);
                }
            }

            let Some((seq, item)) = next else {
                continue;
            };

            match item {
                WorkerItem::Cmd(cmd) => on_cmd(cmd),
                // `run_release_held` right below drains any pending wakeup
                // before `state.completed` advances to `seq`.
                WorkerItem::Drain => {}
            }

            self.run_release_held(on_release_held);

            {
                let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
                state.completed = seq;
                last_completed = seq;
                self.completed_atomic.store(seq, Ordering::Release);
                if state.drain_waiters > 0 {
                    self.done_cv.notify_all();
                }
            }
        }
    }

    #[cfg(test)]
    fn shutdown(&self) {
        self.shutdown_atomic.store(true, Ordering::Release);
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.shutdown = true;
        drop(state);
        self.work_cv.notify_all();
        self.done_cv.notify_all();
    }
}

static WORKER: OnceLock<Arc<SubmitChannel<SubmitCmd>>> = OnceLock::new();

fn worker() -> &'static Arc<SubmitChannel<SubmitCmd>> {
    WORKER.get_or_init(|| {
        let channel = SubmitChannel::new(MAX_PENDING_PRESENTS);
        let res = channel.spawn(
            "cesium-submit",
            || {
                crate::host::frame_thread();
                crate::host::hint_primary_domain_thread_once();
                crate::list::elevate_thread_priority("the async submission thread");
                #[cfg(feature = "diagnostics")]
                crate::copystat::own_thread();
            },
            execute_cmd,
            || {
                crate::list::elevate_thread_priority("the async submission thread");
                crate::queue::release_held(crate::queue::Releaser::Helper);
            },
        );
        if let Err(e) = res {
            crate::host::fail(format_args!("no dedicated async submission thread (cesium-submit): {e}"));
        }
        channel
    })
}

fn execute_cmd(cmd: SubmitCmd) {
    crate::list::elevate_thread_priority("the async submission thread");
    match cmd {
        SubmitCmd::Execute { queue, prefix, suffix, fg_inputs } => {
            crate::queue::run_execute_from_worker(queue, prefix, suffix, fg_inputs);
        }
        SubmitCmd::Signal { queue, fence, value } => {
            crate::queue::run_signal_from_worker(queue, fence, value);
        }
        SubmitCmd::Wait { queue, fence, value } => {
            crate::queue::run_wait_from_worker(queue, fence, value);
        }
        SubmitCmd::Pix { queue, op } => {
            crate::queue::run_pix_from_worker(queue, op);
        }
        SubmitCmd::Present { queue, frame, target, reflex_frame, done, permit } => {
            // Run present with `permit` owned by the inner helper so `permit`
            // is guaranteed to drop (releasing `PENDING_PRESENTS` and waking
            // any backpressured title thread) BEFORE `done` unblocks a
            // synchronous `read_now` capture caller.
            run_present_with_permit(queue, frame, target, reflex_frame, permit);
            if let Some(tx) = done {
                let _ = tx.send(());
            }
        }
    }
}

fn run_present_with_permit(
    queue: Option<crate::queue::QueueRef>,
    frame: u64,
    target: Option<PresentTarget>,
    reflex_frame: Option<crate::reflex::Frame>,
    _permit: PresentPermit,
) {
    crate::queue::run_present_from_worker(queue, frame, target, reflex_frame);
}

/// Enqueues a pre-detached `ExecuteCommandLists` batch onto `cesium-submit`.
pub(crate) fn enqueue_execute(
    queue: crate::queue::QueueRef,
    prefix: Option<crate::list::DetachedBatch>,
    suffix: crate::list::Parts,
    fg_inputs: Option<crate::dlssfg::SubmittedInputs>,
) {
    // Proactively wake `cesium-copyfeed` only once enough buffered small fed-heap
    // writes have accumulated (`>= STAGE_WAKE_BYTES`) so background WC staging
    // overlaps submission handoff without fragmenting small coalesced batches.
    if crate::heapfeed::pending_bytes() >= crate::heapfeed::STAGE_WAKE_BYTES {
        crate::host::wake_copyfeed_heap();
    }
    worker().enqueue(SubmitCmd::Execute { queue, prefix, suffix, fg_inputs });
}

/// Enqueues a COM-retained `Queue::Signal` onto `cesium-submit`.
pub(crate) fn enqueue_signal(
    queue: Option<crate::queue::QueueRef>,
    fence: crate::fence::FenceRef,
    value: u64,
) {
    worker().enqueue(SubmitCmd::Signal { queue, fence, value });
}

/// Enqueues a COM-retained `Queue::Wait` onto `cesium-submit`.
pub(crate) fn enqueue_wait(
    queue: crate::queue::QueueRef,
    fence: crate::fence::FenceRef,
    value: u64,
) {
    worker().enqueue(SubmitCmd::Wait { queue, fence, value });
}

/// Enqueues a forwarded PIX queue marker/event onto `cesium-submit`.
pub(crate) fn enqueue_pix(queue: crate::queue::QueueRef, op: crate::queue::PixOp) {
    worker().enqueue(SubmitCmd::Pix { queue, op });
}

/// Enqueues a `Present` onto `cesium-submit` with bounded 1-in-flight
/// backpressure. Blocks until completion when `read_now` is true (synchronous
/// frame capture / diagnostics listing).
pub(crate) fn enqueue_present(
    queue: Option<crate::queue::QueueRef>,
    frame: u64,
    target: Option<PresentTarget>,
    reflex_frame: Option<crate::reflex::Frame>,
    read_now: bool,
) {
    let w = worker();
    let permit = w.acquire_present_permit();
    let (done, rx) = if read_now {
        let (tx, rx) = mpsc::channel();
        (Some(tx), Some(rx))
    } else {
        (None, None)
    };
    w.enqueue(SubmitCmd::Present { queue, frame, target, reflex_frame, done, permit });
    if let Some(rx) = rx {
        let _ = rx.recv();
    }
}

/// Requests a coalesced `queue::release_held` pass on `cesium-submit`.
/// No-op if the worker has never been started yet.
pub(crate) fn notify_release_held() {
    if let Some(w) = WORKER.get() {
        w.notify_release_held();
    }
}

/// Waits until all commands and `release_held` wakeups already queued on
/// `cesium-submit` have completed.
///
/// Immediate no-op when called from `cesium-submit` itself (prevents
/// self-deadlock during internal `settle_now` / `late_met` / resize) or when
/// `cesium-submit` has not been started.
pub(crate) fn drain_submit_queue() {
    if is_submit_thread() {
        return;
    }
    if let Some(w) = WORKER.get() {
        w.drain();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsStr;

    #[test]
    fn strict_fifo_ordering_execute_signal_wait_present() {
        #[derive(Debug, PartialEq, Eq)]
        enum Op {
            Execute(u32),
            Signal(u32),
            Wait(u32),
            Present(u32),
        }

        let channel = SubmitChannel::<Op>::new(MAX_PENDING_PRESENTS);
        let log = Arc::new(Mutex::new(Vec::new()));
        let log_w = Arc::clone(&log);
        let handle = channel
            .spawn(
                "cesium-submit-test-fifo",
                || {},
                move |op| {
                    log_w.lock().unwrap().push(op);
                },
                || {},
            )
            .unwrap();

        let expected = vec![
            Op::Execute(1),
            Op::Signal(1),
            Op::Wait(1),
            Op::Execute(2),
            Op::Present(1),
            Op::Execute(3),
            Op::Signal(2),
            Op::Present(2),
        ];
        for op in [
            Op::Execute(1),
            Op::Signal(1),
            Op::Wait(1),
            Op::Execute(2),
            Op::Present(1),
            Op::Execute(3),
            Op::Signal(2),
            Op::Present(2),
        ] {
            channel.enqueue(op);
        }
        channel.drain();
        assert_eq!(*log.lock().unwrap(), expected);

        channel.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn drain_on_submit_thread_is_immediate_noop_without_self_deadlock() {
        let channel = SubmitChannel::<()>::new(MAX_PENDING_PRESENTS);
        let channel_w = Arc::clone(&channel);
        let observed_tls = Arc::new(AtomicBool::new(false));
        let observed_w = Arc::clone(&observed_tls);
        let ran = Arc::new(AtomicUsize::new(0));
        let ran_w = Arc::clone(&ran);

        let handle = channel
            .spawn(
                "cesium-submit-test-noop-drain",
                || {},
                move |()| {
                    observed_w.store(is_submit_thread(), Ordering::Release);
                    // Both the channel-local drain and global drain_submit_queue
                    // must return immediately on the worker thread without
                    // deadlocking even while work is still queued behind us.
                    channel_w.drain();
                    drain_submit_queue();
                    ran_w.fetch_add(1, Ordering::Relaxed);
                },
                || {},
            )
            .unwrap();

        assert!(!is_submit_thread());
        channel.enqueue(());
        channel.enqueue(());
        channel.drain();
        assert!(observed_tls.load(Ordering::Acquire));
        assert_eq!(ran.load(Ordering::Relaxed), 2);

        channel.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn pending_presents_bounded_backpressure_and_drop_guard_cleanup() {
        enum PresentOp {
            Hold {
                entered: mpsc::Sender<()>,
                release: mpsc::Receiver<()>,
                permit: PresentPermit,
            },
            EarlyReturn {
                permit: PresentPermit,
            },
        }

        let channel = SubmitChannel::<PresentOp>::new(1);
        let done_count = Arc::new(AtomicUsize::new(0));
        let done_w = Arc::clone(&done_count);

        let handle = channel
            .spawn(
                "cesium-submit-test-present-bp",
                || {},
                move |op| match op {
                    PresentOp::Hold { entered, release, permit } => {
                        let _permit = permit;
                        let _ = entered.send(());
                        let _ = release.recv();
                        done_w.fetch_add(1, Ordering::Relaxed);
                    }
                    PresentOp::EarlyReturn { permit } => {
                        // Drop guard runs on early return without manual release.
                        let _permit = permit;
                        done_w.fetch_add(1, Ordering::Relaxed);
                        return;
                    }
                },
                || {},
            )
            .unwrap();

        // Frame 1 acquires the single in-flight permit and blocks inside worker.
        let (entered_tx, entered_rx) = mpsc::channel();
        let (release_tx, release_rx) = mpsc::channel();
        let p1 = channel.acquire_present_permit();
        assert_eq!(channel.present_gate.pending(), 1);
        channel.enqueue(PresentOp::Hold {
            entered: entered_tx,
            release: release_rx,
            permit: p1,
        });
        entered_rx.recv_timeout(Duration::from_secs(5)).unwrap();

        // Frame 2 attempting to acquire a permit MUST block while Frame 1 is in flight.
        let channel_t2 = Arc::clone(&channel);
        let (acquired_tx, acquired_rx) = mpsc::channel();
        let producer = std::thread::spawn(move || {
            let p2 = channel_t2.acquire_present_permit();
            let _ = acquired_tx.send(());
            channel_t2.enqueue(PresentOp::EarlyReturn { permit: p2 });
        });

        assert!(
            matches!(
                acquired_rx.recv_timeout(Duration::from_millis(30)),
                Err(mpsc::RecvTimeoutError::Timeout)
            ),
            "second present must block while PENDING_PRESENTS == 1"
        );
        assert_eq!(channel.present_gate.pending(), 1);

        // Release Frame 1 -> permit drops -> Frame 2 acquires immediately and
        // its EarlyReturn drops the permit cleanly back to 0.
        release_tx.send(()).unwrap();
        acquired_rx.recv_timeout(Duration::from_secs(5)).unwrap();
        producer.join().unwrap();
        channel.drain();
        assert_eq!(done_count.load(Ordering::Relaxed), 2);
        assert_eq!(channel.present_gate.pending(), 0);

        // Panic/unwind inside permit owner still cleans up PENDING_PRESENTS to 0.
        let permit = channel.acquire_present_permit();
        assert_eq!(channel.present_gate.pending(), 1);
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(move || {
            let _guard = permit;
            panic!("simulated present error unwind");
        }));
        assert_eq!(channel.present_gate.pending(), 0);

        channel.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn needs_release_held_coalesced_wakeup_from_parked_and_busy_states() {
        let channel = SubmitChannel::<mpsc::Receiver<()>>::new(MAX_PENDING_PRESENTS);
        let release_calls = Arc::new(AtomicUsize::new(0));
        let release_w = Arc::clone(&release_calls);
        let (woke_tx, woke_rx) = mpsc::channel();
        let woke_tx = Mutex::new(woke_tx);

        let handle = channel
            .spawn(
                "cesium-submit-test-release-held",
                || {},
                move |gate| {
                    let _ = gate.recv();
                },
                move || {
                    let n = release_w.fetch_add(1, Ordering::SeqCst) + 1;
                    let _ = woke_tx.lock().unwrap().send(n);
                },
            )
            .unwrap();

        // 1. Coalescing while worker is busy executing a command: 8 back-to-back
        //    wakeups coalesce into at most a couple of drain passes and never drop.
        let (gate_tx, gate_rx) = mpsc::channel();
        channel.enqueue(gate_rx);
        std::thread::sleep(Duration::from_millis(5));
        for _ in 0..8 {
            channel.notify_release_held();
        }
        gate_tx.send(()).unwrap();
        channel.drain();
        let after_busy = release_calls.load(Ordering::SeqCst);
        assert!(
            (1..=2).contains(&after_busy),
            "8 notifications while busy should coalesce, got {after_busy}"
        );
        while woke_rx.try_recv().is_ok() {}

        // 2. Wakeup from condvar-parked idle state (sleep well past 20 us IDLE_SPIN):
        //    Dekker handshake guarantees zero lost wakeups.
        std::thread::sleep(Duration::from_millis(10));
        assert!(channel.worker_parked.load(Ordering::Acquire));
        channel.notify_release_held();
        let n = woke_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("parked worker must wake on notify_release_held");
        assert!(n > after_busy);
        channel.drain();

        channel.shutdown();
        handle.join().unwrap();
    }

    #[test]
    fn async_submit_env_parsing_and_late_gate() {
        for val in [None, Some(""), Some("1"), Some("on"), Some("ON"), Some(" 1 ")] {
            assert!(
                should_activate(true, val.map(OsStr::new)),
                "late=true val={val:?} should activate async submit"
            );
            assert!(
                !should_activate(false, val.map(OsStr::new)),
                "late=false (CESIUM_GPU_TIMING=1) must disable async submit"
            );
        }
        for val in ["0", "off", "OFF", "Off", " 0 ", "off ", "\t0\r\n"] {
            assert!(
                !should_activate(true, Some(OsStr::new(val))),
                "CESIUM_ASYNC_SUBMIT={val:?} must disable async submit"
            );
        }
    }

    #[test]
    fn reflex_take_submitting_frame_prevents_overlapping_frame_clobber() {
        let mut harness = crate::reflex::testing::HandoffHarness::default();
        harness.post_tick_frame(101);
        harness.post_tick_frame(102);

        // Title Submit thread begins Frame 101, then pops it synchronously at PresentX.
        assert_eq!(harness.submit_begin(), 101);
        let handed_101 = harness.take_submitting_frame();
        assert_eq!(handed_101, (101, true));

        // Title Submit thread immediately starts Frame 102 BEFORE cesium-submit
        // runs Present(101): Frame 102 installs into `current` without clobbering
        // the already-popped `handed_101`.
        assert_eq!(harness.submit_begin(), 102);

        // cesium-submit runs Present(101) with its handed Frame (101, true), while
        // Frame 102 remains intact in `current` until PresentX(102) pops it.
        assert_eq!(handed_101.0, 101);
        let handed_102 = harness.take_submitting_frame();
        assert_eq!(handed_102, (102, true));

        // Unposted / loading-screen present allocates a monotonic fallback ID.
        let fallback = harness.take_submitting_frame();
        assert_eq!(fallback, (1, false));
    }

    #[test]
    fn queue_ref_retains_queue_across_worker_thread_drop() {
        use crate::object::{self, S_OK, This};

        assert!(crate::queue::QueueRef::try_retain(std::ptr::null()).is_none());

        let desc = crate::queue::QueueDesc::for_test(0);
        let mut raw_q: This = std::ptr::null();
        assert_eq!(
            crate::queue::create(
                std::ptr::null(),
                &raw const desc,
                &crate::resource::PAGEABLE_IIDS[0],
                &mut raw_q,
            ),
            S_OK
        );
        assert!(!raw_q.is_null());

        let retained = crate::queue::QueueRef::retain(raw_q);
        // Title releases its own reference while `cesium-submit` still holds `retained`.
        let release_com = |obj: This| -> u32 {
            // SAFETY: `obj` is a live COM `Queue` whose slot 2 is `IUnknown::Release`.
            let rel: extern "system" fn(This) -> u32 =
                unsafe { std::mem::transmute(*(*obj).table().add(2)) };
            rel(obj)
        };
        assert_eq!(release_com(raw_q), 1, "QueueRef must keep Queue alive after title Release");

        let channel = SubmitChannel::<crate::queue::QueueRef>::new(MAX_PENDING_PRESENTS);
        let seen_addr = Arc::new(AtomicUsize::new(0));
        let seen_w = Arc::clone(&seen_addr);
        let handle = channel
            .spawn(
                "cesium-submit-test-qref",
                || {},
                move |qref| {
                    seen_w.store(qref.as_this() as usize, Ordering::Release);
                    // `qref` drops here on the worker thread, releasing the final COM ref.
                },
                || {},
            )
            .unwrap();

        channel.enqueue(retained);
        channel.drain();
        assert_eq!(seen_addr.load(Ordering::Acquire), raw_q as usize);

        // Verify `object::add_ref` / `QueueRef` did not leak or double-free;
        // worker exited cleanly.
        channel.shutdown();
        handle.join().unwrap();
        let _ = object::S_OK;
    }

    #[test]
    fn worker_panic_unwind_clears_releasing_held_and_unblocks_drain_waiters() {
        let channel = SubmitChannel::<bool>::new(1);
        let handle = channel
            .spawn(
                "cesium-submit-test-panic-unwind",
                || {},
                move |boom| {
                    if boom {
                        panic!("simulated submit worker panic");
                    }
                },
                || {},
            )
            .unwrap();

        channel.enqueue(false);
        channel.drain();

        // Trigger panic on worker and verify drain unblocks rather than deadlocking.
        channel.enqueue(true);
        let (done_tx, done_rx) = mpsc::channel();
        let ch_drain = Arc::clone(&channel);
        let waiter = std::thread::spawn(move || {
            ch_drain.drain();
            let _ = done_tx.send(());
        });
        done_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("drain must unblock when submit worker unwinds on panic");
        waiter.join().unwrap();
        assert!(!channel.releasing_held.load(Ordering::Acquire));
        assert!(channel.shutdown_atomic.load(Ordering::Acquire));
        assert!(handle.join().is_err());
    }
}
