//! Reads of title memory in place, without a call into the system (x86_64
//! builds), where we know the pages are readable before touching them.
//!
//! A refresh reads title memory through the kernel
//! (`crate::host::copy_mapped`, `ReadProcessMemory` of our own process) so
//! that a page that is not there (the runtime remapping it, a streamed
//! texture's missing mips) makes the read fail instead of faulting. That is
//! a system call per range: 19,592 a frame in the refresh phase of one run,
//! 75.9 ms with their bytes, and under Wine each one also takes the lock
//! over the process's memory map.
//!
//! Here the bytes are copied by runtime-dispatched x86_64 leaf routines:
//! 64-byte/iter unrolled SSE2 (`cesium_read_in_place_sse2`) up to 1 KiB and as
//! the non-AVX2 fallback, 128-byte/iter AVX2 (`cesium_read_in_place_avx2`) above
//! 1 KiB for write-back / small WC destinations, and 128-byte/iter AVX2
//! non-temporal streaming stores (`cesium_read_in_place_avx2_nt`) at >= 4 KiB
//! strictly for write-only D3D12 WC staging destinations. Only where the source
//! is known readable from our own notes, decided before the copy
//! (`crate::watch::read_only_why`): every 64 KiB block of the range is
//! view memory we made read-only ourselves and the runtime has not remapped
//! since, and the copy runs while the runtime cannot remap it
//! (`crate::watch::title_memory_reading_now`). Only into memory of ours
//! (`crate::host::read_to`). Anything else (write-watched heaps, whose
//! protection is the title's; blocks open for writing; memory that is no
//! title memory, such as the thread stack beside title memory that one run
//! read through its guard page) goes through the kernel, as before.
//!
//! Two kinds of memory are read in place with the guards not asked:
//! - a range that lies whole in one of the title's heaps committed at their
//!   reservation, the write-combined heap and the coherent heaps
//!   (`crate::regions::in_committed_heap`), with nothing asked at all: the
//!   title makes each with one call that reserves and commits it readable
//!   and writable, the runtime answers the call with plain committed memory
//!   and maps no view into it (`cesium_hle`, `XMemVirtualAlloc`), the
//!   title has no call that changes a protection, and it frees them only as
//!   it ends. Buffer objects' and taken buffers' bytes are read from them
//!   at every close of a lock;
//! - a range that views the runtime mapped show whole
//!   (`crate::titleviews::shown`), asked while the mapping holds still, for
//!   every reader ([`read`] says why such a view is readable).
//!
//! A vectored handler stays as a backstop: an access violation or in-page
//! error within the copy routine's load/store range sends the thread to the
//! failure return, and the kernel then reads the range. The reads above
//! expect none; one reader relies on it ([`copy_known`] of memory that
//! may be gone). Guard pages and stack overflows are not taken.

#[cfg(target_arch = "x86_64")]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl cesium_read_in_place_sse2",
    ".def cesium_read_in_place_sse2; .scl 2; .type 32; .endef",
    ".seh_proc cesium_read_in_place_sse2",
    "cesium_read_in_place_sse2:",
    ".seh_endprologue",
    ".globl cesium_read_in_place_sse2_start",
    "cesium_read_in_place_sse2_start:",
    "cmp r8, 64",
    "jb .Lsse2_16",
    ".p2align 4",
    ".Lsse2_64:",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmm1, xmmword ptr [rdx + 16]",
    "movdqu xmm2, xmmword ptr [rdx + 32]",
    "movdqu xmm3, xmmword ptr [rdx + 48]",
    "movdqu xmmword ptr [rcx], xmm0",
    "movdqu xmmword ptr [rcx + 16], xmm1",
    "movdqu xmmword ptr [rcx + 32], xmm2",
    "movdqu xmmword ptr [rcx + 48], xmm3",
    "add rdx, 64",
    "add rcx, 64",
    "sub r8, 64",
    "cmp r8, 64",
    "jae .Lsse2_64",
    ".Lsse2_16:",
    "cmp r8, 16",
    "jb .Lsse2_tail",
    ".Lsse2_16_loop:",
    "movdqu xmm0, xmmword ptr [rdx]",
    "movdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    "sub r8, 16",
    "cmp r8, 16",
    "jae .Lsse2_16_loop",
    ".Lsse2_tail:",
    "test r8, r8",
    "jz .Lsse2_done",
    "test r8, 8",
    "jz .Lsse2_4",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    ".Lsse2_4:",
    "test r8, 4",
    "jz .Lsse2_2",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    ".Lsse2_2:",
    "test r8, 2",
    "jz .Lsse2_1",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    ".Lsse2_1:",
    "test r8, 1",
    "jz .Lsse2_done",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    ".Lsse2_done:",
    ".globl cesium_read_in_place_sse2_end",
    "cesium_read_in_place_sse2_end:",
    "xor eax, eax",
    "ret",
    ".globl cesium_read_in_place_sse2_fault",
    "cesium_read_in_place_sse2_fault:",
    "mov eax, 1",
    "ret",
    ".seh_endproc",

    // AVX2 128-byte/iter forward copy for WB and small/medium WC destinations.
    // True Win64 leaf: zero stack frame, zero callee-saved regs, volatile ymm0..ymm3 only.
    ".p2align 4",
    ".globl cesium_read_in_place_avx2",
    ".def cesium_read_in_place_avx2; .scl 2; .type 32; .endef",
    ".seh_proc cesium_read_in_place_avx2",
    "cesium_read_in_place_avx2:",
    ".seh_endprologue",
    ".globl cesium_read_in_place_avx2_start",
    "cesium_read_in_place_avx2_start:",
    "cmp r8, 32",
    "jb .Lavx2_tail",
    "test rcx, 31",
    "jz .Lavx2_aligned",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "mov r9, rcx",
    "neg r9",
    "and r9, 31",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    ".Lavx2_aligned:",
    "cmp r8, 128",
    "jb .Lavx2_32",
    ".p2align 4",
    ".Lavx2_128:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "vmovdqa ymmword ptr [rcx + 32], ymm1",
    "vmovdqa ymmword ptr [rcx + 64], ymm2",
    "vmovdqa ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae .Lavx2_128",
    ".Lavx2_32:",
    "cmp r8, 32",
    "jb .Lavx2_tail",
    ".Lavx2_32_loop:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqa ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "cmp r8, 32",
    "jae .Lavx2_32_loop",
    ".Lavx2_tail:",
    "test r8, r8",
    "jz .Lavx2_done",
    "test r8, 16",
    "jz .Lavx2_8",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    ".Lavx2_8:",
    "test r8, 8",
    "jz .Lavx2_4",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    ".Lavx2_4:",
    "test r8, 4",
    "jz .Lavx2_2",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    ".Lavx2_2:",
    "test r8, 2",
    "jz .Lavx2_1",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    ".Lavx2_1:",
    "test r8, 1",
    "jz .Lavx2_done",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    ".Lavx2_done:",
    ".globl cesium_read_in_place_avx2_end",
    "cesium_read_in_place_avx2_end:",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl cesium_read_in_place_avx2_fault",
    "cesium_read_in_place_avx2_fault:",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",

    // AVX2 128-byte/iter non-temporal streaming forward copy strictly for
    // write-only D3D12 WC staging destinations (>= 4 KiB).
    // True Win64 leaf: sfence + vzeroupper in BOTH normal and VEH fault epilogues.
    ".p2align 4",
    ".globl cesium_read_in_place_avx2_nt",
    ".def cesium_read_in_place_avx2_nt; .scl 2; .type 32; .endef",
    ".seh_proc cesium_read_in_place_avx2_nt",
    "cesium_read_in_place_avx2_nt:",
    ".seh_endprologue",
    ".globl cesium_read_in_place_avx2_nt_start",
    "cesium_read_in_place_avx2_nt_start:",
    "cmp r8, 32",
    "jb .Lavx2_nt_tail",
    "test rcx, 31",
    "jz .Lavx2_nt_aligned",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymmword ptr [rcx], ymm0",
    "mov r9, rcx",
    "neg r9",
    "and r9, 31",
    "add rcx, r9",
    "add rdx, r9",
    "sub r8, r9",
    ".Lavx2_nt_aligned:",
    "cmp r8, 128",
    "jb .Lavx2_nt_32",
    ".p2align 4",
    ".Lavx2_nt_128:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovdqu ymm1, ymmword ptr [rdx + 32]",
    "vmovdqu ymm2, ymmword ptr [rdx + 64]",
    "vmovdqu ymm3, ymmword ptr [rdx + 96]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "vmovntdq ymmword ptr [rcx + 32], ymm1",
    "vmovntdq ymmword ptr [rcx + 64], ymm2",
    "vmovntdq ymmword ptr [rcx + 96], ymm3",
    "add rdx, 128",
    "add rcx, 128",
    "sub r8, 128",
    "cmp r8, 128",
    "jae .Lavx2_nt_128",
    ".Lavx2_nt_32:",
    "cmp r8, 32",
    "jb .Lavx2_nt_tail",
    ".Lavx2_nt_32_loop:",
    "vmovdqu ymm0, ymmword ptr [rdx]",
    "vmovntdq ymmword ptr [rcx], ymm0",
    "add rdx, 32",
    "add rcx, 32",
    "sub r8, 32",
    "cmp r8, 32",
    "jae .Lavx2_nt_32_loop",
    ".Lavx2_nt_tail:",
    "test r8, r8",
    "jz .Lavx2_nt_done",
    "test r8, 16",
    "jz .Lavx2_nt_8",
    "vmovdqu xmm0, xmmword ptr [rdx]",
    "vmovdqu xmmword ptr [rcx], xmm0",
    "add rdx, 16",
    "add rcx, 16",
    ".Lavx2_nt_8:",
    "test r8, 8",
    "jz .Lavx2_nt_4",
    "mov rax, qword ptr [rdx]",
    "mov qword ptr [rcx], rax",
    "add rdx, 8",
    "add rcx, 8",
    ".Lavx2_nt_4:",
    "test r8, 4",
    "jz .Lavx2_nt_2",
    "mov eax, dword ptr [rdx]",
    "mov dword ptr [rcx], eax",
    "add rdx, 4",
    "add rcx, 4",
    ".Lavx2_nt_2:",
    "test r8, 2",
    "jz .Lavx2_nt_1",
    "movzx eax, word ptr [rdx]",
    "mov word ptr [rcx], ax",
    "add rdx, 2",
    "add rcx, 2",
    ".Lavx2_nt_1:",
    "test r8, 1",
    "jz .Lavx2_nt_done",
    "mov al, byte ptr [rdx]",
    "mov byte ptr [rcx], al",
    ".Lavx2_nt_done:",
    ".globl cesium_read_in_place_avx2_nt_end",
    "cesium_read_in_place_avx2_nt_end:",
    "sfence",
    "vzeroupper",
    "xor eax, eax",
    "ret",
    ".globl cesium_read_in_place_avx2_nt_fault",
    "cesium_read_in_place_avx2_nt_fault:",
    "sfence",
    "vzeroupper",
    "mov eax, 1",
    "ret",
    ".seh_endproc",
);

#[cfg(all(test, target_arch = "x86_64"))]
std::arch::global_asm!(
    ".section .text,\"xr\"",
    ".p2align 4",
    ".globl cesium_read_in_place",
    ".def cesium_read_in_place; .scl 2; .type 32; .endef",
    ".seh_proc cesium_read_in_place",
    "cesium_read_in_place:",
    "push rdi",
    ".seh_pushreg rdi",
    "push rsi",
    ".seh_pushreg rsi",
    ".seh_endprologue",
    "mov rdi, rcx",
    "mov rsi, rdx",
    "mov rcx, r8",
    ".globl cesium_read_in_place_at",
    "cesium_read_in_place_at:",
    "rep movsb",
    "xor eax, eax",
    "pop rsi",
    "pop rdi",
    "ret",
    ".globl cesium_read_in_place_fault",
    "cesium_read_in_place_fault:",
    "mov eax, 1",
    "pop rsi",
    "pop rdi",
    "ret",
    ".seh_endproc",
);

/// Up to 1 KiB, the SSE2 leaf routine avoids AVX2 setup / `vzeroupper` overhead;
/// above 1 KiB, AVX2 copies 128 bytes/iter (falling back to 64-byte/iter SSE2 on
/// pre-AVX2 CPUs).
#[cfg(target_arch = "x86_64")]
const SMALL_COPY_MAX: usize = 1024;

/// Minimum length for non-temporal streaming stores (`vmovntdq`) into write-only
/// D3D12 WC staging memory.
#[cfg(target_arch = "x86_64")]
const WC_NT_MIN: usize = 4096;

/// Runtime AVX2 support flag initialized once inside [`install`]:
/// 0 = uninitialized, 1 = SSE2 only, 2 = AVX2 available.
#[cfg(target_arch = "x86_64")]
static HAS_AVX2: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(target_arch = "x86_64")]
#[inline]
fn has_avx2() -> bool {
    HAS_AVX2.load(std::sync::atomic::Ordering::Relaxed) == 2
}

#[cfg(target_arch = "x86_64")]
unsafe extern "C" {
    /// Leaf SSE2 64B/iter forward copy (`<= SMALL_COPY_MAX` and non-AVX2 fallback);
    /// 0 if done, 1 if a page faulted (part of `dst` may be written).
    fn cesium_read_in_place_sse2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Leaf AVX2 128B/iter forward copy for WB and small/medium WC destinations;
    /// 0 if done, 1 if a page faulted (part of `dst` may be written).
    fn cesium_read_in_place_avx2(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Leaf AVX2 128B/iter non-temporal (`vmovntdq` + `sfence`) forward copy
    /// strictly for write-only WC staging destinations; 0 if done, 1 if faulted.
    fn cesium_read_in_place_avx2_nt(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Baseline `rep movsb` routine (tests / benchmarks only).
    #[cfg(test)]
    fn cesium_read_in_place(dst: *mut u8, src: *const u8, len: usize) -> u32;
    /// Faulting-instruction ranges and their failure return addresses.
    static cesium_read_in_place_sse2_start: u8;
    static cesium_read_in_place_sse2_end: u8;
    static cesium_read_in_place_sse2_fault: u8;
    static cesium_read_in_place_avx2_start: u8;
    static cesium_read_in_place_avx2_end: u8;
    static cesium_read_in_place_avx2_fault: u8;
    static cesium_read_in_place_avx2_nt_start: u8;
    static cesium_read_in_place_avx2_nt_end: u8;
    static cesium_read_in_place_avx2_nt_fault: u8;
    #[cfg(test)]
    static cesium_read_in_place_at: u8;
    #[cfg(test)]
    static cesium_read_in_place_fault: u8;
}

/// Copies `len` bytes forward from `src` to `dst` under the VEH backstop
/// (general WB / cached-RAM destination).
///
/// # Safety
/// `dst` must be writable for `len` bytes, `[src, src + len)` and
/// `[dst, dst + len)` must not overlap (not `memmove`-safe), and [`install`]
/// must have registered the vectored handler.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: caller guarantees `dst` is writable for `len` bytes, `src` and
    // `dst` do not overlap, and VEH + AVX2 detection were initialized by `install()`.
    unsafe {
        if len <= SMALL_COPY_MAX || !has_avx2() {
            cesium_read_in_place_sse2(dst, src, len) == 0
        } else {
            cesium_read_in_place_avx2(dst, src, len) == 0
        }
    }
}

/// Copies `len` bytes forward from `src` into write-only WC staging destination
/// `dst` under the VEH backstop, using non-temporal AVX2 streaming stores at
/// `>= 4 KiB` and regular AVX2/SSE2 stores below that.
///
/// # Safety
/// Same as [`read_in_place`]; additionally `dst` should be a write-only WC
/// staging destination (never cached RAM read back by the CPU).
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn read_in_place_wc(dst: *mut u8, src: *const u8, len: usize) -> bool {
    // SAFETY: caller guarantees `dst` is writable for `len` bytes, `src` and
    // `dst` do not overlap, and VEH + AVX2 detection were initialized by `install()`.
    unsafe {
        if len >= WC_NT_MIN && has_avx2() {
            cesium_read_in_place_avx2_nt(dst, src, len) == 0
        } else if len > SMALL_COPY_MAX && has_avx2() {
            cesium_read_in_place_avx2(dst, src, len) == 0
        } else {
            cesium_read_in_place_sse2(dst, src, len) == 0
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn install() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, EXCEPTION_IN_PAGE_ERROR, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    unsafe extern "system" fn on_fault(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched and the
        // faulting thread's context.
        unsafe {
            let r = &*(*info).ExceptionRecord;
            let code = r.ExceptionCode;
            if code != EXCEPTION_ACCESS_VIOLATION as NTSTATUS && code != EXCEPTION_IN_PAGE_ERROR as NTSTATUS {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let context = &mut *(*info).ContextRecord;
            let rip = context.Rip as usize;
            let sse2_start = std::ptr::addr_of!(cesium_read_in_place_sse2_start) as usize;
            let sse2_end = std::ptr::addr_of!(cesium_read_in_place_sse2_end) as usize;
            if (sse2_start..sse2_end).contains(&rip) {
                context.Rip = std::ptr::addr_of!(cesium_read_in_place_sse2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let avx2_start = std::ptr::addr_of!(cesium_read_in_place_avx2_start) as usize;
            let avx2_end = std::ptr::addr_of!(cesium_read_in_place_avx2_end) as usize;
            if (avx2_start..avx2_end).contains(&rip) {
                context.Rip = std::ptr::addr_of!(cesium_read_in_place_avx2_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            let nt_start = std::ptr::addr_of!(cesium_read_in_place_avx2_nt_start) as usize;
            let nt_end = std::ptr::addr_of!(cesium_read_in_place_avx2_nt_end) as usize;
            if (nt_start..nt_end).contains(&rip) {
                context.Rip = std::ptr::addr_of!(cesium_read_in_place_avx2_nt_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            #[cfg(test)]
            if rip == std::ptr::addr_of!(cesium_read_in_place_at) as usize {
                context.Rip = std::ptr::addr_of!(cesium_read_in_place_fault) as u64;
                return EXCEPTION_CONTINUE_EXECUTION;
            }
            EXCEPTION_CONTINUE_SEARCH
        }
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler reads the exception and moves only a thread that
    // faulted within our copy routines to that routine's failure return.
    ONCE.call_once(|| {
        let avx2 = if std::arch::is_x86_feature_detected!("avx2") { 2 } else { 1 };
        HAS_AVX2.store(avx2, std::sync::atomic::Ordering::Release);
        unsafe {
            AddVectoredExceptionHandler(1, Some(on_fault));
        }
    });
}

/// Since the last frame-rate line, reads of title memory that went through
/// the kernel, by why, as (reads, bytes): 0 into title memory (a title
/// buffer copy), 1 unused, 2 the runtime was changing the
/// range's mapping, 3 the guards' lock was held, 4 view memory the guards
/// know but do not hold read-only now, 5 memory the guards do not keep.
pub(crate) static NOT_IN_PLACE: [[std::sync::atomic::AtomicU64; 2]; 6] =
    [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; 6];

/// Counts a read the kernel does, `why` as in [`NOT_IN_PLACE`].
pub(crate) fn not_in_place(why: usize, len: usize) {
    NOT_IN_PLACE[why][0].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    NOT_IN_PLACE[why][1].fetch_add(len as u64, std::sync::atomic::Ordering::Relaxed);
}

/// How a copy or fill step's first read of title memory went
/// ([`step`]); the index of a row of [`STEPS`].
pub(crate) mod how {
    /// In place: views the runtime mapped show every byte ([`super::read`]).
    pub(crate) const VIEWS: u8 = 0;
    /// In place by the guards' rule (blocks read-only by our hand).
    pub(crate) const GUARDS: u8 = 1;
    /// Done on the card (`host::copy_late`, `host::fill_late`): no
    /// read on the CPU.
    #[cfg(feature = "diagnostics")]
    pub(crate) const CARD: u8 = 2;
    /// Through the kernel: the destination is title memory (a title buffer
    /// copy on the CPU), which is only written through it.
    pub(crate) const TITLE_DST: u8 = 3;
    /// Through the kernel: views do not show every byte and the guards'
    /// rule says no.
    pub(crate) const NOT_SHOWN: u8 = 4;
    /// Through the kernel: the runtime was changing the range's mapping.
    pub(crate) const CHANGING: u8 = 5;
    /// Through the kernel: the copy in place faulted (expected never).
    pub(crate) const FAULTED: u8 = 6;
    /// In place: the source lies whole in a heap of the title's committed
    /// at its reservation, for the run ([`super::read`]).
    pub(crate) const HEAPS: u8 = 7;
    /// No read of title memory (nothing to copy, or a diagnostics copy
    /// mode).
    pub(crate) const NONE: u8 = 8;
    #[cfg(feature = "diagnostics")]
    pub(crate) const N: usize = 9;
}

/// Outside a step.
#[cfg(feature = "diagnostics")]
const NOT_STEP: u8 = u8::MAX;

#[cfg(feature = "diagnostics")]
thread_local! {
    /// In a copy or fill step: [`how::NONE`] until its first read says how
    /// it went; [`NOT_STEP`] outside one.
    static STEP: std::cell::Cell<u8> = const { std::cell::Cell::new(NOT_STEP) };
}

/// While it lives, reads of title memory on this thread are a copy or
/// fill step's ([`step`]).
pub(crate) struct Step(());

impl Step {
    /// How the step's first read went ([`how`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn how(&self) -> u8 {
        STEP.with(|s| s.get())
    }
}

impl Drop for Step {
    #[inline]
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        STEP.with(|s| s.set(NOT_STEP));
    }
}

/// Reads of title memory on this thread are a copy or fill step's until
/// what it returns is dropped.
#[inline]
pub(crate) fn step() -> Step {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| s.set(how::NONE));
    Step(())
}

/// Notes how a read went, if it is a step's first.
#[inline]
pub(crate) fn step_read(how: u8) {
    #[cfg(feature = "diagnostics")]
    STEP.with(|s| {
        if s.get() == how::NONE {
            s.set(how);
        }
    });
    #[cfg(not(feature = "diagnostics"))]
    let _ = how;
}

/// Diagnostics: copy and fill steps since the last line, by producer
/// (`crate::host::StepFrom`) and [`how`] their first read went, as
/// (steps, bytes).
#[cfg(feature = "diagnostics")]
static STEPS: [[[std::sync::atomic::AtomicU64; 2]; how::N]; crate::host::StepFrom::N] =
    [const { [const { [const { std::sync::atomic::AtomicU64::new(0) }; 2] }; how::N] }; crate::host::StepFrom::N];

/// Diagnostics: counts a step of `from` of `len` bytes that went `how`.
#[cfg(feature = "diagnostics")]
pub(crate) fn count_step(from: crate::host::StepFrom, how: u8, len: usize) {
    use std::sync::atomic::Ordering::Relaxed;
    let row = &STEPS[from as usize][usize::from(how).min(how::N - 1)];
    row[0].fetch_add(1, Relaxed);
    row[1].fetch_add(len as u64, Relaxed);
}

/// Diagnostics: the steps' lines, one per producer that made steps, per
/// frame.
#[cfg(feature = "diagnostics")]
pub(crate) fn steps_line(frames: f64) {
    use std::sync::atomic::Ordering::Relaxed;
    for from in crate::host::StepFrom::ALL {
        let r: Vec<[f64; 2]> = STEPS[from as usize]
            .iter()
            .map(|r| [r[0].swap(0, Relaxed) as f64 / frames, r[1].swap(0, Relaxed) as f64 / 1e6 / frames])
            .collect();
        let (steps, mb) = r.iter().fold((0.0, 0.0), |(n, b), r| (n + r[0], b + r[1]));
        if steps == 0.0 {
            continue;
        }
        let kernel: f64 = [how::TITLE_DST, how::NOT_SHOWN, how::CHANGING, how::FAULTED]
            .iter()
            .map(|&h| r[usize::from(h)][0])
            .sum();
        let f = |h: u8| {
            let r = r[usize::from(h)];
            format!("{:.0} ({:.2} MB)", r[0], r[1])
        };
        tracing::debug!(
            "  copy and fill steps per frame, {}: {steps:.0} steps, {mb:.2} MB; in place by the runtime's views {}, \
             by the guards' rule {}, in a heap committed at its reservation {}; on the card {}; through the kernel {kernel:.0}: the destination title memory {}, \
             views not showing every byte {}, the runtime changing the mapping {}, the copy in place faulted {}; \
             no read {}",
            from.name(),
            f(how::VIEWS),
            f(how::GUARDS),
            f(how::HEAPS),
            f(how::CARD),
            f(how::TITLE_DST),
            f(how::NOT_SHOWN),
            f(how::CHANGING),
            f(how::FAULTED),
            f(how::NONE),
        );
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` with the in-place
/// copy routine and nothing asked first: for a source the caller knows
/// committed (the fed heap's memory, `crate::heapfeed`, shown whole by the
/// runtime's views when its card buffer was made, and reserved for the
/// run), or for one that may be gone, where a failed read is the answer
/// (a piece's system copy in the streaming allocator's arena, read by the
/// rectangle expansion at submission: `crate::draw`). False if a page
/// faulted (the vectored handler's backstop; part of `dst` may be
/// written): the caller then reads through the kernel or gives up. `dst`
/// is mapped writable memory of ours of `len` bytes that does not overlap
/// `[src, src + len)` (forward copy, not `memmove`-safe).
pub(crate) fn copy_known(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place(dst, src, len) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// [`copy_known`] strictly for write-only D3D12 WC staging destinations:
/// uses AVX2 non-temporal streaming stores (`vmovntdq` + `sfence`) at >= 4 KiB
/// and regular AVX2/SSE2 stores below that. Never call with cached RAM `dst`.
pub(crate) fn copy_known_wc(src: *const u8, dst: *mut u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        // SAFETY: `dst` is the caller's mapped write-only WC staging memory of
        // `len` bytes; a fault reading the source goes to the failure return.
        unsafe { read_in_place_wc(dst, src, len) }
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len);
        false
    }
}

/// Copies `len` bytes from our own committed RAM buffer `src` into write-only
/// D3D12 WC staging memory `dst` using non-temporal AVX2 streaming stores at
/// >= 4 KiB (with portable fallback off x86_64).
///
/// # Safety
/// `[src, src + len)` must be valid readable RAM, `[dst, dst + len)` must be
/// valid writable WC staging memory, and the ranges must not overlap.
#[inline]
pub(crate) unsafe fn copy_ram_to_wc(src: *const u8, dst: *mut u8, len: usize) {
    if len == 0 {
        return;
    }
    if !copy_known_wc(src, dst, len) {
        // SAFETY: caller guarantees valid non-overlapping `src` and `dst` of `len` bytes.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
    }
}

/// Copies `len` bytes of title memory at `src` to `dst` in place; false if
/// it did not (the source is not known readable, the runtime is changing
/// the range's mapping, or reads in place are off): the caller then reads
/// through the kernel. `dst` is mapped writable memory of ours of `len`
/// bytes that does not overlap `[src, src + len)` (forward copy, not
/// `memmove`-safe).
///
/// A source that views the runtime mapped show whole is read in place,
/// whoever reads it. The guards' rule
/// ([`crate::watch::read_only_why`]) knows readable only what they made
/// read-only themselves; memory nothing guards would go to the kernel. A
/// view the runtime mapped and told of (`crate::titleviews::title_memory_view`) is
/// committed (`xmem` commits a reserved section's pages before it tells;
/// under Wine the section is committed whole) and read-write, or read-only
/// by the guards' hand; it stays so until the runtime changes the mapping,
/// which it does only under [`crate::watch::title_memory_remapping`] and
/// after taking the view out of the table
/// ([`crate::watch::title_memory_remapped`]). The read holds
/// [`crate::watch::title_memory_reading_now`] across the question and the
/// copy, so a view found there stays mapped until the bytes are read.
///
/// What it assumes, as the guards do: the title changes view memory's
/// mapping and protection only through the runtime. If not, the copy
/// faults, the vectored handler sends it to the failure return, and the
/// kernel reads the range (counted as "the copy faulted").
pub(crate) fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_impl(src, dst, len, false)
}

/// [`read`] strictly for write-only D3D12 WC staging destinations (uses AVX2
/// non-temporal streaming stores at >= 4 KiB). Never call with cached RAM `dst`.
pub(crate) fn read_wc(src: *const u8, dst: *mut u8, len: usize) -> bool {
    read_impl(src, dst, len, true)
}

/// Whether `[addr, addr + len)` is non-empty and lies strictly inside a
/// thread's already-committed stack range `[stack_limit, stack_base)`
/// (strictly above any `PAGE_GUARD` page, which lives below `stack_limit`).
#[cfg(any(all(windows, target_arch = "x86_64"), test))]
#[inline]
fn in_committed_stack_bounds(addr: usize, len: usize, stack_limit: usize, stack_base: usize) -> bool {
    len > 0
        && stack_limit < stack_base
        && addr >= stack_limit
        && addr.checked_add(len).is_some_and(|end| end <= stack_base)
}

/// Fast lock-free, syscall-free check against the calling thread's committed
/// Windows x64 `NT_TIB` stack bounds (`[gs:[0x10], gs:[0x08])`), rejecting any
/// address below `StackLimit` so a `PAGE_GUARD` page is never touched.
#[cfg(all(windows, target_arch = "x86_64"))]
#[inline]
fn in_current_thread_stack(addr: usize, len: usize) -> bool {
    let base: usize;
    let limit: usize;
    // SAFETY: On x86-64 Windows, GS addresses the current thread's TEB/NT_TIB:
    // `gs:[0x08]` is `StackBase` (exclusive high bound) and `gs:[0x10]` is
    // `StackLimit` (inclusive low bound of already-committed stack pages).
    unsafe {
        core::arch::asm!(
            "mov {base}, gs:[0x08]",
            "mov {limit}, gs:[0x10]",
            base = out(reg) base,
            limit = out(reg) limit,
            options(nostack, readonly, preserves_flags),
        );
    }
    in_committed_stack_bounds(addr, len, limit, base)
}

#[cfg(all(target_arch = "x86_64", not(windows)))]
#[inline]
fn in_current_thread_stack(_addr: usize, _len: usize) -> bool {
    false
}

fn read_impl(src: *const u8, dst: *mut u8, len: usize, wc_dst: bool) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        install();
        let copy = || unsafe {
            if wc_dst {
                read_in_place_wc(dst, src, len)
            } else {
                read_in_place(dst, src, len)
            }
        };
        // Fast lock-free, syscall-free sources (VEH backstop stays active):
        // - heaps committed at reservation (`regions::in_committed_heap`),
        // - the fed graphics heap (`heapfeed::holds`),
        // - the streaming pager arena (`pager::in_arena`: exclusively
        //   `MEM_COMMIT`/`PAGE_READWRITE` or `MEM_DECOMMIT`, never `PAGE_GUARD`,
        //   so any decommitted page faults cleanly into VEH),
        // - the calling thread's already-committed stack `[StackLimit, StackBase)`
        //   (strictly above the stack `PAGE_GUARD` page).
        if crate::regions::in_committed_heap(src as usize, len)
            || crate::heapfeed::holds(src as u64, len as u64)
            || crate::pager::in_arena(src as usize, len)
            || in_current_thread_stack(src as usize, len)
        {
            // SAFETY: `dst` is the caller's mapped writable memory of `len`
            // bytes; the source is committed readable memory or a pager-arena
            // range whose decommitted pages fault cleanly to VEH.
            let done = crate::vmcalls::timed(copy, |_| crate::vmcalls::Vm::ReadInPlace);
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        // While the runtime cannot change what the range shows; if it is
        // changing it now, the kernel reads it (and waits for it there).
        let Some(_held) = crate::watch::title_memory_reading_now(src as usize, len) else {
            not_in_place(2, len);
            step_read(how::CHANGING);
            return false;
        };
        // A source that views the runtime mapped show whole, asked while
        // the mapping holds still: a step's or any other reader's.
        let shown = crate::titleviews::shown(src as usize, len);
        let taken = if shown {
            how::VIEWS
        } else {
            // Known readable, asked while the mapping holds still.
            let why = crate::watch::read_only_why(src as usize, len);
            if why != 0 {
                not_in_place(2 + usize::from(why), len);
                step_read(how::NOT_SHOWN);
                return false;
            }
            how::GUARDS
        };
        // SAFETY: `dst` is the caller's mapped writable memory of `len`
        // bytes; the source's pages are committed and read-only by our
        // hand, or shown by views the runtime mapped committed, and stay
        // committed while `_held` is held.
        let done = crate::vmcalls::timed(copy, |_| crate::vmcalls::Vm::ReadInPlace);
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (src, dst, len, wc_dst);
        false
    }
}

/// Whether `[dst, dst + len)` and `[src, src + len)` are both valid (no
/// `usize` wrap) and non-overlapping. Required by [`read_in_place`], which is
/// a forward-only copy (not `memmove`-safe).
#[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
#[inline]
pub(crate) fn non_overlapping(dst: usize, src: usize, len: usize) -> bool {
    let Some(dst_end) = dst.checked_add(len) else {
        return false;
    };
    let Some(src_end) = src.checked_add(len) else {
        return false;
    };
    dst_end <= src || src_end <= dst
}

/// Copies `len` bytes from title memory `src` to title memory `dst` in place
/// (called from `crate::host::copy_mapped` while `watch::writing(dst, len)`
/// is held); false if it did not (ranges overlap, either side is not known
/// committed/shown, the runtime is remapping either range, or the VEH
/// backstop caught a fault): the caller then falls back to `read_to` through
/// the kernel.
pub(crate) fn copy_title_to_title(dst: *mut u8, src: *const u8, len: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        if len == 0 {
            return true;
        }
        if !non_overlapping(dst as usize, src as usize, len) {
            return false;
        }
        install();
        let src_committed = crate::regions::in_committed_heap(src as usize, len)
            || crate::heapfeed::holds(src as u64, len as u64);
        let dst_committed = crate::regions::in_committed_heap(dst as usize, len)
            || crate::heapfeed::holds(dst as u64, len as u64);
        if src_committed && dst_committed {
            // SAFETY: ranges are non-overlapping, both lie wholly in committed
            // RW title heaps (or the fed heap), `watch::writing(dst, len)` was
            // opened by the caller, and VEH is installed as a fault backstop.
            let done = crate::vmcalls::timed(
                || unsafe { read_in_place(dst, src, len) },
                |_| crate::vmcalls::Vm::ReadInPlace,
            );
            step_read(if done { how::HEAPS } else { how::FAULTED });
            return done;
        }
        let Some(_hold_src) = crate::watch::title_memory_reading_now(src as usize, len) else {
            step_read(how::CHANGING);
            return false;
        };
        let Some(_hold_dst) = crate::watch::title_memory_reading_now(dst as usize, len) else {
            step_read(how::CHANGING);
            return false;
        };
        let dst_ok = dst_committed || crate::titleviews::shown(dst as usize, len);
        if !dst_ok {
            return false;
        }
        let (src_ok, taken) = if src_committed {
            (true, how::VIEWS)
        } else if crate::titleviews::shown(src as usize, len) {
            (true, how::VIEWS)
        } else if crate::watch::read_only_why(src as usize, len) == 0 {
            (true, how::GUARDS)
        } else {
            (false, how::NONE)
        };
        if !src_ok {
            return false;
        }
        // SAFETY: ranges are non-overlapping, mappings cannot change while
        // `_hold_src` and `_hold_dst` are held, `dst` is committed or shown
        // (and opened by `watch::writing`), `src` is committed, shown, or
        // guarded read-only, and VEH catches any unexpected fault.
        let done = crate::vmcalls::timed(
            || unsafe { read_in_place(dst, src, len) },
            |_| crate::vmcalls::Vm::ReadInPlace,
        );
        step_read(if done { taken } else { how::FAULTED });
        done
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (dst, src, len);
        false
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::{
        SMALL_COPY_MAX, WC_NT_MIN, copy_known, copy_known_wc, has_avx2, in_committed_stack_bounds,
        in_current_thread_stack, install, cesium_read_in_place, cesium_read_in_place_avx2,
        cesium_read_in_place_avx2_nt, cesium_read_in_place_sse2, non_overlapping, read_in_place,
    };

    #[test]
    fn stack_bounds_accepts_committed_range_and_rejects_guard_overflow_and_empty() {
        let limit = 0x0010_0000usize;
        let base = 0x0018_0000usize;
        // Exact committed interior and boundary ranges succeed.
        assert!(in_committed_stack_bounds(limit, 1, limit, base));
        assert!(in_committed_stack_bounds(limit, base - limit, limit, base));
        assert!(in_committed_stack_bounds(base - 64, 64, limit, base));
        // Below `stack_limit` (where PAGE_GUARD sits) is strictly rejected.
        assert!(!in_committed_stack_bounds(limit - 1, 1, limit, base));
        assert!(!in_committed_stack_bounds(limit - 16, 64, limit, base));
        // Past `stack_base` is strictly rejected.
        assert!(!in_committed_stack_bounds(base, 1, limit, base));
        assert!(!in_committed_stack_bounds(base - 32, 33, limit, base));
        // Zero length, degenerate bounds, and `usize` overflow are rejected.
        assert!(!in_committed_stack_bounds(limit, 0, limit, base));
        assert!(!in_committed_stack_bounds(limit, 8, base, limit));
        assert!(!in_committed_stack_bounds(limit, 8, limit, limit));
        assert!(!in_committed_stack_bounds(usize::MAX - 4, 8, limit, usize::MAX));

        #[cfg(windows)]
        {
            let local = [0xA5u8; 64];
            let heap = vec![0x5Au8; 64];
            assert!(in_current_thread_stack(local.as_ptr() as usize, local.len()));
            assert!(!in_current_thread_stack(heap.as_ptr() as usize, heap.len()));
        }
    }

    #[test]
    fn non_overlapping_checks_bounds_and_overflow() {
        assert!(non_overlapping(0x1000, 0x1000, 0));
        assert!(non_overlapping(0x1000, 0x1100, 0x100));
        assert!(non_overlapping(0x1100, 0x1000, 0x100));
        assert!(!non_overlapping(0x1000, 0x10ff, 0x100));
        assert!(!non_overlapping(0x10ff, 0x1000, 0x100));
        assert!(!non_overlapping(0x1000, 0x1000, 1));
        assert!(!non_overlapping(usize::MAX - 4, 0x1000, 8));
        assert!(!non_overlapping(0x1000, usize::MAX - 4, 8));
    }

    #[test]
    fn small_avx2_and_wc_copies_match_exact_bytes_across_lengths_and_alignments() {
        install();
        let max_len = WC_NT_MIN + 512;
        let mut src = vec![0u8; max_len + 128];
        for (i, b) in src.iter_mut().enumerate() {
            *b = ((i * 73 + 19) & 0xff) as u8;
        }
        let mut dst = vec![0xA5u8; max_len + 128];
        let lengths = [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129, 255, 256,
            512, 1023, SMALL_COPY_MAX, SMALL_COPY_MAX + 1, SMALL_COPY_MAX + 137, WC_NT_MIN - 1, WC_NT_MIN,
            WC_NT_MIN + 1, WC_NT_MIN + 191,
        ];
        let alignments = [0usize, 1, 7, 15, 16, 31, 32];
        for len in lengths {
            for &src_off in &alignments {
                for &dst_off in &alignments {
                    dst.fill(0xA5);
                    assert!(copy_known(
                        src[src_off..].as_ptr(),
                        dst[dst_off..].as_mut_ptr(),
                        len,
                    ));
                    assert!(dst[..dst_off].iter().all(|&b| b == 0xA5));
                    assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                    assert_eq!(dst[dst_off + len], 0xA5);

                    dst.fill(0xA5);
                    assert!(copy_known_wc(
                        src[src_off..].as_ptr(),
                        dst[dst_off..].as_mut_ptr(),
                        len,
                    ));
                    assert!(dst[..dst_off].iter().all(|&b| b == 0xA5));
                    assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                    assert_eq!(dst[dst_off + len], 0xA5);

                    // Direct SSE2 fallback test across all lengths & alignments.
                    dst.fill(0xA5);
                    // SAFETY: `dst` and `src` do not overlap, have `len` bytes, and VEH is installed.
                    assert_eq!(
                        unsafe { cesium_read_in_place_sse2(dst[dst_off..].as_mut_ptr(), src[src_off..].as_ptr(), len) },
                        0
                    );
                    assert!(dst[..dst_off].iter().all(|&b| b == 0xA5));
                    assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                    assert_eq!(dst[dst_off + len], 0xA5);

                    if has_avx2() {
                        for routine in [cesium_read_in_place_avx2, cesium_read_in_place_avx2_nt] {
                            dst.fill(0xA5);
                            // SAFETY: CPU supports AVX2, ranges are non-overlapping, VEH is installed.
                            assert_eq!(
                                unsafe { routine(dst[dst_off..].as_mut_ptr(), src[src_off..].as_ptr(), len) },
                                0
                            );
                            assert!(dst[..dst_off].iter().all(|&b| b == 0xA5));
                            assert_eq!(&dst[dst_off..dst_off + len], &src[src_off..src_off + len]);
                            assert_eq!(dst[dst_off + len], 0xA5);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn sse2_avx2_and_nt_copies_recover_cleanly_from_veh_faults() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
            VirtualProtect,
        };
        install();
        let mut dst = vec![0u8; WC_NT_MIN + 512];
        // Null source hits 64B/128B/32B/16B loops, 8/4/2/1 scalar tails, AVX2 and AVX2-NT paths.
        for len in [1, 2, 4, 8, 15, 16, 31, 32, 64, 128, 256, SMALL_COPY_MAX, SMALL_COPY_MAX + 64, WC_NT_MIN, WC_NT_MIN + 64] {
            assert!(!copy_known(std::ptr::null(), dst.as_mut_ptr(), len));
            assert!(!copy_known_wc(std::ptr::null(), dst.as_mut_ptr(), len));
            if has_avx2() {
                for dst_off in [0usize, 1, 7, 15, 16, 31, 32] {
                    // SAFETY: VEH is installed; null source faults cleanly into fault epilogue.
                    assert_ne!(unsafe { cesium_read_in_place_avx2(dst[dst_off..].as_mut_ptr(), std::ptr::null(), len) }, 0);
                    assert_ne!(unsafe { cesium_read_in_place_avx2_nt(dst[dst_off..].as_mut_ptr(), std::ptr::null(), len) }, 0);
                }
            }
        }
        // Cross two readable pages (8 KiB) into a PAGE_NOACCESS page so faults occur
        // mid-copy in head peel, 128B main loop, 32B tail loop, and scalar tail.
        // SAFETY: allocating three 4 KiB pages for this test and freeing them before return.
        let base = unsafe { VirtualAlloc(std::ptr::null(), 12_288, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
        assert!(!base.is_null());
        let mut old = 0u32;
        // SAFETY: third page lies within the 12 KiB allocation.
        let ok = unsafe { VirtualProtect((base as *mut u8).add(8192).cast(), 4096, PAGE_NOACCESS, &mut old) };
        assert_ne!(ok, 0);
        let alignments = [0usize, 1, 7, 15, 16, 31, 32];
        for back in [1usize, 4, 8, 15, 16, 31, 32, 64, 100, 128, 200, SMALL_COPY_MAX + 32, WC_NT_MIN + 48] {
            // SAFETY: `base + 8192 - back` starts inside readable pages and crosses into PAGE_NOACCESS.
            let src = unsafe { (base as *const u8).add(8192 - back) };
            let len = back + 32;
            assert!(!copy_known(src, dst.as_mut_ptr(), len));
            assert!(!copy_known_wc(src, dst.as_mut_ptr(), len));
            // SAFETY: VEH is installed; `dst` is writable for `len` bytes.
            assert_ne!(unsafe { cesium_read_in_place_sse2(dst.as_mut_ptr(), src, len) }, 0);
            assert_ne!(unsafe { cesium_read_in_place(dst.as_mut_ptr(), src, len) }, 0);
            if has_avx2() {
                for &dst_off in &alignments {
                    // SAFETY: CPU supports AVX2, VEH is installed, `dst[dst_off..]` has >= `len` bytes.
                    assert_ne!(unsafe { cesium_read_in_place_avx2(dst[dst_off..].as_mut_ptr(), src, len) }, 0);
                    assert_ne!(unsafe { cesium_read_in_place_avx2_nt(dst[dst_off..].as_mut_ptr(), src, len) }, 0);
                }
            }
        }
        // SAFETY: matches the VirtualAlloc above.
        unsafe {
            VirtualFree(base, 0, MEM_RELEASE);
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --release -- --ignored --nocapture"]
    fn bench_safecopy_vs_rep_movsb() {
        use std::hint::black_box;
        use std::time::Instant;

        install();
        let max_len = 65_536usize;
        let src = vec![0x5Au8; max_len + 64];
        let mut dst = vec![0u8; max_len + 64];
        println!("off |      size |  rep movsb (ns / GB/s) | read_in_place (ns / GB/s) | speedup");
        for &off in &[0usize, 16] {
            for &len in &[16usize, 64, 128, 256, 512, 1024, 4096, 16_384, 65_536] {
                let iters = (64_000_000usize / len.max(64)).clamp(400, 1_000_000);
                let s = src[off..].as_ptr();
                let d = dst[off..].as_mut_ptr();

                for _ in 0..64 {
                    // SAFETY: `d` and `s` are valid for `len` bytes and VEH is installed.
                    unsafe { cesium_read_in_place(d, s, len) };
                }
                let t0 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: exact baseline `rep movsb` routine.
                    let rc = unsafe { cesium_read_in_place(black_box(d), black_box(s), black_box(len)) };
                    black_box(rc);
                }
                let rep_ns = t0.elapsed().as_secs_f64() * 1e9 / iters as f64;

                let t1 = Instant::now();
                for _ in 0..iters {
                    // SAFETY: `d` and `s` are valid for `len` bytes and VEH is installed.
                    let ok = unsafe { read_in_place(black_box(d), black_box(s), black_box(len)) };
                    black_box(ok);
                }
                let disp_ns = t1.elapsed().as_secs_f64() * 1e9 / iters as f64;

                let gbps = |ns: f64| (len as f64) / ns;
                println!(
                    "{off:>3} | {len:>9} | {:>8.1} ns ({:>5.1} GB/s) | {:>11.1} ns ({:>5.1} GB/s) | {:>6.2}x",
                    rep_ns,
                    gbps(rep_ns),
                    disp_ns,
                    gbps(disp_ns),
                    rep_ns / disp_ns,
                );
            }
        }
    }
}
