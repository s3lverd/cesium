//! Static TLS of an executable mapped as a DLL.
//!
//! An exe always gets TLS index 0, so title code may reach its thread-local
//! block as `mov r64, gs:[0x58]` (the thread's TLS array) followed either by
//! scaled `[r64 + _tls_index*8]` (standard MSVC/CRT codegen) or by unscaled
//! `[r64]` (assuming index 0). Mapped as a DLL, the image gets another OS
//! index.
//!
//! We decode executable sections using `.pdata` function boundaries via
//! `iced-x86` (`analyze`) and classify every `mov r64, gs:[0x58]` load:
//! - In **keep-index mode** (`PatchMode::KeepIndex`), `_tls_index` keeps the
//!   OS index, all provably scaled `[rA + _tls_index*8]` sites stay completely
//!   native (zero thunk call overhead), and only provably unscaled `[rA]` sites
//!   are rewritten to `call thunks[rA]; nop4` (`&array[index]`).
//! - If ANY site in the image is mixed, escaping, or unprovable, or if `.pdata`
//!   is missing/malformed, we fail safe to **fallback mode**
//!   (`PatchMode::FallbackZeroIndex`): `_tls_index` is zeroed and every decoded
//!   `mov r64, gs:[0x58]` site is rewritten to `call thunks[rA]; nop4`.

mod analyze;

use std::ffi::c_void;

use anyhow::{Result, bail};
use cesium_pe::ImageInfo;
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{
    MEM_COMMIT, MEM_RESERVE, PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, PAGE_READWRITE,
    VirtualAlloc, VirtualProtect,
};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

#[cfg(test)]
use analyze::LOAD_LEN;
use analyze::{ExecSection, PatchMode, THUNK_SIZE, analyze_image, apply_section_patches};

const SCN_MEM_EXECUTE: u32 = 0x2000_0000;
const TLS64_ADDRESS_OF_INDEX: usize = 16;
const PE_RVA_COUNT: usize = 108;
const PE_DIRECTORIES: usize = 112;
const PE_EXCEPTION_DIR: usize = 3;

/// The TLS index the OS gave the title's image (`u32::MAX`: none yet).
static TITLE_INDEX: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);

/// The slot of the thread's TLS array that holds the title's static TLS
/// block (`gs:[0x58]` then `[index]`): what the title's `[gs:58h][0]`
/// reads once its loads are redirected. `None` before the image is mapped,
/// or if it has no static TLS.
pub fn title_tls_index() -> Option<u32> {
    let index = TITLE_INDEX.load(std::sync::atomic::Ordering::Relaxed);
    (index != u32::MAX).then_some(index)
}

/// Reads validated `.pdata` `(begin_rva, end_rva)` function bounds from the
/// mapped PE32+ image at `base`. Returns `None` if the headers or exception
/// directory are absent, truncated, or malformed.
///
/// # Safety
/// `base` is a mapped PE32+ image of at least `size_of_image` bytes.
unsafe fn read_pdata(base: usize, size_of_image: u32) -> Option<Vec<(u32, u32)>> {
    let len = size_of_image as usize;
    if len < 0x1000 {
        return None;
    }
    let image_end = base.checked_add(len)?;
    // SAFETY: bounds-checked against `[base, base + len)` on every read.
    unsafe {
        let u16_at = |at: usize| -> Option<u16> {
            let p = base.checked_add(at)?;
            (p.checked_add(2)? <= image_end).then(|| (p as *const u16).read_unaligned())
        };
        let u32_at = |at: usize| -> Option<u32> {
            let p = base.checked_add(at)?;
            (p.checked_add(4)? <= image_end).then(|| (p as *const u32).read_unaligned())
        };
        if u16_at(0)? != 0x5A4D {
            return None;
        }
        let pe = u32_at(0x3C)? as usize;
        let optional = pe.checked_add(24)?;
        if optional.checked_add(60)? > 0x1000 {
            return None;
        }
        if u32_at(pe)? != 0x4550 || u16_at(optional)? != 0x20B {
            return None;
        }
        let optional_size = u16_at(pe + 20)? as usize;
        let need_dirs = PE_EXCEPTION_DIR + 1;
        if optional_size < PE_DIRECTORIES + 8 * need_dirs
            || (u32_at(optional.checked_add(PE_RVA_COUNT)?)? as usize) < need_dirs
        {
            return None;
        }
        let dir_at = optional.checked_add(PE_DIRECTORIES)?.checked_add(8 * PE_EXCEPTION_DIR)?;
        let table = u32_at(dir_at)? as usize;
        let size = u32_at(dir_at.checked_add(4)?)? as usize;
        if table == 0 || size < 12 || size % 12 != 0 || table.checked_add(size)? > len {
            return None;
        }
        let count = size / 12;
        let mut funcs = Vec::with_capacity(count);
        for i in 0..count {
            let at = table.checked_add(12 * i)?;
            let b = u32_at(at)?;
            let e = u32_at(at.checked_add(4)?)?;
            if b >= e || (e as usize) > len {
                return None;
            }
            funcs.push((b, e));
        }
        (!funcs.is_empty()).then_some(funcs)
    }
}

/// Redirects the image's TLS-array loads if the OS gave it an index other
/// than 0. Returns the number of loads patched.
///
/// # Safety
/// `base` is the image `info` describes, mapped and not yet running.
pub(crate) unsafe fn redirect(base: usize, info: &ImageInfo) -> Result<usize> {
    let Some(tls) = &info.tls else { return Ok(0) };
    // SAFETY: the TLS directory and the index it points to are in the image;
    // the OS relocated the pointer and wrote the index.
    let index_at = unsafe {
        ((base + tls.directory_rva as usize + TLS64_ADDRESS_OF_INDEX) as *const usize).read()
    } as *mut u32;
    // SAFETY: as above.
    let index = unsafe { index_at.read() };
    TITLE_INDEX.store(index, std::sync::atomic::Ordering::Relaxed);
    if index == 0 {
        return Ok(0);
    }

    let index_rva = (index_at as usize)
        .checked_sub(base)
        .and_then(|off| u32::try_from(off).ok())
        .filter(|&rva| rva < info.size_of_image);
    // SAFETY: `base` is a mapped PE32+ image of `info.size_of_image` bytes.
    let pdata = unsafe { read_pdata(base, info.size_of_image) };

    let mut exec_meta: Vec<(usize, u32, usize)> = Vec::new();
    for s in info
        .sections
        .iter()
        .filter(|s| s.characteristics & SCN_MEM_EXECUTE != 0 && s.virtual_size > 0)
    {
        if !s
            .rva
            .checked_add(s.virtual_size)
            .is_some_and(|e| e <= info.size_of_image && base.checked_add(e as usize).is_some())
        {
            bail!(
                "malformed executable section: rva={:#x} virtual_size={:#x} exceeds image size {:#x}",
                s.rva,
                s.virtual_size,
                info.size_of_image
            );
        }
        exec_meta.push((base + s.rva as usize, s.rva, s.virtual_size as usize));
    }

    // SAFETY: executable sections are mapped and readable; no title code runs yet.
    let exec_slices: Vec<ExecSection<'_>> = exec_meta
        .iter()
        .map(|&(start, rva, len)| ExecSection {
            rva,
            bytes: unsafe { std::slice::from_raw_parts(start as *const u8, len) },
        })
        .collect();

    let plan = analyze_image(&exec_slices, pdata.as_deref(), index_rva);
    let to_patch = plan.sites_to_patch();

    let mut patched = 0usize;
    if to_patch > 0 {
        let thunks = thunks(near(base, info.size_of_image as usize)?, index)?;
        for (sec_idx, &(start, _, len)) in exec_meta.iter().enumerate() {
            if !plan
                .sites
                .iter()
                .any(|s| s.section_index == sec_idx && plan.should_patch(s))
            {
                continue;
            }
            let mut old = 0;
            // SAFETY: the section is part of the mapped image.
            if unsafe { VirtualProtect(start as _, len, PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
                bail!(
                    "VirtualProtect(code) failed: {}",
                    std::io::Error::last_os_error()
                );
            }
            // SAFETY: writable now, and no title code runs yet.
            let code = unsafe { std::slice::from_raw_parts_mut(start as *mut u8, len) };
            let patched_here = apply_section_patches(&plan, sec_idx, code, start, thunks);
            // SAFETY: restoring the protection we changed; flushing our own code.
            unsafe {
                VirtualProtect(start as _, len, old, &mut old);
                FlushInstructionCache(GetCurrentProcess(), start as _, len);
            }
            patched += patched_here.map_err(|e| anyhow::anyhow!(e))?;
        }
    }

    if plan.zero_tls_index() {
        // SAFETY: see `index_at`; `.data` is writable.
        unsafe { index_at.write(0) };
    }

    match plan.mode {
        PatchMode::KeepIndex => tracing::info!(
            index,
            total_sites = plan.sites.len(),
            native_scaled = plan.native_scaled,
            thunked_unscaled = patched,
            "static TLS: keep-index active (elided {} of {} thunks)",
            plan.native_scaled,
            plan.sites.len(),
        ),
        PatchMode::FallbackZeroIndex(reason) => tracing::info!(
            index,
            patched,
            native_scaled = plan.native_scaled,
            thunked_unscaled = plan.thunked_unscaled,
            ambiguous = plan.ambiguous,
            ?reason,
            "static TLS: fallback zero-index mode (all decoded sites thunked)",
        ),
    }
    Ok(patched)
}

/// Rewrites each decoded `mov r64, gs:[0x58]` in `code` (at address `at`) as
/// `call thunks[r]; nop4` in fallback mode. `thunks` must be within 2 GiB of
/// `code`; if any thunk is out of `rel32` reach, bails without writing any byte.
#[cfg_attr(not(test), allow(dead_code))]
fn patch(code: &mut [u8], at: usize, thunks: usize) -> Result<usize> {
    let plan = analyze_image(&[ExecSection { rva: 0, bytes: code }], None, None);
    apply_section_patches(&plan, 0, code, at, thunks).map_err(|e| anyhow::anyhow!(e))
}

/// Fills `block` with one thunk per register: `mov r, gs:[0x58];
/// lea r, [r + index * 8]; ret` (flags untouched, like the load it replaces).
fn thunks(block: *mut u8, index: u32) -> Result<usize> {
    let disp = (index * 8).to_le_bytes();
    for reg in 0..16u8 {
        let (r, low) = (reg >> 3, reg & 7);
        let mut code = vec![0x65, 0x48 | r << 2, 0x8B, low << 3 | 4, 0x25, 0x58, 0, 0, 0];
        code.extend([0x48 | r << 2 | r, 0x8D, 0x80 | low << 3 | low]);
        if low == 4 {
            code.push(0x24); // SIB: [r12 + disp32]
        }
        code.extend(disp);
        code.push(0xC3);
        // SAFETY: `block` holds 16 thunks and is still writable.
        unsafe {
            std::ptr::copy_nonoverlapping(
                code.as_ptr(),
                block.add(usize::from(reg) * THUNK_SIZE),
                code.len(),
            )
        };
    }
    let mut old = 0;
    // SAFETY: `block` is our allocation of one page.
    if unsafe { VirtualProtect(block as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!(
            "VirtualProtect(TLS thunks) failed: {}",
            std::io::Error::last_os_error()
        );
    }
    // The block now contains executable code; flush it before the first call.
    unsafe {
        FlushInstructionCache(GetCurrentProcess(), block as _, 4096);
    }
    Ok(block as usize)
}

/// One writable page within `rel32` reach of `[base, base + size)`. Leaked:
/// title code calls into it for the life of the process (these thunks, and
/// the blocks of `crate::detour`).
pub(crate) fn near(base: usize, size: usize) -> Result<*mut u8> {
    near_block(base, size, 4096)
}

/// `len` writable, zeroed bytes within `rel32` reach of `[base, base +
/// size)`, leaked like [`near`]'s page.
pub(crate) fn near_block(base: usize, size: usize, len: usize) -> Result<*mut u8> {
    const GRANULE: usize = 0x1_0000;
    // The search spans 1 GiB each side, so every call site stays in reach.
    if size >= 1 << 30 {
        bail!("image too large for a page of ours within rel32 reach");
    }
    let above = (base + size).next_multiple_of(GRANULE);
    for k in 0..(1usize << 14) {
        for hint in [
            base.checked_sub(len.next_multiple_of(GRANULE) + k * GRANULE),
            Some(above + k * GRANULE),
        ] {
            let Some(hint) = hint else { continue };
            // SAFETY: a fresh allocation at a free address, or null.
            let p = unsafe {
                VirtualAlloc(
                    hint as *const c_void,
                    len,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_READWRITE,
                )
            };
            if !p.is_null() {
                return Ok(p.cast());
            }
        }
    }
    bail!("no free page near the image")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `mov rax, gs:[0x58]` (REX.W), the load `patch` rewrites.
    const LOAD: [u8; LOAD_LEN] = [0x65, 0x48, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0];

    fn buffer() -> Vec<u8> {
        let mut code = vec![0xCC; 16];
        code[..LOAD_LEN].copy_from_slice(&LOAD);
        code
    }

    #[test]
    fn patch_rewrites_load_within_reach() {
        let at = 0x0000_7FF6_8000_0000;
        let thunks = 0x0000_7FF6_9000_0000;
        let mut code = buffer();
        let count = patch(&mut code, at, thunks).unwrap();
        assert_eq!(count, 1);
        assert_eq!(code[0], 0xE8);
        let rel = thunks as i64 - (at + 5) as i64;
        assert_eq!(code[1..5], i32::try_from(rel).unwrap().to_le_bytes());
        assert_eq!(code[5..9], [0x0F, 0x1F, 0x40, 0x00]);
    }

    #[test]
    fn patch_targets_register_specific_thunk_slot_and_skips_rsp() {
        let at = 0x0000_7FF6_8000_0000;
        let thunks = 0x0000_7FF6_9000_0000;
        let rcx_load = [0x65, 0x48, 0x8B, 0x0C, 0x25, 0x58, 0, 0, 0]; // reg = 1
        let rsp_load = [0x65, 0x48, 0x8B, 0x24, 0x25, 0x58, 0, 0, 0]; // reg = 4 (skipped)
        let r8_load = [0x65, 0x4C, 0x8B, 0x04, 0x25, 0x58, 0, 0, 0]; // reg = 8
        let mut code = vec![0xCC; 32];
        code[0..9].copy_from_slice(&rcx_load);
        code[9..18].copy_from_slice(&rsp_load);
        code[18..27].copy_from_slice(&r8_load);

        let count = patch(&mut code, at, thunks).unwrap();
        assert_eq!(count, 2);

        let rel_rcx = (thunks + THUNK_SIZE) as i64 - (at + 5) as i64;
        assert_eq!(code[0], 0xE8);
        assert_eq!(code[1..5], i32::try_from(rel_rcx).unwrap().to_le_bytes());
        assert_eq!(code[5..9], [0x0F, 0x1F, 0x40, 0x00]);

        assert_eq!(code[9..18], rsp_load);

        let rel_r8 = (thunks + 8 * THUNK_SIZE) as i64 - (at + 18 + 5) as i64;
        assert_eq!(code[18], 0xE8);
        assert_eq!(code[19..23], i32::try_from(rel_r8).unwrap().to_le_bytes());
        assert_eq!(code[23..27], [0x0F, 0x1F, 0x40, 0x00]);
    }

    #[test]
    fn patch_bails_without_writing_when_thunk_out_of_reach() {
        let at = 0x0000_7FF6_8000_0000;
        let thunks = 0x0000_01A0_0000_0000; // |rel| > 2^31
        let mut code = buffer();
        let before = code.clone();
        let err = patch(&mut code, at, thunks).unwrap_err();
        assert!(err.to_string().contains("rel32"), "{err}");
        assert_eq!(code, before, "code must be untouched on bail");
    }

    fn synthetic_pe_with_pdata(pdata_size: u32, entries: &[(u32, u32)]) -> Vec<u8> {
        let mut img = vec![0u8; 0x3000];
        // DOS header
        img[0..2].copy_from_slice(&0x5A4Du16.to_le_bytes());
        let pe = 0x80usize;
        img[0x3C..0x40].copy_from_slice(&(pe as u32).to_le_bytes());
        // PE signature + optional header size
        img[pe..pe + 4].copy_from_slice(&0x4550u32.to_le_bytes());
        img[pe + 20..pe + 22].copy_from_slice(&0xF0u16.to_le_bytes());
        let opt = pe + 24;
        // PE32+ magic
        img[opt..opt + 2].copy_from_slice(&0x20Bu16.to_le_bytes());
        // NumberOfRvaAndSizes = 16
        img[opt + PE_RVA_COUNT..opt + PE_RVA_COUNT + 4].copy_from_slice(&16u32.to_le_bytes());
        // Exception directory (index 3) at RVA 0x2000
        let dir = opt + PE_DIRECTORIES + 8 * PE_EXCEPTION_DIR;
        let table_rva = 0x2000u32;
        img[dir..dir + 4].copy_from_slice(&table_rva.to_le_bytes());
        img[dir + 4..dir + 8].copy_from_slice(&pdata_size.to_le_bytes());
        for (i, &(b, e)) in entries.iter().enumerate() {
            let off = table_rva as usize + i * 12;
            img[off..off + 4].copy_from_slice(&b.to_le_bytes());
            img[off + 4..off + 8].copy_from_slice(&e.to_le_bytes());
        }
        img
    }

    #[test]
    fn read_pdata_rejects_misaligned_size_or_malformed_entry() {
        let valid = synthetic_pe_with_pdata(12, &[(0x1000, 0x1020)]);
        assert_eq!(
            unsafe { read_pdata(valid.as_ptr() as usize, valid.len() as u32) },
            Some(vec![(0x1000, 0x1020)])
        );

        // Non-multiple of 12 bytes -> None
        let misaligned = synthetic_pe_with_pdata(14, &[(0x1000, 0x1020)]);
        assert_eq!(
            unsafe { read_pdata(misaligned.as_ptr() as usize, misaligned.len() as u32) },
            None
        );

        // Any entry with begin >= end -> None (must not silently drop)
        let inverted = synthetic_pe_with_pdata(24, &[(0x1000, 0x1020), (0x1030, 0x1030)]);
        assert_eq!(
            unsafe { read_pdata(inverted.as_ptr() as usize, inverted.len() as u32) },
            None
        );

        // Any entry with end > size_of_image -> None
        let oob = synthetic_pe_with_pdata(24, &[(0x1000, 0x1020), (0x1030, 0x4000)]);
        assert_eq!(
            unsafe { read_pdata(oob.as_ptr() as usize, oob.len() as u32) },
            None
        );
    }
}
