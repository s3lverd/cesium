//! Buffer shader resource views by byte offset.
//!
//! `ID3D12Device::CreateShaderResourceView` places a buffer view by element
//! and, on Microsoft's runtime, takes none that ends past the buffer's
//! first 4 GiB: it removes the device (DXGI_ERROR_INVALID_CALL), with or
//! without the debug layer, for raw, typed and structured views alike
//! (measured on D3D12Core 10.0.26100.9278 and on the Agility SDK's
//! 1.620.2; a raw view ending at byte
//! 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; unordered access
//! views are not held to it; vkd3d-proton takes any). A view inside a
//! host copy longer than 4 GiB needs a byte offset; the buffers of pieces
//! (`crate::pieces`) are far shorter.
//!
//! `ID3D12Device15::TryCreateShaderResourceView` with
//! `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` places the view by a 64-bit
//! byte offset and size (Microsoft's `D3D12RevisedCreateViews.md`), is
//! taken anywhere in the buffer, and answers a view it refuses with an
//! error in place of the removal. It needs the Agility SDK's runtime
//! (`apps/cesium` names it to the loader) and a driver that reports
//! `D3D12_OPTIONS22.CreateByteOffsetViewsSupported`. Where the device has
//! it every buffer view is made that way; where it has not (vkd3d-proton),
//! by element as before.
//!
//! `CESIUM_BYTE_VIEWS=0` makes every buffer view by element, as on a device
//! without them, so a device removal that goes with this path can be told
//! from one that does not (a view ending past 4 GiB is then made null, as on
//! any device without byte offset views; see [`srv`]).

use std::ffi::c_void;
use std::sync::OnceLock;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, IUnknown, Interface};

/// `ID3D12Device15`.
const DEVICE15: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);
/// `D3D12_FEATURE_D3D12_OPTIONS22`.
const OPTIONS22: D3D12_FEATURE = D3D12_FEATURE(65);
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`.
const BYTE_OFFSET: D3D12_SRV_DIMENSION = D3D12_SRV_DIMENSION(12);
/// The last byte a view by element may end at on Microsoft's runtime (measured: a raw view
/// ending at 0xFFFFFFC0 is taken, one ending at 0xFFFFFFF0 is not; see the module notes).
const LIMIT: u64 = 0xFFFF_FFC0;

/// `D3D12_SHADER_RESOURCE_VIEW_DESC` with its `D3D12_BUFFER_SRV_BYTE_OFFSET`.
#[repr(C)]
struct Desc {
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    offset: u64,
    size: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
}
const _: () = assert!(size_of::<Desc>() == size_of::<D3D12_SHADER_RESOURCE_VIEW_DESC>());

type TryCreate =
    unsafe extern "system" fn(*mut c_void, *mut c_void, *const Desc, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT;

/// The device as `ID3D12Device15`, with its `TryCreateShaderResourceView`.
struct ByOffset {
    device: IUnknown,
    create: TryCreate,
}
// SAFETY: a D3D12 device is free-threaded.
unsafe impl Send for ByOffset {}
// SAFETY: as above.
unsafe impl Sync for ByOffset {}

/// Cached `ID3D12Device15` byte-offset view support probed once for the host device.
static BY_OFFSET: OnceLock<Option<ByOffset>> = OnceLock::new();

/// Asked of the host device once, and said.
fn by_offset(device: &ID3D12Device) -> Option<&'static ByOffset> {
    BY_OFFSET
        .get_or_init(|| {
            if std::env::var("CESIUM_BYTE_VIEWS").is_ok_and(|v| {
                cesium_core::switch::match_word(&v, &["0", "off"]).is_some()
            }) {
                tracing::info!(
                    "buffer views by byte offset: off (CESIUM_BYTE_VIEWS=0), every buffer view is made by element"
                );
                return None;
            }
            // `D3D12_FEATURE_DATA_D3D12_OPTIONS22`: BOOL ShaderExecutionReorderingActuallyReorders,
            // BOOL CreateByteOffsetViewsSupported, UINT Max1DDispatchSize, UINT Max1DDispatchMeshSize.
            let mut options = [0i32; 4];
            // SAFETY: writes `options` of the given size.
            let asked =
                unsafe { device.CheckFeatureSupport(OPTIONS22, options.as_mut_ptr().cast(), size_of_val(&options) as u32) };
            let supported = asked.is_ok() && options[1] != 0;
            let mut raw: *mut c_void = std::ptr::null_mut();
            // SAFETY: a live device; `raw` takes a reference of its own.
            let device15 = unsafe { device.query(&DEVICE15, &mut raw) }
                .ok()
                .ok()
                .filter(|()| !raw.is_null())
                // SAFETY: the reference `query` gave.
                .map(|()| unsafe { IUnknown::from_raw(raw) });
            tracing::info!(
                device15 = device15.is_some(),
                asked = ?asked.as_ref().err(),
                supported,
                "buffer views by byte offset (ID3D12Device15, D3D12_OPTIONS22): without them a view ending past a \
                 buffer's first 4 GiB is refused by Microsoft's runtime, which removes the device"
            );
            let device = device15.filter(|_| supported)?;
            // `ID3D12Device15` adds RegisterTrimNotificationCallback,
            // UnregisterTrimNotificationCallback and then
            // TryCreateShaderResourceView to `ID3D12Device14`'s methods.
            let index = size_of::<ID3D12Device14_Vtbl>() / size_of::<usize>() + 2;
            // SAFETY: a COM object's first word is its table of methods,
            // which for this interface has more than `index` entries.
            let create = unsafe { *(*device.as_raw().cast::<*const TryCreate>()).add(index) };
            Some(ByOffset { device, create })
        })
        .as_ref()
}

/// Whether the host device supports byte-offset buffer views
/// (`ID3D12Device15` + `D3D12_OPTIONS22.CreateByteOffsetViewsSupported`, with
/// `CESIUM_BYTE_VIEWS` not set to `0`/`off`).
#[inline]
pub(crate) fn supported() -> bool {
    if let Some(cached) = BY_OFFSET.get() {
        return cached.is_some();
    }
    crate::host::host().is_some_and(|host| by_offset(&host.device).is_some())
}

/// Minimum byte-offset alignment D3D12 requires for a
/// `D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET` view (DirectX-Specs
/// `D3D12RevisedCreateViews.md`):
/// - Raw buffer views (`D3D12_BUFFER_SRV_FLAG_RAW`): 16 bytes
/// - Power-of-2 typed formats (1, 2, 4, 8, 16 B): `element`
/// - Non-power-of-2 typed formats (12 B `R32G32B32_*`) & structured strides:
///   `min(1 << element.trailing_zeros(), 16)` (4 B for 12-byte formats).
#[inline]
pub(crate) fn byte_offset_align(element: u64, raw: bool) -> u64 {
    if raw {
        16
    } else if element == 0 {
        0
    } else {
        (1u64 << element.trailing_zeros()).min(16)
    }
}

/// Whether a buffer SRV over `[byte_offset, byte_offset + byte_size)` with
/// element stride `element` requires `ID3D12Device15::TryCreateShaderResourceView`
/// (`D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`): either it ends past Microsoft's
/// 4 GiB element-view limit (`LIMIT`) or `byte_offset` is not aligned to `element`.
#[inline]
fn needs_byte_offset(byte_offset: u64, byte_size: u64, element: u64) -> bool {
    element > 0
        && (byte_offset.saturating_add(byte_size) > LIMIT || !byte_offset.is_multiple_of(element))
}

/// Where a buffer view by element of `count` elements from `first`, each of
/// `element` bytes, ends, in bytes; the title's numbers, so saturated, never
/// wrapped (a wrapped end would look like one inside the first 4 GiB).
fn view_end(first: u64, count: u32, element: u64) -> u64 {
    first
        .saturating_add(u64::from(count))
        .saturating_mul(element)
}

fn create_byte_offset(
    by_offset: &ByOffset,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    offset: u64,
    size: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let by_bytes = Desc {
        format: desc.Format,
        dimension: BYTE_OFFSET,
        mapping: desc.Shader4ComponentMapping,
        offset,
        size,
        stride: view.StructureByteStride,
        flags: view.Flags,
    };
    // SAFETY: the device's own method, a live buffer, a slot of a heap of ours.
    let made = unsafe { (by_offset.create)(by_offset.device.as_raw(), buffer.as_raw(), &by_bytes, at) };
    if made.is_ok() {
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return true;
    }
    static SAID: std::sync::Once = std::sync::Once::new();
    SAID.call_once(|| {
        tracing::warn!(
            error = %windows::core::Error::from(made),
            format = desc.Format.0,
            offset = format_args!("{:#x}", by_bytes.offset),
            size = format_args!("{:#x}", by_bytes.size),
            stride = by_bytes.stride,
            flags = by_bytes.flags.0,
            "buffer view by byte offset: refused, its slot is left as it was"
        );
    });
    false
}

/// The buffer view `desc` (dimension BUFFER) of `buffer` into the slot `at`:
/// routes element-aligned views ending within 4 GiB directly to standard
/// `ID3D12Device::CreateShaderResourceView` (eliminating `ID3D12Device15`
/// validation overhead on ~99% of SRVs), and uses `ID3D12Device15`'s byte-offset
/// path only when the view ends past 4 GiB (`LIMIT`). `element` is the bytes of
/// one of its elements (4 for a raw view, the stride of a structured one, the
/// format's size of a typed one). A view the runtime refuses by byte offset
/// leaves the slot as it was, said once.
pub(crate) fn srv(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) {
    // Probe once on first buffer SRV so startup logs always report `device15`/`supported`.
    let by_off = by_offset(device);
    // SAFETY: the caller's view is a buffer's.
    let view = unsafe { desc.Anonymous.Buffer };
    let end = view_end(view.FirstElement, view.NumElements, element);
    if element == 0 || end <= LIMIT {
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return;
    }
    if let Some(by_off) = by_off {
        let offset = view.FirstElement.saturating_mul(element);
        let size = u64::from(view.NumElements).saturating_mul(element);
        let _ = create_byte_offset(by_off, buffer, desc, offset, size, at);
        return;
    }
    // By element (a device without byte offset views, AMD RDNA 2 among them): a view that
    // ends past the buffer's first 4 GiB is one Microsoft's runtime does not take (see the
    // module notes); on such a device it removed the device or left a view that faulted.
    // It is made a null view instead, said once. Not under Wine: vkd3d-proton takes a view
    // by element anywhere in the buffer (module notes), so it is made as before there.
    // (From iceboerg00/cesium-amd 05e41403.)
    if !crate::host::on_wine() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| {
            tracing::warn!(
                end = format_args!("{end:#x}"),
                first = view.FirstElement,
                count = view.NumElements,
                element,
                "buffer view by element ending past 4 GiB (no byte offset views on this device): made null (said once)"
            );
        });
        // SAFETY: a null view of the same kind into a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(desc), at) };
        crate::shows::wrote(at, None, "as a null buffer view");
        return;
    }
    // SAFETY: a live buffer and a slot of a heap of ours.
    unsafe { device.CreateShaderResourceView(buffer, Some(desc), at) };
    crate::shows::wrote(at, Some(buffer), "as a buffer view");
}

/// Creates a buffer SRV covering `[byte_offset, byte_offset + byte_size)` of
/// `buffer` with element stride `element`: uses `ID3D12Device15::TryCreateShaderResourceView`
/// (`D3D12_SRV_DIMENSION_BUFFER_BYTE_OFFSET`) only when `needs_byte_offset` holds
/// (`end > LIMIT` or `byte_offset % element != 0`), routing aligned `<= 4 GiB`
/// views directly to standard `ID3D12Device::CreateShaderResourceView`.
/// Returns `true` if a descriptor was written to `at`, `false` if refused or
/// unsupported so the caller can fall back cleanly to a null view.
pub(crate) fn srv_at_byte_offset(
    device: &ID3D12Device,
    buffer: &ID3D12Resource,
    desc: &D3D12_SHADER_RESOURCE_VIEW_DESC,
    byte_offset: u64,
    byte_size: u64,
    element: u64,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
) -> bool {
    if !needs_byte_offset(byte_offset, byte_size, element) {
        let mut aligned = *desc;
        if element > 0 {
            aligned.Anonymous.Buffer.FirstElement = byte_offset / element;
        }
        // SAFETY: a live buffer and a slot of a heap of ours.
        unsafe { device.CreateShaderResourceView(buffer, Some(&aligned), at) };
        crate::shows::wrote(at, Some(buffer), "as a buffer view");
        return true;
    }
    let Some(by_off) = by_offset(device) else {
        return false;
    };
    create_byte_offset(by_off, buffer, desc, byte_offset, byte_size, at)
}

#[cfg(test)]
mod view_end_tests {
    /// The end of a view by element, saturated where the title's numbers
    /// would wrap.
    #[test]
    fn a_view_end_saturates() {
        assert_eq!(super::view_end(0, 10, 16), 160);
        assert_eq!(super::view_end(u64::MAX, 1, 4), u64::MAX);
        assert_eq!(super::view_end(1 << 62, 1, 8), u64::MAX);
    }

    #[test]
    fn needs_byte_offset_gates_device15_to_over_4gib_or_unaligned() {
        // Aligned views ending at or below LIMIT use standard CreateShaderResourceView.
        assert!(!super::needs_byte_offset(0, 256, 4));
        assert!(!super::needs_byte_offset(0, super::LIMIT, 4));
        assert!(!super::needs_byte_offset(super::LIMIT - 64, 64, 16));
        assert!(!super::needs_byte_offset(24, 120, 12));
        // Views ending past LIMIT require Device15 byte-offset views.
        assert!(super::needs_byte_offset(super::LIMIT, 4, 4));
        assert!(super::needs_byte_offset(1u64 << 32, 64, 16));
        assert!(super::needs_byte_offset(u64::MAX - 8, 16, 4));
        // Unaligned byte offset relative to element stride requires Device15 even < 4 GiB.
        assert!(super::needs_byte_offset(16, 120, 12));
        assert!(super::needs_byte_offset(4, 12, 12));
        assert!(super::needs_byte_offset(20, 24, 12));
        // Zero element stride never routes to Device15.
        assert!(!super::needs_byte_offset(16, 120, 0));
        assert!(!super::needs_byte_offset(1u64 << 33, 120, 0));
    }

    #[test]
    fn byte_offset_align_matches_d3d12_revised_views_rules() {
        assert_eq!(super::byte_offset_align(4, true), 16);
        assert_eq!(super::byte_offset_align(0, true), 16);
        assert_eq!(super::byte_offset_align(0, false), 0);
        assert_eq!(super::byte_offset_align(1, false), 1);
        assert_eq!(super::byte_offset_align(2, false), 2);
        assert_eq!(super::byte_offset_align(4, false), 4);
        assert_eq!(super::byte_offset_align(8, false), 8);
        assert_eq!(super::byte_offset_align(12, false), 4);
        assert_eq!(super::byte_offset_align(16, false), 16);
        assert_eq!(super::byte_offset_align(24, false), 8);
        assert_eq!(super::byte_offset_align(64, false), 16);
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn byte_views_off_words_are_case_insensitive() {
        for value in ["0", "off", "OFF", "Off", "oFf", " off ", " 0 "] {
            assert!(
                cesium_core::switch::match_word(value, &["0", "off"]).is_some(),
                "{value:?} should switch byte-offset views off"
            );
        }
        // Only `0` and `off` switch them off (the documented `0`, as this
        // reader has always taken it); `false` and `no` leave them on.
        for value in ["", "1", "on", "true", "false", "FALSE", "no", "NO"] {
            assert!(
                cesium_core::switch::match_word(value, &["0", "off"]).is_none(),
                "{value:?} should leave byte-offset views on"
            );
        }
    }
}
