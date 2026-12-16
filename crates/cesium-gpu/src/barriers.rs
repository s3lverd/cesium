//! The title's barrier groups and the layer's own waits on host lists.
//!
//! The title records its orderings as barrier groups only (`BarrierX`,
//! `crate::list` `barrier_groups`): PC `D3D12_BARRIER_GROUP`s of buffer and
//! texture barriers, the values PC sync, access and layout constants.
//! Each call goes to the host as one `Barrier` call: its buffer
//! entries as global barriers, one per entry with its four values
//! unchanged (those that order nothing on the host, SyncBefore or
//! SyncAfter NONE, are dropped), and its texture entries as texture
//! barriers on the host textures ([`Read::texture`]). A buffer barrier's
//! resource has no host counterpart: a title buffer's bytes are served by
//! whichever host buffer holds their address (its host copy,
//! `crate::shadow`; the graphics heap's one buffer, `crate::heapfeed`; a
//! piece's buffer, `crate::pieces`), so no one host
//! resource stands for it. The layer's own waits become global barriers
//! that name what follows them ([`Wait`]).
//!
//! # Textures
//!
//! A title texture's host texture is in the layout the title's records
//! state, subresource by subresource, at every point of the order in which
//! the lists are submitted. The title makes that true by itself: it creates
//! the texture with its initial layout (the host texture is made in it,
//! `crate::resource` `hosted`, at its first use or at the first barrier
//! that names it, so that none is recorded without it), records a barrier
//! wherever a use needs another layout, and states a list's first use of a
//! texture in a list of its own that it submits ahead.
//! The layer changes no title texture's
//! layout for a use that mirrors a title command (a draw's targets, a
//! table's views, a copy, a clear, a resolve): the title recorded the
//! layout each needs. A host texture named by enhanced barriers is named by
//! no legacy `ResourceBarrier` (the specification allows the two on one
//! texture only through the common state): a legacy transition of the
//! title's is recorded as the texture barrier it stands for
//! ([`title_transition`]), its other legacy barriers of a texture name no
//! resource (`crate::list` `host_barrier`). The layer's own textures (a
//! depth texture's twins, an object at a loaded handle,
//! `crate::resource::HostTexture::rest`) keep legacy states, and an entry
//! of the title's that names one is not passed.
//!
//! An entry is translated by itself, so the layout before one entry is the
//! layout after the entry before it without the layer keeping any
//! ([`side`]):
//! - SHADER_RESOURCE becomes GENERIC_READ, and an access SHADER_RESOURCE
//!   in a read layout also has COPY_SOURCE, its sync COPY: a texture the
//!   title's shaders read is one the layer's copies read too (frame
//!   generation's copies of the upscaler's inputs, a cast view's copy),
//!   with no barrier of the layer's. A list cannot bracket such a read: it
//!   does not know the layout a texture has at its start.
//! - Layout 31, the back buffer handed to the display (state 22), becomes
//!   the common layout with any access: the layer reads the frame from it
//!   there (`crate::host` `present`).
//! - UNORDERED_ACCESS on a depth texture becomes the common layout with
//!   any access. The host gives a depth texture no unordered access: the
//!   shaders write its colour twin (`crate::resource::Twin`), and the
//!   common layout holds the reads and writes of the copies between the
//!   two, which stand at these entries: behind one that enters the layout
//!   the depth texture is copied to the twin, ahead of one that leaves it
//!   the twin to the depth texture ([`Read::twins`]). The entry's sync
//!   and access are also passed as a global barrier, which orders the
//!   twin's writes and reads: the texture barrier does not name the twin.
//! - A texture in the alias pool's heap (`crate::poolheap`) that an entry
//!   takes out of the undefined layout with the discard flag, for shaders,
//!   is given zeros at that entry ([`taken`]): the host's discard leaves in
//!   it what the last member to use that memory wrote.
//! - Everything else, the subresource range and the flags, is the title's.
//!
//! What the layer records of its own on a title texture outside these: at
//! a submission, ahead of or behind its lists (uploads, the copy back of
//! written textures, the capture, the present), bracketed from and to the
//! layout each subresource has there ([`bracket`]), which each list's
//! entries are applied to when the list is submitted
//! (`crate::host::HostList::layouts_submitted`).
//!
//! An indirect record is ordered before its fetch by the title's barriers
//! alone, passed through, wherever they stand on the one host queue, and by
//! its waits for memory values, which need no barrier: the write a queue
//! waits for ends its `ExecuteCommandLists` call
//! (`crate::host::Host::send_groups`), the waiter's list is sent after it,
//! and D3D12 finishes and flushes a call's work at its completion
//! (DirectX-Specs `D3D12EnhancedBarriers.md`). The layer orders only what it
//! writes itself, the clamp's scratch ([`Wait::ClampAfter`]).
//!
//! With diagnostics each call and each wait of the layer's own is a line of
//! the frame dump's ops file, and the diagnostics report counts them.

use windows::Win32::Graphics::Direct3D12::{
    D3D12_BARRIER_ACCESS, D3D12_BARRIER_GROUP, D3D12_BARRIER_GROUP_0, D3D12_BARRIER_LAYOUT,
    D3D12_BARRIER_SUBRESOURCE_RANGE, D3D12_BARRIER_SYNC, D3D12_BARRIER_TYPE_BUFFER,
    D3D12_BARRIER_TYPE_GLOBAL, D3D12_BARRIER_TYPE_TEXTURE, D3D12_BUFFER_BARRIER,
    D3D12_GLOBAL_BARRIER, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
    D3D12_RESOURCE_BARRIER_FLAG_NONE, D3D12_RESOURCE_BARRIER_TYPE_UAV, D3D12_RESOURCE_DIMENSION,
    D3D12_RESOURCE_UAV_BARRIER, D3D12_TEXTURE_BARRIER, D3D12_TEXTURE_BARRIER_FLAGS,
    ID3D12DescriptorHeap, ID3D12GraphicsCommandList, ID3D12GraphicsCommandList7, ID3D12Resource,
};
use windows::core::Interface;

use crate::host::HostList;

// D3D12_BARRIER_SYNC bits.
pub(crate) const SYNC_NONE: u32 = 0;
pub(crate) const SYNC_ALL: u32 = 0x1;
const SYNC_DRAW: u32 = 0x2;
const SYNC_INDEX_INPUT: u32 = 0x4;
const SYNC_VERTEX_SHADING: u32 = 0x8;
const SYNC_PIXEL_SHADING: u32 = 0x10;
const SYNC_DEPTH_STENCIL: u32 = 0x20;
const SYNC_RENDER_TARGET: u32 = 0x40;
pub(crate) const SYNC_COMPUTE_SHADING: u32 = 0x80;
pub(crate) const SYNC_RAYTRACING: u32 = 0x100;
pub(crate) const SYNC_COPY: u32 = 0x200;
const SYNC_RESOLVE: u32 = 0x400;
pub(crate) const SYNC_EXECUTE_INDIRECT: u32 = 0x800;
pub(crate) const SYNC_ALL_SHADING: u32 = 0x1000;
const SYNC_NON_PIXEL_SHADING: u32 = 0x2000;
pub(crate) const SYNC_CLEAR_UAV: u32 = 0x8000;
pub(crate) const SYNC_BUILD_RTAS: u32 = 0x80_0000;
pub(crate) const SYNC_COPY_RTAS: u32 = 0x100_0000;

/// Single non-composite `D3D12_BARRIER_SYNC` stages that perform read-only
/// texture accesses (never composite scopes `SYNC_ALL`/`SYNC_DRAW`/
/// `SYNC_ALL_SHADING`/`SYNC_NON_PIXEL_SHADING`, never `SYNC_NONE`, never
/// `SYNC_EXECUTE_INDIRECT` or `SYNC_SPLIT`).
const SYNC_SINGLE_READ_STAGES: u32 = SYNC_VERTEX_SHADING
    | SYNC_PIXEL_SHADING
    | SYNC_DEPTH_STENCIL
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_RESOLVE;

// D3D12_BARRIER_ACCESS bits.
pub(crate) const ACCESS_COMMON: u32 = 0;
const ACCESS_VERTEX_BUFFER: u32 = 0x1;
const ACCESS_CONSTANT_BUFFER: u32 = 0x2;
const ACCESS_INDEX_BUFFER: u32 = 0x4;
const ACCESS_RENDER_TARGET: u32 = 0x8;
pub(crate) const ACCESS_UNORDERED_ACCESS: u32 = 0x10;
const ACCESS_DEPTH_STENCIL_WRITE: u32 = 0x20;
const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
pub(crate) const ACCESS_SHADER_RESOURCE: u32 = 0x80;
pub(crate) const ACCESS_INDIRECT_ARGUMENT: u32 = 0x200;
pub(crate) const ACCESS_COPY_DEST: u32 = 0x400;
pub(crate) const ACCESS_COPY_SOURCE: u32 = 0x800;
const ACCESS_RESOLVE_DEST: u32 = 0x1000;
const ACCESS_RESOLVE_SOURCE: u32 = 0x2000;
pub(crate) const ACCESS_RTAS_READ: u32 = 0x4000;
pub(crate) const ACCESS_RTAS_WRITE: u32 = 0x8000;
const ACCESS_SHADING_RATE_SOURCE: u32 = 0x1_0000;
const ACCESS_NO_ACCESS: u32 = 0x8000_0000;

/// `D3D12_BARRIER_ACCESS` bits that are strictly read-only (never write memory
/// or compression metadata). `ACCESS_COMMON` (0) covers all accesses including
/// writes and is excluded; `ACCESS_NO_ACCESS` is excluded.
const ACCESS_READ_ONLY: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_DEPTH_STENCIL_READ
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_SOURCE
    | ACCESS_RESOLVE_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_SHADING_RATE_SOURCE;
// D3D12_BARRIER_LAYOUT values; 31 is the console's for a back buffer handed
// to the display.
pub(crate) const LAYOUT_UNDEFINED: u32 = u32::MAX;
pub(crate) const LAYOUT_COMMON: u32 = 0;
const LAYOUT_GENERIC_READ: u32 = 1;
const LAYOUT_RENDER_TARGET: u32 = 2;
pub(crate) const LAYOUT_UNORDERED_ACCESS: u32 = 3;
const LAYOUT_DEPTH_STENCIL_WRITE: u32 = 4;
const LAYOUT_DEPTH_STENCIL_READ: u32 = 5;
const LAYOUT_SHADER_RESOURCE: u32 = 6;
pub(crate) const LAYOUT_COPY_SOURCE: u32 = 7;
pub(crate) const LAYOUT_COPY_DEST: u32 = 8;
const LAYOUT_RESOLVE_SOURCE: u32 = 9;
const LAYOUT_RESOLVE_DEST: u32 = 10;
const LAYOUT_SHADING_RATE_SOURCE: u32 = 11;
const LAYOUT_DIRECT_COMMON: u32 = 18;
const LAYOUT_DIRECT_GENERIC_READ: u32 = 19;
const LAYOUT_DIRECT_UNORDERED_ACCESS: u32 = 20;
const LAYOUT_DIRECT_SHADER_RESOURCE: u32 = 21;
const LAYOUT_DIRECT_COPY_SOURCE: u32 = 22;
const LAYOUT_DIRECT_COPY_DEST: u32 = 23;
const LAYOUT_DISPLAYED: u32 = 31;

/// The sync bits the title's sync mapping gives (`gctx_state_code_to_barrier_sync`
/// 0x144E3A780; the title's global barrier ORs pending ones): ALL,
/// INDEX_INPUT, VERTEX_SHADING, PIXEL_SHADING, DEPTH_STENCIL, RENDER_TARGET,
/// COMPUTE_SHADING, COPY, RESOLVE, EXECUTE_INDIRECT, ALL_SHADING.
const SYNC_IMAGE: u32 = 0x1 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000;
/// The access bits its access mapping gives (`gctx_state_code_to_barrier_access`
/// 0x144E3A820); NO_ACCESS only alone.
const ACCESS_IMAGE: u32 =
    0x1 | 0x2 | 0x4 | 0x8 | 0x10 | 0x20 | 0x40 | 0x80 | 0x200 | 0x400 | 0x800 | 0x1000 | 0x2000 | 0x10000;

/// The accesses each texture layout allows, for the layouts no other
/// contains (the specification's "Layout Access Compatibility", a direct
/// queue's): COMMON (SHADER_RESOURCE, COPY_DEST, COPY_SOURCE,
/// UNORDERED_ACCESS), GENERIC_READ (SHADER_RESOURCE, COPY_SOURCE,
/// DEPTH_STENCIL_READ, RESOLVE_SOURCE, SHADING_RATE_SOURCE), RENDER_TARGET,
/// DEPTH_STENCIL_WRITE (with DEPTH_STENCIL_READ), RESOLVE_DEST. The other
/// access bits are a buffer's, which has no layout.
const LAYOUTS: [u32; 5] = [0x80 | 0x400 | 0x800 | 0x10, 0x80 | 0x800 | 0x40 | 0x2000 | 0x10000, 0x8, 0x20 | 0x40, 0x1000];

/// The most groups a title call has (its batch holds 256), and records of
/// one kind (1,024).
const MOST_GROUPS: u32 = 256;
const MOST_RECORDS: u32 = 1024;

const GROUP_TEXTURE: u32 = 1;
const GROUP_BUFFER: u32 = 2;

/// `D3D12_BARRIER_GROUP` as the title builds it.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    records: *const u8,
}

/// `D3D12_BUFFER_BARRIER`.
#[repr(C)]
struct BufferRecord {
    sync: [u32; 2],
    access: [u32; 2],
    resource: usize,
    offset: u64,
    size: u64,
}

/// `D3D12_TEXTURE_BARRIER`, with its `D3D12_BARRIER_SUBRESOURCE_RANGE`
/// (first mip, mips, first slice, slices, first plane, planes).
#[repr(C)]
struct TextureRecord {
    sync: [u32; 2],
    access: [u32; 2],
    layout: [u32; 2],
    resource: usize,
    sub: [u32; 6],
    flags: u32,
    _pad: u32,
}
/// A texture barrier's first mip level when it names every subresource.
const ALL_SUBRESOURCES: u32 = u32::MAX;
const _: () = assert!(size_of::<Group>() == 16);
const _: () = assert!(size_of::<BufferRecord>() == 40);
const _: () = assert!(size_of::<TextureRecord>() == 64);
const _: () = assert!(size_of::<Global>() == size_of::<D3D12_GLOBAL_BARRIER>());
const _: () = assert!(size_of::<Buffer>() == size_of::<D3D12_BUFFER_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<D3D12_TEXTURE_BARRIER>());
const _: () = assert!(size_of::<Texture>() == size_of::<TextureRecord>());

/// A targeted buffer barrier on a uniquely resolved host buffer
/// (`D3D12_BUFFER_BARRIER`'s layout): sync and access before and after,
/// borrowed `ID3D12Resource` pointer (held in `Read::buffer_res` during the
/// call and retained on the host command list via `HostList::keep`),
/// `offset == 0`, `size == u64::MAX`.
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct Buffer {
    sync: [u32; 2],
    access: [u32; 2],
    resource: *mut core::ffi::c_void,
    offset: u64,
    size: u64,
}

/// Valid `D3D12_BARRIER_SYNC` bits on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue.
const COMPUTE_SYNC_MASK: u32 = SYNC_ALL
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_EXECUTE_INDIRECT
    | SYNC_CLEAR_UAV
    | SYNC_BUILD_RTAS
    | SYNC_COPY_RTAS;

/// Valid `D3D12_BARRIER_ACCESS` bits on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` queue
/// (besides `ACCESS_COMMON == 0` and `ACCESS_NO_ACCESS`).
const COMPUTE_ACCESS_MASK: u32 = ACCESS_CONSTANT_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_RTAS_WRITE;

/// Buffer-valid `D3D12_BARRIER_SYNC` bits on `DIRECT` vs `COMPUTE` lists.
const BUFFER_VALID_SYNC_DIRECT: u32 = SYNC_ALL
    | SYNC_DRAW
    | SYNC_INDEX_INPUT
    | SYNC_VERTEX_SHADING
    | SYNC_PIXEL_SHADING
    | SYNC_COMPUTE_SHADING
    | SYNC_RAYTRACING
    | SYNC_COPY
    | SYNC_EXECUTE_INDIRECT
    | SYNC_ALL_SHADING
    | SYNC_NON_PIXEL_SHADING
    | SYNC_CLEAR_UAV
    | SYNC_BUILD_RTAS
    | SYNC_COPY_RTAS;

const BUFFER_VALID_SYNC_COMPUTE: u32 = COMPUTE_SYNC_MASK;

/// Buffer-valid `D3D12_BARRIER_ACCESS` bits on `DIRECT` vs `COMPUTE` lists
/// (besides `ACCESS_COMMON == 0`).
const BUFFER_VALID_ACCESS_DIRECT: u32 = ACCESS_VERTEX_BUFFER
    | ACCESS_CONSTANT_BUFFER
    | ACCESS_INDEX_BUFFER
    | ACCESS_UNORDERED_ACCESS
    | ACCESS_SHADER_RESOURCE
    | ACCESS_INDIRECT_ARGUMENT
    | ACCESS_COPY_DEST
    | ACCESS_COPY_SOURCE
    | ACCESS_RTAS_READ
    | ACCESS_RTAS_WRITE;

const BUFFER_VALID_ACCESS_COMPUTE: u32 = COMPUTE_ACCESS_MASK;

fn parse_targeted_buffer_barriers(value: Option<&str>) -> bool {
    value
        .map(str::trim)
        .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("off") && !v.eq_ignore_ascii_case("false"))
}

/// `CESIUM_TARGETED_BUFFER_BARRIERS` (default on; `0` / `off` / `false` forces
/// all `GROUP_BUFFER` records through `D3D12_GLOBAL_BARRIER`).
fn targeted_buffer_barriers_enabled() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        let on = parse_targeted_buffer_barriers(std::env::var("CESIUM_TARGETED_BUFFER_BARRIERS").ok().as_deref());
        tracing::info!(
            on,
            "barriers: targeted GROUP_BUFFER -> D3D12_BARRIER_TYPE_BUFFER (CESIUM_TARGETED_BUFFER_BARRIERS)"
        );
        on
    })
}

/// Remaps direct-queue-specific texture layouts (`18..=23`) to their
/// queue-agnostic equivalents (`0, 1, 3, 6, 7, 8`) so layouts stay valid on
/// `COMPUTE` lists and consistent across `DIRECT` <-> `COMPUTE` handoffs.
///
/// `LAYOUT_DIRECT_GENERIC_READ` (`19`) is preserved on `DIRECT` lists
/// (`direct == true`) ONLY when `preserve_direct_generic_read` is true (depth-
/// stencil resources or barriers whose access requires `DEPTH_STENCIL_READ |
/// SHADING_RATE_SOURCE`), because D3D12 Enhanced Barriers reject those accesses
/// with queue-agnostic `LAYOUT_GENERIC_READ` (`1`). Non-depth textures remap
/// `19 -> 1` on BOTH `DIRECT` and `COMPUTE` so the two queues never disagree on
/// texture layout.
const fn remap_direct_layout_for(direct: bool, preserve_direct_generic_read: bool, layout: u32) -> u32 {
    match layout {
        LAYOUT_DIRECT_COMMON => LAYOUT_COMMON,
        LAYOUT_DIRECT_GENERIC_READ if !(direct && preserve_direct_generic_read) => LAYOUT_GENERIC_READ,
        LAYOUT_DIRECT_UNORDERED_ACCESS => LAYOUT_UNORDERED_ACCESS,
        LAYOUT_DIRECT_SHADER_RESOURCE => LAYOUT_SHADER_RESOURCE,
        LAYOUT_DIRECT_COPY_SOURCE => LAYOUT_COPY_SOURCE,
        LAYOUT_DIRECT_COPY_DEST => LAYOUT_COPY_DEST,
        _ => layout,
    }
}

#[cfg(test)]
const fn remap_direct_layout(layout: u32) -> u32 {
    remap_direct_layout_for(false, false, layout)
}

/// Layouts illegal on a `D3D12_COMMAND_LIST_TYPE_COMPUTE` command list.
pub(crate) const fn is_graphics_only_layout(layout: u32) -> bool {
    matches!(
        layout,
        LAYOUT_RENDER_TARGET
            | LAYOUT_DEPTH_STENCIL_WRITE
            | LAYOUT_DEPTH_STENCIL_READ
            | LAYOUT_RESOLVE_SOURCE
            | LAYOUT_RESOLVE_DEST
            | LAYOUT_SHADING_RATE_SOURCE
    )
}

/// Sanitizes a `D3D12_BARRIER_SYNC` mask for `D3D12_COMMAND_LIST_TYPE_COMPUTE`:
/// remaps `ALL_SHADING | NON_PIXEL_SHADING` to `COMPUTE_SHADING | RAYTRACING`,
/// strips graphics-only stages, and promotes an emptied non-`NONE` mask to `SYNC_ALL`.
fn sanitize_compute_sync(mut sync: u32) -> u32 {
    if sync == SYNC_NONE {
        return SYNC_NONE;
    }
    if sync & SYNC_ALL != 0 {
        return SYNC_ALL;
    }
    if sync & (SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING) != 0 {
        sync &= !(SYNC_ALL_SHADING | SYNC_NON_PIXEL_SHADING);
        sync |= SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    sync &= COMPUTE_SYNC_MASK;
    if sync == 0 { SYNC_ALL } else { sync }
}

/// Sanitizes a `D3D12_BARRIER_ACCESS` mask for `D3D12_COMMAND_LIST_TYPE_COMPUTE`:
/// strips graphics-only accesses, promoting an emptied non-`COMMON`/non-`NO_ACCESS`
/// mask to `ACCESS_COMMON`.
fn sanitize_compute_access(access: u32) -> u32 {
    if access == ACCESS_COMMON || access == ACCESS_NO_ACCESS {
        return access;
    }
    let clean = access & COMPUTE_ACCESS_MASK;
    if clean == 0 { ACCESS_COMMON } else { clean }
}

/// Sanitizes a `(sync, access)` side for `D3D12_COMMAND_LIST_TYPE_COMPUTE`,
/// ensuring every remaining compute access bit is covered by a compatible
/// compute sync bit after graphics sync bits are stripped.
fn sanitize_compute_pair(sync: u32, access: u32) -> (u32, u32) {
    let mut s = sanitize_compute_sync(sync);
    let mut a = sanitize_compute_access(access);
    if s == SYNC_NONE {
        if a == ACCESS_NO_ACCESS {
            return (SYNC_NONE, ACCESS_NO_ACCESS);
        }
        s = SYNC_ALL;
    } else if a == ACCESS_NO_ACCESS {
        a = ACCESS_COMMON;
    }
    if s != SYNC_ALL && a != ACCESS_COMMON {
        if a & ACCESS_CONSTANT_BUFFER != 0 && s & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING) == 0 {
            s |= SYNC_COMPUTE_SHADING;
        }
        if a & ACCESS_UNORDERED_ACCESS != 0
            && s & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_BUILD_RTAS) == 0
        {
            s |= SYNC_COMPUTE_SHADING;
        }
        if a & ACCESS_SHADER_RESOURCE != 0
            && s & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS) == 0
        {
            s |= SYNC_COMPUTE_SHADING;
        }
        if a & ACCESS_INDIRECT_ARGUMENT != 0 && s & SYNC_EXECUTE_INDIRECT == 0 {
            s |= SYNC_EXECUTE_INDIRECT;
        }
        if a & (ACCESS_COPY_DEST | ACCESS_COPY_SOURCE) != 0 && s & SYNC_COPY == 0 {
            s |= SYNC_COPY;
        }
        if a & ACCESS_RTAS_READ != 0
            && s & (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0
        {
            s |= SYNC_RAYTRACING;
        }
        if a & ACCESS_RTAS_WRITE != 0 && s & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) == 0 {
            s |= SYNC_BUILD_RTAS;
        }
    }
    (s, a)
}

/// Whether `(sync, access)` is D3D12-legal for one side of a
/// `D3D12_BUFFER_BARRIER` on a `direct` (`DIRECT`) or `!direct` (`COMPUTE`) list.
fn buffer_side_valid(direct: bool, sync: u32, access: u32) -> bool {
    if sync == SYNC_NONE || access == ACCESS_NO_ACCESS {
        return false;
    }
    if sync & SYNC_ALL != 0 && sync != SYNC_ALL {
        return false;
    }
    let valid_sync = if direct { BUFFER_VALID_SYNC_DIRECT } else { BUFFER_VALID_SYNC_COMPUTE };
    if sync & !valid_sync != 0 {
        return false;
    }
    let valid_access = if direct { BUFFER_VALID_ACCESS_DIRECT } else { BUFFER_VALID_ACCESS_COMPUTE };
    if access & !valid_access != 0 {
        return false;
    }
    if access == ACCESS_COMMON || sync == SYNC_ALL {
        return true;
    }
    let shading = if direct {
        SYNC_DRAW
            | SYNC_ALL_SHADING
            | SYNC_NON_PIXEL_SHADING
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
    } else {
        SYNC_COMPUTE_SHADING | SYNC_RAYTRACING
    };
    let checks: [(u32, u32); 10] = [
        (ACCESS_VERTEX_BUFFER, SYNC_DRAW | SYNC_VERTEX_SHADING),
        (ACCESS_CONSTANT_BUFFER, shading),
        (ACCESS_INDEX_BUFFER, SYNC_DRAW | SYNC_INDEX_INPUT),
        (ACCESS_UNORDERED_ACCESS, shading | SYNC_CLEAR_UAV | SYNC_BUILD_RTAS),
        (ACCESS_SHADER_RESOURCE, shading | SYNC_BUILD_RTAS),
        (ACCESS_INDIRECT_ARGUMENT, SYNC_DRAW | SYNC_EXECUTE_INDIRECT),
        (ACCESS_COPY_DEST, SYNC_COPY),
        (ACCESS_COPY_SOURCE, SYNC_COPY),
        (ACCESS_RTAS_READ, shading | SYNC_BUILD_RTAS | SYNC_COPY_RTAS),
        (ACCESS_RTAS_WRITE, SYNC_BUILD_RTAS | SYNC_COPY_RTAS),
    ];
    for (bit, allowed_sync) in checks {
        if access & bit != 0 && sync & allowed_sync == 0 {
            return false;
        }
    }
    true
}

/// Lock-free cached `[start, end)` guest range of the fed graphics heap
/// (`crate::heapfeed`), once initialized. Used to reject any cached buffer
/// shadow whose span intersects the fed heap (avoiding dual-host-resource
/// aliasing).
fn fed_heap_range() -> Option<(u64, u64)> {
    static RANGE: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    if let Some(&r) = RANGE.get() {
        return Some(r);
    }
    if !crate::heapfeed::made() {
        return None;
    }
    let (_, start, len) = crate::heapfeed::card_buffer()?;
    let end = start.checked_add(len)?;
    Some(*RANGE.get_or_init(|| (start, end)))
}

/// Host shadow class eligible for targeted `D3D12_BUFFER_BARRIER` resolution
/// via `crate::resource::unique_buffer_shadow`. Only `DEFAULT`-heap buffers in
/// `COMMON` state (`shadow.owned()` or `shadow.uploaded()`) qualify.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum CachedShadowClass {
    /// GPU-owned `DEFAULT` buffer (`ownedslab`, `copyheaps`, non-shared
    /// `poolheap`, or committed `wcheap` taken buffer).
    Owned,
    /// Uploaded `bufobj` `DEFAULT` buffer (`shadow.uploaded()`).
    UploadedBufObj,
    /// Mirrored / loose window / carded shadow — never targeted here.
    Other,
}

/// Pure uniqueness and anti-aliasing predicate for a cached shadow in
/// [`resolve_unique_buffer`]. Returns `true` ONLY when no second host
/// `ID3D12Resource` (`pieces`, `heapfeed`, overlapping `bufobj`, overlapping
/// GPU-owned region, or physically aliased shared `poolheap` heap) can alias
/// `[span.0, span.1)`.
#[allow(clippy::too_many_arguments)]
fn cached_buffer_is_unique(
    class: CachedShadowClass,
    span: (u64, u64),
    shadow_span: (u64, u64),
    touches_pieces: bool,
    fed_range: Option<(u64, u64)>,
    regions_owned_full: bool,
    regions_touches_owned: bool,
    regions_touches_taken: bool,
    bufobj_meets: bool,
    bufobj_exact_in_class: bool,
    in_pool_range: bool,
    pool_may_alias: bool,
    shadow_copies_live: bool,
) -> bool {
    let (start, end) = span;
    if start == 0 || end <= start || shadow_span != span {
        return false;
    }
    if touches_pieces {
        return false;
    }
    if let Some((fed_start, fed_end)) = fed_range
        && start < fed_end
        && fed_start < end
    {
        return false;
    }
    if !shadow_copies_live {
        return false;
    }
    match class {
        CachedShadowClass::Owned => {
            // Entire span must be GPU-owned (`in_taken` or `in_pool`) with no
            // overlapping `bufobj`, and must NOT reside in a physically shared
            // `poolheap` heap where another `ID3D12Resource` (texture or
            // transient buffer) may alias the same physical VRAM.
            regions_owned_full && !bufobj_meets && !(in_pool_range && pool_may_alias)
        }
        CachedShadowClass::UploadedBufObj => {
            // Exact live `in_class()` `bufobj` matching this title resource span,
            // with zero overlap against GPU-owned / taken ranges.
            bufobj_exact_in_class && !regions_touches_owned && !regions_touches_taken
        }
        CachedShadowClass::Other => false,
    }
}

/// Read-only lookup resolving a title buffer resource (`BufferRecord.resource`)
/// to a single non-aliased host `ID3D12Resource` covering `[guest_ptr, guest_ptr + size)`.
/// Never creates shadows or mutates any lookup table; returns `None` whenever
/// unmapped, multi-shadow, physically aliased, or uncertain so the caller falls
/// back to `D3D12_GLOBAL_BARRIER`.
fn resolve_unique_buffer(title_resource: usize) -> Option<ID3D12Resource> {
    if title_resource == 0 {
        return None;
    }
    let (ptr, size) = crate::resource::buffer_bytes(title_resource as crate::object::This)?;
    let guest_ptr = ptr as u64;
    if guest_ptr == 0 || size == 0 {
        return None;
    }
    let end = guest_ptr.checked_add(size)?;
    // Host acceleration structures live in `crate::rt` buffers/slabs rather than
    // `pieces`'s `shadow.buffer` or `fed.buffer`; never mis-target a buffer barrier
    // covering a live RTAS range onto a title buffer shadow.
    if crate::rt::touches_title_range(guest_ptr, size) {
        return None;
    }
    // 1. Streamed pieces (`crate::pieces`): `shadow::found` always routes
    //    piece addresses here first, so no other shadow can alias this span.
    if crate::pieces::holds(guest_ptr, size) {
        let rc = crate::pieces::answer_kept(guest_ptr)?;
        let shadow = &*rc;
        if shadow.offset_in(guest_ptr).is_some() && shadow.left(guest_ptr) >= size {
            return Some(shadow.buffer.clone());
        }
        return None;
    }
    // 2. Fed graphics heap (`crate::heapfeed`): lock-free read-only lookup.
    //    Confirm no `bufobj`, GPU-owned alias-pool range, taken `wcheap` buffer,
    //    or live title buffer extending outside `[fed.start, fed.start + fed.len)`
    //    overlaps this span so `fed.buffer` uniquely backs it.
    if let Some(fed) = crate::heapfeed::copy_holding(guest_ptr, size) {
        let start = usize::try_from(guest_ptr).ok()?;
        let len = usize::try_from(size).ok()?;
        let fed_end = fed.start.saturating_add(fed.len);
        if !fed.has_element_lines()
            && !crate::bufobj::meets(start, len)
            && !crate::regions::touches_owned(start, len)
            && !crate::regions::touches_taken(start, len)
            && !crate::resource::buffer_overlaps_outside(guest_ptr, end, fed.start, fed_end)
            && fed.offset_in(guest_ptr).is_some()
            && fed.left(guest_ptr) >= size
        {
            return Some(fed.buffer.clone());
        }
        return None;
    }
    // 3. Cached unique `bufobj` or GPU-owned (`shadow` / `ownedslab` / `wcheap`)
    //    buffer: read-only lookup via `resource::unique_buffer_shadow` (which
    //    already guarantees zero other live title buffer `Resource`s overlap
    //    `[guest_ptr, end)`), verified against every aliasing class and live
    //    `shadow::BUFFERS` ownership (`shadow::copies`, read-only).
    let shadow = crate::resource::unique_buffer_shadow(title_resource, guest_ptr, size)?;
    let class = if shadow.owned() {
        CachedShadowClass::Owned
    } else if shadow.uploaded() {
        CachedShadowClass::UploadedBufObj
    } else {
        CachedShadowClass::Other
    };
    if class == CachedShadowClass::Other {
        return None;
    }
    let start = usize::try_from(guest_ptr).ok()?;
    let len = usize::try_from(size).ok()?;
    let last_byte = start.checked_add(len - 1)?;
    let shadow_end = shadow.start.checked_add(shadow.len)?;
    let touches_pieces = crate::pieces::holds(guest_ptr, 1) || crate::pieces::holds(end - 1, 1);
    let fed_range = fed_heap_range();
    let (
        regions_owned_full,
        regions_touches_owned,
        regions_touches_taken,
        bufobj_meets,
        bufobj_exact_in_class,
        in_pool_range,
        pool_may_alias,
    ) = match class {
        CachedShadowClass::Owned => (
            crate::regions::owned(start, len),
            true,
            false,
            crate::bufobj::meets(start, len),
            false,
            crate::regions::pool_range_of(start).is_some()
                || crate::regions::pool_range_of(last_byte).is_some(),
            crate::cardmem::share_pool() || crate::cardmem::may_share_by_need(),
        ),
        CachedShadowClass::UploadedBufObj => (
            false,
            crate::regions::touches_owned(start, len),
            crate::regions::touches_taken(start, len),
            true,
            crate::bufobj::holding(start)
                .is_some_and(|obj| obj.in_class() && obj.start == start && obj.len == len),
            false,
            false,
        ),
        CachedShadowClass::Other => unreachable!(),
    };
    if cached_buffer_is_unique(
        class,
        (guest_ptr, end),
        (shadow.start, shadow_end),
        touches_pieces,
        fed_range,
        regions_owned_full,
        regions_touches_owned,
        regions_touches_taken,
        bufobj_meets,
        bufobj_exact_in_class,
        in_pool_range,
        pool_may_alias,
        true,
    ) && crate::shadow::copies(guest_ptr, &shadow.buffer)
    {
        return Some(shadow.buffer.clone());
    }
    None
}

/// A texture barrier on a host texture (`D3D12_TEXTURE_BARRIER`'s layout):
/// sync, access and layout before and after, the texture (borrowed: whoever
/// records the barrier holds it), the subresource range (an index with no
/// mip count, all of them for `u32::MAX`; or first mip, mips, first slice,
/// slices, first plane, planes) and the flags (1: discard).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) struct Texture {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
    pub(crate) layout: [u32; 2],
    resource: *mut core::ffi::c_void,
    pub(crate) sub: [u32; 6],
    flags: u32,
}

/// Every subresource of a texture, as a barrier's range.
pub(crate) const WHOLE: [u32; 6] = [ALL_SUBRESOURCES, 0, 0, 0, 0, 0];

/// The title layouts in which the title writes a texture (target,
/// unordered access, depth write, copy and resolve destination, the direct
/// queue's of these): a list whose entry takes a texture to one names it
/// as written for the order between the host queues
/// (`crate::host::HostList::stated`).
pub(crate) fn written_layout(layout: u32) -> bool {
    matches!(layout, 2 | 3 | 4 | 8 | 10 | 20 | 23)
}

/// One side of a title texture entry on the host: the layout, access and
/// sync of the title's `(layout, access, sync)` (the module's notes say why
/// each). `depth_unordered`: the texture is a depth texture the title also
/// asks unordered access for.
#[cfg(test)]
fn side(layout: u32, access: u32, sync: u32, depth_unordered: bool) -> (u32, u32, u32) {
    side_for(true, layout, access, sync, depth_unordered, depth_unordered)
}

fn side_for(
    direct: bool,
    layout: u32,
    access: u32,
    sync: u32,
    is_depth: bool,
    depth_unordered: bool,
) -> (u32, u32, u32) {
    let preserve_direct_generic_read = is_depth
        || depth_unordered
        || (access != ACCESS_NO_ACCESS
            && (access & (ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADING_RATE_SOURCE) != 0));
    let layout = if !direct || crate::queues::async_compute_enabled() {
        remap_direct_layout_for(direct, preserve_direct_generic_read, layout)
    } else {
        layout
    };
    // (ALL names every stage: no other bit goes with it. NONE goes with no
    // access.)
    let with_copy = |sync: u32| if sync & SYNC_ALL != 0 || sync == SYNC_NONE { sync } else { sync | SYNC_COPY };
    let (layout, access, sync) = match layout {
        LAYOUT_DISPLAYED => (LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS if depth_unordered => {
            if access == ACCESS_NO_ACCESS {
                (LAYOUT_COMMON, access, sync)
            } else {
                (LAYOUT_COMMON, ACCESS_COMMON, with_copy(sync))
            }
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            let layout = if layout == LAYOUT_SHADER_RESOURCE { LAYOUT_GENERIC_READ } else { layout };
            if access != ACCESS_NO_ACCESS && access & ACCESS_SHADER_RESOURCE != 0 {
                (layout, access | ACCESS_COPY_SOURCE, with_copy(sync))
            } else {
                (layout, access, sync)
            }
        }
        _ => (layout, access, sync),
    };
    // The enhanced-barrier spec requires NONE to pair with NO_ACCESS and
    // ALL to stand alone. Widen malformed title scopes conservatively.
    let sync = if sync & SYNC_ALL != 0 || (sync == SYNC_NONE && access != ACCESS_NO_ACCESS) {
        SYNC_ALL
    } else {
        sync
    };
    if !direct {
        let (sync, access) = sanitize_compute_pair(sync, access);
        return (layout, access, sync);
    }
    (layout, access, sync)
}

/// Exact `(D3D12_BARRIER_SYNC, D3D12_BARRIER_ACCESS)` for a known texture layout
/// on a `DIRECT` (`direct == true`) or `COMPUTE` (`direct == false`) command
/// list. Keeps `(SYNC_ALL, ACCESS_COMMON)` only for `LAYOUT_COMMON` (`0`, which
/// is also `LAYOUT_PRESENT`), `LAYOUT_DIRECT_COMMON` (`18`), and unknown layouts.
fn layout_sync_access(direct: bool, layout: u32) -> (u32, u32) {
    match layout {
        LAYOUT_UNDEFINED => (SYNC_NONE, ACCESS_NO_ACCESS),
        LAYOUT_COMMON | LAYOUT_DIRECT_COMMON => (SYNC_ALL, ACCESS_COMMON),
        LAYOUT_RENDER_TARGET if direct => (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET),
        LAYOUT_DEPTH_STENCIL_WRITE if direct => {
            (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ)
        }
        LAYOUT_DEPTH_STENCIL_READ if direct => (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ),
        LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS => {
            let sync = if direct {
                SYNC_ALL_SHADING | SYNC_CLEAR_UAV
            } else {
                SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV
            };
            (sync, ACCESS_UNORDERED_ACCESS)
        }
        LAYOUT_SHADER_RESOURCE | LAYOUT_DIRECT_SHADER_RESOURCE => {
            let sync = if direct { SYNC_ALL_SHADING } else { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING };
            (sync, ACCESS_SHADER_RESOURCE)
        }
        LAYOUT_COPY_SOURCE | LAYOUT_DIRECT_COPY_SOURCE => (SYNC_COPY, ACCESS_COPY_SOURCE),
        LAYOUT_COPY_DEST | LAYOUT_DIRECT_COPY_DEST => (SYNC_COPY, ACCESS_COPY_DEST),
        LAYOUT_RESOLVE_SOURCE if direct => (SYNC_RESOLVE, ACCESS_RESOLVE_SOURCE),
        LAYOUT_RESOLVE_DEST if direct => (SYNC_RESOLVE, ACCESS_RESOLVE_DEST),
        LAYOUT_SHADING_RATE_SOURCE if direct => (SYNC_PIXEL_SHADING, ACCESS_SHADING_RATE_SOURCE),
        LAYOUT_GENERIC_READ | LAYOUT_DIRECT_GENERIC_READ => {
            if direct {
                (SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_RESOLVE, ACCESS_COMMON)
            } else {
                (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE)
            }
        }
        _ => (SYNC_ALL, ACCESS_COMMON),
    }
}

/// Like [`layout_sync_access`], narrowing `LAYOUT_COMMON` /
/// `LAYOUT_DIRECT_COMMON` for strictly read-only textures (`flags & 0x7 == 0`,
/// i.e., no `ALLOW_RENDER_TARGET`, `ALLOW_DEPTH_STENCIL`, or
/// `ALLOW_UNORDERED_ACCESS`): such a texture can only undergo shading and copy
/// accesses in `COMMON`, so `(SYNC_ALL_SHADING | SYNC_COPY, ACCESS_COMMON)` on
/// `DIRECT` (and `(SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY,
/// ACCESS_COMMON)` on `COMPUTE`) is D3D12-legal without draining ROP/depth stages.
pub(crate) fn layout_sync_access_for_flags(direct: bool, layout: u32, flags: u32) -> (u32, u32) {
    const TARGET_DEPTH_UNORDERED: u32 = 0x7;
    if flags & TARGET_DEPTH_UNORDERED == 0 && matches!(layout, LAYOUT_COMMON | LAYOUT_DIRECT_COMMON) {
        let sync = if direct {
            SYNC_ALL_SHADING | SYNC_COPY
        } else {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY
        };
        return (sync, ACCESS_COMMON);
    }
    layout_sync_access(direct, layout)
}

/// Whether the layer itself accesses a texture after a title barrier in the
/// same command list (which would violate D3D12 Debug Layer ID 1417 if the
/// title's `SyncAfter = NONE` / `AccessAfter = NO_ACCESS` were kept).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum AfterInList {
    /// No layer command accesses this subresource later in this list.
    None,
    /// `HostList::twin_in` copies out of this depth texture (in `LAYOUT_COMMON`)
    /// immediately after the title's barrier in this list.
    TwinInCopy,
    /// Alias-pool discard zeroing (`copied_batch`) copies zeros into this texture
    /// immediately after the title's barrier in this list (DIRECT list only).
    CopiedZeros,
}

/// The after-side of a title texture entry on the host.
///
/// `SyncAfter = NONE` forbids any subsequent access to the subresource in the
/// same `ExecuteCommandLists` call (Debug Layer ID 1417), which forces
/// [`scope_cut_sub`] to split submissions across `ExecuteCommandLists` calls.
/// For known non-`COMMON`, non-`UNDEFINED` layouts (`AfterInList::None`),
/// emit the narrow layout-specific `(sync, access)` from [`layout_sync_access`]
/// with `terminal = false` — avoiding both full-pipeline `SYNC_ALL` drains and
/// unnecessary `ExecuteCommandLists` over-splitting! Keep
/// `(SYNC_NONE, ACCESS_NO_ACCESS)` with `terminal = true` only when the layout
/// is `LAYOUT_UNDEFINED` or cannot be narrowed (`LAYOUT_COMMON`,
/// `LAYOUT_DIRECT_COMMON`, or an unknown/incompatible layout).
#[cfg(test)]
fn after_side(
    direct: bool,
    layout: u32,
    access: u32,
    sync: u32,
    is_depth: bool,
    depth_unordered: bool,
    in_list: AfterInList,
) -> ((u32, u32, u32), bool) {
    after_side_for_flags(direct, layout, access, sync, is_depth, depth_unordered, 0x7, in_list)
}

fn after_side_for_flags(
    direct: bool,
    layout: u32,
    access: u32,
    sync: u32,
    is_depth: bool,
    depth_unordered: bool,
    flags: u32,
    in_list: AfterInList,
) -> ((u32, u32, u32), bool) {
    let (layout, access, sync) = side_for(direct, layout, access, sync, is_depth, depth_unordered);
    if sync != SYNC_NONE {
        return ((layout, access, sync), false);
    }
    if layout == LAYOUT_UNDEFINED {
        return ((LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE), true);
    }
    match in_list {
        AfterInList::TwinInCopy => ((layout, ACCESS_COPY_SOURCE, SYNC_COPY), true),
        AfterInList::CopiedZeros => {
            let (s, a) = layout_sync_access_for_flags(direct, layout, flags);
            ((layout, a, s), false)
        }
        AfterInList::None => {
            let (s, a) = layout_sync_access_for_flags(direct, layout, flags);
            if s != SYNC_ALL && s != SYNC_NONE {
                ((layout, a, s), false)
            } else {
                ((layout, ACCESS_NO_ACCESS, SYNC_NONE), true)
            }
        }
    }
}

/// Identifies which subresources of a host texture a list accessed or barriered
/// for execution-scope splitting ([`scope_cut_sub`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) enum SubresourceKey {
    /// Every subresource of the texture (`IndexOrFirstMipLevel == u32::MAX`,
    /// a full-texture range, or an unindexed `HostList::uses` access).
    All,
    /// A specific half-open subresource box
    /// `[mip_start..mip_end) x [slice_start..slice_end) x [plane_start..plane_end)`.
    Range {
        mip_start: u32,
        mip_end: u32,
        slice_start: u32,
        slice_end: u32,
        plane_start: u32,
        plane_end: u32,
    },
}

impl SubresourceKey {
    /// Converts a flattened D3D12 subresource index (or `u32::MAX` for all
    /// subresources) on a texture of `shape = [mips, slices, planes]`.
    pub(crate) fn from_single(shape: [u32; 3], index: u32) -> Self {
        if index == ALL_SUBRESOURCES {
            return Self::All;
        }
        let [mips, slices, planes] = shape;
        if mips == 0 || slices == 0 || planes == 0 || (mips == 1 && slices == 1 && planes == 1 && index == 0) {
            return Self::All;
        }
        let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
            return Self::All;
        };
        if index >= total {
            return Self::All;
        }
        let mip = index % mips;
        let slice = (index / mips) % slices;
        let plane = index / (mips * slices);
        Self::Range {
            mip_start: mip,
            mip_end: mip + 1,
            slice_start: slice,
            slice_end: slice + 1,
            plane_start: plane,
            plane_end: plane + 1,
        }
    }

    /// Converts a `D3D12_BARRIER_SUBRESOURCE_RANGE` (`[first_mip_or_index,
    /// num_mips, first_slice, num_slices, first_plane, num_planes]`) on a
    /// texture of `shape = [mips, slices, planes]`.
    pub(crate) fn from_barrier(shape: [u32; 3], sub: [u32; 6]) -> Self {
        if sub[1] == 0 {
            return Self::from_single(shape, sub[0]);
        }
        let [mips, slices, planes] = shape;
        if mips == 0 || slices == 0 || planes == 0 {
            return Self::All;
        }
        let mip_start = sub[0].min(mips);
        let mip_end = sub[0].saturating_add(sub[1]).min(mips);
        let slice_start = sub[2].min(slices);
        let slice_end = sub[2].saturating_add(sub[3].max(1)).min(slices);
        let plane_start = sub[4].min(planes);
        let plane_end = sub[4].saturating_add(sub[5].max(1)).min(planes);
        if mip_start >= mip_end || slice_start >= slice_end || plane_start >= plane_end {
            return Self::All;
        }
        if mip_start == 0
            && mip_end == mips
            && slice_start == 0
            && slice_end == slices
            && plane_start == 0
            && plane_end == planes
        {
            return Self::All;
        }
        Self::Range { mip_start, mip_end, slice_start, slice_end, plane_start, plane_end }
    }

    /// Whether two subresource keys share at least one subresource.
    #[inline]
    pub(crate) fn overlaps(self, other: Self) -> bool {
        match (self, other) {
            (Self::All, _) | (_, Self::All) => true,
            (
                Self::Range {
                    mip_start: am0,
                    mip_end: am1,
                    slice_start: as0,
                    slice_end: as1,
                    plane_start: ap0,
                    plane_end: ap1,
                },
                Self::Range {
                    mip_start: bm0,
                    mip_end: bm1,
                    slice_start: bs0,
                    slice_end: bs1,
                    plane_start: bp0,
                    plane_end: bp1,
                },
            ) => am0 < bm1 && bm0 < am1 && as0 < bs1 && bs0 < as1 && ap0 < bp1 && bp0 < ap1,
        }
    }
}

/// Whether the next list must start a new `ExecuteCommandLists` call (Debug
/// Layer ID 1417), keyed by `(HostTexture_ptr, SubresourceKey)` so touching
/// mip/slice A in list 1 and `UNDEFINED -> X` on disjoint mip/slice B in list 2
/// does not split the submission.
pub(crate) fn scope_cut_sub<S: std::hash::BuildHasher>(
    scope: &mut std::collections::HashMap<(usize, SubresourceKey), bool, S>,
    by_tex: &mut std::collections::HashMap<usize, Vec<SubresourceKey>, S>,
    named: impl IntoIterator<Item = (usize, SubresourceKey, bool, bool), IntoIter: Clone>,
) -> bool {
    let named = named.into_iter();
    let cut = named.clone().any(|(t, sub, before_none, _)| {
        by_tex.get(&t).is_some_and(|keys| {
            keys.iter().any(|&prev| {
                prev.overlaps(sub)
                    && scope.get(&(t, prev)).is_some_and(|after_none| *after_none || before_none)
            })
        })
    });
    if cut {
        scope.clear();
        by_tex.clear();
    }
    for (t, sub, _, after_none) in named {
        match scope.entry((t, sub)) {
            std::collections::hash_map::Entry::Occupied(mut e) => *e.get_mut() |= after_none,
            std::collections::hash_map::Entry::Vacant(e) => {
                e.insert(after_none);
                by_tex.entry(t).or_default().push(sub);
            }
        }
    }
    cut
}

/// Whether the next list must start a new `ExecuteCommandLists` call (Debug
/// Layer ID 1417). Each entry names a host copy and its before/after NONE
/// sides; an ordinary access has neither. Compare the whole list against
/// the *previous* lists before adding any of its own accesses. Texture uses
/// need not specify a subresource, so the cut is conservative per host copy.
/// The new scope remembers every access, including a read with no barrier.
#[cfg(test)]
pub(crate) fn scope_cut(
    scope: &mut std::collections::HashMap<usize, bool, impl std::hash::BuildHasher>,
    named: impl IntoIterator<Item = (usize, bool, bool), IntoIter: Clone>,
) -> bool {
    let named = named.into_iter();
    let cut = named.clone().any(|(t, before_none, _)| scope.get(&t).is_some_and(|after_none| *after_none || before_none));
    if cut {
        scope.clear();
    }
    for (t, _, after_none) in named {
        *scope.entry(t).or_insert(false) |= after_none;
    }
    cut
}

/// The layout a title texture's host texture is made in for the layout the
/// title creates it with ([`side`]'s; a texture the title creates in no
/// layout, a member of its alias pool, in the common one: the first
/// barrier that names it leaves UNDEFINED, which any layout may be left
/// as).
pub(crate) fn made_in(layout: u32, is_depth: bool, depth_unordered: bool) -> u32 {
    match side_for(true, layout, ACCESS_COMMON, SYNC_ALL, is_depth, depth_unordered).0 {
        LAYOUT_UNDEFINED => LAYOUT_COMMON,
        layout => layout,
    }
}

/// A legacy resource state the title creates a texture in, as the layout
/// the enhanced barriers specification gives a texture created in it.
pub(crate) fn state_layout(state: u32) -> u32 {
    match crate::host::texture_state(state) {
        0 => LAYOUT_COMMON,
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        0x20 => LAYOUT_DEPTH_STENCIL_READ,
        0x40 | 0x80 | 0xc0 => LAYOUT_SHADER_RESOURCE,
        0x400 => LAYOUT_COPY_DEST,
        0x800 => LAYOUT_COPY_SOURCE,
        0x1000 => LAYOUT_RESOLVE_DEST,
        0x2000 => LAYOUT_RESOLVE_SOURCE,
        0x100_0000 => LAYOUT_SHADING_RATE_SOURCE,
        // Several read states together: with the depth read, the direct
        // queue's (every host queue is one), which holds it.
        state if state & 0x20 != 0 => LAYOUT_DIRECT_GENERIC_READ,
        _ => LAYOUT_GENERIC_READ,
    }
}

/// Whether a texture in host layout `layout` may be used with `access`
/// (one of COPY_SOURCE, COPY_DEST, SHADER_RESOURCE) with no change of
/// layout, by the specification's table of the accesses each layout is
/// compatible with.
pub(crate) fn holds(layout: u32, access: u32) -> bool {
    match access {
        ACCESS_SHADER_RESOURCE => matches!(layout, 0 | 1 | 6 | 18 | 19 | 21),
        ACCESS_COPY_SOURCE => matches!(layout, 0 | 1 | 7 | 18 | 19 | 22),
        ACCESS_COPY_DEST => matches!(layout, 0 | 8 | 18 | 23),
        _ => false,
    }
}

/// Whether `D3D12_BARRIER_SUBRESOURCE_RANGE` `sub` covers flattened
/// `subresource` on a texture of `shape = [mips, slices, planes]`.
pub(crate) fn subresource_in_range(shape: [u32; 3], sub: [u32; 6], subresource: u32) -> bool {
    let [mips, slices, planes] = shape;
    let Some(total) = mips.checked_mul(slices).and_then(|n| n.checked_mul(planes)) else {
        return false;
    };
    if subresource >= total {
        return false;
    }
    if sub[1] == 0 {
        return sub[0] == u32::MAX || sub[0] == subresource;
    }
    let mip = subresource % mips;
    let slice = (subresource / mips) % slices;
    let plane = subresource / (mips * slices);
    mip >= sub[0]
        && mip < sub[0].saturating_add(sub[1])
        && slice >= sub[2]
        && slice < sub[2].saturating_add(sub[3])
        && plane >= sub[4]
        && plane < sub[4].saturating_add(sub[5])
}

/// Resolves the current host layout of flattened `subresource` starting from
/// `initial` and applying barrier `(sub, layout)` entries in recording order.
pub(crate) fn resolve_subresource_layout(
    shape: [u32; 3],
    initial: u32,
    entries: impl IntoIterator<Item = ([u32; 6], u32)>,
    subresource: u32,
) -> Option<u32> {
    let [mips, slices, planes] = shape;
    let total = mips.checked_mul(slices)?.checked_mul(planes)?;
    if subresource >= total {
        return None;
    }
    let mut layout = initial;
    for (sub, stated) in entries {
        if subresource_in_range(shape, sub, subresource) {
            layout = stated;
        }
    }
    Some(layout)
}

/// The texture barriers that take host texture `texture` of a title
/// texture, at a submission (ahead of or behind its lists: the layouts it
/// has are those of the lists submitted, `HostTexture::layouts`), to a
/// layout in which a list of the layer's may use it with `access`
/// ([`ACCESS_COPY_SOURCE`], [`ACCESS_COPY_DEST`] or, for a shader of the
/// layer's that reads it, [`ACCESS_SHADER_RESOURCE`]), and those that take
/// it back: none for a subresource whose layout holds the access. One in
/// no layout (the title's last barrier left it UNDEFINED) is taken from
/// and back to UNDEFINED with no access, as the specification asks.
pub(crate) fn bracket(texture: &crate::resource::HostTexture, access: u32) -> (Vec<Texture>, Vec<Texture>) {
    bracket_for(true, texture, access)
}

/// Like [`bracket`], emitting sync stages and layouts legal for `direct`
/// (`DIRECT`) or `!direct` (`COMPUTE`) command lists.
pub(crate) fn bracket_for(
    direct: bool,
    texture: &crate::resource::HostTexture,
    access: u32,
) -> (Vec<Texture>, Vec<Texture>) {
    let mut there = Vec::new();
    let mut back = Vec::new();
    let is_depth = texture.is_depth();
    let flags = texture.flags();
    for (sub, layout) in texture.layouts() {
        let layout = if !direct || crate::queues::async_compute_enabled() {
            remap_direct_layout_for(direct, is_depth, layout)
        } else {
            layout
        };
        if holds(layout, access) {
            continue;
        }
        if !direct && is_graphics_only_layout(layout) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    layout,
                    "barriers: skipped graphics-only texture layout bracket on a COMPUTE list (said once)"
                );
            });
            continue;
        }
        let [to, from] = around_for_flags(direct, &texture.texture, sub, layout, access, is_depth, flags);
        there.push(to);
        back.push(from);
    }
    #[cfg(feature = "diagnostics")]
    stats::add(stats::BRACKETS, there.len() as u64);
    (there, back)
}

/// The two barriers that take the subresources `sub` of `texture` from
/// `layout` to the layout of `access` ([`ACCESS_COPY_SOURCE`],
/// [`ACCESS_COPY_DEST`] or [`ACCESS_SHADER_RESOURCE`]) and back, on a `DIRECT`
/// command list.
pub(crate) fn around(texture: &ID3D12Resource, sub: [u32; 6], layout: u32, access: u32) -> [Texture; 2] {
    around_for_flags(true, texture, sub, layout, access, false, 0x7)
}

/// As [`around`], using sync stages valid for `list`'s command list type
/// (`DIRECT` or `COMPUTE`) and resource `flags`.
pub(crate) fn around_on(
    list: &HostList,
    texture: &ID3D12Resource,
    sub: [u32; 6],
    layout: u32,
    access: u32,
    is_depth: bool,
    flags: u32,
) -> [Texture; 2] {
    let direct = list.list_kind() == crate::allocators::DIRECT;
    around_for_flags(direct, texture, sub, layout, access, is_depth, flags)
}

/// Copy-queue-legal Enhanced Barrier pair bracketing a `LAYOUT_UNDEFINED`
/// subresource into `LAYOUT_COMMON` (`SYNC_COPY` / `ACCESS_COPY_DEST`) and back
/// to `LAYOUT_UNDEFINED` so `object_send` can upload on `copy_queue` without
/// mutating the title's tracked subresource layout.
pub(crate) fn copy_queue_undefined_bracket(texture: &ID3D12Resource, subresource: u32) -> [Texture; 2] {
    use windows::core::Interface;
    let resource = texture.as_raw();
    let sub = [subresource, 0, 0, 0, 0, 0];
    [
        Texture {
            sync: [SYNC_NONE, SYNC_COPY],
            access: [ACCESS_NO_ACCESS, ACCESS_COPY_DEST],
            layout: [LAYOUT_UNDEFINED, LAYOUT_COMMON],
            resource,
            sub,
            flags: 0,
        },
        Texture {
            sync: [SYNC_COPY, SYNC_NONE],
            access: [ACCESS_COPY_DEST, ACCESS_NO_ACCESS],
            layout: [LAYOUT_COMMON, LAYOUT_UNDEFINED],
            resource,
            sub,
            flags: 0,
        },
    ]
}

fn around_for_flags(
    direct: bool,
    texture: &ID3D12Resource,
    sub: [u32; 6],
    layout: u32,
    access: u32,
    is_depth: bool,
    flags: u32,
) -> [Texture; 2] {
    use windows::core::Interface;
    let layout = if !direct || crate::queues::async_compute_enabled() {
        remap_direct_layout_for(direct, is_depth, layout)
    } else {
        layout
    };
    let (to, used) = match access {
        ACCESS_COPY_DEST => (LAYOUT_COPY_DEST, SYNC_COPY),
        ACCESS_SHADER_RESOURCE => (
            LAYOUT_SHADER_RESOURCE,
            if direct { SYNC_ALL_SHADING } else { SYNC_COMPUTE_SHADING | SYNC_RAYTRACING },
        ),
        _ => (LAYOUT_COPY_SOURCE, SYNC_COPY),
    };
    let resource = texture.as_raw();
    // (UNDEFINED holds no access and is left and entered with no sync;
    // known layouts and read-only COMMON use exact (sync, access) instead of SYNC_ALL.)
    let (sync, held) = layout_sync_access_for_flags(direct, layout, flags);
    [
        Texture { sync: [sync, used], access: [held, access], layout: [layout, to], resource, sub, flags: 0 },
        Texture { sync: [used, sync], access: [access, held], layout: [to, layout], resource, sub, flags: 0 },
    ]
}

/// Diagnostics (the pass recorder's and the capture's copies inside a
/// title list): the two barriers around a copy out of the first
/// subresource of title texture `texture` where a command of the title's
/// in the list just used it with legacy state `last`
/// (`crate::host::HostList::last_use`), by the layout that use needs: a
/// target's, an unordered access view's, a written depth plane's. None
/// where the layout holds the copy's read: any use that reads the texture
/// through a shader's view ([`side`]), and unordered access to a depth
/// texture, which is its twin's. (Not told apart: a depth view that
/// writes the stencil plane alone, which has the depth plane in a read
/// layout; a depth view that writes no plane and is not sampled, whose
/// layout, DEPTH_STENCIL_READ, does not hold the copy's read.)
#[cfg(feature = "diagnostics")]
pub(crate) fn read_first(texture: &ID3D12Resource, last: u32, depth: bool) -> Option<[Texture; 2]> {
    let layout = match last {
        0x4 => LAYOUT_RENDER_TARGET,
        0x8 if !depth => LAYOUT_UNORDERED_ACCESS,
        0x10 => LAYOUT_DEPTH_STENCIL_WRITE,
        _ => return None,
    };
    Some(around(texture, [0, 0, 0, 0, 0, 0], layout, ACCESS_COPY_SOURCE))
}

/// One `Barrier` call of the texture barriers `barriers` into `list`, a
/// list of the layer's own (nothing for none).
pub(crate) fn record_textures(list: &ID3D12GraphicsCommandList, barriers: &[Texture]) {
    if barriers.is_empty() {
        return;
    }
    match list.cast::<ID3D12GraphicsCommandList7>() {
        Ok(list7) => record(&list7, &[], barriers),
        Err(e) => crate::host::fail(format_args!("a host list is no ID3D12GraphicsCommandList7 ({e})")),
    }
}

/// The barriers that take the whole of a depth texture from the common
/// layout to DEPTH_STENCIL_WRITE and back: around the pass that draws a
/// depth plane's twin into the plane (`crate::host::HostList::twin_out`),
/// where an entry takes the whole texture out of UNORDERED_ACCESS.
pub(crate) fn depth_written(texture: &crate::resource::HostTexture) -> [Texture; 2] {
    use windows::core::Interface;
    // A depth texture in `LAYOUT_COMMON` can only be touched by shading, depth,
    // copy, or resolve stages (never RTAS builds, indirect args, or render targets).
    const DEPTH_COMMON_SYNC: u32 = SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_COPY | SYNC_RESOLVE;
    let resource = texture.texture.as_raw();
    let (common, write) = (LAYOUT_COMMON, LAYOUT_DEPTH_STENCIL_WRITE);
    [
        Texture {
            sync: [DEPTH_COMMON_SYNC, SYNC_DEPTH_STENCIL],
            access: [ACCESS_COMMON, ACCESS_DEPTH_STENCIL_WRITE],
            layout: [common, write],
            resource,
            sub: WHOLE,
            flags: 0,
        },
        Texture {
            sync: [SYNC_DEPTH_STENCIL, DEPTH_COMMON_SYNC],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
            layout: [write, common],
            resource,
            sub: WHOLE,
            flags: 0,
        },
    ]
}

/// A global barrier: sync before and after, access before and after
/// (`D3D12_GLOBAL_BARRIER`'s layout).
#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Global {
    pub(crate) sync: [u32; 2],
    pub(crate) access: [u32; 2],
}

/// What a group of an unknown type or an entry with a value outside the
/// title's mappings becomes: everything before, everything after.
pub(crate) const FULL: Global = Global { sync: [SYNC_ALL, SYNC_ALL], access: [ACCESS_COMMON, ACCESS_COMMON] };

/// Normalizes a D3D12 enhanced-barrier sync mask: `SYNC_ALL` must stand alone
/// per the Enhanced Barriers specification.
#[inline]
fn normalize_sync(sync: u32) -> u32 {
    if sync & SYNC_ALL != 0 { SYNC_ALL } else { sync }
}

/// Expands composite `D3D12_BARRIER_SYNC` scopes (`SYNC_ALL_SHADING`,
/// `SYNC_NON_PIXEL_SHADING`, `SYNC_DRAW`) into their constituent stage bits
/// per DirectX-Specs `D3D12EnhancedBarriers.md` for subsumption checks.
#[inline]
fn expand_sync(mut sync: u32) -> u32 {
    if sync & SYNC_ALL_SHADING != 0 {
        sync |= SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_COMPUTE_SHADING
            | SYNC_RAYTRACING
            | SYNC_NON_PIXEL_SHADING;
    }
    if sync & SYNC_NON_PIXEL_SHADING != 0 {
        sync |= SYNC_VERTEX_SHADING | SYNC_COMPUTE_SHADING | SYNC_RAYTRACING;
    }
    if sync & SYNC_DRAW != 0 {
        sync |= SYNC_INDEX_INPUT
            | SYNC_VERTEX_SHADING
            | SYNC_PIXEL_SHADING
            | SYNC_DEPTH_STENCIL
            | SYNC_RENDER_TARGET;
    }
    sync
}

/// Whether sync mask `a` covers every GPU stage covered by sync mask `b`.
#[inline]
fn sync_covers(a: u32, b: u32) -> bool {
    if a & SYNC_ALL != 0 {
        return true;
    }
    if b & SYNC_ALL != 0 {
        return false;
    }
    (expand_sync(b) & !expand_sync(a)) == 0
}

#[inline]
fn sync_equiv(a: u32, b: u32) -> bool {
    sync_covers(a, b) && sync_covers(b, a)
}

#[inline]
fn pick_simpler_sync(a: u32, b: u32) -> u32 {
    let a = normalize_sync(a);
    let b = normalize_sync(b);
    if a.count_ones() <= b.count_ones() { a } else { b }
}

#[inline]
fn union_sync(a: u32, b: u32) -> u32 {
    let a = normalize_sync(a);
    let b = normalize_sync(b);
    if (a | b) & SYNC_ALL != 0 {
        SYNC_ALL
    } else if sync_equiv(a, b) {
        pick_simpler_sync(a, b)
    } else if sync_covers(a, b) {
        a
    } else if sync_covers(b, a) {
        b
    } else {
        a | b
    }
}

/// Whether access mask `a` covers every cache/access bit covered by `b`
/// (`ACCESS_COMMON` covers all accesses; `ACCESS_NO_ACCESS` covers only itself).
#[inline]
fn access_covers(a: u32, b: u32) -> bool {
    if b == ACCESS_NO_ACCESS {
        return true;
    }
    if a == ACCESS_NO_ACCESS {
        return false;
    }
    a == ACCESS_COMMON || (b != ACCESS_COMMON && (b & !a) == 0)
}

#[inline]
fn union_access(a: u32, b: u32) -> u32 {
    if a == ACCESS_NO_ACCESS {
        b
    } else if b == ACCESS_NO_ACCESS {
        a
    } else if a == ACCESS_COMMON || b == ACCESS_COMMON {
        ACCESS_COMMON
    } else {
        a | b
    }
}

/// Whether `access` contains only strictly read-only bits (zero write bits,
/// neither `ACCESS_COMMON` nor `ACCESS_NO_ACCESS`).
#[inline]
fn is_pure_read_access(access: u32) -> bool {
    access != ACCESS_COMMON && access != ACCESS_NO_ACCESS && (access & !ACCESS_READ_ONLY) == 0
}

/// Whether `sync` is a single non-composite read-only texture stage.
#[inline]
fn is_single_read_sync(sync: u32) -> bool {
    sync != SYNC_NONE && sync.is_power_of_two() && (sync & !SYNC_SINGLE_READ_STAGES) == 0
}

/// Merges two normalized global barriers in the same `Barrier` call when the
/// merged barrier enforces the exact same synchronization/visibility edges (or
/// strict subsumption) and remains valid under [`Global::global_takes`].
fn merge_global(a: Global, b: Global) -> Option<Global> {
    if a.subsumes(b) {
        if b.subsumes(a)
            && (b.sync[0].count_ones() + b.sync[1].count_ones()
                < a.sync[0].count_ones() + a.sync[1].count_ones())
        {
            return Some(b);
        }
        return Some(a);
    }
    if b.subsumes(a) {
        return Some(b);
    }
    // Equivalent sync scopes on both sides: union access masks only when D3D12
    // accepts the combined access pair in one global barrier (zero extra stall).
    if sync_equiv(a.sync[0], b.sync[0]) && sync_equiv(a.sync[1], b.sync[1]) {
        let merged = Global {
            sync: [pick_simpler_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
            access: [union_access(a.access[0], b.access[0]), union_access(a.access[1], b.access[1])],
        };
        if merged.global_takes() {
            return Some(merged);
        }
    }
    // Identical access pair + matching sync on one side: exact bipartite
    // factoring `(s0:a0 -> s1a:a1) U (s0:a0 -> s1b:a1) == (s0:a0 -> (s1a|s1b):a1)`
    // and its dual. Adds zero false cross-stage edges.
    if a.access == b.access {
        if sync_equiv(a.sync[0], b.sync[0]) {
            return Some(Global {
                sync: [pick_simpler_sync(a.sync[0], b.sync[0]), union_sync(a.sync[1], b.sync[1])],
                access: a.access,
            });
        }
        if sync_equiv(a.sync[1], b.sync[1]) {
            return Some(Global {
                sync: [union_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
                access: a.access,
            });
        }
    }
    None
}

/// Per-entry metadata recorded alongside [`Read::textures`] for
/// [`Read::coalesce_textures`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct TextureMeta {
    /// Original title `SyncBefore`/`SyncAfter` before [`side`] adds `SYNC_COPY`.
    raw_sync: [u32; 2],
    /// Whether this entry belongs to a depth texture with a colour twin.
    has_twin: bool,
}

/// Merges two adjacent texture barriers on the same `(resource, sub)` inside a
/// single `Barrier` call when both have identical non-`UNDEFINED` in-place
/// layouts (`LayoutBefore == LayoutAfter`), zero discard flags, and neither
/// side uses `SYNC_NONE` / `ACCESS_NO_ACCESS`.
fn merge_same_layout_texture(a: Texture, b: Texture) -> Option<Texture> {
    if a.resource != b.resource
        || a.sub != b.sub
        || a.flags != 0
        || b.flags != 0
        || a.layout[0] != a.layout[1]
        || b.layout[0] != b.layout[1]
        || a.layout[0] != b.layout[0]
        || a.layout[0] == LAYOUT_UNDEFINED
        || a.sync[0] == SYNC_NONE
        || a.sync[1] == SYNC_NONE
        || b.sync[0] == SYNC_NONE
        || b.sync[1] == SYNC_NONE
        || a.access[0] == ACCESS_NO_ACCESS
        || a.access[1] == ACCESS_NO_ACCESS
        || b.access[0] == ACCESS_NO_ACCESS
        || b.access[1] == ACCESS_NO_ACCESS
    {
        return None;
    }

    let a_subsumes_b = sync_covers(a.sync[0], b.sync[0])
        && sync_covers(a.sync[1], b.sync[1])
        && access_covers(a.access[0], b.access[0])
        && access_covers(a.access[1], b.access[1]);
    let b_subsumes_a = sync_covers(b.sync[0], a.sync[0])
        && sync_covers(b.sync[1], a.sync[1])
        && access_covers(b.access[0], a.access[0])
        && access_covers(b.access[1], a.access[1]);
    if a_subsumes_b {
        if b_subsumes_a
            && (b.sync[0].count_ones() + b.sync[1].count_ones()
                < a.sync[0].count_ones() + a.sync[1].count_ones())
        {
            return Some(b);
        }
        return Some(a);
    }
    if b_subsumes_a {
        return Some(b);
    }

    // Equivalent sync scopes on both sides: union accesses (both access masks
    // are already compatible with the same layout and the same sync scopes).
    if sync_equiv(a.sync[0], b.sync[0]) && sync_equiv(a.sync[1], b.sync[1]) {
        return Some(Texture {
            sync: [pick_simpler_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
            access: [union_access(a.access[0], b.access[0]), union_access(a.access[1], b.access[1])],
            ..a
        });
    }

    // Identical accesses + matching sync on one side: exact bipartite factoring.
    if a.access == b.access {
        if sync_equiv(a.sync[0], b.sync[0]) {
            return Some(Texture {
                sync: [pick_simpler_sync(a.sync[0], b.sync[0]), union_sync(a.sync[1], b.sync[1])],
                ..a
            });
        }
        if sync_equiv(a.sync[1], b.sync[1]) {
            return Some(Texture {
                sync: [union_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
                ..a
            });
        }
    }

    None
}

/// Whether `t` (with pre-[`side`] sync and twin metadata `meta`) is a provably
/// redundant read-to-read no-op texture barrier:
/// - `flags == 0` (no discard),
/// - `!meta.has_twin` (no depth-twin copy ordering around this barrier),
/// - `layout[0] == layout[1] && layout[0] != LAYOUT_UNDEFINED` (no layout transition),
/// - `access[0]` and `access[1]` are strictly read-only (`ACCESS_READ_ONLY` only,
///   neither `ACCESS_COMMON` nor `ACCESS_NO_ACCESS`) and `(access[1] & !access[0]) == 0`
///   (no new read cache requires invalidation),
/// - neither host sync side is `SYNC_NONE` or `SYNC_ALL`, and the title's
///   pre-[`side`] sync on both sides is the exact same single non-composite
///   read stage (`SYNC_SINGLE_READ_STAGES`), so no cross-stage transitive
///   execution dependency can exist.
fn is_pure_read_noop_texture(t: &Texture, meta: &TextureMeta) -> bool {
    t.flags == 0
        && !meta.has_twin
        && t.layout[0] == t.layout[1]
        && t.layout[0] != LAYOUT_UNDEFINED
        && is_pure_read_access(t.access[0])
        && is_pure_read_access(t.access[1])
        && (t.access[1] & !t.access[0]) == 0
        && t.sync[0] != SYNC_NONE
        && t.sync[1] != SYNC_NONE
        && (t.sync[0] & SYNC_ALL) == 0
        && (t.sync[1] & SYNC_ALL) == 0
        && meta.raw_sync[0] == meta.raw_sync[1]
        && is_single_read_sync(meta.raw_sync[0])
}

#[inline]
fn merge_raw_sync(a: u32, b: u32) -> u32 {
    if a == b {
        a
    } else if a == SYNC_NONE || b == SYNC_NONE {
        SYNC_NONE
    } else {
        union_sync(a, b)
    }
}

/// Coalesces a single `Barrier` call's texture barriers in place (when no
/// alias-pool discard-zeroing entries reference indices into `textures`):
/// 1. Deduplicates/merges adjacent same-`(resource, sub)`, same-layout
///    (`LayoutBefore == LayoutAfter != UNDEFINED`, `flags == 0`) barriers when
///    no intervening overlapping barrier on that resource separates them.
/// 2. Elides standalone pure read-to-read no-op barriers when no other barrier
///    in the batch touches an overlapping subresource of the same resource.
#[cfg(test)]
fn coalesce_texture_batch(textures: &mut Vec<Texture>, meta: &mut Vec<TextureMeta>) {
    coalesce_texture_batch_with_says(textures, meta, None);
}

fn coalesce_texture_batch_with_says(
    textures: &mut Vec<Texture>,
    meta: &mut Vec<TextureMeta>,
    mut says: Option<&mut Vec<(usize, bool, bool)>>,
) {
    if textures.is_empty() || textures.len() != meta.len() {
        return;
    }

    // Pass 1: deduplicate/merge adjacent same-(resource, sub) same-layout barriers.
    let mut changed = true;
    while changed && textures.len() > 1 {
        changed = false;
        let mut i = 0;
        while i < textures.len() {
            if textures[i].flags == 0
                && textures[i].layout[0] == textures[i].layout[1]
                && textures[i].layout[0] != LAYOUT_UNDEFINED
            {
                let mut j = i + 1;
                while j < textures.len() {
                    if textures[j].resource != textures[i].resource {
                        j += 1;
                        continue;
                    }
                    if !ranges_overlap(textures[i].sub, textures[j].sub) {
                        j += 1;
                        continue;
                    }
                    if let Some(merged) = merge_same_layout_texture(textures[i], textures[j]) {
                        textures[i] = merged;
                        meta[i] = TextureMeta {
                            raw_sync: [
                                merge_raw_sync(meta[i].raw_sync[0], meta[j].raw_sync[0]),
                                merge_raw_sync(meta[i].raw_sync[1], meta[j].raw_sync[1]),
                            ],
                            has_twin: meta[i].has_twin || meta[j].has_twin,
                        };
                        textures.remove(j);
                        meta.remove(j);
                        if let Some(says) = says.as_deref_mut() {
                            says[i].1 |= says[j].1;
                            says[i].2 |= says[j].2;
                            says.remove(j);
                        }
                        changed = true;
                    } else {
                        // Never merge across an intervening overlapping barrier on this resource.
                        break;
                    }
                }
            }
            i += 1;
        }
    }

    // Pass 2: elide standalone pure read-to-read no-op texture barriers.
    let mut i = 0;
    while i < textures.len() {
        if is_pure_read_noop_texture(&textures[i], &meta[i]) {
            let res = textures[i].resource;
            let sub = textures[i].sub;
            let has_other_overlap = textures
                .iter()
                .enumerate()
                .any(|(j, other)| j != i && other.resource == res && ranges_overlap(sub, other.sub));
            if !has_other_overlap {
                textures.remove(i);
                meta.remove(i);
                if let Some(says) = says.as_deref_mut() {
                    says.remove(i);
                }
                continue;
            }
        }
        i += 1;
    }
}

impl Global {
    /// Whether what follows it reads indirect arguments behind it: SyncAfter
    /// covers execute-indirect and AccessAfter names indirect arguments or
    /// any access (the test vkd3d-proton makes,
    /// `d3d12_barrier_invalidates_indirect_arguments`).
    pub(crate) fn orders_indirect(&self) -> bool {
        self.sync[1] & (SYNC_ALL | SYNC_EXECUTE_INDIRECT) != 0
            && (self.access[1] == ACCESS_COMMON || self.access[1] & ACCESS_INDIRECT_ARGUMENT != 0)
    }

    /// Whether D3D12 takes its access pair in a global barrier. A global
    /// barrier changes no texture's layout, so it "may not be used in
    /// transitions that otherwise would require a layout change"
    /// (Microsoft's D3D12EnhancedBarriers.md, "Global Barriers"; the debug
    /// layer's id 1331, and the list does not close): the accesses a
    /// texture can be given, before and after together, must be ones a
    /// single layout allows ([`LAYOUTS`]; that this is the runtime's test
    /// is read from its two refusals, DEPTH_STENCIL_WRITE to
    /// SHADER_RESOURCE and the rule for COMMON, not from the
    /// specification). Any access before (COMMON) goes with any after
    /// alone, and NO_ACCESS is no global barrier's.
    fn global_takes(&self) -> bool {
        let [before, after] = self.access;
        if before == ACCESS_NO_ACCESS || after == ACCESS_NO_ACCESS {
            return false;
        }
        if before == ACCESS_COMMON {
            return after == ACCESS_COMMON;
        }
        let all_textures = LAYOUTS.iter().fold(0, |all, l| all | l);
        if after == ACCESS_COMMON {
            return (before & all_textures) & !LAYOUTS[0] == 0;
        }
        let textures = (before | after) & all_textures;
        LAYOUTS.iter().any(|layout| textures & !layout == 0)
    }

    /// Whether its values are in the image of the title's mappings.
    fn known(&self) -> bool {
        let access = |a: u32| a == ACCESS_NO_ACCESS || a & !ACCESS_IMAGE == 0;
        self.sync.iter().all(|&s| s & !SYNC_IMAGE == 0) && self.access.iter().all(|&a| access(a))
    }

    /// Whether `self` enforces every synchronization and cache-visibility edge
    /// that `other` enforces when both appear in the same `Barrier` call (after
    /// [`Read::host_access`] has normalized access pairs). Expands composite
    /// sync scopes (`SYNC_ALL_SHADING`, `SYNC_NON_PIXEL_SHADING`, `SYNC_DRAW`).
    fn subsumes(self, other: Global) -> bool {
        sync_covers(self.sync[0], other.sync[0])
            && sync_covers(self.sync[1], other.sync[1])
            && access_covers(self.access[0], other.access[0])
            && access_covers(self.access[1], other.access[1])
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn text(&self) -> String {
        format!(
            "sync {}>{} access {}>{}",
            sync_name(self.sync[0]),
            sync_name(self.sync[1]),
            access_name(self.access[0]),
            access_name(self.access[1])
        )
    }
}

#[cfg(feature = "diagnostics")]
const SYNC_NAMES: [(u32, &str); 19] = [
    (0x1, "ALL"),
    (0x2, "DRAW"),
    (0x4, "INDEX_INPUT"),
    (0x8, "VERTEX_SHADING"),
    (0x10, "PIXEL_SHADING"),
    (0x20, "DEPTH_STENCIL"),
    (0x40, "RENDER_TARGET"),
    (0x80, "COMPUTE_SHADING"),
    (0x100, "RAYTRACING"),
    (0x200, "COPY"),
    (0x400, "RESOLVE"),
    (0x800, "EXECUTE_INDIRECT"),
    (0x1000, "ALL_SHADING"),
    (0x2000, "NON_PIXEL_SHADING"),
    (0x4000, "EMIT_RTAS_POSTBUILD_INFO"),
    (0x8000, "CLEAR_UAV"),
    (0x80_0000, "BUILD_RTAS"),
    (0x100_0000, "COPY_RTAS"),
    (0x8000_0000, "SPLIT"),
];

#[cfg(feature = "diagnostics")]
const ACCESS_NAMES: [(u32, &str); 18] = [
    (0x1, "VERTEX_BUFFER"),
    (0x2, "CONSTANT_BUFFER"),
    (0x4, "INDEX_BUFFER"),
    (0x8, "RENDER_TARGET"),
    (0x10, "UNORDERED_ACCESS"),
    (0x20, "DEPTH_STENCIL_WRITE"),
    (0x40, "DEPTH_STENCIL_READ"),
    (0x80, "SHADER_RESOURCE"),
    (0x100, "STREAM_OUTPUT"),
    (0x200, "INDIRECT_ARGUMENT"),
    (0x400, "COPY_DEST"),
    (0x800, "COPY_SOURCE"),
    (0x1000, "RESOLVE_DEST"),
    (0x2000, "RESOLVE_SOURCE"),
    (0x4000, "RTAS_READ"),
    (0x8000, "RTAS_WRITE"),
    (0x1_0000, "SHADING_RATE_SOURCE"),
    (0x8000_0000, "NO_ACCESS"),
];

/// The names of the bits of `value`, joined by `|`; bits without a name in
/// hex; `zero` for none.
#[cfg(feature = "diagnostics")]
fn bit_names(value: u32, names: &[(u32, &str)], zero: &str) -> String {
    if value == 0 {
        return zero.to_owned();
    }
    let mut text = String::new();
    let mut left = value;
    for &(bit, name) in names {
        if value & bit != 0 {
            if !text.is_empty() {
                text.push('|');
            }
            text.push_str(name);
            left &= !bit;
        }
    }
    if left != 0 {
        if !text.is_empty() {
            text.push('|');
        }
        text.push_str(&format!("{left:#x}"));
    }
    text
}

#[cfg(feature = "diagnostics")]
fn sync_name(sync: u32) -> String {
    bit_names(sync, &SYNC_NAMES, "NONE")
}

#[cfg(feature = "diagnostics")]
fn access_name(access: u32) -> String {
    bit_names(access, &ACCESS_NAMES, "COMMON")
}

#[cfg(feature = "diagnostics")]
fn layout_name(layout: u32) -> String {
    if layout == u32::MAX { "UNDEFINED".to_owned() } else { layout.to_string() }
}

/// What a title call states, read.
pub(crate) struct Read {
    /// Entries kept, as global barriers, in the title's order.
    pub(crate) kept: Vec<Global>,
    /// Uniquely resolved `GROUP_BUFFER` entries kept as targeted
    /// `D3D12_BUFFER_BARRIER`s (`Offset = 0, Size = u64::MAX`), bypassing
    /// `global_takes()` and avoiding texture/RTV/DSV cache flushes.
    buffers: Vec<Buffer>,
    /// Live host `ID3D12Resource`s backing `buffers`, cleared at the end of
    /// [`title_groups`] after retaining them on the command list via `HostList::keep`.
    buffer_res: Vec<ID3D12Resource>,
    /// Entries dropped: SyncBefore NONE; SyncAfter NONE (SyncBefore not).
    pub(crate) dropped: [u32; 2],
    /// Whether a kept entry orders execute-indirect after it
    /// ([`Global::orders_indirect`]).
    pub(crate) orders_indirect: bool,
    /// Kept entries given the clamp's read ([`Read::widen`]).
    widened: u32,
    /// Kept entries given any access ([`Read::host_access`]).
    any_access: u32,
    /// The call's texture entries as barriers on the host textures, in the
    /// title's order ([`Read::texture`]), and the host textures they
    /// borrow.
    textures: Vec<Texture>,
    /// Pre-[`side`] sync and twin metadata in lockstep with `textures`, for
    /// [`Read::coalesce_textures`].
    texture_meta: Vec<TextureMeta>,
    copies: Vec<std::sync::Arc<crate::resource::HostTexture>>,
    /// Per texture barrier: its copy, whether the title may write it in
    /// the new layout (or the layer gives it zeros there), and whether a
    /// later list must start a new scope before naming it again
    /// ([`crate::host::HostList::stated`]).
    says: Vec<(usize, bool, bool)>,
    /// The entries that take a depth texture with a colour twin into
    /// UNORDERED_ACCESS (true) or out of it: the texture's place in
    /// `copies`, its twin and the entry's subresource range. The twin is
    /// given what the depth texture holds behind the first kind, the depth
    /// texture what the twin holds ahead of the second (not where the
    /// other layout is UNDEFINED: nothing is held).
    twins: Vec<(bool, usize, std::sync::Arc<crate::resource::Twin>, [u32; 6])>,
    /// Depth-texture colour twins that need a targeted legacy UAV barrier
    /// (never a global `[ACCESS_COMMON, ACCESS_COMMON]` barrier) to order
    /// UAV accesses (`(twin, include_colour)` — `false` barriers `twin.plane`
    /// alone when `twin_in` already transitions `twin.colour`).
    twin_uavs: Vec<(std::sync::Arc<crate::resource::Twin>, bool)>,
    /// Depth twins entering `UNORDERED_ACCESS` from a defined layout in this
    /// barrier call (`(twin_uid, sub)`), recorded onto the `HostList` AFTER
    /// `twin_out_batch` so same-list idle-UAV `twin_out` elision stays exact.
    twin_enters: Vec<(u64, [u32; 6])>,
    /// Texture entries whose texture has no host texture (the host refused
    /// it): not passed.
    refused: u32,
    /// The places in `textures` of the entries whose texture is
    /// [`Taken::Cleared`]: each is recorded first as a barrier to
    /// RENDER_TARGET, its subresources cleared to zero, then taken on to the
    /// layout the title named ([`title_groups`]).
    zeroed: Vec<usize>,
    /// As `zeroed`, of those that are [`Taken::Copied`]: recorded as the
    /// title states them, the zeros copied in behind ([`copied_batch`]).
    copied: Vec<usize>,
    /// The call is on a direct list, the only kind a target can be cleared
    /// on.
    direct: bool,
    /// Diagnostics: what the call's texture entries that name a whole
    /// texture state of its layout, one entry a texture in the title's
    /// order: the resource and the layout its last entry goes to; and the
    /// textures of the entries that name a range ([`stated`]).
    #[cfg(feature = "diagnostics")]
    told: Vec<(usize, u32)>,
    #[cfg(feature = "diagnostics")]
    ranged_named: Vec<usize>,
}

impl Default for Read {
    fn default() -> Self {
        Self {
            kept: Vec::new(),
            buffers: Vec::new(),
            buffer_res: Vec::new(),
            dropped: [0; 2],
            orders_indirect: false,
            widened: 0,
            any_access: 0,
            textures: Vec::new(),
            texture_meta: Vec::new(),
            copies: Vec::new(),
            says: Vec::new(),
            twins: Vec::new(),
            twin_uavs: Vec::new(),
            twin_enters: Vec::new(),
            refused: 0,
            zeroed: Vec::new(),
            copied: Vec::new(),
            direct: true,
            #[cfg(feature = "diagnostics")]
            told: Vec::new(),
            #[cfg(feature = "diagnostics")]
            ranged_named: Vec::new(),
        }
    }
}

/// The groups of a title call `(count, groups)`, read into `read` (emptied
/// first). A group of an unknown type or with a record count outside
/// 1..=1024, a call of more than 256 groups, and an entry with a value
/// outside the title's mappings, become [`FULL`] (counted).
pub(crate) fn read(count: u32, groups: *const u8, read: &mut Read) {
    read.kept.clear();
    read.buffers.clear();
    read.buffer_res.clear();
    read.dropped = [0; 2];
    read.orders_indirect = false;
    read.widened = 0;
    read.any_access = 0;
    read.textures.clear();
    read.texture_meta.clear();
    read.copies.clear();
    read.says.clear();
    read.twins.clear();
    read.twin_uavs.clear();
    read.twin_enters.clear();
    read.refused = 0;
    read.zeroed.clear();
    read.copied.clear();
    #[cfg(feature = "diagnostics")]
    {
        read.told.clear();
        read.ranged_named.clear();
    }
    if groups.is_null() || count > MOST_GROUPS {
        #[cfg(feature = "diagnostics")]
        stats::add(stats::UNKNOWN_GROUPS, 1);
        read.keep(FULL);
    } else {
        // SAFETY: the title passes `count` groups.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        #[cfg(feature = "diagnostics")]
        let mut pairs = stats::PAIRS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let pairs = pairs.get_or_insert_with(Default::default);
        #[cfg(feature = "diagnostics")]
        let mut objects = stats::OBJECTS.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let objects = objects.get_or_insert_with(Default::default);
        for group in groups {
            if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS {
                #[cfg(feature = "diagnostics")]
                stats::add(stats::UNKNOWN_GROUPS, 1);
                read.keep(FULL);
                continue;
            }
            match group.kind {
                GROUP_BUFFER => {
                    // SAFETY: the group holds `count` buffer barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::BUFFER_ENTRIES, u64::from(group.count));
                    let targeted = targeted_buffer_barriers_enabled();
                    for r in records {
                        let g = Global { sync: r.sync, access: r.access };
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(g).or_insert(0) += 1;
                            *objects.entry(r.resource).or_insert(0) += 1;
                        }
                        read.take_buffer(r.resource, g, targeted);
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: the group holds `count` texture barriers.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::TEXTURE_ENTRIES, u64::from(group.count));
                    for r in records {
                        #[cfg(feature = "diagnostics")]
                        {
                            *pairs.entry(Global { sync: r.sync, access: r.access }).or_insert(0) += 1;
                            if r.sub[1] != 0 || r.sub[0] != ALL_SUBRESOURCES {
                                read.ranged_named.push(r.resource);
                            } else if let Some(t) = read.told.iter_mut().find(|t| t.0 == r.resource) {
                                t.1 = r.layout[1];
                            } else {
                                read.told.push((r.resource, r.layout[1]));
                            }
                        }
                        read.texture(r);
                    }
                }
                _ => {
                    #[cfg(feature = "diagnostics")]
                    stats::add(stats::UNKNOWN_GROUPS, 1);
                    read.keep(FULL);
                }
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    {
        stats::add(stats::PASSED, (read.kept.len() + read.buffers.len()) as u64);
        stats::add(stats::DROPPED_BEFORE, u64::from(read.dropped[0]));
        stats::add(stats::DROPPED_AFTER, u64::from(read.dropped[1]));
        stats::add(stats::CALLS, 1);
        stats::add(stats::TEXTURES_PASSED, read.textures.len() as u64);
        stats::add(stats::TEXTURES_REFUSED, u64::from(read.refused));
        if read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty() {
            stats::add(stats::EMPTY_CALLS, 1);
        }
        if read.orders_indirect {
            stats::add(stats::CALLS_ORDERING_INDIRECT, 1);
        }
    }
}

impl Read {
    /// The kept entries that order execute-indirect after them also order
    /// the clamp's read of the record, a compute shader's (`crate::indirect`)
    /// that stands between them and the fetch: SyncAfter EXECUTE_INDIRECT gets
    /// COMPUTE_SHADING, AccessAfter INDIRECT_ARGUMENT gets SHADER_RESOURCE.
    /// Also applies compute-queue sync/access sanitization when `!self.direct`.
    fn widen(&mut self) {
        let direct = self.direct;
        for g in &mut self.kept {
            g.sync[0] = normalize_sync(g.sync[0]);
            g.sync[1] = normalize_sync(g.sync[1]);
            let before = *g;
            if g.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                g.sync[1] = normalize_sync(g.sync[1] | SYNC_COMPUTE_SHADING);
            }
            if g.sync[1] & SYNC_BUILD_RTAS != 0 {
                g.sync[1] = normalize_sync(g.sync[1] | SYNC_COMPUTE_SHADING);
                if g.access[1] != ACCESS_COMMON && g.access[1] != ACCESS_NO_ACCESS {
                    g.access[1] |= ACCESS_SHADER_RESOURCE;
                }
            }
            if g.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                g.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            if !direct {
                let (s0, a0) = sanitize_compute_pair(g.sync[0], g.access[0]);
                let (s1, a1) = sanitize_compute_pair(g.sync[1], g.access[1]);
                g.sync = [s0, s1];
                g.access = [a0, a1];
            }
            self.widened += u32::from(*g != before);
        }
        let mut fallback = Vec::new();
        self.buffers.retain_mut(|b| {
            b.sync[0] = normalize_sync(b.sync[0]);
            b.sync[1] = normalize_sync(b.sync[1]);
            let before = (b.sync, b.access);
            if b.sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                b.sync[1] = normalize_sync(b.sync[1] | SYNC_COMPUTE_SHADING);
            }
            if b.sync[1] & SYNC_BUILD_RTAS != 0 {
                b.sync[1] = normalize_sync(b.sync[1] | SYNC_COMPUTE_SHADING);
                if b.access[1] != ACCESS_COMMON && b.access[1] != ACCESS_NO_ACCESS {
                    b.access[1] |= ACCESS_SHADER_RESOURCE;
                }
            }
            if b.access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                b.access[1] |= ACCESS_SHADER_RESOURCE;
            }
            if !direct {
                let (s0, a0) = sanitize_compute_pair(b.sync[0], b.access[0]);
                let (s1, a1) = sanitize_compute_pair(b.sync[1], b.access[1]);
                b.sync = [s0, s1];
                b.access = [a0, a1];
            }
            self.widened += u32::from((b.sync, b.access) != before);
            if buffer_side_valid(direct, b.sync[0], b.access[0]) && buffer_side_valid(direct, b.sync[1], b.access[1]) {
                true
            } else {
                fallback.push(Global { sync: b.sync, access: b.access });
                false
            }
        });
        for g in fallback {
            self.kept.push(g);
        }
    }

    /// The kept entries whose access pair D3D12 refuses in a global barrier
    /// ([`Global::global_takes`]: the title states them of one buffer)
    /// keep their syncs, which order, and name any access before and
    /// after.
    fn host_access(&mut self) {
        for g in &mut self.kept {
            if !g.global_takes() {
                g.access = [ACCESS_COMMON, ACCESS_COMMON];
                self.any_access += 1;
            }
        }
        #[cfg(feature = "diagnostics")]
        stats::add(stats::ANY_ACCESS, u64::from(self.any_access));
    }

    /// Removes no-op (`SYNC_NONE`), duplicate, subsumed, and exactly-mergeable
    /// global barriers within a single `Barrier` call in place.
    ///
    /// Title `GROUP_BUFFER` batches commonly carry many per-buffer barriers with
    /// identical, subsumed (including composite scopes like `SYNC_ALL_SHADING`),
    /// or factorable `(sync, access)` masks, all of which map to global barriers
    /// on the host. Coalescing them after [`Self::widen`] and [`Self::host_access`]
    /// sends only the minimal equivalent set to `ID3D12GraphicsCommandList7::Barrier`.
    fn coalesce_globals(&mut self) {
        // Normalize SYNC_ALL (must stand alone) and drop any pure no-op global
        // barrier with SYNC_NONE on either side.
        self.kept.retain_mut(|g| {
            g.sync[0] = normalize_sync(g.sync[0]);
            g.sync[1] = normalize_sync(g.sync[1]);
            g.sync[0] != SYNC_NONE && g.sync[1] != SYNC_NONE
        });
        if self.kept.len() <= 1 {
            return;
        }
        if self.kept.contains(&FULL) {
            self.kept.clear();
            self.kept.push(FULL);
            return;
        }
        let mut write = 0usize;
        for read in 0..self.kept.len() {
            let g = self.kept[read];
            if self.kept[..write].iter().any(|prev| prev.subsumes(g)) {
                continue;
            }
            let mut keep = 0usize;
            for i in 0..write {
                if !g.subsumes(self.kept[i]) {
                    self.kept[keep] = self.kept[i];
                    keep += 1;
                }
            }
            self.kept[keep] = g;
            write = keep + 1;
        }
        self.kept.truncate(write);

        // Pairwise exact merge (same-sync access union when `global_takes()`
        // holds, or identical-access bipartite sync factoring) to fixed point.
        if self.kept.len() >= 2 && self.kept.len() <= 64 {
            let mut changed = true;
            while changed && self.kept.len() > 1 {
                changed = false;
                let mut i = 0;
                while i < self.kept.len() {
                    let mut j = i + 1;
                    while j < self.kept.len() {
                        if let Some(merged) = merge_global(self.kept[i], self.kept[j]) {
                            self.kept[i] = merged;
                            self.kept.remove(j);
                            changed = true;
                        } else {
                            j += 1;
                        }
                    }
                    i += 1;
                }
            }
        }
    }

    /// Coalesces targeted `D3D12_BUFFER_BARRIER` entries: drops any entry already
    /// subsumed by a kept `D3D12_GLOBAL_BARRIER` in the same call, and
    /// deduplicates/merges entries targeting the same host `ID3D12Resource`.
    fn coalesce_buffers(&mut self) {
        let direct = self.direct;
        self.buffers.retain(|b| {
            let as_global = Global { sync: b.sync, access: b.access };
            b.sync[0] != SYNC_NONE
                && b.sync[1] != SYNC_NONE
                && !self.kept.iter().any(|g| g.subsumes(as_global))
        });
        if self.buffers.len() <= 1 {
            return;
        }
        let mut write = 0usize;
        for read_idx in 0..self.buffers.len() {
            let b = self.buffers[read_idx];
            let bg = Global { sync: b.sync, access: b.access };
            if self.buffers[..write]
                .iter()
                .any(|prev| prev.resource == b.resource && Global { sync: prev.sync, access: prev.access }.subsumes(bg))
            {
                continue;
            }
            let mut keep = 0usize;
            for i in 0..write {
                let prev = self.buffers[i];
                if !(prev.resource == b.resource && bg.subsumes(Global { sync: prev.sync, access: prev.access })) {
                    self.buffers[keep] = prev;
                    keep += 1;
                }
            }
            self.buffers[keep] = b;
            write = keep + 1;
        }
        self.buffers.truncate(write);

        if self.buffers.len() >= 2 && self.buffers.len() <= 64 {
            let mut changed = true;
            while changed && self.buffers.len() > 1 {
                changed = false;
                let mut i = 0;
                while i < self.buffers.len() {
                    let mut j = i + 1;
                    while j < self.buffers.len() {
                        if self.buffers[i].resource == self.buffers[j].resource
                            && let Some(merged) = merge_buffer(direct, self.buffers[i], self.buffers[j])
                        {
                            self.buffers[i] = merged;
                            self.buffers.remove(j);
                            changed = true;
                        } else {
                            j += 1;
                        }
                    }
                    i += 1;
                }
            }
        }
    }

    /// Coalesces same-layout duplicate/mergeable texture barriers and elides
    /// standalone pure read-to-read no-op texture barriers in this call.
    fn coalesce_textures(&mut self) {
        coalesce_texture_batch_with_says(&mut self.textures, &mut self.texture_meta, Some(&mut self.says));
    }

    /// One texture entry of a group, as a barrier on the texture's host
    /// texture (made now if it is not: the module's notes), with what it
    /// says to the list and to the texture's twin.
    fn texture(&mut self, r: &TextureRecord) {
        use windows::core::Interface;
        let resource = r.resource as crate::object::This;
        let Some((copy, twin)) = (!resource.is_null()).then(|| crate::resource::host_side(resource)).flatten() else {
            self.refused += 1;
            return;
        };
        // A texture of the layer's own (an object at a loaded handle,
        // `crate::resource::HostTexture::rest`): its uses move it.
        if copy.rest().is_some() {
            return;
        }
        let is_depth = copy.is_depth();
        let depth_unordered = crate::resource::depth_and_unordered(resource);
        let at = match self.copies.iter().position(|c| std::sync::Arc::ptr_eq(c, &copy)) {
            Some(at) => at,
            None => {
                self.copies.push(copy.clone());
                self.copies.len() - 1
            }
        };
        let is_uav = |l: u32| matches!(l, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS);
        let [from, to] = r.layout;
        let (from_uav, to_uav) = (is_uav(from), is_uav(to));
        let has_twin = twin.is_some();
        let mut twin_in = false;
        if let Some(twin) = twin {
            let colour_asked = twin.colour_asked();
            let plane_asked = twin.plane.is_some() && twin.plane_asked();
            // The twin rests in legacy `UNORDERED_ACCESS` and uses legacy
            // transitions around `twin_in`/`twin_out`. Never emit a global
            // barrier mixing `DEPTH_STENCIL_WRITE` + `UNORDERED_ACCESS` (which
            // fails `global_takes()` and widens to global `ACCESS_COMMON`).
            // Emit targeted legacy UAV barriers and twin copies only when a UAV
            // view was actually created for the colour or depth-plane twin.
            if to_uav && !from_uav && from != LAYOUT_UNDEFINED {
                if colour_asked || plane_asked {
                    self.twin_enters.push((twin.uid(), r.sub));
                }
                if colour_asked {
                    twin_in = true;
                    if plane_asked {
                        self.twin_uavs.push((twin.clone(), false));
                    }
                    self.twins.push((true, at, twin, r.sub));
                } else if plane_asked {
                    self.twin_uavs.push((twin, false));
                }
            } else if from_uav && !to_uav && to != LAYOUT_UNDEFINED {
                if colour_asked || plane_asked {
                    self.twins.push((false, at, twin, r.sub));
                }
            } else if (from_uav || to_uav) && r.sync[0] != SYNC_NONE && r.sync[1] != SYNC_NONE {
                if colour_asked || plane_asked {
                    self.twin_uavs.push((twin, colour_asked));
                }
            }
        }
        let mut zeros = false;
        let mut copied_zeros = false;
        // (Only an entry out of the undefined layout takes a texture into
        // use: the others cost no query of the resource.)
        if self.direct && r.layout[0] == LAYOUT_UNDEFINED && r.layout[1] != LAYOUT_UNDEFINED && copy.pooled() {
            // SAFETY: a plain query on a live resource.
            let desc = unsafe { copy.texture.GetDesc() };
            if let Some(taken) = taken(r.layout, r.flags, desc.Flags, desc.Format.0 as u32, desc.SampleDesc.Count) {
                note_taken(taken);
                let list = match taken {
                    Taken::Cleared => Some(&mut self.zeroed),
                    Taken::Copied => {
                        copied_zeros = true;
                        Some(&mut self.copied)
                    }
                    _ => None,
                };
                zeros = list.is_some();
                list.into_iter().for_each(|list| list.push(self.textures.len()));
            }
        }
        let in_list = if twin_in {
            AfterInList::TwinInCopy
        } else if copied_zeros {
            AfterInList::CopiedZeros
        } else {
            AfterInList::None
        };
        let before = side_for(self.direct, r.layout[0], r.access[0], r.sync[0], is_depth, depth_unordered);
        let (after, terminal) = after_side_for_flags(
            self.direct,
            r.layout[1],
            r.access[1],
            r.sync[1],
            is_depth,
            depth_unordered,
            copy.flags(),
            in_list,
        );
        const WRITE_ACCESSES: u32 = ACCESS_RENDER_TARGET
            | ACCESS_UNORDERED_ACCESS
            | ACCESS_DEPTH_STENCIL_WRITE
            | ACCESS_COPY_DEST
            | ACCESS_RESOLVE_DEST;
        if zeros
            || written_layout(r.layout[1])
            || (r.access[1] != ACCESS_NO_ACCESS && r.access[1] & WRITE_ACCESSES != 0)
        {
            copy.invalidate_fed_hash();
        }
        if !self.direct && (is_graphics_only_layout(before.0) || is_graphics_only_layout(after.0)) {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    before_layout = before.0,
                    after_layout = after.0,
                    "title barriers: graphics-only texture layout on a COMPUTE list downgraded to compute-legal global sync (said once)"
                );
            });
            if before.2 != SYNC_NONE && after.2 != SYNC_NONE {
                self.keep(Global { sync: [before.2, after.2], access: [ACCESS_COMMON, ACCESS_COMMON] });
            }
            return;
        }
        self.textures.push(Texture {
            sync: [before.2, after.2],
            access: [before.1, after.1],
            layout: [before.0, after.0],
            resource: copy.texture.as_raw(),
            sub: r.sub,
            flags: r.flags,
        });
        self.texture_meta.push(TextureMeta { raw_sync: r.sync, has_twin });
        self.says.push((at, zeros || written_layout(r.layout[1]), terminal));
    }

    fn keep(&mut self, g: Global) {
        self.orders_indirect |= g.orders_indirect();
        self.kept.push(g);
    }

    /// One `GROUP_BUFFER` entry: dropped if `SYNC_NONE`, promoted to `FULL` if
    /// unknown, targeted as a `D3D12_BUFFER_BARRIER` when `targeted` is true and
    /// the title resource uniquely resolves to one host `ID3D12Resource` with
    /// D3D12-legal buffer `(sync, access)`, else kept as a `D3D12_GLOBAL_BARRIER`.
    fn take_buffer(&mut self, resource: usize, g: Global, targeted: bool) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.orders_indirect |= g.orders_indirect();
            // Host acceleration structures live in `crate::rt` buffers rather than
            // `shadow.buffer` / `fed.buffer`; never mis-target RTAS barriers onto a
            // title buffer shadow.
            let touches_rtas = (g.access[0] | g.access[1]) & (ACCESS_RTAS_READ | ACCESS_RTAS_WRITE) != 0
                || (g.sync[0] | g.sync[1]) & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS) != 0;
            if targeted && !touches_rtas {
                let mut sync = [normalize_sync(g.sync[0]), normalize_sync(g.sync[1])];
                let mut access = g.access;
                if sync[1] & SYNC_EXECUTE_INDIRECT != 0 {
                    sync[1] = normalize_sync(sync[1] | SYNC_COMPUTE_SHADING);
                }
                if access[1] & ACCESS_INDIRECT_ARGUMENT != 0 {
                    access[1] |= ACCESS_SHADER_RESOURCE;
                }
                if !self.direct {
                    let (s0, a0) = sanitize_compute_pair(sync[0], access[0]);
                    let (s1, a1) = sanitize_compute_pair(sync[1], access[1]);
                    sync = [s0, s1];
                    access = [a0, a1];
                }
                if buffer_side_valid(self.direct, sync[0], access[0])
                    && buffer_side_valid(self.direct, sync[1], access[1])
                    && let Some(res) = resolve_unique_buffer(resource)
                {
                    let raw = res.as_raw();
                    if !self.buffer_res.iter().any(|held| held.as_raw() == raw) {
                        self.buffer_res.push(res);
                    }
                    self.buffers.push(Buffer {
                        sync: g.sync,
                        access: g.access,
                        resource: raw,
                        offset: 0,
                        size: u64::MAX,
                    });
                    return;
                }
            }
            self.kept.push(g);
        }
    }

    /// One entry of a group: kept, dropped, or made [`FULL`].
    #[cfg(test)]
    fn take(&mut self, g: Global) {
        if !g.known() {
            #[cfg(feature = "diagnostics")]
            stats::add(stats::UNKNOWN_VALUES, 1);
            self.keep(FULL);
        } else if g.sync[0] == SYNC_NONE {
            self.dropped[0] += 1;
        } else if g.sync[1] == SYNC_NONE {
            self.dropped[1] += 1;
        } else {
            self.keep(g);
        }
    }
}

/// The ops line of a title call `(count, groups)` that [`read`] read into
/// `read`: each entry in the title's order, then what was kept, and what the
/// host was given (`recorded`).
#[cfg(feature = "diagnostics")]
pub(crate) fn describe(count: u32, groups: *const u8, read: &Read, recorded: &str) -> String {
    let mut text = String::from("title barriers:");
    if groups.is_null() || count > MOST_GROUPS {
        text.push_str(&format!(" {count} groups at {groups:?}: not read"));
    } else {
        // SAFETY: as in `read`.
        let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
        let mut first = true;
        for group in groups {
            let mut entry = |s: String| {
                text.push_str(if first { " " } else { "; " });
                text.push_str(&s);
                first = false;
            };
            match group.kind {
                _ if group.records.is_null() || group.count == 0 || group.count > MOST_RECORDS => {
                    entry(format!("group of type {} with {} records: not read", group.kind, group.count))
                }
                GROUP_BUFFER => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<BufferRecord>(), group.count as usize)
                    };
                    for r in records {
                        let range = if (r.offset, r.size) == (0, u64::MAX) {
                            String::new()
                        } else {
                            format!(" range {:#x}+{:#x}", r.offset, r.size)
                        };
                        entry(format!(
                            "buffer {:#x}{range} {}",
                            r.resource,
                            Global { sync: r.sync, access: r.access }.text()
                        ));
                    }
                }
                GROUP_TEXTURE => {
                    // SAFETY: as in `read`.
                    let records = unsafe {
                        std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
                    };
                    for r in records {
                        let s = r.sub;
                        entry(format!(
                            "texture {:#x} sub {}+{} {}+{} plane {}+{} {} layout {}>{} flags {:#x}",
                            r.resource,
                            s[0],
                            s[1],
                            s[2],
                            s[3],
                            s[4],
                            s[5],
                            Global { sync: r.sync, access: r.access }.text(),
                            layout_name(r.layout[0]),
                            layout_name(r.layout[1]),
                            r.flags
                        ));
                    }
                }
                kind => entry(format!("group of unknown type {kind} with {} records", group.count)),
            }
        }
    }
    let widened = if read.widened > 0 {
        format!(" ({} given COMPUTE_SHADING / SHADER_RESOURCE for the clamp's read)", read.widened)
    } else {
        String::new()
    };
    let widened = if read.any_access > 0 {
        format!("{widened} ({} given any access: pairs no global barrier takes)", read.any_access)
    } else {
        widened
    };
    text.push_str(&format!(
        " -> {} global{widened}, {} dropped (SyncBefore NONE {}, SyncAfter NONE {}){}; {recorded}",
        read.kept.len(),
        read.dropped[0] + read.dropped[1],
        read.dropped[0],
        read.dropped[1],
        if read.orders_indirect { ", orders execute-indirect" } else { "" },
    ));
    text
}

/// A wait of the layer's own: what follows it, and why.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Wait {
    /// After the clamp's dispatch, before the executions read its scratch
    /// (`crate::indirect`).
    ClampAfter,
    /// Before a copy on the card (`crate::list` `copy_owned`, the texture
    /// and buffer copies of memory the GPU owns).
    #[cfg_attr(not(any(feature = "diagnostics", test)), allow(dead_code))]
    CopyBefore,
    /// Between the two copies through a list buffer of `copy_owned`.
    CopyBetween,
    /// After a copy on the card.
    #[cfg_attr(not(any(feature = "diagnostics", test)), allow(dead_code))]
    CopyAfter,
    /// Before a copy of a ray-tracing structure (`crate::rt` `copied`, a
    /// compaction or a clone).
    StructureCopyBefore,
    /// After a copy of a ray-tracing structure.
    StructureCopyAfter,
    /// Before the byte dump's copies (`CESIUM_DUMP_DRAW_BYTES`).
    #[cfg(feature = "diagnostics")]
    Dump,
}

impl Wait {
    /// The global barrier it is: from the accesses that may have written
    /// what follows reads, to the access that follows.
    /// - After the clamp: its compute writes before; the fetch after.
    /// - Before a copy: earlier accesses, including copies and uploads
    ///   recorded outside this helper; the copy after, named by its sync.
    /// - Between the two copies through a list buffer: the first copy's
    ///   read of a range the second writes.
    /// - After a copy: its reads and writes before; anything after.
    /// - Before a structure copy: the builds and copies of structures that
    ///   wrote its source before; the copy's read after.
    /// - After a structure copy: its write, and earlier builds, before;
    ///   subsequent shader/raytracing reads and RTAS builds/copies after.
    ///
    /// The two structure waits name the copy's own sync. vkd3d-proton turns
    /// that into Vulkan's acceleration-structure copy stage, which a UAV
    /// barrier on the structure does not reach (see `crate::rt` `copied`).
    /// - Before the dump's copies: anything before; the copies after.
    ///
    /// A global barrier whose access before is any (COMMON) has any after:
    /// D3D12 refuses another (the list does not close; vkd3d-proton takes
    /// it), so such a wait names what follows by its sync.
    #[cfg(test)]
    fn global(self) -> Global {
        self.global_for(true)
    }

    fn global_for(self, direct: bool) -> Global {
        let copy_before_sync = if direct {
            SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET | SYNC_RESOLVE | SYNC_CLEAR_UAV
        } else {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY | SYNC_CLEAR_UAV
        };
        let copy_after_sync = if direct {
            SYNC_ALL_SHADING
                | SYNC_COPY
                | SYNC_DEPTH_STENCIL
                | SYNC_RENDER_TARGET
                | SYNC_RESOLVE
                | SYNC_EXECUTE_INDIRECT
                | SYNC_INDEX_INPUT
                | SYNC_CLEAR_UAV
        } else {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY | SYNC_EXECUTE_INDIRECT | SYNC_CLEAR_UAV
        };
        let structure_after_sync = if direct {
            SYNC_ALL_SHADING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS
        } else {
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS
        };
        match self {
            Wait::ClampAfter => Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
            },
            Wait::CopyBefore => Global { sync: [copy_before_sync, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
            Wait::CopyBetween => Global { sync: [SYNC_COPY, SYNC_COPY], access: [ACCESS_COPY_SOURCE, ACCESS_COPY_DEST] },
            Wait::CopyAfter => {
                Global { sync: [SYNC_COPY, copy_after_sync], access: [ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON] }
            }
            Wait::StructureCopyBefore => Global {
                sync: [SYNC_BUILD_RTAS | SYNC_COPY_RTAS, SYNC_COPY_RTAS],
                access: [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ],
            },
            Wait::StructureCopyAfter => Global {
                sync: [SYNC_COPY_RTAS | SYNC_BUILD_RTAS, structure_after_sync],
                access: [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ | ACCESS_RTAS_WRITE],
            },
            #[cfg(feature = "diagnostics")]
            Wait::Dump => Global { sync: [SYNC_ALL, SYNC_COPY], access: [ACCESS_COMMON, ACCESS_COMMON] },
        }
    }

    #[cfg(feature = "diagnostics")]
    fn name(self) -> &'static str {
        match self {
            Wait::ClampAfter => "after a clamp",
            Wait::CopyBefore => "before a copy on the card",
            Wait::CopyBetween => "between the copies through a list buffer",
            Wait::CopyAfter => "after a copy on the card",
            Wait::StructureCopyBefore => "before a copy of a ray-tracing structure",
            Wait::StructureCopyAfter => "after a copy of a ray-tracing structure",
            Wait::Dump => "before the dump's copies of the draw above",
        }
    }

    #[cfg(feature = "diagnostics")]
    fn site(self) -> usize {
        match self {
            Wait::ClampAfter => stats::SITE_CLAMP_AFTER,
            Wait::CopyBefore => stats::SITE_COPY_BEFORE,
            Wait::CopyBetween => stats::SITE_COPY_BETWEEN,
            Wait::CopyAfter => stats::SITE_COPY_AFTER,
            Wait::StructureCopyBefore => stats::SITE_STRUCTURE_COPY_BEFORE,
            Wait::StructureCopyAfter => stats::SITE_STRUCTURE_COPY_AFTER,
            Wait::Dump => stats::SITE_DUMP,
        }
    }
}

#[inline]
fn subresource_range(sub: [u32; 6]) -> D3D12_BARRIER_SUBRESOURCE_RANGE {
    D3D12_BARRIER_SUBRESOURCE_RANGE {
        IndexOrFirstMipLevel: sub[0],
        NumMipLevels: sub[1],
        FirstArraySlice: sub[2],
        NumArraySlices: sub[3],
        FirstPlane: sub[4],
        NumPlanes: sub[5],
    }
}

/// Records the wait `wait` of the layer's own into `list`: its global
/// barrier ([`Wait::global_for`]).
pub(crate) fn wait(list: &HostList, wait: Wait) {
    let direct = list.list_kind() == crate::allocators::DIRECT;
    let global = wait.global_for(direct);
    #[cfg(feature = "diagnostics")]
    {
        let line = || format!("wait (ours, {}): global {}", wait.name(), global.text());
        if wait == Wait::Dump {
            // (Not the dump's draw's number for what follows.)
            crate::capture::keep_last_op(|| list.note_op(line));
        } else {
            list.note_op(line);
        }
        recorded(list, wait.site());
        crate::passes::by(wait.site());
    }
    if list.try_defer_global_barrier(
        D3D12_BARRIER_SYNC(global.sync[0] as i32),
        D3D12_BARRIER_SYNC(global.sync[1] as i32),
        D3D12_BARRIER_ACCESS(global.access[0] as i32),
        D3D12_BARRIER_ACCESS(global.access[1] as i32),
    ) {
        return;
    }
    list.noted_barrier();
    record(&list.list7, &[global], &[]);
}

#[inline]
fn buffer_write_sync(direct: bool) -> u32 {
    if direct {
        SYNC_ALL_SHADING | SYNC_CLEAR_UAV | SYNC_COPY
    } else {
        SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV | SYNC_COPY
    }
}

#[inline]
fn buffer_all_sync(direct: bool) -> u32 {
    if direct {
        SYNC_ALL_SHADING | SYNC_INDEX_INPUT | SYNC_EXECUTE_INDIRECT | SYNC_CLEAR_UAV | SYNC_COPY
    } else {
        SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_EXECUTE_INDIRECT | SYNC_CLEAR_UAV | SYNC_COPY
    }
}

#[inline]
fn buffer_all_access(direct: bool) -> u32 {
    let base = ACCESS_CONSTANT_BUFFER
        | ACCESS_SHADER_RESOURCE
        | ACCESS_UNORDERED_ACCESS
        | ACCESS_INDIRECT_ARGUMENT
        | ACCESS_COPY_SOURCE
        | ACCESS_COPY_DEST;
    if direct {
        base | ACCESS_VERTEX_BUFFER | ACCESS_INDEX_BUFFER
    } else {
        base
    }
}

/// Records targeted enhanced `D3D12_BARRIER_TYPE_BUFFER` barriers on each
/// deduplicated buffer in `resources` (`Offset = 0, Size = u64::MAX`).
/// Returns `false` if `list` cannot be cast to `ID3D12GraphicsCommandList7`.
pub(crate) fn record_buffer_barriers(
    list: &ID3D12GraphicsCommandList,
    sync: [u32; 2],
    access: [u32; 2],
    resources: &[&ID3D12Resource],
) -> bool {
    if resources.is_empty() {
        return true;
    }
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    let mut barriers: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(resources.len());
    let mut seen: Vec<*mut core::ffi::c_void> = Vec::with_capacity(resources.len());
    for &res in resources {
        let raw = res.as_raw();
        if seen.contains(&raw) {
            continue;
        }
        seen.push(raw);
        barriers.push(D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
            SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
            // SAFETY: borrowed pointer; caller keeps `res` alive through the call.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Offset: 0,
            Size: u64::MAX,
        });
    }
    if barriers.is_empty() {
        return true;
    }
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: barriers.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: barriers.as_ptr() },
    };
    // SAFETY: an open list; every resource pointer in `barriers` is live for this call.
    unsafe { list7.Barrier(&[group]) };
    true
}

/// Targeted `D3D12_BARRIER_TYPE_BUFFER` barriers before a copy on the card
/// (`crate::list` `copy_owned`, `owned_footprint_source`, `read_back`),
/// replacing global `SYNC_ALL/COMMON` drains when the exact buffers are known.
pub(crate) fn copy_buffers_before(
    list: &HostList,
    reads: &[&ID3D12Resource],
    writes: &[&ID3D12Resource],
) {
    copy_buffers(list, reads, writes, true);
}

/// Targeted `D3D12_BARRIER_TYPE_BUFFER` barriers after a copy on the card.
pub(crate) fn copy_buffers_after(
    list: &HostList,
    reads: &[&ID3D12Resource],
    writes: &[&ID3D12Resource],
) {
    copy_buffers(list, reads, writes, false);
}

fn copy_buffers(
    list: &HostList,
    reads: &[&ID3D12Resource],
    writes: &[&ID3D12Resource],
    before: bool,
) {
    if reads.is_empty() && writes.is_empty() {
        return;
    }
    let direct = list.list_kind() == crate::allocators::DIRECT;
    let write_sync = buffer_write_sync(direct);
    let all_sync = buffer_all_sync(direct);
    let all_access = buffer_all_access(direct);
    let write_access = ACCESS_UNORDERED_ACCESS | ACCESS_COPY_DEST;
    let mut entries: Vec<(&ID3D12Resource, bool, bool)> = Vec::with_capacity(reads.len() + writes.len());
    for &r in reads {
        let raw = r.as_raw();
        if let Some(e) = entries.iter_mut().find(|(res, ..)| res.as_raw() == raw) {
            e.1 = true;
        } else {
            entries.push((r, true, false));
        }
    }
    for &w in writes {
        let raw = w.as_raw();
        if let Some(e) = entries.iter_mut().find(|(res, ..)| res.as_raw() == raw) {
            e.2 = true;
        } else {
            entries.push((w, false, true));
        }
    }
    let mut barriers: Vec<D3D12_BUFFER_BARRIER> = Vec::with_capacity(entries.len());
    for &(res, is_read, is_write) in &entries {
        let copy_access = (if is_read { ACCESS_COPY_SOURCE } else { 0 })
            | (if is_write { ACCESS_COPY_DEST } else { 0 });
        let (other_sync, other_access) = if is_write {
            (all_sync, all_access)
        } else {
            (write_sync, write_access)
        };
        let (sync, access) = if before {
            ([other_sync, SYNC_COPY], [other_access, copy_access])
        } else {
            ([SYNC_COPY, other_sync], [copy_access, other_access])
        };
        barriers.push(D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(sync[0] as i32),
            SyncAfter: D3D12_BARRIER_SYNC(sync[1] as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(access[0] as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(access[1] as i32),
            // SAFETY: borrowed pointer; caller keeps `res` alive through the call.
            pResource: unsafe { std::mem::transmute_copy(res) },
            Offset: 0,
            Size: u64::MAX,
        });
    }
    #[cfg(feature = "diagnostics")]
    {
        let wait = if before { Wait::CopyBefore } else { Wait::CopyAfter };
        list.note_op(|| format!("wait (ours, {}): {} buffer barrier(s)", wait.name(), barriers.len()));
        recorded(list, wait.site());
        crate::passes::by(wait.site());
    }
    let mut emit_from = barriers.len();
    for (idx, b) in barriers.iter().enumerate() {
        if !list.try_defer_buffer_barrier(
            b.SyncBefore,
            b.SyncAfter,
            b.AccessBefore,
            b.AccessAfter,
            entries[idx].0.clone(),
        ) {
            emit_from = idx;
            break;
        }
    }
    if emit_from == barriers.len() {
        return;
    }
    list.noted_barrier();
    let remaining = &barriers[emit_from..];
    let group = D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_BUFFER,
        NumBarriers: remaining.len() as u32,
        Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: remaining.as_ptr() },
    };
    // SAFETY: an open list; every resource pointer in `remaining` is live for this call.
    unsafe { list.list7.Barrier(&[group]) };
}

/// Targeted same-layout `D3D12_BARRIER_TYPE_TEXTURE` barrier before or after an
/// unbracketed copy-source read of `texture` subresource `sub` (whose current
/// layout `layout` already holds `ACCESS_COPY_SOURCE`), avoiding a global
/// `SYNC_ALL/COMMON` drain (`crate::list` `copy_into_block`).
pub(crate) fn copy_texture_in_place(
    list: &HostList,
    texture: &ID3D12Resource,
    sub: [u32; 6],
    layout: u32,
    is_depth: bool,
    flags: u32,
    before: bool,
) {
    let direct = list.list_kind() == crate::allocators::DIRECT;
    let layout = if !direct || crate::queues::async_compute_enabled() {
        remap_direct_layout_for(direct, is_depth, layout)
    } else {
        layout
    };
    let (other_sync, other_access) = layout_sync_access_for_flags(direct, layout, flags);
    let (sync, access) = if before {
        ([other_sync, SYNC_COPY], [other_access, ACCESS_COPY_SOURCE])
    } else {
        ([SYNC_COPY, other_sync], [ACCESS_COPY_SOURCE, other_access])
    };
    let barrier = Texture {
        sync,
        access,
        layout: [layout, layout],
        resource: texture.as_raw(),
        sub,
        flags: 0,
    };
    #[cfg(feature = "diagnostics")]
    {
        let wait = if before { Wait::CopyBefore } else { Wait::CopyAfter };
        list.note_op(|| format!("wait (ours, {}): 1 texture barrier", wait.name()));
        recorded(list, wait.site());
        crate::passes::by(wait.site());
    }
    if list.try_defer_texture_barrier(
        D3D12_BARRIER_SYNC(sync[0] as i32),
        D3D12_BARRIER_SYNC(sync[1] as i32),
        D3D12_BARRIER_ACCESS(access[0] as i32),
        D3D12_BARRIER_ACCESS(access[1] as i32),
        D3D12_BARRIER_LAYOUT(layout as i32),
        D3D12_BARRIER_LAYOUT(layout as i32),
        texture.clone(),
        subresource_range(sub),
        D3D12_TEXTURE_BARRIER_FLAGS(0),
    ) {
        return;
    }
    list.noted_barrier();
    record(&list.list7, &[], &[barrier]);
}

fn legacy_uav_barrier(resource: &ID3D12Resource) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                // SAFETY: borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
            }),
        },
    }
}

/// Pairwise exact merge of two targeted buffer barriers on the same resource.
fn merge_buffer(direct: bool, a: Buffer, b: Buffer) -> Option<Buffer> {
    if a.resource != b.resource {
        return None;
    }
    if sync_equiv(a.sync[0], b.sync[0]) && sync_equiv(a.sync[1], b.sync[1]) {
        let merged = Buffer {
            sync: [pick_simpler_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
            access: [union_access(a.access[0], b.access[0]), union_access(a.access[1], b.access[1])],
            ..a
        };
        if buffer_side_valid(direct, merged.sync[0], merged.access[0])
            && buffer_side_valid(direct, merged.sync[1], merged.access[1])
        {
            return Some(merged);
        }
        return None;
    }
    if a.access == b.access {
        if sync_equiv(a.sync[0], b.sync[0]) {
            let merged = Buffer {
                sync: [pick_simpler_sync(a.sync[0], b.sync[0]), union_sync(a.sync[1], b.sync[1])],
                ..a
            };
            if buffer_side_valid(direct, merged.sync[0], merged.access[0])
                && buffer_side_valid(direct, merged.sync[1], merged.access[1])
            {
                return Some(merged);
            }
        }
        if sync_equiv(a.sync[1], b.sync[1]) {
            let merged = Buffer {
                sync: [union_sync(a.sync[0], b.sync[0]), pick_simpler_sync(a.sync[1], b.sync[1])],
                ..a
            };
            if buffer_side_valid(direct, merged.sync[0], merged.access[0])
                && buffer_side_valid(direct, merged.sync[1], merged.access[1])
            {
                return Some(merged);
            }
        }
    }
    None
}

/// Returns `true` if any texture barrier in `(count, groups)` requires a
/// `DIRECT` command list (a depth-stencil texture needing `twin_in`/`twin_out`
/// copies or depth-plane restore, a depth texture using
/// `LAYOUT_DIRECT_GENERIC_READ`, or a graphics-only texture layout such as
/// `RENDER_TARGET`/`DEPTH_STENCIL_*`/`RESOLVE_*`/`SHADING_RATE_SOURCE`).
/// Called only on `COMPUTE` lists (`list.is_compute()`) before recording so
/// `list.rs` can promote/cut the recording to a `DIRECT` host list.
pub(crate) fn groups_need_direct(count: u32, groups: *const u8) -> bool {
    if groups.is_null() || count == 0 || count > MOST_GROUPS {
        return false;
    }
    let is_uav = |l: u32| matches!(l, LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS);
    // SAFETY: the title passes `count` groups, same contract as `read`.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for group in groups {
        if group.kind != GROUP_TEXTURE
            || group.records.is_null()
            || group.count == 0
            || group.count > MOST_RECORDS
        {
            continue;
        }
        // SAFETY: as in `read`.
        let records = unsafe {
            std::slice::from_raw_parts(group.records.cast::<TextureRecord>(), group.count as usize)
        };
        for r in records {
            let [from, to] = r.layout;
            if is_graphics_only_layout(from) || is_graphics_only_layout(to) {
                return true;
            }
            let resource = r.resource as crate::object::This;
            if resource.is_null() {
                continue;
            }
            let has_direct_read =
                |a: u32| a != ACCESS_NO_ACCESS && (a & (ACCESS_DEPTH_STENCIL_READ | ACCESS_SHADING_RATE_SOURCE) != 0);
            if (from == LAYOUT_DIRECT_GENERIC_READ || to == LAYOUT_DIRECT_GENERIC_READ)
                && (crate::resource::is_depth_resource(resource)
                    || has_direct_read(r.access[0])
                    || has_direct_read(r.access[1]))
            {
                return true;
            }
            let (from_uav, to_uav) = (is_uav(from), is_uav(to));
            if from_uav == to_uav || !crate::resource::depth_and_unordered(resource) {
                continue;
            }
            if let Some((copy, Some(twin))) = crate::resource::host_side(resource)
                && copy.rest().is_none()
            {
                let colour_asked = twin.colour_asked();
                let plane_asked = twin.plane.is_some() && twin.plane_asked();
                if to_uav && !from_uav && from != LAYOUT_UNDEFINED && colour_asked {
                    return true;
                }
                if from_uav && !to_uav && to != LAYOUT_UNDEFINED && (colour_asked || plane_asked) {
                    return true;
                }
            }
        }
    }
    false
}

/// One `Barrier` call of the global barriers `globals` and the texture
/// barriers `textures` (not both empty), a group of each kind there is.
fn record(list7: &ID3D12GraphicsCommandList7, globals: &[Global], textures: &[Texture]) {
    record_all(list7, globals, &[], textures);
}

/// One `Barrier` call of `globals`, targeted `buffers`, and `textures`
/// (not all empty), one `D3D12_BARRIER_GROUP` per non-empty slice.
fn record_all(list7: &ID3D12GraphicsCommandList7, globals: &[Global], buffers: &[Buffer], textures: &[Texture]) {
    let mut groups = [
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
        D3D12_BARRIER_GROUP::default(),
    ];
    let mut count = 0;
    if !globals.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_GLOBAL,
            NumBarriers: globals.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: globals.as_ptr().cast() },
        };
        count += 1;
    }
    if !buffers.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER,
            NumBarriers: buffers.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: buffers.as_ptr().cast() },
        };
        count += 1;
    }
    if !textures.is_empty() {
        groups[count] = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_TEXTURE,
            NumBarriers: textures.len() as u32,
            Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: textures.as_ptr().cast() },
        };
        count += 1;
    }
    if count == 0 {
        return;
    }
    // SAFETY: an open list; `Global` has `D3D12_GLOBAL_BARRIER`'s layout,
    // `Buffer` has `D3D12_BUFFER_BARRIER`'s, and `Texture` has
    // `D3D12_TEXTURE_BARRIER`'s; the barriers outlive the call, and all
    // borrowed resources are held by the caller.
    unsafe { list7.Barrier(&groups[..count]) };
}

/// A title call `(count, groups)` on `list`: read, and recorded as one
/// `Barrier` call of its uniquely resolved buffer entries as targeted
/// `D3D12_BUFFER_BARRIER`s, unresolved buffer entries as global barriers
/// (those ordering execute-indirect widened for the clamp's read,
/// [`Read::widen`]), and its texture entries as texture barriers (nothing
/// when no entry is left), with the copies of depth textures' twins ahead
/// of and behind it ([`Read::twins`]). The list is told what the entries
/// say of each texture (`HostList::stated`). Whether an entry orders
/// execute-indirect after it.
pub(crate) fn title_groups(list: &HostList, count: u32, groups: *const u8) -> bool {
    thread_local! {
        static READ: std::cell::RefCell<Read> = Default::default();
    }
    READ.with_borrow_mut(|read| {
        read.direct = list.list_kind() == crate::allocators::DIRECT;
        self::read(count, groups, read);
        read.widen();
        read.host_access();
        read.coalesce_globals();
        read.coalesce_buffers();
        #[cfg(feature = "diagnostics")]
        stated(list, read);
        if read.zeroed.is_empty() && read.copied.is_empty() {
            read.coalesce_textures();
        }
        for (texture, &(at, written, terminal)) in read.textures.iter().zip(&read.says) {
            list.stated(&read.copies[at], texture, written, terminal);
        }
        #[cfg(feature = "diagnostics")]
        list.note_op(|| {
            let recorded = if read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty() {
                "nothing recorded".to_owned()
            } else {
                format!(
                    "one Barrier call of {} global, {} buffer, and {} texture barriers ({} twins given their depth textures, {} depth textures their twins)",
                    read.kept.len(),
                    read.buffers.len(),
                    read.textures.len(),
                    read.twins.iter().filter(|t| t.0).count(),
                    read.twins.iter().filter(|t| !t.0).count(),
                )
            };
            describe(count, groups, read, &recorded)
        });
        list.twin_out_batch(
            read.twins
                .iter()
                .filter(|t| !t.0)
                .map(|(_, at, twin, sub)| (&read.copies[*at], twin, *sub)),
        );
        if !read.twin_uavs.is_empty() {
            let mut uavs: Vec<D3D12_RESOURCE_BARRIER> = Vec::with_capacity(read.twin_uavs.len() * 2);
            let mut seen: Vec<*mut core::ffi::c_void> = Vec::with_capacity(read.twin_uavs.len() * 2);
            let mut push = |res: &ID3D12Resource| {
                let raw = res.as_raw();
                if !seen.contains(&raw) {
                    seen.push(raw);
                    uavs.push(legacy_uav_barrier(res));
                }
            };
            for (twin, colour_too) in &read.twin_uavs {
                let want_colour = *colour_too && twin.colour_asked();
                let want_plane = twin.plane.is_some() && twin.plane_asked();
                if want_colour || want_plane {
                    list.holds_twin(twin);
                    if want_colour {
                        push(&twin.colour.texture);
                    }
                    if want_plane
                        && let Some(plane) = &twin.plane
                    {
                        push(&plane.texture);
                    }
                }
            }
            if !uavs.is_empty() {
                let mut emit_from = uavs.len();
                for (idx, uav) in uavs.iter().enumerate() {
                    if !list.try_defer_legacy_barrier(uav.clone()) {
                        emit_from = idx;
                        break;
                    }
                }
                if emit_from < uavs.len() {
                    list.note_gpu_work();
                    // SAFETY: an open list; every twin is held by `list` until reset
                    // and rests in legacy `D3D12_RESOURCE_STATE_UNORDERED_ACCESS`.
                    unsafe { list.list.ResourceBarrier(&uavs[emit_from..]) };
                }
            }
        }
        if !(read.kept.is_empty() && read.buffers.is_empty() && read.textures.is_empty()) {
            // Retain every targeted buffer resource on `list` before recording.
            for res in &read.buffer_res {
                let raw = res.as_raw();
                if read.buffers.iter().any(|b| b.resource == raw) {
                    list.keep(res);
                }
            }
            // If this call runs an in-list `copied_batch` or `twin_in` copy
            // after a multi-entry chain on the same texture, ensure the chain's
            // final entry does not leave `SYNC_NONE`/`ACCESS_NO_ACCESS`
            // (D3D12 Debug Layer ID 1417).
            if !read.copied.is_empty() {
                let direct = read.direct;
                for &i in &read.copied {
                    if let Some(last) = chain_end(&read.textures, i) {
                        let t = &mut read.textures[last];
                        if t.sync[1] == SYNC_NONE && t.layout[1] != LAYOUT_UNDEFINED {
                            let (s, a) = layout_sync_access(direct, t.layout[1]);
                            t.sync[1] = s;
                            t.access[1] = a;
                        }
                    }
                }
            }
            for (_, at, twin, _) in read.twins.iter().filter(|t| t.0) {
                if !twin.colour_asked() {
                    continue;
                }
                let raw = read.copies[*at].texture.as_raw();
                for t in &mut read.textures {
                    if t.resource == raw && t.sync[1] == SYNC_NONE && t.layout[1] != LAYOUT_UNDEFINED {
                        t.sync[1] = SYNC_COPY;
                        t.access[1] = ACCESS_COPY_SOURCE;
                    }
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::passes::by(stats::SITE_TITLE);
            if read.zeroed.is_empty() && read.copied.is_empty() {
                let mut g_from = read.kept.len();
                let mut b_from = read.buffers.len();
                let mut t_from = read.textures.len();
                let mut deferring = true;
                for (idx, g) in read.kept.iter().enumerate() {
                    if !list.try_defer_global_barrier(
                        D3D12_BARRIER_SYNC(g.sync[0] as i32),
                        D3D12_BARRIER_SYNC(g.sync[1] as i32),
                        D3D12_BARRIER_ACCESS(g.access[0] as i32),
                        D3D12_BARRIER_ACCESS(g.access[1] as i32),
                    ) {
                        g_from = idx;
                        b_from = 0;
                        t_from = 0;
                        deferring = false;
                        break;
                    }
                }
                if deferring {
                    for (idx, b) in read.buffers.iter().enumerate() {
                        let Some(res) = read.buffer_res.iter().find(|r| r.as_raw() == b.resource).cloned() else {
                            b_from = idx;
                            t_from = 0;
                            deferring = false;
                            break;
                        };
                        if !list.try_defer_buffer_barrier(
                            D3D12_BARRIER_SYNC(b.sync[0] as i32),
                            D3D12_BARRIER_SYNC(b.sync[1] as i32),
                            D3D12_BARRIER_ACCESS(b.access[0] as i32),
                            D3D12_BARRIER_ACCESS(b.access[1] as i32),
                            res,
                        ) {
                            b_from = idx;
                            t_from = 0;
                            deferring = false;
                            break;
                        }
                    }
                }
                if deferring {
                    for (idx, (t, &(at, _, _))) in read.textures.iter().zip(&read.says).enumerate() {
                        if !list.try_defer_texture_barrier(
                            D3D12_BARRIER_SYNC(t.sync[0] as i32),
                            D3D12_BARRIER_SYNC(t.sync[1] as i32),
                            D3D12_BARRIER_ACCESS(t.access[0] as i32),
                            D3D12_BARRIER_ACCESS(t.access[1] as i32),
                            D3D12_BARRIER_LAYOUT(t.layout[0] as i32),
                            D3D12_BARRIER_LAYOUT(t.layout[1] as i32),
                            read.copies[at].texture.clone(),
                            subresource_range(t.sub),
                            D3D12_TEXTURE_BARRIER_FLAGS(t.flags as i32),
                        ) {
                            t_from = idx;
                            deferring = false;
                            break;
                        }
                    }
                }
                if !deferring {
                    list.note_gpu_work();
                    if !read.kept.is_empty() || !read.buffers.is_empty() {
                        list.noted_barrier();
                    }
                    record_all(
                        &list.list7,
                        &read.kept[g_from..],
                        &read.buffers[b_from..],
                        &read.textures[t_from..],
                    );
                }
            } else {
                list.note_gpu_work();
                if !read.kept.is_empty() || !read.buffers.is_empty() {
                    list.noted_barrier();
                }
                zero_textures(list, read);
            }
            #[cfg(feature = "diagnostics")]
            recorded(list, stats::SITE_TITLE);
        }
        list.twin_in_batch(
            read.twins
                .iter()
                .filter(|t| t.0)
                .map(|(_, at, twin, sub)| (&read.copies[*at], twin, *sub)),
        );
        for &(uid, sub) in &read.twin_enters {
            list.note_twin_enter_uav(uid, sub);
        }
        // (The list holds the textures via `HostList::stated` and targeted
        // buffers via `HostList::keep`.)
        read.buffers.clear();
        read.buffer_res.clear();
        read.textures.clear();
        read.texture_meta.clear();
        read.copies.clear();
        read.twins.clear();
        read.twin_uavs.clear();
        read.orders_indirect
    })
}

/// What becomes of a texture in the alias pool's heap
/// (`crate::poolheap::pooled`) at a title entry that takes it into use out
/// of the undefined layout ([`taken`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Taken {
    /// Given zeros, by a clear of it as a render target.
    Cleared,
    /// Given zeros, by a copy: one that shaders write and that is no render
    /// target.
    Copied,
    // Left as it is, holding what shares its memory, and counted
    // ([`note_taken`]).
    /// Discarded into a layout only draws, clears, copies or resolves
    /// write it in.
    Written,
    /// With no discard flag.
    Kept,
    /// Of several samples.
    Samples,
    /// A depth texture, a render target of a typeless format (no view of it
    /// clears it, and D3D12 takes only a copy of a whole subresource as a
    /// target's initialisation, not [`copy_zeros`]' parts), or one that
    /// neither draws nor shaders write.
    Other,
}

/// What becomes of a pooled texture of resource flags `made`, `format` and
/// `samples` at a title entry of `layout` (before and after) and `flags`;
/// `None` where the entry does not take it into use.
///
/// The title discards textures straight into a layout its shaders read,
/// or read and write, and then reads texels it has not written (the Series
/// S profile's focus view samples two 1920x1080 targets so every frame; its
/// water reads a target a compute shader wrote part of): the console's
/// discard of a compressed target leaves its metadata saying cleared, and
/// the reads give zero. The host's discard leaves the memory as it is, here
/// other members' last writes: the focus view drew them as green and yellow
/// blocks, the water as fringes. A texture of memory of its own came out
/// right only because nothing else wrote that memory. So such a texture is
/// given zeros on the host instead.
fn taken(
    layout: [u32; 2],
    flags: u32,
    made: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_FLAGS,
    format: u32,
    samples: u32,
) -> Option<Taken> {
    use windows::Win32::Graphics::Direct3D12::{D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS};
    if layout[0] != LAYOUT_UNDEFINED || layout[1] == LAYOUT_UNDEFINED {
        return None;
    }
    let unordered = matches!(layout[1], LAYOUT_UNORDERED_ACCESS | LAYOUT_DIRECT_UNORDERED_ACCESS);
    let target = made.contains(D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET);
    Some(if flags & 1 == 0 {
        Taken::Kept
    } else if written_layout(layout[1]) && !unordered {
        Taken::Written
    } else if samples > 1 {
        Taken::Samples
    } else if target && !typeless(format) {
        Taken::Cleared
    } else if !target && made.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS) {
        Taken::Copied
    } else {
        Taken::Other
    })
}

/// Counts what became of pooled textures taken into use, and says the
/// counts once, some way into play: what is left as it is then names what a
/// picture still wrong with the pool shared may come from. Once the line is
/// said nothing is counted: a load, and no write to the shared counters.
fn note_taken(taken: Taken) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    /// A few hundred a frame: about half a minute.
    const SAID_AT: u64 = 1 << 17;
    static SEEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static ALL: AtomicU64 = AtomicU64::new(0);
    if ALL.load(Relaxed) >= SAID_AT {
        return;
    }
    SEEN[taken as usize].fetch_add(1, Relaxed);
    if ALL.fetch_add(1, Relaxed) + 1 == SAID_AT {
        let n = |taken: Taken| SEEN[taken as usize].load(Relaxed);
        tracing::info!(
            "alias pool: of the first {SAID_AT} times the title took a texture that shares memory into use, {} were given \
             zeros by a clear and {} by a copy; left holding what shares their memory: {} discarded to be drawn, cleared or \
             copied into, {} with no discard, {} of several samples, {} depth textures, typeless targets and others (said once)",
            n(Taken::Cleared),
            n(Taken::Copied),
            n(Taken::Written),
            n(Taken::Kept),
            n(Taken::Samples),
            n(Taken::Other),
        );
    }
}

/// A typeless format (`DXGI_FORMAT_*_TYPELESS`), which a render target view
/// cannot be made in.
fn typeless(format: u32) -> bool {
    matches!(format, 1 | 5 | 9 | 15 | 19 | 23 | 27 | 33 | 39 | 44 | 48 | 53 | 60 | 70 | 73 | 76 | 79 | 82 | 90 | 92 | 94 | 97)
}

/// The batches [`zero_textures`] records: the call's entries with each
/// picked entry (one per resource and subresource range) sent to
/// RENDER_TARGET in place, the clears' entries, and the transitions back.
///
/// A picked entry's own later entries in the same call naming the same
/// resource and range are dropped from the first batch: the resource is
/// in RENDER_TARGET then, not in the layout the picked entry named, so
/// recording them there would transition it out of RENDER_TARGET before
/// the clear (and from a layout it is not in). They collapse into the
/// picked entry: cleared once in RENDER_TARGET, then restored straight
/// to the last such entry's layout — the layout the title's chain ends
/// in.
///
/// An entry of the same resource, earlier or later, whose range overlaps
/// the picked entry's without being equal to it leaves the batch as the
/// title stated, with no clear ([`ranges_overlap`]): recording it against
/// the resource the clear has put in RENDER_TARGET would name a state it
/// is no longer in, and its own after layout could move the overlapping
/// part out of RENDER_TARGET before the clear. The check is symmetric, so
/// when both overlapping entries are picked neither is injected and the
/// whole conflicting set stands as the title stated it.
fn zeroed_batch(textures: &[Texture], zeroed: &[usize], scratch: &mut BatchScratch) {
    scratch.split(textures.len(), zeroed.len());
    for &i in zeroed {
        let t = textures[i];
        if scratch.cleared.iter().any(|&c| textures[c].resource == t.resource && textures[c].sub == t.sub) {
            continue;
        }
        // Where the chain ends is where the restore lands.
        let Some(last) = chain_end(textures, i) else { continue };
        scratch.cleared.push(i);
        let fin = textures[last];
        scratch.then.push(Texture {
            sync: [SYNC_RENDER_TARGET, fin.sync[1]],
            access: [ACCESS_RENDER_TARGET, fin.access[1]],
            layout: [LAYOUT_RENDER_TARGET, fin.layout[1]],
            resource: t.resource,
            sub: t.sub,
            flags: 0,
        });
        for j in i + 1..=last {
            if textures[j].resource == t.resource && textures[j].sub == t.sub {
                scratch.dropped[j] = true;
            }
        }
    }
    for (idx, t) in textures.iter().enumerate() {
        if scratch.dropped[idx] {
            continue;
        }
        let mut e = *t;
        if scratch.cleared.contains(&idx) {
            e.layout[1] = LAYOUT_RENDER_TARGET;
            e.access[1] = ACCESS_RENDER_TARGET;
            e.sync[1] = SYNC_RENDER_TARGET;
        }
        scratch.first.push(e);
    }
}

/// [`zeroed_batch`]'s working storage, kept per thread across calls
/// ([`BatchScratch`]): each call clears what the last left and reuses the
/// capacity, so no call allocates.
struct BatchScratch {
    cleared: Vec<usize>,
    dropped: Vec<bool>,
    then: Vec<Texture>,
    first: Vec<Texture>,
}

impl BatchScratch {
    fn new() -> Self {
        BatchScratch { cleared: Vec::new(), dropped: Vec::new(), then: Vec::new(), first: Vec::new() }
    }

    /// Clears the buffers and sizes them for this call: `dropped` one flag
    /// per entry, `then` room for the `zeroed` picks, `cleared` and `first`
    /// empty. [`zeroed_batch`] fills them through `scratch`.
    fn split(&mut self, textures: usize, zeroed: usize) {
        self.cleared.clear();
        self.dropped.clear();
        self.dropped.resize(textures, false);
        self.then.clear();
        self.then.reserve(zeroed);
        self.first.clear();
        self.first.reserve(textures);
    }
}

/// The last of the call's entries of picked entry `i`'s resource and range:
/// its layout is the one the title's chain ends in, so the one zeros given
/// at `i` must leave the texture in. `None` where the texture is given none
/// and the entries stand as the title stated them: another entry's range
/// overlaps the picked one without being equal to it ([`zeroed_batch`]), or
/// the chain ends in the undefined layout. There the call has let the
/// texture go, and may have taken another that shares its memory into use:
/// zeros written behind the call would land in that one.
fn chain_end(textures: &[Texture], i: usize) -> Option<usize> {
    let t = textures[i];
    let of = |e: &Texture| e.resource == t.resource;
    if textures.iter().any(|e| of(e) && e.sub != t.sub && ranges_overlap(t.sub, e.sub)) {
        return None;
    }
    let last = textures.iter().rposition(|e| of(e) && e.sub == t.sub)?;
    (textures[last].layout[1] != LAYOUT_UNDEFINED).then_some(last)
}

/// The barriers around the copies of zeros into the entries `copied`,
/// recorded behind the title's own batch: out of the layout that batch
/// leaves each texture in ([`chain_end`]) to where a copy writes it, and
/// back, one pair per resource and range. The title's entry stands as it
/// is, so its discard has made the texture's metadata valid before copies
/// that each write a part of it ([`zero_boxes`]). The first waits for
/// everything: what used the memory last may be any member of the pool.
fn copied_batch(textures: &[Texture], copied: &[usize]) -> (Vec<Texture>, Vec<Texture>) {
    let (mut there, mut back) = (Vec::<Texture>::new(), Vec::new());
    for &i in copied {
        let Some(last) = chain_end(textures, i) else { continue };
        let t = textures[last];
        if there.iter().any(|e| e.resource == t.resource && e.sub == t.sub) {
            continue;
        }
        there.push(Texture {
            sync: [SYNC_ALL, SYNC_COPY],
            access: [t.access[1], ACCESS_COPY_DEST],
            layout: [t.layout[1], LAYOUT_COPY_DEST],
            flags: 0,
            ..t
        });
        back.push(Texture {
            sync: [SYNC_COPY, t.sync[1]],
            access: [ACCESS_COPY_DEST, t.access[1]],
            layout: [LAYOUT_COPY_DEST, t.layout[1]],
            flags: 0,
            ..t
        });
    }
    (there, back)
}

/// A picked entry that waits for nothing (the title waits for the memory's
/// last use elsewhere, or not at all) waits for everything ahead of it:
/// the zeros are a write the title does not know of, and must not run
/// before the member that had the memory is done with it.
fn wait_for_the_memory(entry: &mut Texture) {
    if entry.sync[0] == SYNC_NONE {
        entry.sync[0] = SYNC_ALL;
    }
}

/// Whether two entries' subresource ranges of one resource can name a
/// subresource in common: the whole range meets every range; the single
/// form names one index and ignores the rest of its array
/// ([`subresource_in_range`]), so two singles meet when their indices are
/// equal; a single index cannot be placed against a range of mips and
/// slices without the texture's mip count, so it is always taken to meet
/// it; two ranges meet where their mip spans and slice spans cross.
/// Planes are not told apart (a clear takes plane 0 of each mip and slice
/// it names), so ranges differing only in planes are taken to meet.
fn ranges_overlap(a: [u32; 6], b: [u32; 6]) -> bool {
    if a == b {
        return true;
    }
    if a[0] == ALL_SUBRESOURCES || b[0] == ALL_SUBRESOURCES {
        return true;
    }
    let a_single = a[1] == 0;
    let b_single = b[1] == 0;
    if a_single && b_single {
        return a[0] == b[0];
    }
    if a_single || b_single {
        return true;
    }
    a[0] < b[0].saturating_add(b[1])
        && b[0] < a[0].saturating_add(a[1])
        && a[2] < b[2].saturating_add(b[3].max(1))
        && b[2] < a[2].saturating_add(a[3].max(1))
}

/// Records the call's barriers with the entries to clear ([`taken`]) sent to
/// RENDER_TARGET, clears what those name to zero, and takes them on to the
/// layout the title named (see [`zeroed_batch`] for a resource the call
/// names again after a picked entry); and behind them copies zeros into the
/// textures that cannot be cleared so ([`copied_batch`]). The clears' view slots are reserved
/// before any barrier is recorded: when they cannot be, the title's own
/// batch is recorded with nothing cleared and nothing restored, never a
/// transition through RENDER_TARGET as though the clear had happened
/// ([`zero_plan`]).
fn zero_textures(list: &HostList, read: &mut Read) {
    use std::sync::atomic::{AtomicBool, Ordering::Relaxed};
    // One-time notices. Each flag is read before it is taken, so once set the
    // steady path only reads the flag — no shared cache-line write per call —
    // and the first event takes it, so each line is said exactly once.
    static SAID: AtomicBool = AtomicBool::new(false);
    static SKIPPED: AtomicBool = AtomicBool::new(false);
    for &i in read.zeroed.iter().chain(&read.copied) {
        wait_for_the_memory(&mut read.textures[i]);
    }
    // The most one clear of the picked entries takes, from each one's
    // texture: one reservation of this thread's view heap covers every
    // clear of the call ([`reserve_views`], [`clear_range`]).
    let needed = cleared_slots(&read.textures, &read.zeroed);
    // The batches live in this thread's scratch across calls: no call
    // allocates for its clears, the largest a call has needed is kept
    // ([`BatchScratch`]). A call that copies zeros makes those two batches
    // anew ([`copied_batch`]).
    SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let scratch = scratch.get_or_insert_with(BatchScratch::new);
        let planned = zero_plan(&read.textures, &read.zeroed, needed, reserve_views, scratch);
        // Said once, and the flag is only read on the steady path: once it
        // is set, no write touches the shared cache line per call.
        if planned.is_none() && !SKIPPED.load(Relaxed) {
            SKIPPED.store(true, Relaxed);
            tracing::warn!("alias pool: render target clears skipped, the view heap could not be grown (said once)");
        }
        // A failed plan leaves the title's own batch standing (nothing
        // cleared, nothing restored): `read.textures` is recorded as it is,
        // no clone. A planned one records the scratch's rewritten entries.
        let first: &[Texture] = if planned.is_some() { &scratch.first } else { &read.textures };
        record_all(&list.list7, &read.kept, &read.buffers, first);
        for &i in &scratch.cleared {
            let t = &read.textures[i];
            // SAFETY: the texture is borrowed from `read.copies`, live for the call.
            let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
            clear_range(&list.list7, texture, t.sub);
        }
        // (Behind the title's batch and the clears, whose textures are others.)
        if !read.copied.is_empty()
            && let Some(zeros) = zero_texels()
        {
            let (there, back) = copied_batch(&read.textures, &read.copied);
            if !there.is_empty() {
                record(&list.list7, &[], &there);
                for t in &there {
                    // SAFETY: as above.
                    let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&t.resource) }) else { continue };
                    copy_zeros(&list.list7, texture, t.sub, zeros);
                }
                scratch.then.extend(back);
            }
        }
        if !scratch.then.is_empty() {
            record(&list.list7, &[], &scratch.then);
        }
        // Said once, and only when a clear was really recorded: a plan
        // with nothing picked (every candidate rejected) clears nothing.
        // The flag is only read on the steady path: once set, no write
        // touches the shared cache line per call.
        if !scratch.cleared.is_empty() && !SAID.load(Relaxed) {
            SAID.store(true, Relaxed);
            tracing::info!(
                "alias pool: a render target the title takes into use for its shaders with discard is cleared to zero, as the \
                 console's discard leaves it (said once)"
            );
        }
    });
}

// This thread's scratch for [`zeroed_batch`], kept across calls and grown
// to the largest a call has needed: the batches are cleared and reused, so
// a call on the recording thread's barrier path allocates nothing.
thread_local! {
    static SCRATCH: std::cell::RefCell<Option<BatchScratch>> = const { std::cell::RefCell::new(None) };
}

/// The bytes of [`zero_texels`].
const ZERO_TEXELS: u64 = 8 << 20;

/// [`ZERO_TEXELS`] bytes of zeros in the card's memory, the source of
/// [`copy_zeros`]: a committed buffer as the system made it, which nothing
/// writes. Made at the first call, for the run.
fn zero_texels() -> Option<&'static ID3D12Resource> {
    static ZEROS: std::sync::OnceLock<Option<ID3D12Resource>> = std::sync::OnceLock::new();
    ZEROS
        .get_or_init(|| {
            let zeros = crate::host::host()?.uav_buffer(crate::hostmem::Pool::Copies, ZERO_TEXELS)?;
            crate::host::name(&zeros, || "zeros for the alias pool's textures".to_owned());
            Some(zeros)
        })
        .as_ref()
}

/// The boxes `[y, z, height, depth]` in which a subresource of `height`
/// rows of `pitch` bytes and `depth` slices is filled from a buffer of
/// [`ZERO_TEXELS`] bytes: whole slices, as many as it holds, or rows of one
/// slice. (A 3840x2160 texture of 8 bytes a texel is 63 MB: a buffer as
/// large would take memory from the card the pool is shared to save.)
fn zero_boxes(height: u32, depth: u32, pitch: u32) -> impl Iterator<Item = [u32; 4]> {
    let slice = u64::from(height) * u64::from(pitch);
    let (rows, slices) = if slice <= ZERO_TEXELS {
        (height, ZERO_TEXELS / slice.max(1))
    } else {
        ((ZERO_TEXELS / u64::from(pitch)) as u32, 1)
    };
    (0..depth)
        .step_by(slices as usize)
        .flat_map(move |z| (0..height).step_by(rows as usize).map(move |y| [y, z, rows.min(height - y), depth.min(z + slices as u32) - z]))
}

/// Copies zeros from `zeros` ([`zero_texels`]) into subresource range `sub`
/// (a [`Texture::sub`]) of colour texture `texture`, in COPY_DEST.
fn copy_zeros(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6], zeros: &ID3D12Resource) {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return };
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    for index in slice_range.flat_map(|slice| mip_range.clone().map(move |mip| mip + slice * mips)) {
        let mut whole = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        // SAFETY: a plain query of the device for one subresource.
        unsafe { host.device.GetCopyableFootprints(&desc, index, 1, 0, Some(&mut whole), None, None, None) };
        let to = D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: index },
        };
        for [y, z, height, depth] in zero_boxes(whole.Footprint.Height, whole.Footprint.Depth, whole.Footprint.RowPitch) {
            let from = D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(zeros) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Height: height, Depth: depth, ..whole.Footprint },
                    },
                },
            };
            // SAFETY: an open list, a live texture the list holds
            // (`HostList::stated`) and a buffer that is never let go.
            unsafe { list.CopyTextureRegion(&to, 0, y, z, &from, None) };
        }
    }
}

/// The batches [`zero_textures`] records: [`zeroed_batch`] of the call's
/// entries when the clears' `needed` view slots can be reserved, or `None`
/// when they cannot — then the title's own batch is recorded with nothing
/// cleared and nothing restored, never a transition through RENDER_TARGET
/// as though the clear had happened. Nothing to reserve (`needed` zero):
/// the injection stands without a reservation. The batches live in
/// `scratch`, reused across calls.
fn zero_plan(
    textures: &[Texture],
    zeroed: &[usize],
    needed: usize,
    reserve: impl FnOnce(usize) -> Result<(), ()>,
    scratch: &mut BatchScratch,
) -> Option<()> {
    if needed > 0 && reserve(needed).is_err() {
        // The caller records the title's own batch; the scratch's buffers
        // must not carry the last call's clears or restores into it.
        scratch.cleared.clear();
        scratch.then.clear();
        scratch.first.clear();
        return None;
    }
    zeroed_batch(textures, zeroed, scratch);
    Some(())
}

/// The render target view slots the most one of the clears of `zeroed`
/// takes: each picked entry's range cut to its texture's mips and slices,
/// as [`clear_range`] clears it. Entries the batch leaves (deduped, or
/// left as the title stated) are counted as well: the reservation is the
/// most a clear of the call could take.
fn cleared_slots(textures: &[Texture], zeroed: &[usize]) -> usize {
    use windows::Win32::Graphics::Direct3D12::*;
    let mut needed = 0usize;
    for &i in zeroed {
        // SAFETY: the texture is borrowed from `read.copies`, live for the call.
        let Some(texture) = (unsafe { ID3D12Resource::from_raw_borrowed(&textures[i].resource) }) else { continue };
        // SAFETY: a plain query on a live resource.
        let desc = unsafe { texture.GetDesc() };
        let mips = u32::from(desc.MipLevels).max(1);
        let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
            1
        } else {
            u32::from(desc.DepthOrArraySize).max(1)
        };
        let (mip_range, slice_range) = clear_ranges(mips, slices, textures[i].sub);
        needed = needed.max(mip_range.len() * slice_range.len());
    }
    needed
}

/// Grows this thread's render target view heap to `capacity` slots, as the
/// clears of a call take them ([`RTV_VIEWS`], [`clear_range`]). Fails when
/// the host has no device or the heap cannot be made.
fn reserve_views(capacity: usize) -> Result<(), ()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let Some(host) = crate::host::host() else { return Err(()) };
    RTV_VIEWS.with(|views| {
        let mut views = views.borrow_mut();
        if views.as_ref().is_none_or(|(_, held)| *held < capacity as u32) {
            // SAFETY: a plain creation on our device.
            let made = unsafe {
                host.device.CreateDescriptorHeap::<ID3D12DescriptorHeap>(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: capacity.max(16) as u32,
                    ..Default::default()
                })
            };
            let Ok(made) = made else { return Err(()) };
            *views = Some((made, capacity.max(16) as u32));
        }
        Ok(())
    })
}

// This thread's render target view heap for the clears of a call
// ([`clear_range`]), grown to the most a call has needed
// ([`reserve_views`]). (A clear's view is read when the clear is
// recorded, as for every non-shader-visible view, so the slots are free
// again once the call returns.)
thread_local! {
    static RTV_VIEWS: std::cell::RefCell<Option<(ID3D12DescriptorHeap, u32)>> = const { std::cell::RefCell::new(None) };
}

/// The kind of render target view a clear's view of a texture takes:
/// every texture dimension the allocator places a render target in (its
/// `d3d12ma` resource classes) has one, so no pooled target's clear is
/// silently skipped. `array`: more than one array slice.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum RtvKind {
    Texture1D,
    Texture1DArray,
    Texture2D,
    Texture2DArray,
    Texture3D,
}

/// The [`RtvKind`] of a texture of `dimension`, which has more than one
/// array slice: none for a buffer, which is no render target.
fn rtv_kind(dimension: D3D12_RESOURCE_DIMENSION, array: bool) -> Option<RtvKind> {
    use windows::Win32::Graphics::Direct3D12::*;
    match dimension {
        D3D12_RESOURCE_DIMENSION_TEXTURE1D => Some(if array { RtvKind::Texture1DArray } else { RtvKind::Texture1D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE2D => Some(if array { RtvKind::Texture2DArray } else { RtvKind::Texture2D }),
        D3D12_RESOURCE_DIMENSION_TEXTURE3D => Some(RtvKind::Texture3D),
        _ => None,
    }
}

/// Clears subresource range `sub` (a [`Texture::sub`]) of render target
/// `texture`, in RENDER_TARGET, to zero.
fn clear_range(list: &ID3D12GraphicsCommandList7, texture: &ID3D12Resource, sub: [u32; 6]) {
    use windows::Win32::Graphics::Direct3D12::*;
    // SAFETY: a plain query on a live resource.
    let desc = unsafe { texture.GetDesc() };
    let mips = u32::from(desc.MipLevels).max(1);
    let slices = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(desc.DepthOrArraySize).max(1) };
    let (mip_range, slice_range) = clear_ranges(mips, slices, sub);
    let count = mip_range.len() as u32 * slice_range.len() as u32;
    if count == 0 {
        return;
    }
    let Some(host) = crate::host::host() else { return };
    RTV_VIEWS.with(|views| {
        let held = views.borrow();
        let Some((heap, _)) = held.as_ref() else { return };
        // SAFETY: plain queries of a live heap and device.
        let (start, step) = unsafe {
            (heap.GetCPUDescriptorHandleForHeapStart(), host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV))
        };
        let mut slot = 0usize;
        for mip in mip_range {
            for slice in slice_range.clone() {
                let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start.ptr + slot * step as usize };
                slot += 1;
                let mut view = D3D12_RENDER_TARGET_VIEW_DESC { Format: desc.Format, ..Default::default() };
                match rtv_kind(desc.Dimension, desc.DepthOrArraySize > 1) {
                    Some(RtvKind::Texture3D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE3D;
                        view.Anonymous.Texture3D = D3D12_TEX3D_RTV { MipSlice: mip, FirstWSlice: 0, WSize: u32::MAX };
                    }
                    Some(RtvKind::Texture2DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2DARRAY;
                        view.Anonymous.Texture2DArray =
                            D3D12_TEX2D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture2D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE2D;
                        view.Anonymous.Texture2D = D3D12_TEX2D_RTV { MipSlice: mip, PlaneSlice: 0 };
                    }
                    Some(RtvKind::Texture1DArray) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1DARRAY;
                        view.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_RTV { MipSlice: mip, FirstArraySlice: slice, ArraySize: 1 };
                    }
                    Some(RtvKind::Texture1D) => {
                        view.ViewDimension = D3D12_RTV_DIMENSION_TEXTURE1D;
                        view.Anonymous.Texture1D = D3D12_TEX1D_RTV { MipSlice: mip };
                    }
                    None => return,
                }
                // SAFETY: a slot of our heap no other clear of this call
                // uses, a live resource and a view of a subresource it has.
                unsafe {
                    host.device.CreateRenderTargetView(texture, Some(&view), handle);
                    list.ClearRenderTargetView(handle, &[0.0; 4], None);
                }
            }
        }
    });
}

/// The mips and slices [`clear_range`] clears for a barrier's subresource
/// range `sub` of a texture of `mips` levels and `slices` slices: all, one
/// subresource by index (`sub[1] == 0`), or a range of each, cut to the
/// texture's.
fn clear_ranges(mips: u32, slices: u32, sub: [u32; 6]) -> (std::ops::Range<u32>, std::ops::Range<u32>) {
    if sub[0] == ALL_SUBRESOURCES {
        (0..mips, 0..slices)
    } else if sub[1] == 0 {
        let (mip, slice) = (sub[0] % mips, (sub[0] / mips) % slices);
        (mip..mip + 1, slice..slice + 1)
    } else {
        // (A count may be `u32::MAX`, all that remain: as `twin_copy_indices`.)
        (sub[0]..sub[0].saturating_add(sub[1]).min(mips), sub[2]..sub[2].saturating_add(sub[3].max(1)).min(slices))
    }
}

/// A legacy transition of the title's (`ResourceBarrier`) of title texture
/// `resource` from state `before` to `after`, of one subresource or all
/// (`u32::MAX`): the texture barrier between the layouts the specification
/// gives the two states, with every access either holds, recorded as a
/// title entry is ([`title_groups`]). A title texture is driven by
/// enhanced barriers alone.
pub(crate) fn title_transition(list: &HostList, resource: usize, subresource: u32, before: u32, after: u32) {
    let record = TextureRecord {
        sync: [SYNC_ALL, SYNC_ALL],
        access: [ACCESS_COMMON, ACCESS_COMMON],
        layout: [state_layout(before), state_layout(after)],
        resource,
        sub: [subresource, 0, 0, 0, 0, 0],
        flags: 0,
        _pad: 0,
    };
    let group = Group { kind: GROUP_TEXTURE, count: 1, records: std::ptr::from_ref(&record).cast() };
    title_groups(list, 1, std::ptr::from_ref(&group).cast());
}

/// The title's wait for earlier work (pipeline sync 0x420) on `list`: a
/// global barrier ALL / COMMON to ALL / COMMON.
pub(crate) fn sync_wait(list: &HostList) {
    #[cfg(feature = "diagnostics")]
    crate::passes::by(stats::SITE_SYNC);
    if list.try_defer_global_barrier(
        D3D12_BARRIER_SYNC(FULL.sync[0] as i32),
        D3D12_BARRIER_SYNC(FULL.sync[1] as i32),
        D3D12_BARRIER_ACCESS(FULL.access[0] as i32),
        D3D12_BARRIER_ACCESS(FULL.access[1] as i32),
    ) {
        #[cfg(feature = "diagnostics")]
        recorded(list, stats::SITE_SYNC);
        return;
    }
    list.noted_barrier();
    record(&list.list7, &[FULL], &[]);
    #[cfg(feature = "diagnostics")]
    recorded(list, stats::SITE_SYNC);
}

/// The title's wait for earlier work as [`sync_wait`] records it, into
/// `list`, a list of ours; the error of its cast to
/// `ID3D12GraphicsCommandList7` if that fails (the host device's lists
/// have the interface, `crate::host` `enhanced_barriers`).
pub(crate) fn sync_on(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    record(&list.cast()?, &[FULL], &[]);
    Ok(())
}

/// What `crate::barriers` keeps of a host list's draws and barrier calls
/// (`crate::host::HostList::barrier_marks`), for the list numbered `id`
/// ([`HostList::id`]): taken anew when the number is not the list's now.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
pub(crate) struct Marks {
    id: u64,
    /// A key of the target set of the list's last draw, and the barrier
    /// calls recorded since ([`drawn`]).
    targets: u64,
    since_draw: u32,
    /// Barrier calls of any kind recorded into the list ([`recorded`],
    /// [`other_barrier`]).
    calls: u64,
    /// The title's barrier calls ordering execute-indirect after them, and
    /// its syncs 0x420 ([`title_ordered_indirect`]).
    ordering: u64,
    /// The layout the title's barriers in this list last stated of each
    /// texture they named ([`stated`]): of the whole texture, or none where
    /// its last entry named a range of subresources.
    stated: std::collections::HashMap<usize, Option<u32>>,
    /// The uses in this list of textures no barrier of the list had named,
    /// each its texture, the host state the use needs and the use's place
    /// in the code: counted when the list is submitted ([`submitted`]).
    pending: Vec<(usize, u32, (&'static str, u32))>,
}

#[cfg(feature = "diagnostics")]
fn marks(list: &HostList) -> std::sync::MutexGuard<'_, Marks> {
    let mut marks = list.barrier_marks();
    let id = list.id();
    if marks.id != id {
        *marks = Marks { id, ..Default::default() };
    }
    marks
}

/// Diagnostics: the layouts a title call states of its textures are kept
/// for the list ([`Marks::stated`]), for [`used`] and
/// [`submitted`]. (A texture a call names both whole and by a range counts
/// as named by the range: the call's order between the two is not kept.)
#[cfg(feature = "diagnostics")]
fn stated(list: &HostList, read: &Read) {
    if read.told.is_empty() && read.ranged_named.is_empty() {
        return;
    }
    let mut marks = marks(list);
    for &(resource, after) in &read.told {
        marks.stated.insert(resource, Some(after));
    }
    for &resource in &read.ranged_named {
        marks.stated.insert(resource, None);
    }
}

/// The host states a texture in layout `layout` (a `D3D12_BARRIER_LAYOUT`)
/// may be used in, by the enhanced barriers specification's table of the
/// accesses each layout is compatible with: shader reads 0x40 | 0x80, depth
/// read 0x20 and write 0x10, render target 0x4, unordered access 0x8, copy
/// destination 0x400 and source 0x800, resolve destination 0x1000 and
/// source 0x2000; as the host has the title's layout ([`side`]). A layout
/// not in the table holds none.
#[cfg(feature = "diagnostics")]
fn layout_holds(layout: u32) -> u32 {
    const SHADER: u32 = 0x40 | 0x80;
    match layout {
        // COMMON; GENERIC_READ.
        0 => SHADER | 0x400 | 0x800,
        1 => SHADER | 0x800,
        // RENDER_TARGET, UNORDERED_ACCESS, DEPTH_STENCIL_WRITE and _READ,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST, RESOLVE_SOURCE and _DEST.
        2 => 0x4,
        3 => 0x8,
        4 => 0x10 | 0x20,
        5 => 0x20,
        // (GENERIC_READ on the host, [`side`].)
        6 => SHADER | 0x800,
        7 => 0x800,
        8 => 0x400,
        9 => 0x2000,
        10 => 0x1000,
        // The back buffer handed to the display: the common layout on the
        // host ([`side`]).
        31 => SHADER | 0x400 | 0x800,
        // The direct queue's COMMON, GENERIC_READ, UNORDERED_ACCESS,
        // SHADER_RESOURCE, COPY_SOURCE, COPY_DEST.
        18 => SHADER | 0x400 | 0x800 | 0x8,
        19 => SHADER | 0x800 | 0x20 | 0x2000,
        20 => 0x8,
        21 => SHADER,
        22 => 0x800,
        23 => 0x400,
        _ => 0,
    }
}

/// Diagnostics: a command of the title's in `list` uses title texture
/// `resource` in a way that needs host state `wanted` (the legacy state of
/// the use: a target, a depth target read or written, a shader's read or
/// unordered access, a copy's or resolve's side), at `at` in the code.
/// Counted by what the title's own barriers said of the texture
/// ([`stats::Moved`]): the layer records no layout change for the use, so
/// the layout the title states must hold it. With a barrier of the texture
/// in the list already, by that; else when the list is submitted
/// ([`submitted`]), by the barriers of the lists submitted before it: the
/// title states a list's first use of a texture in a list of its own,
/// recorded when the lists are submitted and submitted ahead of them
/// (`gctx_barrier_record_transition`'s first uses).
#[cfg(feature = "diagnostics")]
pub(crate) fn used(list: &HostList, resource: usize, wanted: u32, at: &'static std::panic::Location<'static>) {
    use stats::Moved;
    let site = (at.file(), at.line());
    let said = {
        let mut marks = marks(list);
        let Some(&said) = marks.stated.get(&resource) else {
            marks.pending.push((resource, wanted, site));
            return;
        };
        said
    };
    count_move(said, wanted, site, [Moved::Stated, Moved::Other, Moved::Ranged]);
}

/// Diagnostics: `list` is submitted, in the title's order. Its uses of
/// textures no barrier of its own had named ([`used`]) are counted
/// by what the lists submitted before it said, and what its own barriers
/// say is kept for the lists after it ([`stats::NAMED`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn submitted(list: &HostList) {
    use stats::Moved;
    let (pending, stated) = {
        let mut marks = marks(list);
        let stated: Vec<(usize, Option<u32>)> = marks.stated.iter().map(|(&r, &s)| (r, s)).collect();
        (std::mem::take(&mut marks.pending), stated)
    };
    if pending.is_empty() && stated.is_empty() {
        return;
    }
    let said: Vec<Option<Option<u32>>> = {
        let mut named = stats::NAMED.lock().unwrap_or_else(|e| e.into_inner());
        let named = named.get_or_insert_with(Default::default);
        let said = pending.iter().map(|p| named.get(&p.0).copied()).collect();
        named.extend(stated);
        said
    };
    for (&(_, wanted, site), said) in pending.iter().zip(said) {
        match said {
            Some(said) => count_move(said, wanted, site, [Moved::EarlierStated, Moved::EarlierOther, Moved::EarlierRanged]),
            None => count_move(None, wanted, site, [Moved::Never; 3]),
        }
    }
}

/// One use counted ([`stats::MOVED`]): `said`, the layout
/// the title's last barrier left the whole texture in (none: it named a
/// range), holds host state `wanted`, does not, or is none, as `classes`.
#[cfg(feature = "diagnostics")]
fn count_move(said: Option<u32>, wanted: u32, site: (&'static str, u32), classes: [stats::Moved; 3]) {
    // (The common state, no bit: held by the common layouts alone.)
    let holds = |layout: u32| {
        if wanted == 0 { matches!(layout, 0 | 18) } else { layout_holds(layout) & wanted == wanted }
    };
    let class = match said {
        Some(layout) if holds(layout) => classes[0],
        Some(layout) => {
            let mut other = stats::MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner());
            *other.get_or_insert_with(Default::default).entry((layout, wanted)).or_insert(0) += 1;
            classes[1]
        }
        None => classes[2],
    };
    let mut moved = stats::MOVED.lock().unwrap_or_else(|e| e.into_inner());
    moved.get_or_insert_with(Default::default).entry(site).or_insert([0; 7])[class as usize] += 1;
}

/// A host barrier call of site `site` was recorded into `list`.
#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(list: &HostList, site: usize) {
    stats::add(site, 1);
    let mut marks = marks(list);
    marks.since_draw += 1;
    marks.calls += 1;
}

/// A barrier call of no site above was recorded into `list` (the title's
/// legacy barriers): for [`epochs`] only.
#[cfg(feature = "diagnostics")]
pub(crate) fn other_barrier(list: &HostList) {
    marks(list).calls += 1;
}

/// A title barrier call with an entry ordering execute-indirect after it,
/// or a sync 0x420, was recorded into `list`: for [`epochs`].
#[cfg(feature = "diagnostics")]
pub(crate) fn title_ordered_indirect(list: &HostList) {
    marks(list).ordering += 1;
}

/// The barrier calls of any kind recorded into `list` so far, and the
/// title's calls ordering execute-indirect ([`Marks`]): what
/// `crate::draw::State`'s count of unordered views compares.
#[cfg(feature = "diagnostics")]
pub(crate) fn epochs(list: &HostList) -> (u64, u64) {
    let marks = marks(list);
    (marks.calls, marks.ordering)
}

/// A draw into the target set `targets` (a key of its handles) is
/// recorded into `list`: the barrier calls recorded since the list's last
/// draw into the same set are counted (each may end a render pass that
/// the draws could have shared).
#[cfg(feature = "diagnostics")]
pub(crate) fn drawn(list: &HostList, targets: u64) {
    let mut marks = marks(list);
    if marks.targets == targets {
        stats::add(stats::BETWEEN_DRAWS, u64::from(marks.since_draw));
    }
    marks.targets = targets;
    marks.since_draw = 0;
}

/// What orders the record of an indirect execution of the title's own
/// record on the host (counted).
#[cfg(feature = "diagnostics")]
pub(crate) enum Execution {
    /// Unclamped, the record in an unordered access range bound earlier in
    /// its host list; whether a title barrier ordering execute-indirect
    /// stands after the last such bind.
    Bound(bool),
    /// Unclamped, the record bound as a UAV nowhere earlier in its host
    /// list (written in another list, or not by a shader).
    Elsewhere,
    /// Clamped (the clamp reads the record in a shader).
    Clamped,
}

/// An indirect execution of the title's record, `first` of its host list.
#[cfg(feature = "diagnostics")]
pub(crate) fn execution(e: Execution, first: bool) {
    stats::add(
        match e {
            Execution::Bound(true) => stats::INDIRECT_BOUND_ORDERED,
            Execution::Bound(false) => stats::INDIRECT_BOUND_OPEN,
            Execution::Elsewhere => stats::INDIRECT_ELSEWHERE,
            Execution::Clamped => stats::INDIRECT_CLAMPED,
        },
        1,
    );
    if first {
        stats::add(stats::INDIRECT_FIRST, 1);
    }
}

/// A command binding an unordered access view that a command which may
/// store bound earlier in its host list, with no barrier call between
/// (`indirect`: an indirect execution), counted.
#[cfg(feature = "diagnostics")]
pub(crate) fn unordered(indirect: bool) {
    stats::add(if indirect { stats::UNORDERED_INDIRECT } else { stats::UNORDERED_OTHER }, 1);
}

/// A pipeline sync of the title's: vt+0x418 (`cache`, a cache write-back
/// or invalidate) or vt+0x420 (a wait for earlier work), counted and noted.
#[cfg(feature = "diagnostics")]
pub(crate) fn sync_seen(list: &HostList, cache: bool, flags: u32, control: u32, recorded: &str) {
    stats::add(if cache { stats::SYNC_418 } else { stats::SYNC_420 }, 1);
    list.note_op(|| {
        format!(
            "pipeline sync {} flags {flags:#x} control {control:#x}: {recorded}",
            if cache { "0x418 (caches)" } else { "0x420 (wait for earlier work)" }
        )
    });
}

#[cfg(test)]
mod coalesce_tests {
    use super::{
        ACCESS_COMMON, ACCESS_COPY_DEST, ACCESS_COPY_SOURCE, ACCESS_DEPTH_STENCIL_READ,
        ACCESS_DEPTH_STENCIL_WRITE, ACCESS_INDIRECT_ARGUMENT, ACCESS_NO_ACCESS,
        ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE, ACCESS_UNORDERED_ACCESS, FULL, Global,
        LAYOUT_COMMON, LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE, LAYOUT_DEPTH_STENCIL_READ,
        LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET,
        LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, Read, SYNC_ALL,
        SYNC_ALL_SHADING, SYNC_COMPUTE_SHADING, SYNC_COPY, SYNC_DEPTH_STENCIL, SYNC_DRAW,
        SYNC_EXECUTE_INDIRECT, SYNC_INDEX_INPUT, SYNC_NONE, SYNC_NON_PIXEL_SHADING,
        SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET, SYNC_VERTEX_SHADING, Texture, TextureMeta, WHOLE,
        AfterInList, after_side, coalesce_texture_batch, side,
    };

    #[test]
    fn duplicate_global_barriers_collapse_to_one() {
        let g = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![g; 32], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![g]);
    }

    #[test]
    fn full_barrier_subsumes_all_others() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![narrow, FULL, narrow], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![FULL]);
    }

    #[test]
    fn broader_barrier_subsumes_narrower_in_either_order() {
        let narrow = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let broad = Global {
            sync: [SYNC_COMPUTE_SHADING | SYNC_COPY, SYNC_ALL],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };

        let mut forward = Read { kept: vec![broad, narrow], ..Default::default() };
        forward.coalesce_globals();
        assert_eq!(forward.kept, vec![broad]);

        let mut reverse = Read { kept: vec![narrow, broad], ..Default::default() };
        reverse.coalesce_globals();
        assert_eq!(reverse.kept, vec![broad]);
    }

    #[test]
    fn incomparable_barriers_are_both_preserved() {
        let a = Global {
            sync: [SYNC_COPY, SYNC_COMPUTE_SHADING],
            access: [ACCESS_COPY_DEST, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_COPY_SOURCE],
        };
        let mut read = Read { kept: vec![a, b, a, b], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![a, b]);
    }

    #[test]
    fn specific_access_never_subsumes_access_common_and_widen_coalesces() {
        let specific = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let common = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        assert!(!specific.subsumes(common));
        assert!(common.subsumes(specific));

        // After widen(), an execute-indirect barrier and an already-widened one match and merge.
        let raw_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT],
        };
        let pre_widened = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE],
        };
        let mut read = Read { kept: vec![raw_indirect, pre_widened], ..Default::default() };
        read.widen();
        read.host_access();
        read.coalesce_globals();
        assert_eq!(read.kept, vec![pre_widened]);
    }

    #[test]
    fn global_coalescing_drops_sync_none_and_normalizes_sync_all() {
        let noop_both = Global {
            sync: [SYNC_NONE, SYNC_NONE],
            access: [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
        };
        let noop_before = Global {
            sync: [SYNC_NONE, SYNC_COMPUTE_SHADING],
            access: [ACCESS_NO_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let noop_after = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_NONE],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_NO_ACCESS],
        };
        let mut single = Read { kept: vec![noop_both], ..Default::default() };
        single.coalesce_globals();
        assert!(single.kept.is_empty());

        let dirty_all = Global {
            sync: [SYNC_ALL | SYNC_COPY, SYNC_ALL | SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_COMMON, ACCESS_COMMON],
        };
        let mut mixed = Read {
            kept: vec![noop_both, noop_before, dirty_all, noop_after],
            ..Default::default()
        };
        mixed.widen();
        mixed.host_access();
        mixed.coalesce_globals();
        assert_eq!(mixed.kept, vec![FULL]);
    }

    #[test]
    fn composite_sync_scopes_subsume_constituent_stages_only() {
        let all_shading = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_ALL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let pixel_and_compute = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let non_pixel = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_NON_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let with_indirect = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_EXECUTE_INDIRECT],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let with_copy = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COPY],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert!(all_shading.subsumes(pixel_and_compute));
        assert!(all_shading.subsumes(non_pixel));
        assert!(!pixel_and_compute.subsumes(all_shading));
        assert!(!all_shading.subsumes(with_indirect));
        assert!(!all_shading.subsumes(with_copy));

        let draw = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_DRAW],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let vs_ps = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_INDEX_INPUT | SYNC_VERTEX_SHADING | SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let cs = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        assert!(draw.subsumes(vs_ps));
        assert!(!draw.subsumes(cs));
        assert!(!draw.subsumes(with_indirect));

        let mut read = Read {
            kept: vec![pixel_and_compute, non_pixel, all_shading],
            ..Default::default()
        };
        read.coalesce_globals();
        assert_eq!(read.kept, vec![all_shading]);
    }

    #[test]
    fn compatible_globals_merge_accesses_and_factor_syncs_without_invalid_pairs() {
        const ACCESS_CONSTANT_BUFFER: u32 = 0x2;

        // 1. Exact bipartite sync factoring followed by same-sync access union.
        let a = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let b = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_VERTEX_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let c = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING | SYNC_VERTEX_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER],
        };
        let mut read = Read { kept: vec![c, a, b], ..Default::default() };
        read.coalesce_globals();
        assert_eq!(
            read.kept,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING | SYNC_VERTEX_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER],
            }]
        );

        // 2. Dual factoring on SyncBefore when SyncAfter and access match.
        let d = Global {
            sync: [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let e = Global {
            sync: [SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut dual = Read { kept: vec![d, e], ..Default::default() };
        dual.coalesce_globals();
        assert_eq!(
            dual.kept,
            vec![Global {
                sync: [SYNC_COMPUTE_SHADING | SYNC_VERTEX_SHADING, SYNC_PIXEL_SHADING],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            }]
        );

        // 3. Same-sync globals whose combined access pair fails D3D12's
        //    single-layout `global_takes()` rule must NOT be merged.
        let rt = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_RENDER_TARGET, ACCESS_RENDER_TARGET],
        };
        let uav = Global {
            sync: [SYNC_ALL, SYNC_ALL],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
        };
        let mut incompatible = Read { kept: vec![rt, uav], ..Default::default() };
        incompatible.coalesce_globals();
        assert_eq!(incompatible.kept, vec![rt, uav]);
    }

    fn make_host_tex(
        resource: usize,
        sub: [u32; 6],
        title_layout: [u32; 2],
        title_access: [u32; 2],
        title_sync: [u32; 2],
        flags: u32,
        has_twin: bool,
    ) -> (Texture, TextureMeta) {
        let before = side(title_layout[0], title_access[0], title_sync[0], has_twin);
        let (after, _) =
            after_side(true, title_layout[1], title_access[1], title_sync[1], has_twin, has_twin, AfterInList::None);
        (
            Texture {
                sync: [before.2, after.2],
                access: [before.1, after.1],
                layout: [before.0, after.0],
                resource: resource as *mut core::ffi::c_void,
                sub,
                flags,
            },
            TextureMeta { raw_sync: title_sync, has_twin },
        )
    }

    #[test]
    fn pure_read_to_read_noop_texture_barriers_are_elided_safely() {
        // SHADER_RESOURCE <-> GENERIC_READ mapped by `side()` to GENERIC_READ -> GENERIC_READ
        // with the exact same single atomic read stage: 100% no-op.
        let cases = [
            (
                [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ],
                [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            ),
            (
                [LAYOUT_GENERIC_READ, LAYOUT_SHADER_RESOURCE],
                [ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE],
                [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            ),
            (
                [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
                [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                [SYNC_VERTEX_SHADING, SYNC_VERTEX_SHADING],
            ),
            (
                [LAYOUT_COPY_SOURCE, LAYOUT_COPY_SOURCE],
                [ACCESS_COPY_SOURCE, ACCESS_COPY_SOURCE],
                [SYNC_COPY, SYNC_COPY],
            ),
            (
                [LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ],
                [ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ],
                [SYNC_DEPTH_STENCIL, SYNC_DEPTH_STENCIL],
            ),
        ];
        for (layout, access, sync) in cases {
            let (t, m) = make_host_tex(0x1000, WHOLE, layout, access, sync, 0, false);
            let mut textures = vec![t];
            let mut meta = vec![m];
            coalesce_texture_batch(&mut textures, &mut meta);
            assert!(textures.is_empty(), "expected elision for {layout:?} {access:?} {sync:?}");
            assert!(meta.is_empty());
        }

        // Duplicate identical pure read-to-read no-ops collapse in Pass 1 and elide in Pass 2.
        let (t, m) = make_host_tex(
            0x1000,
            WHOLE,
            [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            0,
            false,
        );
        let mut textures = vec![t, t, t];
        let mut meta = vec![m, m, m];
        coalesce_texture_batch(&mut textures, &mut meta);
        assert!(textures.is_empty());
    }

    #[test]
    fn non_noop_texture_barriers_are_never_elided() {
        let kept_cases: [(&str, (Texture, TextureMeta)); 12] = [
            // Cross-stage read-to-read may carry a transitive execution edge.
            (
                "cross-stage PS->CS",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
                    [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_PIXEL_SHADING, SYNC_COMPUTE_SHADING],
                    0,
                    false,
                ),
            ),
            // Composite sync scope (ALL_SHADING -> ALL_SHADING) could link VS->PS.
            (
                "composite ALL_SHADING",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ],
                    [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_ALL_SHADING, SYNC_ALL_SHADING],
                    0,
                    false,
                ),
            ),
            // SYNC_ALL could wait on prior writes in any stage.
            (
                "SYNC_ALL",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
                    [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_ALL, SYNC_ALL],
                    0,
                    false,
                ),
            ),
            // AccessAfter introduces a read cache (SHADER_RESOURCE) not invalidated by DEPTH_STENCIL_READ.
            (
                "new read access cache",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_GENERIC_READ, LAYOUT_GENERIC_READ],
                    [ACCESS_DEPTH_STENCIL_READ, ACCESS_SHADER_RESOURCE],
                    [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
                    0,
                    false,
                ),
            ),
            // ACCESS_COMMON includes writes.
            (
                "ACCESS_COMMON",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_COMMON, LAYOUT_COMMON],
                    [ACCESS_COMMON, ACCESS_COMMON],
                    [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
                    0,
                    false,
                ),
            ),
            // Write-to-write UAV barrier.
            (
                "UAV->UAV",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
                    [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
                    [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
                    0,
                    false,
                ),
            ),
            // Layout transition (COPY_SOURCE -> SHADER_RESOURCE).
            (
                "COPY_SOURCE->GENERIC_READ layout transition",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_COPY_SOURCE, LAYOUT_SHADER_RESOURCE],
                    [ACCESS_COPY_SOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_COPY, SYNC_COPY],
                    0,
                    false,
                ),
            ),
            // Layout transition (COPY_DEST -> COPY_SOURCE).
            (
                "COPY_DEST->COPY_SOURCE write",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_COPY_DEST, LAYOUT_COPY_SOURCE],
                    [ACCESS_COPY_DEST, ACCESS_COPY_SOURCE],
                    [SYNC_COPY, SYNC_COPY],
                    0,
                    false,
                ),
            ),
            // Discard flag set.
            (
                "discard flag",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
                    [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
                    1,
                    false,
                ),
            ),
            // UNDEFINED layout.
            (
                "UNDEFINED->UNDEFINED",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_UNDEFINED, LAYOUT_UNDEFINED],
                    [ACCESS_NO_ACCESS, ACCESS_NO_ACCESS],
                    [SYNC_NONE, SYNC_NONE],
                    0,
                    false,
                ),
            ),
            // Depth texture with colour twin.
            (
                "depth twin",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_DEPTH_STENCIL_READ, LAYOUT_DEPTH_STENCIL_READ],
                    [ACCESS_DEPTH_STENCIL_READ, ACCESS_DEPTH_STENCIL_READ],
                    [SYNC_DEPTH_STENCIL, SYNC_DEPTH_STENCIL],
                    0,
                    true,
                ),
            ),
            // Malformed title SYNC_NONE widened to SYNC_ALL by `side()`.
            (
                "malformed SYNC_NONE",
                make_host_tex(
                    0x1000,
                    WHOLE,
                    [LAYOUT_SHADER_RESOURCE, LAYOUT_SHADER_RESOURCE],
                    [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
                    [SYNC_NONE, SYNC_NONE],
                    0,
                    false,
                ),
            ),
        ];
        for (label, (t, m)) in kept_cases {
            let mut textures = vec![t];
            let mut meta = vec![m];
            coalesce_texture_batch(&mut textures, &mut meta);
            assert_eq!(textures, vec![t], "must NOT elide: {label}");
        }
    }

    #[test]
    fn same_layout_texture_barriers_merge_only_without_intervening_overlap() {
        let sub0 = [0, 0, 0, 0, 0, 0];
        let sub1 = [1, 0, 0, 0, 0, 0];

        // 1. Two UAV->UAV barriers on (0x1000, sub0) separated by a different resource
        //    and a disjoint subresource (sub1) merge into one; another entry's PS/VS
        //    factor cleanly.
        let (uav_a, m_a) = make_host_tex(
            0x1000,
            sub0,
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            0,
            false,
        );
        let (other_res, m_other) = make_host_tex(
            0x2000,
            WHOLE,
            [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE],
            [ACCESS_RENDER_TARGET, ACCESS_SHADER_RESOURCE],
            [SYNC_RENDER_TARGET, SYNC_PIXEL_SHADING],
            0,
            false,
        );
        let (disjoint_sub, m_disjoint) = make_host_tex(
            0x1000,
            sub1,
            [LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_DEPTH_STENCIL_READ],
            [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_READ],
            [SYNC_DEPTH_STENCIL, SYNC_DEPTH_STENCIL],
            0,
            false,
        );
        let (uav_b, m_b) = make_host_tex(
            0x1000,
            sub0,
            [LAYOUT_UNORDERED_ACCESS, LAYOUT_UNORDERED_ACCESS],
            [ACCESS_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS],
            [SYNC_COMPUTE_SHADING, SYNC_PIXEL_SHADING],
            0,
            false,
        );
        let mut textures = vec![uav_a, other_res, disjoint_sub, uav_b];
        let mut meta = vec![m_a, m_other, m_disjoint, m_b];
        coalesce_texture_batch(&mut textures, &mut meta);
        assert_eq!(textures.len(), 3);
        assert_eq!(textures[0].sync, [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING | SYNC_PIXEL_SHADING]);
        assert_eq!(textures[1], other_res);
        assert_eq!(textures[2], disjoint_sub);

        // 2. An intervening overlapping barrier (WHOLE layout transition) MUST block
        //    merging the first and third entries across it, and MUST also block Pass 2
        //    from eliding a pure-read entry adjacent to an overlapping transition.
        let (read_noop, m_noop) = make_host_tex(
            0x3000,
            sub0,
            [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            0,
            false,
        );
        let (whole_transition, m_whole) = make_host_tex(
            0x3000,
            WHOLE,
            [LAYOUT_GENERIC_READ, LAYOUT_RENDER_TARGET],
            [ACCESS_SHADER_RESOURCE, ACCESS_RENDER_TARGET],
            [SYNC_PIXEL_SHADING, SYNC_RENDER_TARGET],
            0,
            false,
        );
        let mut blocked = vec![uav_a, whole_transition, uav_a];
        let mut blocked_meta = vec![m_a, m_whole, m_a];
        // Give `whole_transition` the same resource as `uav_a` so WHOLE overlaps sub0.
        blocked[1].resource = uav_a.resource;
        coalesce_texture_batch(&mut blocked, &mut blocked_meta);
        assert_eq!(blocked.len(), 3, "must not merge across intervening overlapping barrier");

        let mut adjacent_noop = vec![read_noop, whole_transition];
        let mut adjacent_meta = vec![m_noop, m_whole];
        coalesce_texture_batch(&mut adjacent_noop, &mut adjacent_meta);
        assert_eq!(
            adjacent_noop.len(),
            2,
            "must not elide read-to-read barrier adjacent to overlapping barrier on same resource"
        );
    }

    #[test]
    fn targeted_buffer_barriers_validate_spec_and_coalesce_per_resource() {
        use super::{
            ACCESS_CONSTANT_BUFFER, ACCESS_INDEX_BUFFER, ACCESS_VERTEX_BUFFER, Buffer,
            SYNC_BUILD_RTAS, SYNC_CLEAR_UAV, SYNC_RAYTRACING, buffer_side_valid,
            parse_targeted_buffer_barriers,
        };

        assert!(parse_targeted_buffer_barriers(None));
        assert!(parse_targeted_buffer_barriers(Some("1")));
        assert!(!parse_targeted_buffer_barriers(Some("0")));
        assert!(!parse_targeted_buffer_barriers(Some(" off ")));
        assert!(!parse_targeted_buffer_barriers(Some("FALSE")));

        // Valid buffer sync/access pairs on DIRECT and COMPUTE.
        assert!(buffer_side_valid(true, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS));
        assert!(buffer_side_valid(true, SYNC_VERTEX_SHADING, ACCESS_VERTEX_BUFFER));
        assert!(buffer_side_valid(true, SYNC_INDEX_INPUT, ACCESS_INDEX_BUFFER));
        assert!(buffer_side_valid(true, SYNC_ALL, ACCESS_COMMON));
        assert!(buffer_side_valid(false, SYNC_COMPUTE_SHADING, ACCESS_UNORDERED_ACCESS));
        assert!(buffer_side_valid(false, SYNC_RAYTRACING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS));
        assert!(buffer_side_valid(true, SYNC_BUILD_RTAS, ACCESS_UNORDERED_ACCESS));
        assert!(buffer_side_valid(false, SYNC_BUILD_RTAS, ACCESS_UNORDERED_ACCESS));
        assert!(buffer_side_valid(false, SYNC_BUILD_RTAS, ACCESS_SHADER_RESOURCE));
        assert!(buffer_side_valid(false, SYNC_EXECUTE_INDIRECT | SYNC_COMPUTE_SHADING, ACCESS_INDIRECT_ARGUMENT | ACCESS_SHADER_RESOURCE));

        // Reject texture-only accesses/syncs, SYNC_NONE/NO_ACCESS, dirty SYNC_ALL, and sync/access mismatches.
        assert!(!buffer_side_valid(true, SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET));
        assert!(!buffer_side_valid(true, SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE));
        assert!(!buffer_side_valid(true, SYNC_NONE, ACCESS_NO_ACCESS));
        assert!(!buffer_side_valid(true, SYNC_ALL | SYNC_COPY, ACCESS_COPY_SOURCE));
        assert!(!buffer_side_valid(true, SYNC_COPY, ACCESS_SHADER_RESOURCE));
        assert!(!buffer_side_valid(false, SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE));
        assert!(!buffer_side_valid(false, SYNC_VERTEX_SHADING, ACCESS_VERTEX_BUFFER));
        assert!(!buffer_side_valid(false, SYNC_COMPUTE_SHADING, ACCESS_VERTEX_BUFFER));

        // Coalesce duplicate/mergeable entries on the same resource while keeping distinct resources.
        let b1 = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_SHADER_RESOURCE],
            resource: 0x1000 as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        };
        let b2 = Buffer {
            sync: [SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING],
            access: [ACCESS_UNORDERED_ACCESS, ACCESS_CONSTANT_BUFFER],
            resource: 0x1000 as *mut core::ffi::c_void,
            offset: 0,
            size: u64::MAX,
        };
        let b3 = Buffer {
            resource: 0x2000 as *mut core::ffi::c_void,
            ..b1
        };
        let mut read = Read {
            buffers: vec![b1, b2, b1, b3],
            ..Default::default()
        };
        read.coalesce_buffers();
        assert_eq!(read.buffers.len(), 2);
        assert_eq!(read.buffers[0].resource, 0x1000 as *mut core::ffi::c_void);
        assert_eq!(read.buffers[0].access[1], ACCESS_SHADER_RESOURCE | ACCESS_CONSTANT_BUFFER);
        assert_eq!(read.buffers[1], b3);

        // A kept global barrier subsuming a buffer barrier drops the redundant buffer barrier.
        let mut covered = Read {
            kept: vec![FULL],
            buffers: vec![b1, b3],
            ..Default::default()
        };
        covered.coalesce_buffers();
        assert!(covered.buffers.is_empty());
    }

    #[test]
    fn compute_queue_barrier_sanitization_removes_all_graphics_bits_and_direct_layouts() {
        use super::{
            ACCESS_INDEX_BUFFER, ACCESS_RESOLVE_DEST, ACCESS_SHADING_RATE_SOURCE,
            ACCESS_VERTEX_BUFFER, LAYOUT_DIRECT_COMMON, LAYOUT_DIRECT_COPY_DEST,
            LAYOUT_DIRECT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ,
            LAYOUT_DIRECT_SHADER_RESOURCE, LAYOUT_DIRECT_UNORDERED_ACCESS, SYNC_BUILD_RTAS,
            SYNC_RAYTRACING, SYNC_RESOLVE, remap_direct_layout, remap_direct_layout_for,
            sanitize_compute_access, sanitize_compute_pair, sanitize_compute_sync, side_for,
        };

        assert_eq!(sanitize_compute_sync(SYNC_NONE), SYNC_NONE);
        assert_eq!(sanitize_compute_sync(SYNC_ALL | SYNC_PIXEL_SHADING), SYNC_ALL);
        assert_eq!(sanitize_compute_sync(SYNC_ALL_SHADING), SYNC_COMPUTE_SHADING | SYNC_RAYTRACING);
        assert_eq!(
            sanitize_compute_sync(SYNC_NON_PIXEL_SHADING | SYNC_COPY),
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY
        );
        for gfx in [
            SYNC_DRAW,
            SYNC_INDEX_INPUT,
            SYNC_VERTEX_SHADING,
            SYNC_PIXEL_SHADING,
            SYNC_DEPTH_STENCIL,
            SYNC_RENDER_TARGET,
            SYNC_RESOLVE,
        ] {
            assert_eq!(sanitize_compute_sync(gfx), SYNC_ALL, "pure graphics sync {gfx:#x} must promote to SYNC_ALL");
        }
        assert_eq!(sanitize_compute_sync(SYNC_PIXEL_SHADING | SYNC_COMPUTE_SHADING), SYNC_COMPUTE_SHADING);

        assert_eq!(sanitize_compute_access(ACCESS_COMMON), ACCESS_COMMON);
        assert_eq!(sanitize_compute_access(ACCESS_NO_ACCESS), ACCESS_NO_ACCESS);
        for gfx in [
            ACCESS_VERTEX_BUFFER,
            ACCESS_INDEX_BUFFER,
            ACCESS_RENDER_TARGET,
            ACCESS_DEPTH_STENCIL_WRITE,
            ACCESS_DEPTH_STENCIL_READ,
            ACCESS_RESOLVE_DEST,
            ACCESS_SHADING_RATE_SOURCE,
        ] {
            assert_eq!(
                sanitize_compute_access(gfx),
                ACCESS_COMMON,
                "pure graphics access {gfx:#x} must promote to ACCESS_COMMON"
            );
        }
        assert_eq!(
            sanitize_compute_access(ACCESS_SHADER_RESOURCE | ACCESS_DEPTH_STENCIL_READ),
            ACCESS_SHADER_RESOURCE
        );

        // Stripping PIXEL_SHADING from (PIXEL_SHADING | COPY, SHADER_RESOURCE | COPY_SOURCE)
        // must re-add COMPUTE_SHADING so SHADER_RESOURCE remains sync-compatible.
        assert_eq!(
            sanitize_compute_pair(SYNC_PIXEL_SHADING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE),
            (SYNC_COPY | SYNC_COMPUTE_SHADING, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE)
        );
        // RTAS scratch barrier (SYNC_BUILD_RTAS, ACCESS_UNORDERED_ACCESS) stays tightly scoped on COMPUTE.
        assert_eq!(
            sanitize_compute_pair(SYNC_BUILD_RTAS, ACCESS_UNORDERED_ACCESS),
            (SYNC_BUILD_RTAS, ACCESS_UNORDERED_ACCESS)
        );
        assert_eq!(sanitize_compute_pair(SYNC_NONE, ACCESS_NO_ACCESS), (SYNC_NONE, ACCESS_NO_ACCESS));

        // Direct-queue layouts 18..=23 remap to queue-agnostic equivalents.
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_COMMON), LAYOUT_COMMON);
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_GENERIC_READ), LAYOUT_GENERIC_READ);
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_UNORDERED_ACCESS), LAYOUT_UNORDERED_ACCESS);
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_SHADER_RESOURCE), LAYOUT_SHADER_RESOURCE);
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_COPY_SOURCE), LAYOUT_COPY_SOURCE);
        assert_eq!(remap_direct_layout(LAYOUT_DIRECT_COPY_DEST), LAYOUT_COPY_DEST);

        // `remap_direct_layout_for` preserves LAYOUT_DIRECT_GENERIC_READ (19) on DIRECT
        // ONLY for depth-stencil / direct-only-read textures, remapping 19 -> 1 on both
        // DIRECT and COMPUTE for non-depth textures so both queues agree on layout.
        assert_eq!(remap_direct_layout_for(true, true, LAYOUT_DIRECT_GENERIC_READ), LAYOUT_DIRECT_GENERIC_READ);
        assert_eq!(remap_direct_layout_for(true, false, LAYOUT_DIRECT_GENERIC_READ), LAYOUT_GENERIC_READ);
        assert_eq!(remap_direct_layout_for(false, true, LAYOUT_DIRECT_GENERIC_READ), LAYOUT_GENERIC_READ);
        assert_eq!(remap_direct_layout_for(false, false, LAYOUT_DIRECT_GENERIC_READ), LAYOUT_GENERIC_READ);
        assert_eq!(remap_direct_layout_for(true, true, LAYOUT_DIRECT_SHADER_RESOURCE), LAYOUT_SHADER_RESOURCE);
        assert_eq!(remap_direct_layout_for(true, false, LAYOUT_DIRECT_COMMON), LAYOUT_COMMON);

        // `side_for(false, ...)` remaps LAYOUT_DIRECT_SHADER_RESOURCE -> LAYOUT_GENERIC_READ
        // with compute-legal syncs only.
        assert_eq!(
            side_for(false, LAYOUT_DIRECT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, SYNC_ALL_SHADING, false, false),
            (
                LAYOUT_GENERIC_READ,
                ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE,
                SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY,
            )
        );
    }

    #[test]
    fn coalescing_elides_noop_texture_barriers_together_with_says_entries() {
        let sub0 = [0, 1, 0, 1, 0, 1];
        let (noop, meta) = make_host_tex(
            0x4000,
            sub0,
            [LAYOUT_SHADER_RESOURCE, LAYOUT_GENERIC_READ],
            [ACCESS_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE],
            [SYNC_PIXEL_SHADING, SYNC_PIXEL_SHADING],
            0,
            false,
        );
        let mut read = Read {
            textures: vec![noop],
            texture_meta: vec![meta],
            says: vec![(0, false, false)],
            ..Default::default()
        };
        read.coalesce_textures();
        assert!(read.textures.is_empty());
        assert!(read.says.is_empty());
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) mod stats {
    use std::collections::HashMap;
    use std::sync::Mutex;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    use super::Global;

    pub(crate) const CALLS: usize = 0;
    pub(crate) const BUFFER_ENTRIES: usize = 1;
    pub(crate) const TEXTURE_ENTRIES: usize = 2;
    pub(crate) const PASSED: usize = 3;
    pub(crate) const DROPPED_BEFORE: usize = 4;
    pub(crate) const DROPPED_AFTER: usize = 5;
    pub(crate) const EMPTY_CALLS: usize = 6;
    pub(crate) const UNKNOWN_GROUPS: usize = 7;
    pub(crate) const UNKNOWN_VALUES: usize = 8;
    pub(crate) const CALLS_ORDERING_INDIRECT: usize = 9;
    pub(crate) const INDIRECT_FIRST: usize = 10;
    pub(crate) const INDIRECT_BOUND_ORDERED: usize = 11;
    pub(crate) const INDIRECT_BOUND_OPEN: usize = 12;
    pub(crate) const INDIRECT_ELSEWHERE: usize = 13;
    pub(crate) const INDIRECT_CLAMPED: usize = 14;
    pub(crate) const SITE_TITLE: usize = 15;
    pub(crate) const SITE_COPY_BEFORE: usize = 16;
    pub(crate) const SITE_COPY_BETWEEN: usize = 17;
    pub(crate) const SITE_COPY_AFTER: usize = 18;
    pub(crate) const SITE_DUMP: usize = 19;
    pub(crate) const SITE_SYNC: usize = 20;
    pub(crate) const BETWEEN_DRAWS: usize = 21;
    pub(crate) const SYNC_418: usize = 22;
    pub(crate) const SYNC_420: usize = 23;
    pub(crate) const SITE_CLAMP_AFTER: usize = 24;
    pub(crate) const UNORDERED_INDIRECT: usize = 25;
    pub(crate) const UNORDERED_OTHER: usize = 26;
    pub(crate) const ANY_ACCESS: usize = 27;
    pub(crate) const TEXTURES_PASSED: usize = 28;
    pub(crate) const TEXTURES_REFUSED: usize = 29;
    pub(crate) const BRACKETS: usize = 30;
    pub(crate) const TWINS_IN: usize = 31;
    pub(crate) const TWINS_OUT: usize = 32;
    pub(crate) const TWINS_NOT: usize = 33;
    pub(crate) const SITE_STRUCTURE_COPY_BEFORE: usize = 34;
    pub(crate) const SITE_STRUCTURE_COPY_AFTER: usize = 35;
    const COUNTERS: usize = 36;

    static COUNT: [AtomicU64; COUNTERS] = [const { AtomicU64::new(0) }; COUNTERS];
    /// Entries by their four values (all read, kept or not).
    pub(crate) static PAIRS: Mutex<Option<HashMap<Global, u64>>> = Mutex::new(None);
    /// Buffer entries by the object they name.
    pub(crate) static OBJECTS: Mutex<Option<HashMap<usize, u64>>> = Mutex::new(None);

    pub(crate) fn add(c: usize, n: u64) {
        COUNT[c].fetch_add(n, Relaxed);
    }

    /// What the title's barriers said of a texture a command of the
    /// title's uses (`super::used`). The last one in the same list: left the
    /// whole texture in a layout that holds the use; in one that does not;
    /// named a range of its subresources. With none in the list yet, the
    /// last one of the lists submitted before it (`super::submitted`), the
    /// same three. Or no barrier of the title's in a list submitted before
    /// named the texture.
    #[derive(Clone, Copy)]
    pub(crate) enum Moved {
        Stated = 0,
        Other = 1,
        Ranged = 2,
        EarlierStated = 3,
        EarlierOther = 4,
        EarlierRanged = 5,
        Never = 6,
    }
    /// The uses by their place in the code and [`Moved`].
    pub(crate) static MOVED: Mutex<Option<HashMap<(&'static str, u32), [u64; 7]>>> = Mutex::new(None);
    /// Those of [`Moved::Other`] and [`Moved::EarlierOther`] by the
    /// title's layout and the host state the use needs.
    pub(crate) static MOVED_OTHER: Mutex<Option<HashMap<(u32, u32), u64>>> = Mutex::new(None);
    /// The textures a title barrier named in a list submitted so far, each
    /// with the layout the last one left the whole of it in (none: it named
    /// a range), in the order of submission. By the resource object's
    /// address: one made again at an address has what was said of the one
    /// before.
    pub(crate) static NAMED: Mutex<Option<HashMap<usize, Option<u32>>>> = Mutex::new(None);

    /// The barrier lines of the diagnostics report, per frame.
    pub(crate) fn report(frames: f64) {
        let c: Vec<f64> = COUNT.iter().map(|a| a.swap(0, Relaxed) as f64 / frames).collect();
        let pairs = PAIRS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let objects = OBJECTS.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
        let mut objects: Vec<(usize, u64)> = objects.into_iter().collect();
        objects.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let most = objects.first().map_or_else(
            || "none".to_owned(),
            |&(object, n)| {
                let size = crate::resource::buffer_bytes(object as crate::object::This)
                    .map_or_else(|| "not a title buffer now".to_owned(), |(_, size)| format!("{size:#x} bytes"));
                format!("{:.1} name the most-named object {object:#x} ({size})", n as f64 / frames)
            },
        );
        let others: u64 = objects.iter().skip(1).map(|&(_, n)| n).sum();
        tracing::debug!(
            "  title barriers per frame: {:.1} calls ({:.1} with nothing passed to the host, {:.1} with an entry \
             ordering execute-indirect after it); entries {:.1} buffer, {:.1} texture; of the buffer entries {:.1} \
             kept as global barriers ({:.1} of them given any access, their pair being none a global barrier takes), \
             dropped {:.1} with SyncBefore NONE and {:.1} with SyncAfter NONE; of the texture entries {:.1} passed as \
             texture barriers on their host textures and {:.1} not (the host refused the texture; must be 0); {:.1} \
             groups of an unknown type or count and {:.1} entries with a value outside the title's mappings, each \
             made a full barrier; of the buffer entries {most}, {:.1} name {} other objects",
            c[CALLS],
            c[EMPTY_CALLS],
            c[CALLS_ORDERING_INDIRECT],
            c[BUFFER_ENTRIES],
            c[TEXTURE_ENTRIES],
            c[PASSED],
            c[ANY_ACCESS],
            c[DROPPED_BEFORE],
            c[DROPPED_AFTER],
            c[TEXTURES_PASSED],
            c[TEXTURES_REFUSED],
            c[UNKNOWN_GROUPS],
            c[UNKNOWN_VALUES],
            others as f64 / frames,
            objects.len().saturating_sub(1),
        );
        tracing::debug!(
            "  the layer's own on title textures per frame: {:.1} subresource ranges taken to a copy layout and back at \
             a submission (uploads, the copy back, the capture, the present); at the title's barriers of depth \
             textures with a colour twin, {:.1} twins given what the depth texture holds (entering UNORDERED_ACCESS) \
             and {:.1} depth textures what the twin holds (leaving it), {:.1} not given (a range of a depth texture \
             with a stencil plane; must be 0)",
            c[BRACKETS],
            c[TWINS_IN],
            c[TWINS_OUT],
            c[TWINS_NOT],
        );
        {
            let moved = MOVED.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let other = MOVED_OTHER.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
            let mut sites: Vec<((&'static str, u32), [u64; 7])> = moved.into_iter().collect();
            sites.sort_by_key(|(_, n)| std::cmp::Reverse(n.iter().sum::<u64>()));
            let mut all = [0u64; 7];
            for (_, n) in &sites {
                for (a, n) in all.iter_mut().zip(n) {
                    *a += n;
                }
            }
            let per = |n: u64| n as f64 / frames;
            let row = |n: &[u64; 7]| {
                let n: Vec<String> = n.iter().map(|&n| format!("{:.1}", per(n))).collect();
                n.join(" / ")
            };
            let by_site: Vec<String> = sites
                .iter()
                .take(16)
                .map(|((file, line), n)| format!("{}:{line} {}", file.rsplit(['/', '\\']).next().unwrap_or(file), row(n)))
                .collect();
            let mut other: Vec<((u32, u32), u64)> = other.into_iter().collect();
            other.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
            let other: Vec<String> = other
                .iter()
                .take(8)
                .map(|((layout, wanted), n)| {
                    format!("layout {} for state {wanted:#x} {:.1}", super::layout_name(*layout), per(*n))
                })
                .collect();
            tracing::debug!(
                "  uses of title textures by the title's commands per frame (once a list and texture and kind of use), by \
                 what the title's barriers said of the texture (its last one in the same list left the whole texture \
                 in a layout that holds the use / in one that does not / named a range of it / none in the list yet, \
                 and the last one of the lists submitted before it left it in a layout that holds the use / in one \
                 that does not / named a range of it / no title barrier submitted before named it: a texture the \
                 title does not track, in the common layout): {} in all; by the use's place in the code: {}; those \
                 in a layout that does not hold the use (must be none): {}",
                row(&all),
                by_site.join("; "),
                if other.is_empty() { "none".to_owned() } else { other.join(", ") },
            );
        }
        let mut pairs: Vec<(Global, u64)> = pairs.into_iter().collect();
        pairs.sort_by_key(|&(_, n)| std::cmp::Reverse(n));
        let all = pairs.len();
        let top: Vec<String> =
            pairs.iter().take(10).map(|(g, n)| format!("{} {:.1}", g.text(), *n as f64 / frames)).collect();
        tracing::debug!(
            "  title barrier entries per frame by their values, the ten most frequent of {all}: {}",
            top.join(", ")
        );
        tracing::debug!(
            "  indirect executions of the title's own record per frame, by what orders the record: {:.1} unclamped \
             with the record in a UAV range bound earlier in its host list, {:.1} of them with a title barrier \
             ordering execute-indirect after the last such bind and {:.1} with none; {:.1} unclamped with the record \
             bound as a UAV nowhere earlier in its host list (written in another list or not by a shader: the dump's \
             scan places them); {:.1} clamped; {:.1} the first of their host list",
            c[INDIRECT_BOUND_ORDERED] + c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_BOUND_ORDERED],
            c[INDIRECT_BOUND_OPEN],
            c[INDIRECT_ELSEWHERE],
            c[INDIRECT_CLAMPED],
            c[INDIRECT_FIRST],
        );
        tracing::debug!(
            "  commands per frame binding an unordered access view that a command which may store bound earlier in \
             the same host list, with no barrier call between: {:.1} indirect executions, {:.1} draws and dispatches \
             (views: textures by resource, buffers by title range, root views by address and set size, a table \
             entry's first view; views a program picks from the heap by index are not seen)",
            c[UNORDERED_INDIRECT],
            c[UNORDERED_OTHER],
        );
        tracing::debug!(
            "  host barrier calls per frame by site: {:.1} for the title's groups, {:.1} before, {:.1} between and \
             {:.1} after copies on the card, {:.1} before and {:.1} after copies of ray-tracing structures, {:.1} \
             before the dump's copies, {:.1} for pipeline syncs, {:.1} after a clamp; {:.1} of these between \
             two draws of one target set in a host list (an upper bound on the render passes they end); pipeline \
             syncs seen: {:.1} 0x420, {:.1} 0x418",
            c[SITE_TITLE],
            c[SITE_COPY_BEFORE],
            c[SITE_COPY_BETWEEN],
            c[SITE_COPY_AFTER],
            c[SITE_STRUCTURE_COPY_BEFORE],
            c[SITE_STRUCTURE_COPY_AFTER],
            c[SITE_DUMP],
            c[SITE_SYNC],
            c[SITE_CLAMP_AFTER],
            c[BETWEEN_DRAWS],
            c[SYNC_420],
            c[SYNC_418],
        );
    }
}

#[cfg(test)]
mod scope_hardware_test;

#[cfg(test)]
mod tests {
    use super::*;

    /// The clears of a barrier's range: each named subresource once (each
    /// takes its own view slot in [`clear_range`], in this order), for all, one
    /// by index, and a range of mips and slices of an array.
    #[test]
    fn each_subresource_of_a_range_is_cleared_once() {
        let pairs = |(m, s): (std::ops::Range<u32>, std::ops::Range<u32>)| {
            m.flat_map(move |mip| s.clone().map(move |slice| (mip, slice))).collect::<Vec<_>>()
        };
        let all = pairs(clear_ranges(4, 3, [ALL_SUBRESOURCES, 0, 0, 0, 0, 0]));
        assert_eq!(all.len(), 12);
        let mut unique = all.clone();
        unique.sort_unstable();
        unique.dedup();
        assert_eq!(unique.len(), 12, "a subresource cleared twice: {all:?}");
        // Subresource 5 of 4 mips: mip 1 of slice 1.
        assert_eq!(pairs(clear_ranges(4, 3, [5, 0, 0, 0, 0, 0])), [(1, 1)]);
        // Mips 1-2 of slices 0-2, and a range cut to the texture's.
        assert_eq!(pairs(clear_ranges(4, 3, [1, 2, 0, 3, 0, 0])), [(1, 0), (1, 1), (1, 2), (2, 0), (2, 1), (2, 2)]);
        assert_eq!(pairs(clear_ranges(4, 3, [3, 5, 2, 9, 0, 0])), [(3, 2)]);
    }

    /// A range's counts may name all that remain: neither runs past its
    /// type nor names nothing.
    #[test]
    fn a_range_of_all_that_remains_is_cut_to_the_texture() {
        assert_eq!(clear_ranges(4, 3, [1, u32::MAX, 2, u32::MAX, 0, 1]), (1..4, 2..3));
    }

    /// Which entries give a pooled texture zeros, and how: those that
    /// discard it into a layout its shaders read it in, or read and write
    /// it in. The others are told apart for the count.
    #[test]
    fn a_pooled_texture_discarded_for_shaders_is_given_zeros() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL as DEPTH, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET as TARGET,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS as UNORDERED, D3D12_RESOURCE_FLAG_NONE as NONE,
        };
        const R11G11B10: u32 = 26;
        const RGBA8_TYPELESS: u32 = 27;
        let u = LAYOUT_UNDEFINED;
        for to in [
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_DIRECT_UNORDERED_ACCESS,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_COPY_SOURCE,
            LAYOUT_DIRECT_GENERIC_READ,
        ] {
            let taken = |flags, made, format, samples| taken([u, to], flags, made, format, samples);
            assert_eq!(taken(1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Cleared), "layout {to}");
            assert_eq!(taken(1, UNORDERED, R11G11B10, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Copied), "layout {to}");
            assert_eq!(taken(1, TARGET | UNORDERED, RGBA8_TYPELESS, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(0, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Kept), "layout {to}");
            assert_eq!(taken(1, TARGET, R11G11B10, 4), Some(Taken::Samples), "layout {to}");
            assert_eq!(taken(1, DEPTH, 40, 1), Some(Taken::Other), "layout {to}");
            assert_eq!(taken(1, NONE, R11G11B10, 1), Some(Taken::Other), "layout {to}");
        }
        for to in [LAYOUT_RENDER_TARGET, LAYOUT_DEPTH_STENCIL_WRITE, LAYOUT_COPY_DEST, LAYOUT_RESOLVE_DEST] {
            assert_eq!(taken([u, to], 1, TARGET | UNORDERED, R11G11B10, 1), Some(Taken::Written), "layout {to}");
        }
        // Not taken into use: it was before, or is let go.
        assert_eq!(taken([LAYOUT_RENDER_TARGET, LAYOUT_UNORDERED_ACCESS], 1, TARGET, R11G11B10, 1), None);
        assert_eq!(taken([LAYOUT_SHADER_RESOURCE, u], 1, TARGET, R11G11B10, 1), None);
        // The host's own constants for the clear's barriers (D3D12's).
        assert_eq!((SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET), (0x40, 0x8));
    }

    #[test]
    fn structure_copy_waits_name_the_copy_stage() {
        use windows::Win32::Graphics::Direct3D12::{
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ,
            D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE,
            D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE,
            D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE,
        };
        assert_eq!(SYNC_BUILD_RTAS, D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
        assert_eq!(SYNC_COPY_RTAS, D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32);
        assert_eq!(ACCESS_RTAS_READ, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ.0 as u32);
        assert_eq!(ACCESS_RTAS_WRITE, D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0 as u32);

        // Before: earlier structure builds and copies, then the copy's read.
        let before = Wait::StructureCopyBefore.global();
        assert_eq!(before.sync[0] & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS), SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(before.sync[1], SYNC_COPY_RTAS);
        assert_eq!(before.access, [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ]);

        // After: the copy's write, then shading/raytracing and subsequent RTAS builds/copies.
        let after = Wait::StructureCopyAfter.global();
        assert_eq!(after.sync[0], SYNC_COPY_RTAS | SYNC_BUILD_RTAS);
        assert_eq!(after.sync[1], SYNC_ALL_SHADING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS);
        assert_eq!(after.access, [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ | ACCESS_RTAS_WRITE]);
        assert!(after.global_takes());

        // Compute queue variant must strip ALL_SHADING into COMPUTE_SHADING | RAYTRACING
        // and contain only compute-legal sync/access bits.
        let after_compute = Wait::StructureCopyAfter.global_for(false);
        assert_eq!(after_compute.sync[0], SYNC_COPY_RTAS | SYNC_BUILD_RTAS);
        assert_eq!(
            after_compute.sync[1],
            SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_BUILD_RTAS | SYNC_COPY_RTAS
        );
        assert_eq!(after_compute.access, [ACCESS_RTAS_WRITE, ACCESS_RTAS_READ | ACCESS_RTAS_WRITE]);
        assert_eq!(after_compute.sync[0] & !COMPUTE_SYNC_MASK, 0);
        assert_eq!(after_compute.sync[1] & !COMPUTE_SYNC_MASK, 0);
        assert_eq!(after_compute.access[0] & !COMPUTE_ACCESS_MASK, 0);
        assert_eq!(after_compute.access[1] & !COMPUTE_ACCESS_MASK, 0);
        assert!(after_compute.global_takes());
    }

    #[test]
    fn unique_buffer_resolution_accepts_non_aliased_and_rejects_aliased_buffers() {
        let span = (0x20_0000u64, 0x20_4000u64);
        let disjoint_fed = Some((0x80_0000u64, 0x90_0000u64));
        let overlapping_fed = Some((0x20_2000u64, 0x30_0000u64));

        // 1. GPU-owned wcheap / ownedslab buffer (not in alias pool): resolves uniquely.
        assert!(cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            true, // pool_may_alias is irrelevant outside alias pool
            true,
        ));

        // 2. GPU-owned alias-pool buffer resolves when pool sharing is off,
        //    and MUST fall back (false) when pool sharing/aliasing may be active.
        assert!(cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            true,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            true,
            true,
            true,
        ));

        // 3. GPU-owned buffer overlapping a bufobj or only partially owned falls back.
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            true,
            false,
            false,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            false,
            true,
            false,
            false,
            false,
            false,
            false,
            true,
        ));

        // 4. Uploaded bufobj buffer resolves when exact in-class and disjoint from owned/taken/fed.
        assert!(cached_buffer_is_unique(
            CachedShadowClass::UploadedBufObj,
            span,
            span,
            false,
            disjoint_fed,
            false,
            false,
            false,
            true,
            true,
            false,
            false,
            true,
        ));
        // Overlaps GPU-owned or taken region -> fallback.
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::UploadedBufObj,
            span,
            span,
            false,
            disjoint_fed,
            false,
            true,
            false,
            true,
            true,
            false,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::UploadedBufObj,
            span,
            span,
            false,
            disjoint_fed,
            false,
            false,
            true,
            true,
            true,
            false,
            false,
            true,
        ));
        // Not exact/in-class -> fallback.
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::UploadedBufObj,
            span,
            span,
            false,
            disjoint_fed,
            false,
            false,
            false,
            true,
            false,
            false,
            false,
            true,
        ));

        // 5. Common aliasing / staleness rejections: pieces, heapfeed intersection,
        //    mismatched shadow span, evicted shadow, or mirrored/other class.
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            true,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            overlapping_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            (span.0, span.1 + 0x1000),
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            true,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Owned,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            false,
        ));
        assert!(!cached_buffer_is_unique(
            CachedShadowClass::Other,
            span,
            span,
            false,
            disjoint_fed,
            true,
            true,
            false,
            false,
            false,
            false,
            false,
            true,
        ));
    }

    #[test]
    fn sync_none_is_kept_only_with_no_access() {
        let cases = [
            (LAYOUT_SHADER_RESOURCE, ACCESS_SHADER_RESOURCE, false),
            (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, true),
            (LAYOUT_COPY_DEST, ACCESS_COPY_DEST, false),
            (LAYOUT_RENDER_TARGET, ACCESS_COMMON, false),
        ];
        for (layout, access, depth_unordered) in cases {
            let (_, actual_access, sync) = side(layout, access, SYNC_NONE, depth_unordered);
            assert_ne!(actual_access, ACCESS_NO_ACCESS);
            assert_eq!(sync, SYNC_ALL);
        }

        assert_eq!(
            side(LAYOUT_SHADER_RESOURCE, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_GENERIC_READ, ACCESS_NO_ACCESS, SYNC_NONE),
        );
        assert_eq!(
            side(LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false),
            (LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE),
        );
    }

    #[test]
    fn sync_all_is_never_combined_with_other_scopes() {
        let (_, _, sync) = side(
            LAYOUT_SHADER_RESOURCE,
            ACCESS_SHADER_RESOURCE,
            SYNC_ALL | SYNC_COPY,
            false,
        );
        assert_eq!(sync, SYNC_ALL);
    }

    #[test]
    fn global_takes_rejects_non_common_layout_transitions_to_common() {
        const ACCESS_RENDER_TARGET: u32 = 0x8;
        const ACCESS_DEPTH_STENCIL_READ: u32 = 0x40;
        const ACCESS_RESOLVE_DEST: u32 = 0x1000;
        let g = |access| Global { sync: [SYNC_ALL, SYNC_ALL], access };

        assert!(!g([ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_DEPTH_STENCIL_READ, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RENDER_TARGET, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_RESOLVE_DEST, ACCESS_COMMON]).global_takes());
        assert!(!g([ACCESS_COMMON, ACCESS_COPY_SOURCE]).global_takes());

        assert!(g([ACCESS_COMMON, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_UNORDERED_ACCESS, ACCESS_COMMON]).global_takes());
        assert!(g([ACCESS_COPY_SOURCE | ACCESS_COPY_DEST, ACCESS_COMMON]).global_takes());
        assert!(g([0x2, ACCESS_COMMON]).global_takes());
    }

    #[test]
    fn host_access_rewrites_depth_stencil_write_to_common_global_barrier() {
        let mut r = Read::default();
        r.take(Global {
            sync: [SYNC_DEPTH_STENCIL, SYNC_ALL],
            access: [ACCESS_DEPTH_STENCIL_WRITE, ACCESS_COMMON],
        });
        r.host_access();
        assert_eq!(r.kept.len(), 1);
        assert_eq!(r.kept[0].sync, [SYNC_DEPTH_STENCIL, SYNC_ALL]);
        assert_eq!(r.kept[0].access, [ACCESS_COMMON, ACCESS_COMMON]);
        assert_eq!(r.any_access, 1);
    }

    #[test]
    fn copy_source_holds_only_compatible_layouts() {
        for layout in [LAYOUT_COMMON, LAYOUT_GENERIC_READ, LAYOUT_COPY_SOURCE, LAYOUT_DIRECT_GENERIC_READ] {
            assert!(holds(layout, ACCESS_COPY_SOURCE), "layout {layout} should allow COPY_SOURCE");
        }
        for layout in [
            LAYOUT_RENDER_TARGET,
            LAYOUT_UNORDERED_ACCESS,
            LAYOUT_COPY_DEST,
            LAYOUT_SHADER_RESOURCE,
            LAYOUT_UNDEFINED,
        ] {
            assert!(!holds(layout, ACCESS_COPY_SOURCE), "layout {layout} must be bracketed before COPY_SOURCE");
        }
    }

    #[test]
    fn multi_subresource_nonzero_mip_and_slice_layouts_require_copy_source_bracket() {
        // 4 mips x 3 array slices x 1 plane (12 subresources total)
        let shape = [4, 3, 1];
        let mip2_slice0 = 2; // mip 2, slice 0
        let mip1_slice2 = 1 + 2 * 4; // mip 1, slice 2 => flattened index 9

        let entries = [
            // Whole texture starts in shader resource
            (WHOLE, LAYOUT_SHADER_RESOURCE),
            // Transition mip 2, slice 0 (single-subresource index) to render target
            ([mip2_slice0, 0, 0, 0, 0, 0], LAYOUT_RENDER_TARGET),
            // Transition mips 1..3 of slices 1..3 (range) to UAV
            ([1, 2, 1, 2, 0, 1], LAYOUT_UNORDERED_ACCESS),
            // Unrelated transition on slice 0 mip 0 must not overwrite mip 2 or slice 2
            ([0, 0, 0, 0, 0, 0], LAYOUT_COPY_SOURCE),
        ];

        let rt_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip2_slice0).unwrap();
        assert_eq!(rt_layout, LAYOUT_RENDER_TARGET);
        assert!(!holds(rt_layout, ACCESS_COPY_SOURCE));

        let uav_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, mip1_slice2).unwrap();
        assert_eq!(uav_layout, LAYOUT_UNORDERED_ACCESS);
        assert!(!holds(uav_layout, ACCESS_COPY_SOURCE));

        // Mip 0, slice 0 was moved to COPY_SOURCE and needs no layout bracket
        let copy_layout = resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 0).unwrap();
        assert_eq!(copy_layout, LAYOUT_COPY_SOURCE);
        assert!(holds(copy_layout, ACCESS_COPY_SOURCE));

        // Out-of-bounds subresource returns None
        assert_eq!(resolve_subresource_layout(shape, LAYOUT_COMMON, entries, 12), None);
    }

    #[test]
    fn defined_terminal_after_side_narrows_known_layouts_and_avoids_over_splitting() {
        // Known non-COMMON layouts narrow to exact layout sync/access with terminal = false
        // so they avoid BOTH SYNC_ALL drains AND scope_cut ExecuteCommandLists over-splitting.
        let narrowed_cases = [
            (
                LAYOUT_DEPTH_STENCIL_WRITE,
                false,
                LAYOUT_DEPTH_STENCIL_WRITE,
                ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ,
                SYNC_DEPTH_STENCIL,
            ),
            (
                LAYOUT_DEPTH_STENCIL_READ,
                false,
                LAYOUT_DEPTH_STENCIL_READ,
                ACCESS_DEPTH_STENCIL_READ,
                SYNC_DEPTH_STENCIL,
            ),
            (
                LAYOUT_SHADER_RESOURCE,
                false,
                LAYOUT_GENERIC_READ,
                ACCESS_COMMON,
                SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_RESOLVE,
            ),
            (
                LAYOUT_RENDER_TARGET,
                false,
                LAYOUT_RENDER_TARGET,
                ACCESS_RENDER_TARGET,
                SYNC_RENDER_TARGET,
            ),
            (
                LAYOUT_UNORDERED_ACCESS,
                false,
                LAYOUT_UNORDERED_ACCESS,
                ACCESS_UNORDERED_ACCESS,
                SYNC_ALL_SHADING | SYNC_CLEAR_UAV,
            ),
        ];
        for (layout, depth_unordered, exp_layout, exp_access, exp_sync) in narrowed_cases {
            let (native, terminal) = after_side(
                true,
                layout,
                ACCESS_NO_ACCESS,
                SYNC_NONE,
                depth_unordered,
                depth_unordered,
                AfterInList::None,
            );
            assert_eq!(native, (exp_layout, exp_access, exp_sync));
            assert!(!terminal, "narrowed non-COMMON layout {layout} must not force scope_cut");
            let mut scope = std::collections::HashMap::new();
            assert!(!scope_cut(&mut scope, [(1, false, terminal)]));
            assert!(!scope_cut(&mut scope, [(1, false, false)]));
        }
        // Layouts that cannot be narrowed (COMMON, DIRECT_COMMON, depth-UAV mapped to COMMON)
        // stay (SYNC_NONE, ACCESS_NO_ACCESS) with terminal = true so scope_cut still splits accurately.
        for (layout, depth_unordered, exp_layout) in [
            (LAYOUT_COMMON, false, LAYOUT_COMMON),
            (LAYOUT_DIRECT_COMMON, false, LAYOUT_DIRECT_COMMON),
            (LAYOUT_UNORDERED_ACCESS, true, LAYOUT_COMMON),
        ] {
            let (native, terminal) = after_side(
                true,
                layout,
                ACCESS_NO_ACCESS,
                SYNC_NONE,
                depth_unordered,
                depth_unordered,
                AfterInList::None,
            );
            assert_eq!(native, (exp_layout, ACCESS_NO_ACCESS, SYNC_NONE));
            assert!(terminal);
            let mut scope = std::collections::HashMap::new();
            assert!(!scope_cut(&mut scope, [(1, false, terminal)]));
            assert!(!scope_cut(&mut scope, [(2, false, false)]));
            assert!(scope_cut(&mut scope, [(1, false, false)]), "terminal COMMON after-side must cut next list");
        }
        // Inbound depth-twin copy after a terminal barrier gets COPY/COPY_SOURCE while still cutting next list.
        let (native, terminal) = after_side(
            true,
            LAYOUT_UNORDERED_ACCESS,
            ACCESS_NO_ACCESS,
            SYNC_NONE,
            true,
            true,
            AfterInList::TwinInCopy,
        );
        assert_eq!(native, (LAYOUT_COMMON, ACCESS_COPY_SOURCE, SYNC_COPY));
        assert!(terminal);
        // Alias-pool copied-zeros after a terminal barrier gets narrowed layout sync/access with terminal = false.
        let (native, terminal) = after_side(
            true,
            LAYOUT_UNORDERED_ACCESS,
            ACCESS_NO_ACCESS,
            SYNC_NONE,
            false,
            false,
            AfterInList::CopiedZeros,
        );
        assert_eq!(native, (LAYOUT_UNORDERED_ACCESS, ACCESS_UNORDERED_ACCESS, SYNC_ALL_SHADING | SYNC_CLEAR_UAV));
        assert!(!terminal);
    }

    #[test]
    fn undefined_discard_and_nonterminal_after_sides_stay_intact() {
        assert_eq!(
            after_side(true, LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false, false, AfterInList::None),
            ((LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE), true),
        );
        assert_eq!(
            after_side(true, LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE, false, false, AfterInList::TwinInCopy),
            ((LAYOUT_UNDEFINED, ACCESS_NO_ACCESS, SYNC_NONE), true),
        );
        assert_eq!(
            after_side(
                true,
                LAYOUT_DEPTH_STENCIL_WRITE,
                ACCESS_DEPTH_STENCIL_WRITE,
                SYNC_DEPTH_STENCIL,
                true,
                false,
                AfterInList::None
            ),
            ((LAYOUT_DEPTH_STENCIL_WRITE, ACCESS_DEPTH_STENCIL_WRITE, SYNC_DEPTH_STENCIL), false),
        );
        // A malformed NONE with a real access was already normalized by `side`.
        assert_eq!(
            after_side(true, LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_NONE, false, false, AfterInList::None),
            ((LAYOUT_COMMON, ACCESS_UNORDERED_ACCESS, SYNC_ALL), false),
        );
        // On a COMPUTE list, direct-only layouts cannot be narrowed, so keep SYNC_NONE + terminal = true.
        assert_eq!(
            after_side(false, LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, SYNC_NONE, false, false, AfterInList::None),
            ((LAYOUT_RENDER_TARGET, ACCESS_NO_ACCESS, SYNC_NONE), true),
        );
    }

    #[test]
    fn layout_sync_access_maps_known_layouts_without_sync_all() {
        assert_eq!(layout_sync_access(true, LAYOUT_UNDEFINED), (SYNC_NONE, ACCESS_NO_ACCESS));
        assert_eq!(layout_sync_access(true, LAYOUT_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(true, LAYOUT_DIRECT_COMMON), (SYNC_ALL, ACCESS_COMMON));
        assert_eq!(layout_sync_access(true, LAYOUT_RENDER_TARGET), (SYNC_RENDER_TARGET, ACCESS_RENDER_TARGET));
        assert_eq!(
            layout_sync_access(true, LAYOUT_DEPTH_STENCIL_WRITE),
            (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_WRITE | ACCESS_DEPTH_STENCIL_READ),
        );
        assert_eq!(layout_sync_access(true, LAYOUT_DEPTH_STENCIL_READ), (SYNC_DEPTH_STENCIL, ACCESS_DEPTH_STENCIL_READ));
        assert_eq!(
            layout_sync_access(true, LAYOUT_UNORDERED_ACCESS),
            (SYNC_ALL_SHADING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        );
        assert_eq!(
            layout_sync_access(false, LAYOUT_UNORDERED_ACCESS),
            (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_CLEAR_UAV, ACCESS_UNORDERED_ACCESS),
        );
        assert_eq!(layout_sync_access(true, LAYOUT_SHADER_RESOURCE), (SYNC_ALL_SHADING, ACCESS_SHADER_RESOURCE));
        assert_eq!(layout_sync_access(true, LAYOUT_COPY_SOURCE), (SYNC_COPY, ACCESS_COPY_SOURCE));
        assert_eq!(layout_sync_access(true, LAYOUT_COPY_DEST), (SYNC_COPY, ACCESS_COPY_DEST));
        assert_eq!(
            layout_sync_access(true, LAYOUT_GENERIC_READ),
            (SYNC_ALL_SHADING | SYNC_COPY | SYNC_DEPTH_STENCIL | SYNC_RESOLVE, ACCESS_COMMON),
        );
        assert_eq!(
            layout_sync_access(false, LAYOUT_GENERIC_READ),
            (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY, ACCESS_SHADER_RESOURCE | ACCESS_COPY_SOURCE),
        );
    }

    #[test]
    fn copy_wait_globals_avoid_sync_all_and_respect_compute_list_stages() {
        let before_direct = Wait::CopyBefore.global_for(true);
        assert_eq!(before_direct.sync[0] & SYNC_ALL, 0);
        assert_eq!(before_direct.sync[0] & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS), 0);
        assert_eq!(before_direct.sync[1], SYNC_COPY);
        assert!(before_direct.global_takes());

        let after_direct = Wait::CopyAfter.global_for(true);
        assert_eq!(after_direct.sync[0], SYNC_COPY);
        assert_eq!(after_direct.sync[1] & SYNC_ALL, 0);
        assert_eq!(after_direct.sync[1] & (SYNC_BUILD_RTAS | SYNC_COPY_RTAS), 0);
        assert!(after_direct.global_takes());

        // Compute lists must not include direct-only sync bits.
        const DIRECT_ONLY: u32 = SYNC_ALL_SHADING | SYNC_DEPTH_STENCIL | SYNC_RENDER_TARGET | SYNC_RESOLVE | SYNC_INDEX_INPUT;
        let before_compute = Wait::CopyBefore.global_for(false);
        assert_eq!(before_compute.sync[0] & DIRECT_ONLY, 0);
        assert!(before_compute.global_takes());
        let after_compute = Wait::CopyAfter.global_for(false);
        assert_eq!(after_compute.sync[1] & DIRECT_ONLY, 0);
        assert!(after_compute.global_takes());
    }

    #[test]
    fn scope_ends_between_a_discard_and_the_next_use_of_the_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        // A list that takes texture 1 out of UNDEFINED and leaves it
        // UNDEFINED again (before and after SyncNONE) opens the scope.
        assert!(!scope_cut(&mut scope, [(1, true, true)]));
        // Another texture shares the scope.
        assert!(!scope_cut(&mut scope, [(2, false, false)]));
        // Texture 1 again: left with SyncAfter NONE, so a new scope.
        assert!(scope_cut(&mut scope, [(1, true, true)]));
        // The new scope holds only that list's textures.
        assert_eq!(scope.len(), 1);
        assert!(!scope_cut(&mut scope, [(3, true, false)]));
    }

    #[test]
    fn scope_ends_before_sync_before_none_on_a_named_texture() {
        use std::collections::HashMap;
        let mut scope = HashMap::new();
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        // A barrier from UNDEFINED (SyncBefore NONE) on a texture the scope
        // already named.
        assert!(scope_cut(&mut scope, [(1, true, false)]));
        // Plain uses of a named texture never end the scope.
        assert!(!scope_cut(&mut scope, [(1, false, false)]));
        assert!(!scope_cut(&mut scope, [(1, false, false), (2, false, false)]));
        // But a use after a SyncAfter NONE does.
        assert!(!scope_cut(&mut scope, [(2, false, true)]));
        assert!(scope_cut(&mut scope, [(2, false, false)]));
    }

    fn tex(resource: usize, sub: u32, from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub: [sub, 0, 0, 0, 0, 0],
            flags,
        }
    }

    /// [`tex`] with a whole subresource range of its own.
    fn ranged(resource: usize, sub: [u32; 6], from: u32, to: u32, flags: u32) -> Texture {
        Texture {
            sync: [from, to],
            access: [from, to],
            layout: [from, to],
            resource: resource as *mut core::ffi::c_void,
            sub,
            flags,
        }
    }

    /// Runs [`zeroed_batch`] on a fresh scratch and hands out copies of its
    /// three outputs, so the assertions read typed values.
    fn batch(textures: &[Texture], zeroed: &[usize]) -> (Vec<Texture>, Vec<Texture>, Vec<usize>) {
        let mut scratch = BatchScratch::new();
        zeroed_batch(textures, zeroed, &mut scratch);
        (scratch.first.clone(), scratch.then.clone(), scratch.cleared.clone())
    }

    /// A resource named again after its discard-into-read entry: cleared
    /// once in RENDER_TARGET, the intermediate entries dropped (they would
    /// transition it out of RENDER_TARGET, from a layout it is not in),
    /// and restored straight to the layout its last entry names.
    /// Unrelated entries pass through untouched; a different subresource
    /// range of the same resource never collapses.
    #[test]
    fn a_resource_named_twice_is_cleared_once_and_restored_to_its_final_layout() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, 4, 0),
            tex(0x1000, 0, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 1, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "one clear, at the picked entry");
        assert_eq!(first.len(), 3, "both later same-range entries dropped, the rest kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[0].access[1], ACCESS_RENDER_TARGET);
        assert_eq!(first[0].sync[1], SYNC_RENDER_TARGET);
        assert_eq!(first[1].resource as usize, 0x2000, "the unrelated entry passes through");
        assert_eq!(first[1].layout, textures[2].layout);
        assert_eq!(first[2].sub, textures[4].sub, "another subresource range is not collapsed");
        assert_eq!(first[2].layout, textures[4].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ], "restored to the final layout");
        assert_eq!(then[0].sync[1], textures[3].sync[1]);
        assert_eq!(then[0].access[1], textures[3].access[1]);
    }

    /// The common case is unchanged: a picked entry named nowhere else is
    /// retargeted, cleared, and restored to its own layout.
    #[test]
    fn a_resource_named_once_keeps_its_whole_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0]);
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// The overlap predicate: the whole meets every range; two singles meet
    /// only at the same index; a single meets a range without the mip count;
    /// two ranges meet where their mip and slice spans cross.
    #[test]
    fn ranges_overlap_is_whole_and_index_and_span() {
        let whole = WHOLE;
        let s0 = [0, 0, 0, 0, 0, 0];
        let s1 = [1, 0, 0, 0, 0, 0];
        let r12 = [1, 2, 0, 2, 0, 1];
        assert!(ranges_overlap(whole, s1));
        assert!(ranges_overlap(s1, whole));
        assert!(!ranges_overlap(s0, s1), "two different singles are different subresources");
        assert!(ranges_overlap([0, 0, 0, 1, 0, 1], s0), "singles of one index meet whatever the rest of their arrays carry");
        assert!(!ranges_overlap(s0, [1, 0, 0, 1, 0, 1]), "singles of distinct indices do not meet");
        assert!(ranges_overlap(s1, s1));
        assert!(ranges_overlap(s1, r12), "a single cannot be placed against a range without the mip count");
        assert!(ranges_overlap(r12, [2, 2, 1, 2, 0, 1]), "mips 1-2 slices 0-1 meet mips 2-3 slices 1-2");
        assert!(!ranges_overlap(r12, [3, 1, 2, 1, 0, 1]), "mips 1-2 slices 0-1 meet neither mip 3 slice 2");
        assert!(ranges_overlap(r12, r12));
    }

    /// A whole range picked, named again later by a single subresource: the
    /// ranges overlap without being equal, so the batch stays as the title
    /// stated it — no clear, no rewrite, no restore ([`zeroed_batch`]).
    #[test]
    fn an_overlapping_later_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 3);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// Two ranges of one resource that cross — mips 1-2 of slices 0-1 and
    /// mips 2-3 of slices 1-2 meet at mip 2, slice 1 — leave the batch as
    /// the title stated it; ranges that do not cross still collapse into
    /// the picked entry.
    #[test]
    fn crossing_ranges_leave_the_batch_and_disjoint_ones_collapse() {
        let crossing = [2, 2, 1, 2, 0, 1];
        let apart = [3, 1, 2, 1, 0, 1];
        let picked = [1, 2, 0, 2, 0, 1];
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, crossing, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the crossing leaves no clear");
        assert!(then.is_empty(), "the crossing leaves no restore");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
        let textures = [
            ranged(0x1000, picked, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, apart, LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
            ranged(0x1000, picked, LAYOUT_COPY_SOURCE, LAYOUT_GENERIC_READ, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, vec![0], "the disjoint range does not leave the batch");
        assert_eq!(first.len(), 2, "the equal later entry dropped, the disjoint one kept");
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].sub, apart, "the disjoint range passes through");
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_GENERIC_READ]);
    }

    /// A single subresource against a later range of mips and slices: the
    /// index cannot be placed against the range without the texture's mip
    /// count, so it is taken to meet it and the batch stays as stated.
    #[test]
    fn a_single_subresource_against_a_later_range_is_taken_to_meet_it() {
        let textures = [
            tex(0x1000, 5, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 2, 0, 2, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty());
        assert!(then.is_empty());
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, textures[0].layout);
        assert_eq!(first[1].layout, textures[1].layout);
    }

    /// The single form names one index and ignores the rest of its array
    /// ([`subresource_in_range`]), so two singles of one resource with
    /// different arrays but the same index meet: the pick is not injected,
    /// the batch stands as the title stated it — no clear, no restore, and
    /// the later entry's shader-read-to-copy-source stands against the
    /// layout the resource is actually in ([`zeroed_batch`]).
    #[test]
    fn two_singles_of_one_index_leave_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [0, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert!(cleared.is_empty(), "the same-index single leaves no clear");
        assert!(then.is_empty(), "the same-index single leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// The boundary: singles of distinct indices are different
    /// subresources, so the pick still collapses — index 0 cleared in
    /// RENDER_TARGET and restored to its own layout, index 1's entry
    /// passing through as stated ([`zeroed_batch`]).
    #[test]
    fn singles_of_distinct_indices_still_collapse() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            ranged(0x1000, [1, 0, 0, 1, 0, 1], LAYOUT_SHADER_RESOURCE, LAYOUT_COPY_SOURCE, 0),
        ];
        let (first, then, cleared) = batch(&textures, &[0]);
        assert_eq!(cleared, [0], "distinct indices do not meet: the pick stands");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        assert_eq!(first[1].layout, textures[1].layout);
        assert_eq!(then.len(), 1);
        assert_eq!(then[0].layout, [LAYOUT_RENDER_TARGET, LAYOUT_SHADER_RESOURCE]);
    }

    /// Both overlapping entries picked: a whole range and a single
    /// subresource of one resource, both discarded into a read layout.
    /// The first sees the later overlap and the second sees the earlier
    /// one, so neither is injected — no clear, no restore, and every
    /// barrier stands as the title stated it ([`zeroed_batch`]).
    #[test]
    fn both_overlapping_entries_in_the_set_leave_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 1]);
        assert!(cleared.is_empty(), "the overlap leaves no clear");
        assert!(then.is_empty(), "the overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// A picked entry whose overlapping range comes first and is no
    /// candidate itself: the symmetric check still sees it, so the batch
    /// stays as the title stated it.
    #[test]
    fn an_overlapping_earlier_range_leaves_the_batch_as_the_title_stated() {
        let textures = [
            ranged(0x1000, WHOLE, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[1]);
        assert!(cleared.is_empty(), "the earlier overlap leaves no clear");
        assert!(then.is_empty(), "the earlier overlap leaves no restore");
        assert_eq!(first.len(), 2);
        for (kept, stated) in first.iter().zip(&textures) {
            assert_eq!(kept.layout, stated.layout, "the batch is as the title stated it");
            assert_eq!(kept.access, stated.access);
            assert_eq!(kept.sync, stated.sync);
            assert_eq!(kept.resource, stated.resource);
            assert_eq!(kept.sub, stated.sub);
        }
    }

    /// When the clears' view slots cannot be reserved, the injection drops:
    /// the title's own batch stands with nothing cleared and nothing
    /// restored, never a transition through RENDER_TARGET as though the
    /// clear had happened ([`zero_plan`]). Nothing to reserve: the
    /// injection stands without a reservation.
    #[test]
    fn a_failed_view_reserve_leaves_the_batch_as_the_title_stated() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0),
        ];
        let mut scratch = BatchScratch::new();
        assert!(
            zero_plan(&textures, &[0], 16, |_| Err(()), &mut scratch).is_none(),
            "the reserve failure drops the injection"
        );
        assert!(zero_plan(&textures, &[0], 16, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0]);
        assert_eq!(scratch.then.len(), 1);
        assert_eq!(scratch.first[0].layout, [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET]);
        let calls = std::cell::Cell::new(0);
        zero_plan(&textures, &[0], 0, |_| {
            calls.set(calls.get() + 1);
            Ok(())
        }, &mut scratch)
        .unwrap();
        assert_eq!(calls.get(), 0, "nothing to reserve: no reservation is made");
    }

    /// A failed plan after a planned one carries no stale state: the failure
    /// empties the scratch's clears and restores, so the caller's "nothing
    /// cleared, nothing restored" does not pick up the last call's
    /// ([`zero_plan`]). Without that emptying the next call would clear the
    /// last call's picks a second time and record its restores.
    #[test]
    fn a_failed_plan_after_a_planned_one_carries_no_stale_state() {
        let planned = [tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1)];
        let failed = [tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_COPY_SOURCE, 0)];
        let mut scratch = BatchScratch::new();
        assert!(zero_plan(&planned, &[0], 0, |_| Ok(()), &mut scratch).is_some());
        assert_eq!(scratch.cleared, vec![0], "the planned call clears its pick");
        assert!(zero_plan(&failed, &[0], 16, |_| Err(()), &mut scratch).is_none());
        assert!(scratch.cleared.is_empty(), "the failure leaves no clear behind");
        assert!(scratch.then.is_empty(), "the failure leaves no restore behind");
        assert!(scratch.first.is_empty(), "the failure leaves no rewritten entries behind");
    }

    /// A call that takes a texture into use and lets it go again may take
    /// another of the same memory into use behind it: the first is given no
    /// zeros, which would land in the second.
    #[test]
    fn a_texture_the_call_lets_go_again_is_given_no_zeros() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE, 1),
            tex(0x1000, 0, LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
        ];
        let (first, then, cleared) = batch(&textures, &[0, 2]);
        assert_eq!(cleared, [2]);
        assert_eq!(first.iter().map(|t| t.layout).collect::<Vec<_>>(), [
            [LAYOUT_UNDEFINED, LAYOUT_SHADER_RESOURCE],
            [LAYOUT_SHADER_RESOURCE, LAYOUT_UNDEFINED],
            [LAYOUT_UNDEFINED, LAYOUT_RENDER_TARGET],
        ]);
        assert_eq!(then.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        let (there, back) = copied_batch(&textures, &[0, 2]);
        assert_eq!(there.iter().map(|t| t.resource as usize).collect::<Vec<_>>(), [0x2000]);
        assert_eq!(back.len(), 1);
    }

    /// The copies' barriers leave from and return to where the title's
    /// chain of the texture ends, once for a texture named twice, and wait
    /// for all work ahead; a range that overlaps another gets none.
    #[test]
    fn zeros_are_copied_in_behind_the_titles_batch() {
        let textures = [
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            tex(0x1000, 0, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x2000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1),
            ranged(0x2000, WHOLE, LAYOUT_UNORDERED_ACCESS, LAYOUT_GENERIC_READ, 0),
            tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_GENERIC_READ, 1),
        ];
        let (there, back) = copied_batch(&textures, &[0, 2, 4]);
        assert_eq!((there.len(), back.len()), (1, 1));
        let (there, back) = (there[0], back[0]);
        assert_eq!((there.resource as usize, back.resource as usize), (0x1000, 0x1000));
        assert_eq!((there.layout, back.layout), ([LAYOUT_GENERIC_READ, LAYOUT_COPY_DEST], [LAYOUT_COPY_DEST, LAYOUT_GENERIC_READ]));
        assert_eq!((there.sync, back.sync), ([SYNC_ALL, SYNC_COPY], [SYNC_COPY, textures[4].sync[1]]));
        assert_eq!((there.access[1], back.access), (ACCESS_COPY_DEST, [ACCESS_COPY_DEST, textures[4].access[1]]));
        assert_eq!((there.flags, back.flags), (0, 0), "the zeros are not discarded");
    }

    /// Zeros wait for the memory's last use where the title's entry waits
    /// for nothing; a wait the title states stays as it is.
    #[test]
    fn zeros_wait_for_what_used_the_memory_before() {
        let mut entry = tex(0x1000, 0, LAYOUT_UNDEFINED, LAYOUT_UNORDERED_ACCESS, 1);
        for (stated, waits) in [(SYNC_NONE, SYNC_ALL), (SYNC_COMPUTE_SHADING, SYNC_COMPUTE_SHADING)] {
            entry.sync = [stated, SYNC_COMPUTE_SHADING];
            entry.access[0] = ACCESS_NO_ACCESS;
            wait_for_the_memory(&mut entry);
            assert_eq!((entry.sync, entry.access[0]), ([waits, SYNC_COMPUTE_SHADING], ACCESS_NO_ACCESS));
        }
    }

    /// The boxes of a subresource cover each row of each slice once, none
    /// taking more than the buffer of zeros holds.
    #[test]
    fn boxes_of_zeros_cover_a_subresource_once() {
        // 3840x2160 and 160x90x128 of 8 bytes a texel, one row past a
        // buffer, slices larger than it, and a single texel.
        for (height, depth, pitch) in [(2160, 1, 30720), (90, 128, 1280), (1025, 1, 8192), (1100, 3, 8192), (1, 1, 256)] {
            let mut seen = vec![0u8; (height * depth) as usize];
            for [y, z, rows, slices] in zero_boxes(height, depth, pitch) {
                assert!(u64::from(rows) * u64::from(slices) * u64::from(pitch) <= ZERO_TEXELS);
                for z in z..z + slices {
                    for y in y..y + rows {
                        seen[(z * height + y) as usize] += 1;
                    }
                }
            }
            assert!(seen.iter().all(|&n| n == 1), "{height} rows, {depth} slices of {pitch} bytes a row");
        }
        assert_eq!(zero_boxes(2160, 1, 30720).count(), 8);
        assert_eq!(zero_boxes(90, 128, 1280).count(), 2);
    }

    /// Every texture dimension the allocator places a render target in has
    /// a view kind, so no pooled target's clear is silently skipped; a
    /// buffer is no render target.
    #[test]
    fn every_texture_dimension_has_a_render_target_view_kind() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, false), Some(RtvKind::Texture1D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE1D, true), Some(RtvKind::Texture1DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, false), Some(RtvKind::Texture2D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE2D, true), Some(RtvKind::Texture2DArray));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_TEXTURE3D, true), Some(RtvKind::Texture3D));
        assert_eq!(rtv_kind(D3D12_RESOURCE_DIMENSION_BUFFER, false), None);
    }

    #[test]
    fn layout_sync_access_for_flags_narrows_readonly_common_without_affecting_writable_textures() {
        // Read-only texture (`flags & 0x7 == 0`) in LAYOUT_COMMON / LAYOUT_DIRECT_COMMON
        // narrows from SYNC_ALL to SYNC_ALL_SHADING | SYNC_COPY (DIRECT) or
        // SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY (COMPUTE).
        for layout in [LAYOUT_COMMON, LAYOUT_DIRECT_COMMON] {
            assert_eq!(
                layout_sync_access_for_flags(true, layout, 0),
                (SYNC_ALL_SHADING | SYNC_COPY, ACCESS_COMMON)
            );
            assert_eq!(
                layout_sync_access_for_flags(false, layout, 0),
                (SYNC_COMPUTE_SHADING | SYNC_RAYTRACING | SYNC_COPY, ACCESS_COMMON)
            );
            // Any RTV/DSV/UAV flag (`0x1`, `0x2`, `0x4`) keeps full SYNC_ALL conservatively.
            for writable in [0x1u32, 0x2, 0x4, 0x7] {
                assert_eq!(
                    layout_sync_access_for_flags(true, layout, writable),
                    (SYNC_ALL, ACCESS_COMMON)
                );
            }
        }
        // `after_side_for_flags` narrows SyncAfter=NONE on read-only COMMON (`terminal = false`),
        // while writable COMMON stays terminal `(SYNC_NONE, ACCESS_NO_ACCESS)`.
        assert_eq!(
            after_side_for_flags(true, LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE, false, false, 0, AfterInList::None),
            ((LAYOUT_COMMON, ACCESS_COMMON, SYNC_ALL_SHADING | SYNC_COPY), false)
        );
        assert_eq!(
            after_side_for_flags(true, LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE, false, false, 0x1, AfterInList::None),
            ((LAYOUT_COMMON, ACCESS_NO_ACCESS, SYNC_NONE), true)
        );
    }

    #[test]
    fn widen_adds_compute_shading_for_sync_build_rtas() {
        let mut r = Read {
            direct: true,
            kept: vec![Global {
                sync: [SYNC_COMPUTE_SHADING, SYNC_BUILD_RTAS],
                access: [ACCESS_UNORDERED_ACCESS, ACCESS_RTAS_READ],
            }],
            ..Default::default()
        };
        r.widen();
        assert_eq!(r.kept.len(), 1);
        assert_ne!(
            r.kept[0].sync[1] & SYNC_COMPUTE_SHADING,
            0,
            "SYNC_BUILD_RTAS after-sync must be widened with SYNC_COMPUTE_SHADING for rt.rs pre-build compute shaders"
        );
        assert_ne!(
            r.kept[0].access[1] & ACCESS_SHADER_RESOURCE,
            0,
            "specific after-access paired with SYNC_BUILD_RTAS must include ACCESS_SHADER_RESOURCE"
        );
        // ACCESS_COMMON must stay ACCESS_COMMON (cannot be OR'd with specific access bits).
        let mut r_common = Read {
            direct: true,
            kept: vec![Global {
                sync: [SYNC_COPY, SYNC_BUILD_RTAS],
                access: [ACCESS_COPY_DEST, ACCESS_COMMON],
            }],
            ..Default::default()
        };
        r_common.widen();
        assert_eq!(r_common.kept[0].sync[1], SYNC_BUILD_RTAS | SYNC_COMPUTE_SHADING);
        assert_eq!(r_common.kept[0].access[1], ACCESS_COMMON);
    }
}
