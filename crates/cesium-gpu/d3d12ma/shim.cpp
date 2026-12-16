// The layer's use of D3D12 Memory Allocator (D3D12MemAlloc.h, D3D12MemAlloc.cpp: AMD's, v3.3.0, as
// released; LICENSE.txt, NOTICES.txt), as C functions for `cesium_gpu::texheap`.
//
// A texture is placed in a piece of a heap of one of three pools of the allocator's: by what the heap
// may hold (textures that are targets, and those that are not: as the lowest heap tier wants them),
// and the textures placed on 4 KiB apart from the others (below).
// The pools have a fixed heap size. That is what keeps the allocator's own budget rule out: in its
// default pools, and in a pool that sizes its heaps itself, an allocation made while the process is
// over the system's budget gets a heap of its own before the heaps there are looked at
// (`CalcAllocationParams`, `AllocateMemory`), so their free space is never taken again and every
// texture is a heap. A pool with a fixed heap size has no such path. Whether a pool may make a heap
// is the caller's word (`grow`).
//
// A small texture is placed on 4 KiB where the host allows it (`on_4k`): at the default alignment
// every texture takes a multiple of 64 KiB, and most streamed textures are smaller than that. The
// allocator asks for it only on its own `CreateResource` path, which would own the texture; here
// the caller's `AllocateMemory` is given the sizes the device answers. These textures have heaps of
// their own: tens of thousands of pieces of a few KiB, taken and given back among pieces of
// megabytes, leave free space in which no large texture fits, and a heap is then made for one with
// hundreds of megabytes free (a drive as a Series S: 12 heaps made so with 600 to 870 MB free).
//
// The piece is the texture's private data, so it goes back to the allocator when the host destroys
// the texture, whoever held it last.
#include "D3D12MemAlloc.h"

// {5C2E8E1B-93F4-4B0C-A6D1-3E7F0B2A9C44}
static const GUID PIECE = { 0x5c2e8e1b, 0x93f4, 0x4b0c, { 0xa6, 0xd1, 0x3e, 0x7f, 0x0b, 0x2a, 0x9c, 0x44 } };

// Block size for the 4 KiB small-texture pool (`pools[2]`): 16 MiB avoids pinning large
// heaps for small streamed textures while keeping MinBlockCount = 0.
static const UINT64 SMALL_POOL_BLOCK = 16ULL * 1024 * 1024;
// Block size for the RT/DS pool (`pools[1]`): at least 64 MiB so large render/depth targets
// stay pooled while streamed non-RT/DS textures (`pools[0]`) can use smaller 32 MiB blocks.
static const UINT64 TARGET_POOL_BLOCK = 64ULL * 1024 * 1024;

struct Heaps {
    D3D12MA::Allocator* allocator;
    // [0] textures that are no targets, [1] targets, [2] textures placed on 4 KiB (no targets).
    D3D12MA::Pool* pools[3];
    UINT64 block;
    UINT64 target_block;
    UINT64 small_block;
};

static D3D12_HEAP_FLAGS holds(int target) {
    return target ? D3D12_HEAP_FLAG_ALLOW_ONLY_RT_DS_TEXTURES : D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES;
}

// The allocator and its pools of heaps: `block` bytes for non-RT/DS textures (`pools[0]`),
// at least 64 MiB for RT/DS targets (`pools[1]`), and 16 MiB for 4 KiB small textures (`pools[2]`).
extern "C" HRESULT cesium_d3d12ma_create(ID3D12Device* device, IDXGIAdapter* adapter, UINT64 block, Heaps** heaps) {
    *heaps = nullptr;
    D3D12MA::ALLOCATOR_DESC desc = {};
    desc.pDevice = device;
    desc.pAdapter = adapter;
    // A heap is not zeroed at its making: a piece holds what the texture before it held anyway.
    desc.Flags = D3D12MA::ALLOCATOR_FLAG_DEFAULT_POOLS_NOT_ZEROED;
    Heaps made = {};
    made.block = block;
    made.target_block = block > TARGET_POOL_BLOCK ? block : TARGET_POOL_BLOCK;
    made.small_block = block < SMALL_POOL_BLOCK ? block : SMALL_POOL_BLOCK;
    HRESULT hr = D3D12MA::CreateAllocator(&desc, &made.allocator);
    for (int i = 0; SUCCEEDED(hr) && i < 3; ++i) {
        D3D12MA::POOL_DESC pool = {};
        pool.HeapProperties.Type = D3D12_HEAP_TYPE_DEFAULT;
        pool.HeapFlags = holds(i == 1) | D3D12MA_RECOMMENDED_HEAP_FLAGS;
        pool.BlockSize = (i == 2) ? made.small_block : ((i == 1) ? made.target_block : made.block);
        pool.MinBlockCount = 0;
        hr = made.allocator->CreatePool(&pool, &made.pools[i]);
    }
    if (FAILED(hr)) {
        for (D3D12MA::Pool* pool : made.pools)
            if (pool) pool->Release();
        if (made.allocator) made.allocator->Release();
        return hr;
    }
    *heaps = new Heaps(made);
    return S_OK;
}

// The most a texture takes at the default alignment for the small alignment to be asked for it.
// The host allows 4 KiB for a texture whose most detailed level is 64 KiB at most, and such a
// texture with all its levels takes under 128 KiB; the device says whether one asked is allowed.
static const UINT64 SMALL_MOST = 128 << 10;

// DirectX-Headers exposes the COM return buffer explicitly on Windows GNU.
static D3D12_RESOURCE_ALLOCATION_INFO allocation_info(ID3D12Device* device, const D3D12_RESOURCE_DESC* desc) {
#if defined(_MSC_VER) || !defined(_WIN32)
    return device->GetResourceAllocationInfo(0, 1, desc);
#else
    D3D12_RESOURCE_ALLOCATION_INFO info;
    return *device->GetResourceAllocationInfo(&info, 0, 1, desc);
#endif
}

// Maximum mip-0 pixel count that could fit in 64 KiB even at 1 bit/pixel (R1_UNORM).
static const UINT64 SMALL_MAX_PIXELS = 512ULL * 1024;

// Whether `desc` is eligible to try 4 KiB small-resource placement directly.
// Not for targets (the host allows those only the default), multi-sample textures,
// buffers, or textures whose mip 0 cannot fit in 64 KiB.
static bool may_try_4k(const D3D12_RESOURCE_DESC* desc) {
    if (desc->Alignment != 0 || desc->SampleDesc.Count != 1 ||
        desc->Layout != D3D12_TEXTURE_LAYOUT_UNKNOWN || desc->Dimension == D3D12_RESOURCE_DIMENSION_BUFFER ||
        (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)))
        return false;
    if (desc->Width > SMALL_MAX_PIXELS || desc->Height > SMALL_MAX_PIXELS)
        return false;
    return desc->Width * static_cast<UINT64>(desc->Height) <= SMALL_MAX_PIXELS;
}

// A piece of `info`'s size and alignment of a heap of the pool of targets (`target`), of the textures
// on 4 KiB (`on_small`) or of the other textures; `how` as `cesium_d3d12ma_texture`'s, without the 4.
static HRESULT allocate(Heaps* heaps, const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, int target, BOOL grow,
                        D3D12MA::Allocation** out, UINT32* how) {
    *out = nullptr;
    *how = 0;
    const UINT64 pool_block = on_small ? heaps->small_block : (target ? heaps->target_block : heaps->block);
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr;
    if (info->SizeInBytes > pool_block) {
        D3D12MA::ALLOCATION_DESC own = {};
        own.HeapType = D3D12_HEAP_TYPE_DEFAULT;
        own.ExtraHeapFlags = holds(target);
        own.Flags = D3D12MA::ALLOCATION_FLAG_COMMITTED;
        hr = heaps->allocator->AllocateMemory(&own, info, &piece);
        *how = 2;
    } else {
        D3D12MA::ALLOCATION_DESC in = {};
        in.CustomPool = heaps->pools[on_small ? 2 : target];
        // Pack into the lowest offsets so higher-index blocks drain empty and return to WDDM.
        const D3D12MA::ALLOCATION_FLAGS strategy = D3D12MA::ALLOCATION_FLAG_STRATEGY_MIN_OFFSET;
        in.Flags = grow
            ? strategy
            : static_cast<D3D12MA::ALLOCATION_FLAGS>(strategy | D3D12MA::ALLOCATION_FLAG_NEVER_ALLOCATE);
        hr = heaps->allocator->AllocateMemory(&in, info, &piece);
        if (FAILED(hr) && !grow) {
            in.Flags = strategy;
            hr = heaps->allocator->AllocateMemory(&in, info, &piece);
            *how = 1;
        }
    }
    if (SUCCEEDED(hr)) *out = piece;
    return hr;
}

// A texture of `desc` in `state`, placed in a piece of `info`'s size and alignment (what the device
// answered for `desc`) of a heap, of the pool of the textures on 4 KiB with `on_small`; `how` as
// `cesium_d3d12ma_texture`'s, without the 4.
static HRESULT place(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* desc,
                     const D3D12_RESOURCE_ALLOCATION_INFO* info, bool on_small, D3D12_RESOURCE_STATES state, BOOL grow,
                     ID3D12Resource** texture, UINT32* how) {
    *texture = nullptr;
    const int target = (desc->Flags & (D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL)) != 0;
    D3D12MA::Allocation* piece = nullptr;
    HRESULT hr = allocate(heaps, info, on_small, target, grow, &piece, how);
    if (FAILED(hr)) return hr;
    hr = device->CreatePlacedResource(piece->GetHeap(), piece->GetOffset(), desc, state, nullptr, IID_PPV_ARGS(texture));
    if (SUCCEEDED(hr)) hr = (*texture)->SetPrivateDataInterface(PIECE, piece);
    // The texture holds the piece now; where it does not, this gives the piece back.
    piece->Release();
    if (FAILED(hr) && *texture) {
        (*texture)->Release();
        *texture = nullptr;
    }
    return hr;
}

// A texture of `asked` in `state`, placed in a piece of a heap; `bytes` is the piece's size. With
// `grow` its pool may make a heap for it; without, it is placed in the heaps there are, and only
// where none has room is a heap made all the same (`how` 1: the texture is needed). A texture
// larger than a heap gets a heap of its own (`how` 2). `how` has 4 added for a texture placed on
// 4 KiB, and `saved` is what that took less than the default alignment would have. A texture the
// device said it places on 4 KiB and then does not is placed at the default alignment.
extern "C" HRESULT cesium_d3d12ma_texture(Heaps* heaps, ID3D12Device* device, const D3D12_RESOURCE_DESC* asked,
                                           D3D12_RESOURCE_STATES state, BOOL grow, ID3D12Resource** texture,
                                           UINT64* bytes, UINT32* how, UINT64* saved) {
    *texture = nullptr;
    *how = 0;
    *saved = 0;
    D3D12_RESOURCE_DESC desc = *asked;
    D3D12_RESOURCE_ALLOCATION_INFO whole = {};
    bool have_whole = false;

    if (may_try_4k(&desc)) {
        desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
        const D3D12_RESOURCE_ALLOCATION_INFO on = allocation_info(device, &desc);
        if (on.SizeInBytes != UINT64_MAX && on.SizeInBytes > 0 &&
            on.Alignment == D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT) {
            if (on.SizeInBytes < D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT) {
                *bytes = on.SizeInBytes;
                if (SUCCEEDED(place(heaps, device, &desc, &on, true, state, grow, texture, how))) {
                    *how += 4;
                    *saved = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT - on.SizeInBytes;
                    return S_OK;
                }
            } else if (on.SizeInBytes < SMALL_MOST) {
                desc.Alignment = 0;
                whole = allocation_info(device, &desc);
                have_whole = true;
                if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
                if (on.SizeInBytes < whole.SizeInBytes) {
                    desc.Alignment = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT;
                    *bytes = on.SizeInBytes;
                    if (SUCCEEDED(place(heaps, device, &desc, &on, true, state, grow, texture, how))) {
                        *how += 4;
                        *saved = whole.SizeInBytes - on.SizeInBytes;
                        return S_OK;
                    }
                }
            }
        }
        desc.Alignment = 0;
    }

    if (!have_whole) {
        whole = allocation_info(device, &desc);
        if (whole.SizeInBytes == UINT64_MAX) return E_INVALIDARG;
    }
    *bytes = whole.SizeInBytes;
    return place(heaps, device, &desc, &whole, false, state, grow, texture, how);
}

// The bytes of the allocator's heaps of the card's own memory, and those of them in pieces taken (the
// allocator's own counts; no pass over its heaps).
extern "C" void cesium_d3d12ma_bytes(Heaps* heaps, UINT64* all, UINT64* taken) {
    D3D12MA::Budget own = {};
    heaps->allocator->GetBudget(&own, nullptr);
    *all = own.Stats.BlockBytes;
    *taken = own.Stats.AllocationBytes;
}

// The pools' heaps: their count and bytes (a pass over them, for a line said now and then). What
// `cesium_d3d12ma_bytes` counts beyond these bytes is in heaps of one texture.
extern "C" void cesium_d3d12ma_blocks(Heaps* heaps, UINT64* count, UINT64* bytes) {
    *count = 0;
    *bytes = 0;
    for (D3D12MA::Pool* pool : heaps->pools) {
        D3D12MA::Statistics s = {};
        pool->GetStatistics(&s);
        *count += s.BlockCount;
        *bytes += s.BlockBytes;
    }
}

// A piece of `size` bytes on `alignment` for a texture the caller places itself (the title's texture
// objects, `cesium_gpu::texheap::title_piece`): of the pool of targets (`target`), of the textures on
// 4 KiB (`on_4k_pool`) or of the other textures; `how` as `cesium_d3d12ma_texture`'s, without the 4. The
// heap is the piece's (no reference of the caller's). The caller gives the piece to the texture
// (`cesium_d3d12ma_attach`) or lets it go (`cesium_d3d12ma_let_go`).
extern "C" HRESULT cesium_d3d12ma_piece(Heaps* heaps, UINT64 size, UINT64 alignment, int target, int on_4k_pool,
                                         BOOL grow, D3D12MA::Allocation** piece, ID3D12Heap** heap, UINT64* offset,
                                         UINT32* how) {
    *heap = nullptr;
    *offset = 0;
    D3D12_RESOURCE_ALLOCATION_INFO info = {};
    info.SizeInBytes = size;
    info.Alignment = alignment;
    HRESULT hr = allocate(heaps, &info, on_4k_pool != 0, target, grow, piece, how);
    if (SUCCEEDED(hr)) {
        *heap = (*piece)->GetHeap();
        *offset = (*piece)->GetOffset();
    }
    return hr;
}

// `piece` becomes `texture`'s private data, given back when the host destroys the texture; the
// caller's reference on the piece goes either way.
extern "C" HRESULT cesium_d3d12ma_attach(D3D12MA::Allocation* piece, ID3D12Resource* texture) {
    const HRESULT hr = texture->SetPrivateDataInterface(PIECE, piece);
    piece->Release();
    return hr;
}

// A piece no texture took.
extern "C" void cesium_d3d12ma_let_go(D3D12MA::Allocation* piece) {
    piece->Release();
}
