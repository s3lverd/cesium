//! Host pipelines for title pipelines (decision 0007, step 3): the
//! title's graphics state with the translated shaders, under a root
//! signature of our own that the translated shaders' bindings define
//! (`cesium_shader::emit`): per stage one block of root constants for the
//! user data, root views for the title's root views, static samplers for
//! the immediate samplers, and directly indexed heaps.

use std::collections::HashMap;
use std::ffi::{CStr, CString};
use std::sync::{Arc, LazyLock, OnceLock, RwLock};

use cesium_shader::emit::{ROOT_CBV_SPACE, SAMPLER_SPACE, USER_DATA_SPACE};
use windows::Win32::Graphics::Direct3D::ID3DBlob;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::{Shader, Translated};
use crate::host::host;

#[cfg(test)]
#[path = "host/tests.rs"]
mod tests;

/// A stream's graphics state, owned (the title's stream lives only for the
/// creation call). Subobjects the stream leaves out keep D3D12's defaults.
pub(crate) struct GraphicsState {
    blend: D3D12_BLEND_DESC,
    sample_mask: u32,
    rasterizer: D3D12_RASTERIZER_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC,
    depth_bounds: bool,
    /// Input elements, their names pointing into `names`.
    inputs: Vec<D3D12_INPUT_ELEMENT_DESC>,
    names: Vec<CString>,
    strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE,
    pub(crate) topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE,
    pub(crate) targets: D3D12_RT_FORMAT_ARRAY,
    depth_format: DXGI_FORMAT,
    samples: DXGI_SAMPLE_DESC,
}

// SAFETY: `inputs`'s `SemanticName` pointers reference the `CString` heap buffers owned by
// `names`; after construction the state is only read.
unsafe impl Send for GraphicsState {}
// SAFETY: as above.
unsafe impl Sync for GraphicsState {}

impl Default for GraphicsState {
    fn default() -> Self {
        let target = D3D12_RENDER_TARGET_BLEND_DESC {
            SrcBlend: D3D12_BLEND_ONE,
            DestBlend: D3D12_BLEND_ZERO,
            BlendOp: D3D12_BLEND_OP_ADD,
            SrcBlendAlpha: D3D12_BLEND_ONE,
            DestBlendAlpha: D3D12_BLEND_ZERO,
            BlendOpAlpha: D3D12_BLEND_OP_ADD,
            LogicOp: D3D12_LOGIC_OP_NOOP,
            RenderTargetWriteMask: D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8,
            ..Default::default()
        };
        let keep = D3D12_DEPTH_STENCILOP_DESC {
            StencilFailOp: D3D12_STENCIL_OP_KEEP,
            StencilDepthFailOp: D3D12_STENCIL_OP_KEEP,
            StencilPassOp: D3D12_STENCIL_OP_KEEP,
            StencilFunc: D3D12_COMPARISON_FUNC_ALWAYS,
        };
        GraphicsState {
            blend: D3D12_BLEND_DESC {
                RenderTarget: [target; 8],
                ..Default::default()
            },
            sample_mask: u32::MAX,
            rasterizer: D3D12_RASTERIZER_DESC {
                FillMode: D3D12_FILL_MODE_SOLID,
                CullMode: D3D12_CULL_MODE_BACK,
                DepthClipEnable: true.into(),
                ..Default::default()
            },
            depth: D3D12_DEPTH_STENCIL_DESC {
                DepthEnable: true.into(),
                DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                DepthFunc: D3D12_COMPARISON_FUNC_LESS,
                StencilReadMask: 0xff,
                StencilWriteMask: 0xff,
                FrontFace: keep,
                BackFace: keep,
                ..Default::default()
            },
            depth_bounds: false,
            inputs: Vec::new(),
            names: Vec::new(),
            strip_cut: D3D12_INDEX_BUFFER_STRIP_CUT_VALUE_DISABLED,
            topology: D3D12_PRIMITIVE_TOPOLOGY_TYPE_UNDEFINED,
            targets: D3D12_RT_FORMAT_ARRAY::default(),
            depth_format: DXGI_FORMAT_UNKNOWN,
            samples: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
        }
    }
}

/// Integer render target formats: D3D12 cannot blend into them.
fn integer_format(f: DXGI_FORMAT) -> bool {
    matches!(
        f,
        DXGI_FORMAT_R32G32B32A32_UINT
            | DXGI_FORMAT_R32G32B32A32_SINT
            | DXGI_FORMAT_R32G32B32_UINT
            | DXGI_FORMAT_R32G32B32_SINT
            | DXGI_FORMAT_R16G16B16A16_UINT
            | DXGI_FORMAT_R16G16B16A16_SINT
            | DXGI_FORMAT_R32G32_UINT
            | DXGI_FORMAT_R32G32_SINT
            | DXGI_FORMAT_R10G10B10A2_UINT
            | DXGI_FORMAT_R8G8B8A8_UINT
            | DXGI_FORMAT_R8G8B8A8_SINT
            | DXGI_FORMAT_R16G16_UINT
            | DXGI_FORMAT_R16G16_SINT
            | DXGI_FORMAT_R32_UINT
            | DXGI_FORMAT_R32_SINT
            | DXGI_FORMAT_R8G8_UINT
            | DXGI_FORMAT_R8G8_SINT
            | DXGI_FORMAT_R16_UINT
            | DXGI_FORMAT_R16_SINT
            | DXGI_FORMAT_R8_UINT
            | DXGI_FORMAT_R8_SINT
    )
}

/// The title's blend state as the host takes it: blending off on integer
/// render targets. The console ignores blending there, and titles leave it
/// on (the world sets it on an `R8_UINT` target), but D3D12 does not allow
/// it: vkd3d-proton refuses such a pipeline with `E_INVALIDARG` ("using
/// integer format is not supported"), and its draws are lost. With one
/// description for every target, each target gets its own copy so the
/// others keep theirs.
fn host_blend(blend: &D3D12_BLEND_DESC, targets: &D3D12_RT_FORMAT_ARRAY) -> D3D12_BLEND_DESC {
    let count = (targets.NumRenderTargets as usize).min(8);
    let per_target = blend.IndependentBlendEnable.as_bool();
    let blends = |i: usize| {
        blend.RenderTarget[if per_target { i } else { 0 }]
            .BlendEnable
            .as_bool()
    };
    if !(0..count).any(|i| integer_format(targets.RTFormats[i]) && blends(i)) {
        return *blend;
    }
    let mut host = *blend;
    if !per_target {
        host.IndependentBlendEnable = true.into();
        host.RenderTarget = [blend.RenderTarget[0]; 8];
    }
    for i in 0..count {
        if integer_format(targets.RTFormats[i]) {
            host.RenderTarget[i].BlendEnable = false.into();
        }
    }
    host
}

impl GraphicsState {
    /// Whether a draw can set the quad sample mask with this pipeline (the
    /// title's dithered fade-in, `super::quad_pipeline`): depth-tested,
    /// depth format 20, triangles, one sample. Every quad mask variant seen
    /// in a catalog was of such a pipeline, but most pipelines of that kind
    /// never get one asked for.
    pub(crate) fn takes_quad_mask(&self) -> bool {
        self.depth.DepthEnable.as_bool() && self.depth_format.0 == 20 && self.topology.0 == 3 && self.samples.Count == 1
    }

    /// Takes in one subobject of a stream: its type, then its data at +4
    /// (+8 for those holding pointers). Whether it took anything from it.
    ///
    /// # Safety
    /// `at` points at a whole subobject of type `kind`.
    pub(crate) unsafe fn read(&mut self, kind: u32, at: *const u8) -> bool {
        // SAFETY: the caller passes a whole subobject.
        unsafe {
            let data = at.add(4);
            match kind {
                8 => self.blend = data.cast::<D3D12_BLEND_DESC>().read_unaligned(),
                9 => self.sample_mask = data.cast::<u32>().read_unaligned(),
                10 => self.rasterizer = data.cast::<D3D12_RASTERIZER_DESC>().read_unaligned(),
                11 => {
                    self.depth = data.cast::<D3D12_DEPTH_STENCIL_DESC>().read_unaligned();
                    self.depth_bounds = false;
                }
                21 => {
                    let d = data.cast::<D3D12_DEPTH_STENCIL_DESC1>().read_unaligned();
                    self.depth_bounds = d.DepthBoundsTestEnable.as_bool();
                    self.depth = D3D12_DEPTH_STENCIL_DESC {
                        DepthEnable: d.DepthEnable,
                        DepthWriteMask: d.DepthWriteMask,
                        DepthFunc: d.DepthFunc,
                        StencilEnable: d.StencilEnable,
                        StencilReadMask: d.StencilReadMask,
                        StencilWriteMask: d.StencilWriteMask,
                        FrontFace: d.FrontFace,
                        BackFace: d.BackFace,
                    };
                }
                12 => {
                    let layout = at.add(8).cast::<D3D12_INPUT_LAYOUT_DESC>().read_unaligned();
                    if layout.pInputElementDescs.is_null() {
                        return false;
                    }
                    let elements = std::slice::from_raw_parts(
                        layout.pInputElementDescs,
                        layout.NumElements as usize,
                    );
                    self.names = elements
                        .iter()
                        .map(|e| CStr::from_ptr(e.SemanticName.0.cast()).to_owned())
                        .collect();
                    self.inputs = elements
                        .iter()
                        .zip(&self.names)
                        .map(|(e, name)| D3D12_INPUT_ELEMENT_DESC {
                            SemanticName: PCSTR(name.as_ptr().cast()),
                            Format: DXGI_FORMAT(
                                crate::resource::pc_format(e.Format.0 as u32) as i32
                            ),
                            ..*e
                        })
                        .collect();
                }
                13 => {
                    self.strip_cut =
                        D3D12_INDEX_BUFFER_STRIP_CUT_VALUE(data.cast::<i32>().read_unaligned())
                }
                14 => {
                    self.topology =
                        D3D12_PRIMITIVE_TOPOLOGY_TYPE(data.cast::<i32>().read_unaligned())
                }
                15 => {
                    self.targets = data.cast::<D3D12_RT_FORMAT_ARRAY>().read_unaligned();
                    for f in &mut self.targets.RTFormats {
                        f.0 = crate::resource::target_format(crate::resource::pc_format(
                            f.0 as u32,
                        )) as i32;
                    }
                }
                16 => {
                    let f = data.cast::<u32>().read_unaligned();
                    self.depth_format = DXGI_FORMAT(crate::resource::pc_format(f) as i32);
                }
                17 => self.samples = data.cast::<DXGI_SAMPLE_DESC>().read_unaligned(),
                _ => return false,
            }
        }
        true
    }

    /// Installs input layout elements directly from owned semantic names and
    /// `[semantic_index, format, input_slot, aligned_byte_offset, input_slot_class, instance_data_step_rate]`
    /// records (matching `read(12, ...)` without an intermediate copy).
    pub(crate) fn set_input_layout(
        &mut self,
        names: Vec<CString>,
        fields: impl IntoIterator<Item = [u32; 6]>,
    ) {
        self.names = names;
        self.inputs = self
            .names
            .iter()
            .zip(fields)
            .map(|(name, f)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: f[0],
                Format: DXGI_FORMAT(crate::resource::pc_format(f[1]) as i32),
                InputSlot: f[2],
                AlignedByteOffset: f[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(f[4] as i32),
                InstanceDataStepRate: f[5],
            })
            .collect();
    }

    /// Everything the state holds, as text: part of a pipeline's name in
    /// its blob on disk and of the key a title pipeline has across runs.
    pub(crate) fn describe(&self) -> String {
        let inputs: Vec<String> = self
            .inputs
            .iter()
            .zip(&self.names)
            .map(|(e, name)| {
                format!(
                    "{name:?} {} {} {} {} {} {}",
                    e.SemanticIndex, e.Format.0, e.InputSlot, e.AlignedByteOffset, e.InputSlotClass.0, e.InstanceDataStepRate
                )
            })
            .collect();
        let bounds = if self.depth_bounds {
            " depth-bounds"
        } else {
            ""
        };
        format!(
            "{:?} {} {:?} {:?}{bounds} {inputs:?} {} {} {:?} {} {:?}",
            self.blend,
            self.sample_mask,
            self.rasterizer,
            self.depth,
            self.strip_cut.0,
            self.topology.0,
            self.targets,
            self.depth_format.0,
            self.samples
        )
    }

    fn depth1(&self) -> D3D12_DEPTH_STENCIL_DESC1 {
        let d = &self.depth;
        D3D12_DEPTH_STENCIL_DESC1 {
            DepthEnable: d.DepthEnable,
            DepthWriteMask: d.DepthWriteMask,
            DepthFunc: d.DepthFunc,
            StencilEnable: d.StencilEnable,
            StencilReadMask: d.StencilReadMask,
            StencilWriteMask: d.StencilWriteMask,
            FrontFace: d.FrontFace,
            BackFace: d.BackFace,
            DepthBoundsTestEnable: self.depth_bounds.into(),
        }
    }

    /// The vertex buffer slots the input layout reads.
    fn slots(&self) -> u32 {
        self.inputs
            .iter()
            .fold(0, |m, e| m | 1 << e.InputSlot.min(31))
    }

    /// The input elements with their byte offsets worked out.
    fn elements(&self) -> Vec<Input> {
        let mut next = [0u32; 32];
        self.inputs
            .iter()
            .map(|e| {
                let slot = e.InputSlot.min(31) as usize;
                let format = e.Format.0 as u32;
                let offset = if e.AlignedByteOffset == D3D12_APPEND_ALIGNED_ELEMENT {
                    next[slot]
                } else {
                    e.AlignedByteOffset
                };
                let bytes = crate::resource::element(format).map_or(0, |(b, _)| b as u32);
                // Saturating: a catalog record can name an offset near
                // u32::MAX, which wrapped (or panicked in debug) here.
                next[slot] = offset.saturating_add(bytes);
                Input {
                    slot: slot as u32,
                    offset,
                    format,
                    per_instance: e.InputSlotClass == D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                }
            })
            .collect()
    }
}

/// One input element: vertex buffer slot, byte offset, format.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Input {
    pub(crate) slot: u32,
    pub(crate) offset: u32,
    pub(crate) format: u32,
    pub(crate) per_instance: bool,
}

/// The console's own primitive topology types.
const RECTANGLES: i32 = 19;
const QUADS: i32 = 32;

/// Compact non-Table/Constants/Other root kind stored inside [`UserDataOp::OtherRoot`]
/// so [`UserDataOp`] stays <= 16 bytes (12 bytes on 64-bit targets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub(crate) enum OtherRootKind {
    Descriptor,
    ImmediateSampler,
    ResourceHeap,
    SamplerHeap,
}

impl OtherRootKind {
    #[inline]
    pub(crate) fn to_root_type(self) -> cesium_shader::RootType {
        match self {
            Self::Descriptor => cesium_shader::RootType::Descriptor,
            Self::ImmediateSampler => cesium_shader::RootType::ImmediateSampler,
            Self::ResourceHeap => cesium_shader::RootType::ResourceHeap,
            Self::SamplerHeap => cesium_shader::RootType::SamplerHeap,
        }
    }
}

/// Pre-compiled user-data write operation built once per [`Stage`] at pipeline
/// creation so `draw::State::fill_user_data` runs a flat dispatch with zero
/// per-draw `RootType::Other` chains, coalesced root-constant runs, and elided
/// static-zero slots.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum UserDataOp {
    /// Descriptor table offset for title root parameter `slot` (served from
    /// `MadeTables` first, falling back to the bound heaps' byte offset).
    Table { index: u32, slot: u8 },
    /// Single root-constant dword at `(slot, dword)`.
    Constant { index: u32, slot: u8, dword: u32 },
    /// Contiguous run of `count` root-constant dwords starting at `(slot, dword)`
    /// written to `values[index..index + count]`.
    ConstantRun { index: u32, slot: u8, dword: u32, count: u16 },
    /// `USER_QUAD_MASK`: writes `quad_bits`.
    QuadMask { index: u32 },
    /// `USER_MEMORY_BASE`: writes `memory.map_or(0, |m| m.base)`.
    MemoryBase { index: u32 },
    /// `USER_VIEW_BIAS`: raw-view start alignment bias for root SRV `slot`.
    ViewBias { index: u32, slot: u8 },
    /// `USER_VIEW_ADDRESS` (low 32 bits) or `USER_VIEW_ADDRESS + 1` (high 32 bits).
    ViewAddress { index: u32, slot: u8, dword: u32, high: bool },
    /// Explicit zero write emitted only when a zero-producing entry (`USER_ZERO`,
    /// `USER_GROUP_BASE`, `USER_RTAS..`) aliases an index written by an earlier op.
    Zero { index: u32 },
    /// Unknown `RootType::Other(kind)` (warns once, writes 0).
    UnknownOther { index: u32, kind: u32 },
    /// Unhandled `RootType` variant (warns once, writes 0).
    OtherRoot { index: u32, slot: u8, root: OtherRootKind },
}

const _: () = assert!(std::mem::size_of::<UserDataOp>() <= 16);

/// Compiles a stage's `HostShader::user_data` entries into compact [`UserDataOp`]s
/// once at pipeline creation.
pub(crate) fn compile_user_data(entries: &[cesium_shader::emit::UserData]) -> Box<[UserDataOp]> {
    use cesium_shader::RootType;
    use cesium_shader::emit::{
        USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
        USER_ZERO, sites,
    };
    let mut ops: Vec<UserDataOp> = Vec::with_capacity(entries.len());
    // Track which output indices have been written by earlier ops so static-zero
    // entries (`USER_ZERO`, `USER_GROUP_BASE`, `USER_RTAS..`) can be omitted when
    // `values` is zero-initialized, while still emitting `Zero` if an earlier op
    // wrote that same index.
    let mut written_lo = 0u64;
    let mut written_hi = false;
    let mut i = 0usize;
    while i < entries.len() {
        let u = entries[i];
        let mark_written = |idx: u32, lo: &mut u64, hi: &mut bool| {
            if idx < 64 {
                *lo |= 1u64 << idx;
            } else {
                *hi = true;
            }
        };
        let was_written = |idx: u32, lo: u64, hi: bool| -> bool {
            if idx < 64 { (lo & (1u64 << idx)) != 0 } else { hi }
        };
        match u.root {
            RootType::Table => {
                ops.push(UserDataOp::Table { index: u.index, slot: u.slot });
                mark_written(u.index, &mut written_lo, &mut written_hi);
            }
            RootType::Constants => {
                let mut run = 1usize;
                while i + run < entries.len() && run < usize::from(u16::MAX) {
                    let next = entries[i + run];
                    if next.root == RootType::Constants
                        && next.slot == u.slot
                        && u.index.checked_add(run as u32) == Some(next.index)
                        && u.dword.checked_add(run as u32) == Some(next.dword)
                    {
                        run += 1;
                    } else {
                        break;
                    }
                }
                if run == 1 {
                    ops.push(UserDataOp::Constant { index: u.index, slot: u.slot, dword: u.dword });
                } else {
                    ops.push(UserDataOp::ConstantRun {
                        index: u.index,
                        slot: u.slot,
                        dword: u.dword,
                        count: run as u16,
                    });
                }
                for k in 0..run {
                    mark_written(u.index + k as u32, &mut written_lo, &mut written_hi);
                }
                i += run;
                continue;
            }
            RootType::Other(kind) => {
                if kind == USER_GROUP_BASE
                    || kind == USER_ZERO
                    || kind == sites::USER_RTAS_HEAP
                    || kind.wrapping_sub(sites::USER_RTAS) < u32::from(sites::RTAS_VIEWS)
                {
                    if was_written(u.index, written_lo, written_hi) {
                        ops.push(UserDataOp::Zero { index: u.index });
                    }
                } else if kind == USER_QUAD_MASK {
                    ops.push(UserDataOp::QuadMask { index: u.index });
                    mark_written(u.index, &mut written_lo, &mut written_hi);
                } else if kind == USER_MEMORY_BASE {
                    ops.push(UserDataOp::MemoryBase { index: u.index });
                    mark_written(u.index, &mut written_lo, &mut written_hi);
                } else if kind == USER_VIEW_BIAS {
                    ops.push(UserDataOp::ViewBias { index: u.index, slot: u.slot });
                    mark_written(u.index, &mut written_lo, &mut written_hi);
                } else if kind == USER_VIEW_ADDRESS || kind == USER_VIEW_ADDRESS + 1 {
                    ops.push(UserDataOp::ViewAddress {
                        index: u.index,
                        slot: u.slot,
                        dword: u.dword,
                        high: kind == USER_VIEW_ADDRESS + 1,
                    });
                    mark_written(u.index, &mut written_lo, &mut written_hi);
                } else {
                    ops.push(UserDataOp::UnknownOther { index: u.index, kind });
                    mark_written(u.index, &mut written_lo, &mut written_hi);
                }
            }
            RootType::Descriptor => {
                ops.push(UserDataOp::OtherRoot { index: u.index, slot: u.slot, root: OtherRootKind::Descriptor });
                mark_written(u.index, &mut written_lo, &mut written_hi);
            }
            RootType::ImmediateSampler => {
                ops.push(UserDataOp::OtherRoot {
                    index: u.index,
                    slot: u.slot,
                    root: OtherRootKind::ImmediateSampler,
                });
                mark_written(u.index, &mut written_lo, &mut written_hi);
            }
            RootType::ResourceHeap => {
                ops.push(UserDataOp::OtherRoot { index: u.index, slot: u.slot, root: OtherRootKind::ResourceHeap });
                mark_written(u.index, &mut written_lo, &mut written_hi);
            }
            RootType::SamplerHeap => {
                ops.push(UserDataOp::OtherRoot { index: u.index, slot: u.slot, root: OtherRootKind::SamplerHeap });
                mark_written(u.index, &mut written_lo, &mut written_hi);
            }
        }
        i += 1;
    }
    ops.into_boxed_slice()
}

/// One stage of a host pipeline and where its bindings go.
pub(crate) struct Stage {
    pub(crate) shader: Arc<Shader>,
    /// Direct pointer into `self.shader`'s immutable `OnceLock<Option<Translated>>`
    /// resolved once at `Stage` creation: makes [`Stage::translated`] a single
    /// load with zero `Arc<Shader> -> OnceLock::get()` chase while preserving
    /// exact pointer identity (`std::ptr::eq`).
    translated: *const Translated,
    /// Hot read-only fields mirrored from `Translated` so draw recording can
    /// read them directly off `Stage` with zero pointer chase.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) stores: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) stores_by_address: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) stores_images: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) replaced: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) has_half_views: bool,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) threads: Option<[u32; 3]>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) user_data_entries: Box<[cesium_shader::emit::UserData]>,
    /// Pre-compiled user-data write ops derived once from `t.user_data`
    /// ([`compile_user_data`]) for `draw::State::fill_user_data`.
    pub(crate) user_data_ops: Box<[UserDataOp]>,
    /// The root parameter of its user data, and its size in dwords.
    pub(crate) user_data: Option<(u32, u32)>,
    /// Root parameters of its root views: (title root parameter, ours).
    pub(crate) root_cbvs: Vec<(u8, u32)>,
    pub(crate) root_srvs: Vec<(u8, u32)>,
    /// Root UAVs: one-view tables.
    pub(crate) root_uavs: Vec<(u8, u32)>,
    /// The program walks structures by the sites table
    /// (`cesium_shader::emit::sites::listed`) and binds no host structure
    /// view: what `crate::rt::walks_bound` is told of at each bind.
    pub(crate) walks_listed: bool,
    /// Its replacement picks structures from the view heap
    /// (`crate::shader_replace::heap_structures`): each bind keeps what the
    /// heap's structure slots show (`crate::rt::heap_structures`).
    pub(crate) heap_structures: bool,
    /// The stage runs its program's quad mask variant (`Shader::quad_translated`).
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) quad: bool,
    /// What a bind reads of the stage's program ([`Plan`]).
    pub(crate) plan: Plan,
}

// SAFETY: `Stage::translated` points into the immutable `OnceLock<Option<Translated>>`
// owned by `Stage::shader: Arc<Shader>`, initialized before `Stage` construction and
// kept alive for the entire lifetime of `Stage`. `Translated` is `Send + Sync`.
unsafe impl Send for Stage {}
// SAFETY: as above.
unsafe impl Sync for Stage {}

/// What a bind of a stage reads of its program alone, laid out once when
/// the host pipeline is made (`crate::draw`'s `bind` and `table_lists`).
pub(crate) struct Plan {
    /// It reads its view tables through lists (`t<SLOT_TABLES>`).
    pub(crate) lists: bool,
    /// It reads title memory by address (`t<SLOT_MEMORY>`); it traces a
    /// host structure (a structure view's root SRV).
    pub(crate) memory: bool,
    pub(crate) structures: bool,
    /// The root SRV slots whose raw view's early bytes the shader adds
    /// (`USER_VIEW_BIAS`), one bit per slot.
    pub(crate) biased: [u64; 4],
    /// The user-data entry that holds structure view k's title address:
    /// (root parameter, dword).
    pub(crate) structure_user: [Option<(u8, u32)>; cesium_shader::emit::sites::RTAS_VIEWS as usize],
    /// The used-resource entries read through tables.
    pub(crate) table_used: Vec<cesium_shader::UsedResource>,
    /// The tables whose user-data dword the stage reads or whose entries it
    /// names, by root parameter in order.
    pub(crate) tables: Vec<TablePlan>,
}

/// One table of a [`Plan`].
pub(crate) struct TablePlan {
    pub(crate) slot: u8,
    /// Its used-resource entries.
    pub(crate) used: Vec<cesium_shader::UsedResource>,
    /// The kind the stage names entry k as (its first used-resource entry
    /// there), for k up to the highest entry it names.
    pub(crate) named: Vec<Option<cesium_shader::ResourceType>>,
    /// The entries it names, a bit each (entry k: bit k % 64 of word
    /// k / 64): what a bind tests a list's owed entries against.
    pub(crate) named_bits: Vec<u64>,
    /// The views it picks by a root constant (`root_indexed_views`).
    pub(crate) indexed: Vec<cesium_shader::resource::RootIndexedView>,
    /// The entries the shader moves halves through (`half_views`), in order,
    /// each once; and their dwords as the shader gives them.
    pub(crate) halves: Vec<u32>,
    pub(crate) half_dwords: Vec<u32>,
    /// The entries whose dword the shader takes as a view's slot alone
    /// (`slot_views`), as bits (entry k is bit k % 64 of word k / 64);
    /// `every_slot`: every entry of the table. At the others a buffer
    /// view's bytes may be named by their place.
    pub(crate) slot_bits: Vec<u64>,
    pub(crate) every_slot: bool,
    /// The constant views in the table the shader reads (`constant_reads`):
    /// dword of the view, end of its reads at fixed offsets, reads at
    /// computed ones. Diagnostics builds.
    #[cfg(feature = "diagnostics")]
    pub(crate) constant_reads: Vec<(u32, u32, u32)>,
}

impl Plan {
    fn of(t: &Translated) -> Plan {
        use cesium_shader::RootType;
        use cesium_shader::emit::{SLOT_MEMORY, SLOT_TABLES, USER_VIEW_BIAS, sites};
        let host = &t.host;
        let mut biased = [0u64; 4];
        for u in host.user_data.iter().filter(|u| u.root == RootType::Other(USER_VIEW_BIAS)) {
            biased[usize::from(u.slot / 64)] |= 1 << (u.slot % 64);
        }
        let mut structure_user = [None; sites::RTAS_VIEWS as usize];
        for (k, user) in structure_user.iter_mut().enumerate() {
            *user = host
                .user_data
                .iter()
                .find(|u| u.root == RootType::Other(sites::USER_RTAS + k as u32))
                .map(|u| (u.slot, u.dword));
        }
        let table_used: Vec<_> = t.used.iter().filter(|u| u.root == RootType::Table).copied().collect();
        let mut slots: Vec<u8> = host
            .user_data
            .iter()
            .filter(|u| u.root == RootType::Table)
            .map(|u| u.slot)
            .chain(table_used.iter().map(|u| u.slot))
            .collect();
        slots.sort_unstable();
        slots.dedup();
        let tables = slots
            .into_iter()
            .map(|slot| {
                let used: Vec<_> = table_used.iter().filter(|u| u.slot == slot).copied().collect();
                let mut named = Vec::new();
                for u in &used {
                    let k = (u.table_offset_dwords / 8) as usize;
                    if named.len() <= k {
                        named.resize(k + 1, None);
                    }
                    named[k].get_or_insert(u.kind);
                }
                let mut named_bits = vec![0u64; named.len().div_ceil(64)];
                for (k, _) in named.iter().enumerate().filter(|(_, kind)| kind.is_some()) {
                    named_bits[k / 64] |= 1 << (k % 64);
                }
                let half_dwords: Vec<u32> = host.half_views.iter().filter(|h| h.0 == slot).map(|h| h.1).collect();
                let mut halves: Vec<u32> = half_dwords.iter().map(|d| d / 8).collect();
                halves.sort_unstable();
                halves.dedup();
                TablePlan {
                    slot,
                    used,
                    named,
                    named_bits,
                    indexed: host.root_indexed_views.iter().filter(|v| v.table_slot == slot).copied().collect(),
                    halves,
                    half_dwords,
                    slot_bits: {
                        let mut bits = Vec::new();
                        for v in host.slot_views.iter().filter(|v| v.0 == slot && v.1 != cesium_shader::emit::EVERY_ENTRY) {
                            let at = v.1 as usize / 64;
                            if bits.len() <= at {
                                bits.resize(at + 1, 0u64);
                            }
                            bits[at] |= 1 << (v.1 % 64);
                        }
                        bits
                    },
                    every_slot: host.slot_views.contains(&(slot, cesium_shader::emit::EVERY_ENTRY)),
                    #[cfg(feature = "diagnostics")]
                    constant_reads: host
                        .constant_reads
                        .iter()
                        .filter(|r| r.0 == slot)
                        .map(|&(_, dword, end, computed)| (dword, end, computed))
                        .collect(),
                }
            })
            .collect();
        Plan {
            lists: host.root_srvs.contains(&SLOT_TABLES),
            memory: host.root_srvs.contains(&SLOT_MEMORY),
            structures: host.root_srvs.iter().any(|&s| sites::is_rtas_slot(s)),
            biased,
            structure_user,
            table_used,
            tables,
        }
    }

    /// Whether the shader adds the early bytes of root SRV `slot`'s raw view.
    pub(crate) fn biased(&self, slot: u8) -> bool {
        self.biased[usize::from(slot / 64)] & 1 << (slot % 64) != 0
    }
}

impl Stage {
    /// Builds a `Stage` from a shader whose target `Translated` slot is already
    /// populated (`translated` MUST borrow from `shader`).
    fn from_translated(
        shader: Arc<Shader>,
        translated: &Translated,
        user_data: Option<(u32, u32)>,
        quad: bool,
        fallback: bool,
    ) -> Self {
        let t = &translated.host;
        Stage {
            walks_listed: !t.root_srvs.iter().any(|&s| cesium_shader::emit::sites::is_rtas_slot(s))
                && u64::from_str_radix(&shader.hash, 16).is_ok_and(cesium_shader::emit::sites::listed),
            heap_structures: !fallback
                && (t.uses_heap_structures() || crate::shader_replace::heap_structures(&shader.hash)),
            translated: std::ptr::from_ref(translated),
            stores: translated.stores,
            stores_by_address: translated.stores_by_address,
            stores_images: translated.stores_images,
            replaced: translated.replaced,
            has_half_views: !t.half_views.is_empty(),
            threads: translated.threads,
            user_data_entries: t.user_data.as_slice().into(),
            user_data_ops: compile_user_data(&t.user_data),
            shader,
            user_data,
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            quad,
            plan: Plan::of(translated),
        }
    }

    #[inline(always)]
    pub(crate) fn translated(&self) -> &Translated {
        // SAFETY: `self.translated` points into the immutable `OnceLock<Option<Translated>>`
        // inside `self.shader: Arc<Shader>`, initialized before `Stage` construction and
        // kept alive as long as `self.shader` is held by `self`.
        unsafe { &*self.translated }
    }

    /// The stage's user-data descriptors inlined directly on `Stage`.
    #[cfg_attr(not(test), allow(dead_code))]
    #[inline]
    pub(crate) fn user_data_entries(&self) -> &[cesium_shader::emit::UserData] {
        &self.user_data_entries
    }
}

/// Precomputes where a compute pipeline's stage takes its first thread-group
/// base (`cesium_shader::emit::USER_GROUP_BASE`): `(root_param, dword_index)`.
fn compute_group_base(stages: &[Stage]) -> Option<(u32, u32)> {
    let stage = stages.first()?;
    let (param, _) = stage.user_data?;
    let base = cesium_shader::RootType::Other(cesium_shader::emit::USER_GROUP_BASE);
    let word = stage.user_data_entries.iter().find(|u| u.root == base)?;
    Some((param, word.index))
}

fn should_retry_without_replacement(device_healthy: bool, any_replaced: bool) -> bool {
    device_healthy && any_replaced
}

enum BuildOutcome {
    PassedOver,
    Refused,
}

fn translation(s: &Shader, quad: bool) -> Option<&Translated> {
    if quad { s.quad_translated() } else { s.translated() }
}

pub(crate) struct HostPipeline {
    /// A compute pipeline (else graphics).
    pub(crate) compute: bool,
    /// A mesh pipeline (graphics without vertex input).
    pub(crate) mesh: bool,
    pub(crate) pso: ID3D12PipelineState,
    pub(crate) root: ID3D12RootSignature,
    /// Vertex, then pixel stage, or the compute stage.
    pub(crate) stages: Vec<Stage>,
    /// The vertex buffer slots it reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) inputs: Vec<Input>,
    /// Has the geometry stage that completes the console's rectangles
    /// (`cesium_shader::emit::rect_list_gs`): its rectangle draws go out
    /// as the title gives them, three vertices a rectangle.
    pub(crate) rects: bool,
    /// Its shaders, for reports of slow submissions.
    pub(crate) name: String,
    /// Its depth, stencil, cull and blend state in short, for the frame
    /// listing (empty for compute).
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    pub(crate) state: String,
    /// The title's sample count and sample mask for it (1 and all enabled for
    /// compute): what the quad sample mask is compared with
    /// (`crate::draw::State::quad_class`).
    pub(crate) samples: u32,
    pub(crate) sample_mask: u32,
    /// A quad mask variant (`super::quad_pipeline`) of a title pipeline with
    /// no pixel stage, which it was given (`super::quad_mask_stage`).
    pub(crate) quad_stage: bool,
    /// Precomputed compute `USER_GROUP_BASE` root location `(root_param, dword_index)`
    /// matching `draw::group_base` (`None` for graphics/mesh or when unused).
    #[allow(dead_code)]
    group_base: Option<(u32, u32)>,
    /// What the card's time spent in it goes under (`crate::cardzones::pipeline`): made at its
    /// first mark and kept for the run.
    pub(crate) card_name: std::sync::OnceLock<&'static str>,
}

impl HostPipeline {
    /// Where a compute pipeline's program takes the number of its first thread
    /// group (`cesium_shader::emit::USER_GROUP_BASE`): `(root_param, dword_index)`.
    #[allow(dead_code)]
    #[inline]
    pub(crate) fn group_base(&self) -> Option<(u32, u32)> {
        self.group_base
    }
}

/// How [`with_rect_fallback`] ended.
#[derive(Debug)]
enum Fallback<T> {
    /// Made, with the rectangle geometry stage if the `bool`.
    Made(T, bool),
    /// Its blob is on disk: not made now (`super::blobs::unless_on_disk`),
    /// and not refused.
    PassedOver,
    /// The host refused it.
    Refused(windows::core::Error),
}

/// A graphics pipeline by `make(with_gs)`: with the rectangle geometry
/// stage if `gs`, once more without it (after `retrying`) if the host
/// refused that. A creation `passed_over` says was passed over, the first
/// or the one without the geometry stage, is neither tried again nor
/// refused.
fn with_rect_fallback<T>(
    gs: bool,
    mut make: impl FnMut(bool) -> windows::core::Result<T>,
    passed_over: impl Fn() -> bool,
    retrying: impl FnOnce(),
) -> Fallback<T> {
    let made = make(gs);
    if made.is_err() && passed_over() {
        return Fallback::PassedOver;
    }
    let (made, gs) = match made {
        Err(_) if gs => {
            retrying();
            (make(false), false)
        }
        made => (made, gs),
    };
    match made {
        Ok(pso) => Fallback::Made(pso, gs),
        Err(_) if passed_over() => Fallback::PassedOver,
        Err(e) => Fallback::Refused(e),
    }
}

/// Logs a pipeline that gets no host pipeline, once per reason.
fn refuse(reason: &'static str, shaders: &[Arc<Shader>]) -> Option<HostPipeline> {
    static SEEN: std::sync::Mutex<Vec<&str>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&reason) {
        seen.push(reason);
        tracing::warn!(?shaders, "host pipeline: none for this pipeline, {reason}");
    }
    None
}

impl HostPipeline {
    /// A host pipeline for vertex and pixel shaders with the graphics
    /// state `g`, or for one compute shader. With `quad`, the quad mask
    /// variant of the graphics one (`super::quad_pipeline`).
    pub(crate) fn new(shaders: &[Arc<Shader>], g: Option<&GraphicsState>, quad: bool) -> Option<HostPipeline> {
        let host = host()?;
        // The adapter does not change for the process: ask DXGI once, not
        // once per pipeline.
        static IS_AMD: OnceLock<bool> = OnceLock::new();
        let is_amd = *IS_AMD.get_or_init(|| host.is_amd());
        Self::make_on(
            &host.device,
            is_amd,
            host.mesh_shaders(),
            host.depth_bounds(),
            || {
                host.log_messages();
            },
            shaders,
            g,
            quad,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn make_on(
        device: &ID3D12Device,
        is_amd: bool,
        mesh_shaders: bool,
        depth_bounds_supported: bool,
        log_messages: impl Fn(),
        shaders: &[Arc<Shader>],
        g: Option<&GraphicsState>,
        quad: bool,
    ) -> Option<HostPipeline> {
        let _zone = cesium_tracy::zone!("host pipeline", "{shaders:?}");
        // For the report when the host device is removed: what this thread
        // has on disk from here on.
        super::blobs::label(format!("{shaders:?}"));
        let find = |stage| shaders.iter().find(|s| s.stage == stage);
        let compute = match shaders {
            [cs] if cs.stage == "compute" => Some(cs),
            _ => None,
        };
        if compute.is_none()
            && shaders
                .iter()
                .any(|s| !matches!(s.stage, "vertex" | "pixel" | "mesh"))
        {
            return refuse(
                "only vertex, mesh, pixel and compute stages are translated",
                shaders,
            );
        }
        let mesh = find("mesh");
        if quad && compute.is_some() {
            return refuse("a quad mask variant of a compute pipeline", shaders);
        }
        // The variant's pixel stage where the pipeline has none.
        let quad_stage = match (quad, find("pixel"), mesh.or(find("vertex"))) {
            (true, None, Some(first)) => Some(super::quad_mask_stage(first, false)?),
            _ => None,
        };
        // Each stage, and whether it runs its program's quad mask variant.
        let stages = if let Some(cs) = compute {
            vec![(cs, D3D12_SHADER_VISIBILITY_ALL, false)]
        } else {
            let first = match (mesh, find("vertex")) {
                (Some(ms), _) => (ms, D3D12_SHADER_VISIBILITY_MESH, false),
                (None, Some(vs)) => (vs, D3D12_SHADER_VISIBILITY_VERTEX, false),
                (None, None) => return refuse("no vertex or mesh shader", shaders),
            };
            let mut stages = vec![first];
            stages.extend(find("pixel").map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, quad)));
            stages.extend(quad_stage.as_ref().map(|ps| (ps, D3D12_SHADER_VISIBILITY_PIXEL, false)));
            stages
        };
        if mesh.is_some() && !mesh_shaders {
            return refuse("the host GPU has no mesh shaders (or no shader model 6.6)", shaders);
        }
        for &(s, _, quad) in &stages {
            translation(s, quad)?;
        }
        // The synthetic pixel stage is last, after the first stage it matches.
        let quad_stage_index = quad_stage.as_ref().map(|_| stages.len() - 1);
        let try_build = |build_stages, fallbacks| {
            Self::build_once(
                device,
                is_amd,
                depth_bounds_supported,
                &log_messages,
                shaders,
                build_stages,
                compute.is_some(),
                mesh.is_some(),
                quad_stage.is_some(),
                g,
                quad,
                fallbacks,
            )
        };
        match try_build(&stages, None) {
            Ok(pso) => Some(pso),
            Err(BuildOutcome::PassedOver) => None,
            Err(BuildOutcome::Refused) => {
                let any_replaced = stages
                    .iter()
                    .any(|&(s, _, q)| translation(s, q).is_some_and(|t| t.replaced));
                // SAFETY: plain COM query on a live device.
                let healthy = unsafe { device.GetDeviceRemovedReason() }.is_ok();
                if !should_retry_without_replacement(healthy, any_replaced) {
                    return None;
                }
                let fallbacks: Vec<bool> = stages
                    .iter()
                    .map(|&(s, _, q)| {
                        translation(s, q).is_some_and(|t| t.replaced) && s.translate_unreplaced(q).is_some()
                    })
                    .collect();
                if !fallbacks.iter().any(|&fallback| fallback) {
                    return None;
                }
                // The synthetic pixel stage's input signature came from the
                // first stage. Rebuild it when that stage uses its fallback.
                let fallback_quad_stage = if quad_stage_index.is_some() && fallbacks[0] {
                    Some(super::quad_mask_stage(stages[0].0, true)?)
                } else {
                    None
                };
                let mut fallback_stages = stages.clone();
                if let (Some(index), Some(stage)) = (quad_stage_index, fallback_quad_stage.as_ref()) {
                    fallback_stages[index].0 = stage;
                }
                tracing::warn!(
                    ?shaders,
                    "host pipeline: refused with shader replacement on healthy device, retrying with translated stages"
                );
                try_build(&fallback_stages, Some(fallbacks)).ok()
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_once(
        device: &ID3D12Device,
        is_amd: bool,
        depth_bounds_supported: bool,
        log_messages: &dyn Fn(),
        shaders: &[Arc<Shader>],
        stages: &[(&Arc<Shader>, D3D12_SHADER_VISIBILITY, bool)],
        is_compute: bool,
        is_mesh: bool,
        has_quad_stage: bool,
        g: Option<&GraphicsState>,
        quad: bool,
        fallbacks: Option<Vec<bool>>,
    ) -> Result<HostPipeline, BuildOutcome> {
        // The root signature the translated shaders' bindings define.
        let mut params: Vec<D3D12_ROOT_PARAMETER1> = Vec::new();
        // The ranges table parameters point at, alive until the root
        // signature is made.
        let mut ranges: Vec<Box<D3D12_DESCRIPTOR_RANGE1>> = Vec::new();
        let mut samplers = Vec::new();
        let mut bound = Vec::new();
        // Each stage's static samplers, for their places (`super::samplers`).
        let mut sampled: Vec<&[cesium_shader::emit::StaticSampler]> = Vec::new();
        // On AMD, place every stage's user-data root constants ahead of all
        // root views so hot per-draw constants stay in the first user-data
        // SGPRs instead of spilling behind another stage's descriptors.
        let user_data = if constants_first(is_amd) {
            let wanted = stages
                .iter()
                .enumerate()
                .map(|(k, &(shader, visibility, quad))| {
                    let t = if fallbacks.as_ref().is_some_and(|v| v[k]) {
                        shader.translate_unreplaced(quad)?
                    } else {
                        translation(shader, quad)?
                    };
                    Some((t.host.user_data_dwords(), visibility))
                })
                .collect::<Option<Vec<_>>>()
                .ok_or(BuildOutcome::Refused)?;
            hoist_user_data(&mut params, &wanted)
        } else {
            vec![None; stages.len()]
        };
        for (k, &(shader, visibility, quad)) in stages.iter().enumerate() {
            let fallback = fallbacks.as_ref().is_some_and(|v| v[k]);
            let translated = if fallback {
                shader.translate_unreplaced(quad)
            } else {
                translation(shader, quad)
            }
            .ok_or(BuildOutcome::Refused)?;
            let t = &translated.host;
            let mut stage = Stage::from_translated(shader.clone(), translated, user_data[k], quad, fallback);
            let dwords = t.user_data_dwords();
            if dwords > 0 && stage.user_data.is_none() {
                stage.user_data = Some((params.len() as u32, dwords));
                params.push(user_data_param(dwords, visibility));
            }
            for (slots, kind, out) in [
                (
                    &t.root_cbvs,
                    D3D12_ROOT_PARAMETER_TYPE_CBV,
                    &mut stage.root_cbvs,
                ),
                (
                    &t.root_srvs,
                    D3D12_ROOT_PARAMETER_TYPE_SRV,
                    &mut stage.root_srvs,
                ),
                (
                    &t.root_uavs,
                    D3D12_ROOT_PARAMETER_TYPE_UAV,
                    &mut stage.root_uavs,
                ),
            ] {
                for &slot in slots {
                    let uav = kind == D3D12_ROOT_PARAMETER_TYPE_UAV;
                    // A one-view table: the title's root UAVs, a view of
                    // the buffer's host copy whose size bounds the shader's
                    // writes, and our table lists (`SLOT_TABLES`), which the
                    // view of the scratch chunk bounds. Everything else is a
                    // root descriptor: the title's root SRVs and constant
                    // views, at their bytes in the host copy
                    // (`crate::draw`), and ours (the tables of strides and
                    // of raw view shifts, the directory of title memory by
                    // address and its fault notes, ray tracing's).
                    let tabled = if uav {
                        !(slot == cesium_shader::emit::SLOT_FAULTS
                            || slot == cesium_shader::emit::sites::SLOT_RT_COUNTS
                            || crate::rt::is_positions_slot(slot))
                    } else {
                        kind == D3D12_ROOT_PARAMETER_TYPE_SRV && slot == cesium_shader::emit::SLOT_TABLES
                    };
                    if tabled {
                        ranges.push(Box::new(D3D12_DESCRIPTOR_RANGE1 {
                            RangeType: if uav {
                                D3D12_DESCRIPTOR_RANGE_TYPE_UAV
                            } else {
                                D3D12_DESCRIPTOR_RANGE_TYPE_SRV
                            },
                            NumDescriptors: 1,
                            BaseShaderRegister: u32::from(slot),
                            RegisterSpace: ROOT_CBV_SPACE,
                            Flags: descriptor_range_flags(kind, slot),
                            OffsetInDescriptorsFromTableStart: 0,
                        }));
                        let range: *const D3D12_DESCRIPTOR_RANGE1 = &**ranges.last().expect("just pushed");
                        out.push((slot, params.len() as u32));
                        params.push(D3D12_ROOT_PARAMETER1 {
                            ParameterType: D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE,
                            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                                DescriptorTable: D3D12_ROOT_DESCRIPTOR_TABLE1 {
                                    NumDescriptorRanges: 1,
                                    pDescriptorRanges: range,
                                },
                            },
                            ShaderVisibility: visibility,
                        });
                        continue;
                    }
                    out.push((slot, params.len() as u32));
                    params.push(D3D12_ROOT_PARAMETER1 {
                        ParameterType: kind,
                        Anonymous: D3D12_ROOT_PARAMETER1_0 {
                            Descriptor: D3D12_ROOT_DESCRIPTOR1 {
                                ShaderRegister: u32::from(slot),
                                RegisterSpace: ROOT_CBV_SPACE,
                                Flags: root_descriptor_flags(kind, slot),
                            },
                        },
                        ShaderVisibility: visibility,
                    });
                }
            }
            sampled.push(&t.static_samplers);
            for (n, s) in t.static_samplers.iter().enumerate() {
                samplers.push(D3D12_STATIC_SAMPLER_DESC {
                    Filter: D3D12_FILTER(s.filter as i32),
                    AddressU: D3D12_TEXTURE_ADDRESS_MODE(s.address[0] as i32),
                    AddressV: D3D12_TEXTURE_ADDRESS_MODE(s.address[1] as i32),
                    AddressW: D3D12_TEXTURE_ADDRESS_MODE(s.address[2] as i32),
                    MipLODBias: s.mip_lod_bias,
                    MaxAnisotropy: s.max_anisotropy,
                    ComparisonFunc: D3D12_COMPARISON_FUNC(s.comparison as i32),
                    BorderColor: D3D12_STATIC_BORDER_COLOR(s.border as i32),
                    MinLOD: s.min_lod,
                    MaxLOD: s.max_lod,
                    ShaderRegister: n as u32,
                    RegisterSpace: SAMPLER_SPACE,
                    ShaderVisibility: visibility,
                });
            }
            bound.push(stage);
        }
        if is_amd {
            note_root_cost(&params);
        }
        let visible: Vec<D3D12_SHADER_VISIBILITY> = stages.iter().map(|&(_, v, _)| v).collect();
        let deny = if is_compute || !deny_unused_stages(is_amd) {
            D3D12_ROOT_SIGNATURE_FLAG_NONE
        } else {
            denied_stages(&visible)
        };
        // Where the driver keeps the static samplers: a part of the blobs'
        // names beside the root signature.
        let places = super::samplers::places(device, &sampled);
        let (root, root_blob) = match root_signature(device, &params, &samplers, is_compute, is_mesh, deny) {
            Ok(root) => root,
            Err(e) => {
                tracing::warn!(error = %e, ?shaders, "host root signature: refused");
                return Err(BuildOutcome::Refused);
            }
        };
        let code = |i: usize| {
            bound.get(i).map_or(
                D3D12_SHADER_BYTECODE::default(),
                |s| {
                    let t = s.translated();
                    D3D12_SHADER_BYTECODE {
                        pShaderBytecode: t.host.dxil.as_ptr().cast(),
                        BytecodeLength: t.host.dxil.len(),
                    }
                },
            )
        };
        // The same code as bytes for the pipeline's name on disk, borrowed
        // (a stage's DXIL runs to hundreds of kilobytes).
        let dxil = |i: usize| code_slice(bound.get(i).map(Stage::translated));
        if is_compute {
            let desc = D3D12_COMPUTE_PIPELINE_STATE_DESC {
                // SAFETY: a borrowed pointer the description never releases.
                pRootSignature: unsafe { std::mem::transmute_copy(&root) },
                CS: code(0),
                ..Default::default()
            };
            let name = super::blobs::name("compute", &root_blob, &places, &[dxil(0)], "");
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let made = super::blobs::pipeline(
                &name,
                "compute",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    device.CreateComputePipelineState(&*with_cached(&desc, cached, |d, c| d.CachedPSO = c))
                },
            );
            let pso = match made {
                Ok(pso) => pso,
                Err(_) if super::blobs::passed_over() => return Err(BuildOutcome::PassedOver),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                    log_messages();
                    return Err(BuildOutcome::Refused);
                }
            };
            tracing::trace!(?shaders, "host pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            let group_base = compute_group_base(&bound);
            return Ok(HostPipeline {
                compute: true,
                mesh: false,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: 1,
                sample_mask: u32::MAX,
                quad_stage: false,
                group_base,
                card_name: std::sync::OnceLock::new(),
            });
        }
        let Some(g) = g else {
            refuse("graphics state not kept (plain description)", shaders);
            return Err(BuildOutcome::Refused);
        };
        let depth_bounds = if g.depth_bounds {
            if depth_bounds_supported {
                true
            } else {
                static SEEN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if SEEN.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
                    tracing::warn!(
                        "depth bounds test: a pipeline enables it and the host GPU does not support it, its draws pass \
                         at every depth"
                    );
                }
                false
            }
        } else {
            false
        };
        // The variant's sample mask: all enabled, the quad mask in its place.
        let sample_mask = if quad { u32::MAX } else { g.sample_mask };
        let state = if quad { format!("{} quad mask", g.describe()) } else { g.describe() };
        if is_mesh {
            // "triangles": the stream names its topology (`mesh_pipeline`).
            let name = super::blobs::name(
                "mesh triangles",
                &root_blob,
                &places,
                &[dxil(0), dxil(1)],
                &state,
            );
            // Before the host compiles it: a crash in the driver's compiler
            // leaves this line without the "made" line after it.
            tracing::trace!(?shaders, "host pipeline: creating");
            let pso = match mesh_pipeline(device, &root, code(0), code(1), g, sample_mask, depth_bounds, &name) {
                Ok(pso) => pso,
                // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
                Err(_) if super::blobs::passed_over() => return Err(BuildOutcome::PassedOver),
                Err(e) => {
                    tracing::warn!(error = %e, ?shaders, "host mesh pipeline: refused");
                    log_messages();
                    return Err(BuildOutcome::Refused);
                }
            };
            tracing::trace!(?shaders, "host mesh pipeline: made");
            crate::host::name(&pso, || format!("{shaders:?}"));
            return Ok(HostPipeline {
                compute: false,
                mesh: true,
                pso,
                root,
                stages: bound,
                name: format!("{shaders:?}"),
                slots: 0,
                inputs: Vec::new(),
                rects: false,
                state: String::new(),
                samples: g.samples.Count.max(1),
                sample_mask: g.sample_mask,
                quad_stage: has_quad_stage,
                group_base: None,
                card_name: std::sync::OnceLock::new(),
            });
        }

        // A pipeline the title makes for rectangles gets a geometry stage
        // that completes each one from the three vertices the vertex
        // shader made. Without it (refused here or by the host) the draws
        // fall back on what `draw` does for rectangles.
        let mut rect_gs = None;
        if g.topology.0 == RECTANGLES {
            let ps = bound.get(1).map(Stage::translated);
            let vs = &bound[0].translated().host.dxil;
            match cesium_shader::emit::rect_list_gs(vs, ps.map(|t| &t.host.dxil[..])) {
                Ok(gs) => rect_gs = Some(gs),
                Err(e) => tracing::warn!(error = %e, ?shaders, "rectangle geometry stage: not made, the draws fall back"),
            }
        }
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            // SAFETY: a borrowed pointer the description never releases.
            pRootSignature: unsafe { std::mem::transmute_copy(&root) },
            VS: code(0),
            PS: code(1),
            GS: rect_gs.as_ref().map_or(D3D12_SHADER_BYTECODE::default(), |gs| {
                D3D12_SHADER_BYTECODE {
                    pShaderBytecode: gs.as_ptr().cast(),
                    BytecodeLength: gs.len(),
                }
            }),
            BlendState: host_blend(&g.blend, &g.targets),
            SampleMask: sample_mask,
            RasterizerState: g.rasterizer,
            DepthStencilState: g.depth,
            InputLayout: D3D12_INPUT_LAYOUT_DESC {
                pInputElementDescs: g.inputs.as_ptr(),
                NumElements: g.inputs.len() as u32,
            },
            IBStripCutValue: g.strip_cut,
            // The console's rectangle and quad types draw as triangles on
            // the host (see `draw`).
            PrimitiveTopologyType: match g.topology.0 {
                RECTANGLES | QUADS => D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                _ => g.topology,
            },
            NumRenderTargets: g.targets.NumRenderTargets,
            RTVFormats: g.targets.RTFormats,
            DSVFormat: g.depth_format,
            SampleDesc: g.samples,
            ..Default::default()
        };
        // A pipeline with the geometry stage has a name of its own on
        // disk; the others keep theirs.
        let name = |gs: Option<&Vec<u8>>| match gs {
            Some(gs) => super::blobs::name(
                "graphics rectangles",
                &root_blob,
                &places,
                &[dxil(0), dxil(1), &gs[..]],
                &state,
            ),
            None => {
                super::blobs::name("graphics", &root_blob, &places, &[dxil(0), dxil(1)], &state)
            }
        };
        let make = |desc: &D3D12_GRAPHICS_PIPELINE_STATE_DESC, name: &str| {
            if depth_bounds {
                return graphics_depth_bounds_pipeline(device, &root, desc, g.depth1(), name);
            }
            super::blobs::pipeline(
                name,
                "graphics",
                // SAFETY: the description points at live data; the cached
                // blob outlives the call.
                |cached| unsafe {
                    device.CreateGraphicsPipelineState(&*with_cached(desc, cached, |d, c| d.CachedPSO = c))
                },
            )
        };
        // Before the host compiles it: a crash in the driver's compiler
        // leaves this line without the "made" line after it.
        tracing::trace!(?shaders, "host pipeline: creating");
        let made = with_rect_fallback(
            rect_gs.is_some(),
            |with_gs| {
                if !with_gs {
                    desc.GS = D3D12_SHADER_BYTECODE::default();
                }
                make(&desc, &name(rect_gs.as_ref().filter(|_| with_gs)))
            },
            super::blobs::passed_over,
            || {
                tracing::warn!(?shaders, "host pipeline: refused with the rectangle geometry stage, made again without it");
                log_messages();
            },
        );
        let pso = match made {
            Fallback::Made(pso, with_gs) => {
                if !with_gs {
                    rect_gs = None;
                }
                pso
            }
            // Its blob is on disk: not made now (`super::blobs::unless_on_disk`).
            Fallback::PassedOver => return Err(BuildOutcome::PassedOver),
            Fallback::Refused(e) => {
                tracing::warn!(error = %e, ?shaders, "host pipeline: refused");
                log_messages();
                return Err(BuildOutcome::Refused);
            }
        };
        tracing::trace!(?shaders, "host pipeline: made");
        crate::host::name(&pso, || format!("{shaders:?}"));
        tracing::trace!(
            ?shaders,
            depth = ?g.depth,
            depth_bounds,
            dsv = g.depth_format.0,
            targets = ?&g.targets.RTFormats[..g.targets.NumRenderTargets.min(8) as usize],
            blend = ?g.blend.RenderTarget[0],
            cull = g.rasterizer.CullMode.0,
            "host pipeline: graphics state"
        );
        Ok(HostPipeline {
            compute: false,
            mesh: false,
            pso,
            root,
            stages: bound,
            name: format!("{shaders:?}"),
            slots: g.slots(),
            inputs: g.elements(),
            rects: rect_gs.is_some(),
            samples: g.samples.Count.max(1),
            sample_mask: g.sample_mask,
            quad_stage: has_quad_stage,
            group_base: None,
            card_name: std::sync::OnceLock::new(),
            state: {
                let (d, r, b) = (&g.depth, &g.rasterizer, &g.blend.RenderTarget[0]);
                let face = |f: &D3D12_DEPTH_STENCILOP_DESC| {
                    format!(
                        "fail {} depth-fail {} pass {} func {}",
                        f.StencilFailOp.0, f.StencilDepthFailOp.0, f.StencilPassOp.0, f.StencilFunc.0
                    )
                };
                let bounds = if depth_bounds { " bounds true" } else { "" };
                format!(
                    "depth {} write {} func {}{bounds}; stencil {} read {:#x} write {:#x} front [{}] back [{}]; cull {} front-ccw {}; blend {} src {} dst {} op {} mask {:#x}",
                    d.DepthEnable.as_bool(),
                    d.DepthWriteMask.0,
                    d.DepthFunc.0,
                    d.StencilEnable.as_bool(),
                    d.StencilReadMask,
                    d.StencilWriteMask,
                    face(&d.FrontFace),
                    face(&d.BackFace),
                    r.CullMode.0,
                    r.FrontCounterClockwise.as_bool(),
                    b.BlendEnable.as_bool(),
                    b.SrcBlend.0,
                    b.DestBlend.0,
                    b.BlendOp.0,
                    b.RenderTargetWriteMask
                )
            },
        })
    }
}

/// The host's cached pipeline in `cached` (none: an empty one), as a
/// description or a stream gives it at creation (`pipeline::blobs`).
fn cached_pso(cached: Option<&[u8]>) -> D3D12_CACHED_PIPELINE_STATE {
    cached.map_or(D3D12_CACHED_PIPELINE_STATE::default(), |bytes| D3D12_CACHED_PIPELINE_STATE {
        pCachedBlob: bytes.as_ptr().cast(),
        CachedBlobSizeInBytes: bytes.len(),
    })
}

/// A copy of `desc` with `cached` set in it by `set` (`pipeline::blobs`).
/// Bit for bit, and never dropped: the description's root signature is a
/// borrowed pointer that neither copy releases.
fn with_cached<D>(
    desc: &D,
    cached: Option<&[u8]>,
    set: impl FnOnce(&mut D, D3D12_CACHED_PIPELINE_STATE),
) -> std::mem::ManuallyDrop<D> {
    // SAFETY: a plain description; the copy is never dropped (above).
    let mut copy = std::mem::ManuallyDrop::new(unsafe { std::ptr::read(desc) });
    set(&mut copy, cached_pso(cached));
    copy
}

/// Writes one [`Sub`] field directly into a zeroed `MaybeUninit` stream struct
/// so alignment padding bytes inside and around every subobject stay zeroed
/// without any struct-value move that could reintroduce uninitialized padding.
macro_rules! write_sub {
    ($stream_ptr:expr, $field:ident, $kind:expr, $value:expr) => {{
        let sub_ptr = std::ptr::addr_of_mut!((*$stream_ptr).$field);
        std::ptr::addr_of_mut!((*sub_ptr).0).write($kind);
        std::ptr::addr_of_mut!((*sub_ptr).1).write($value);
    }};
}

/// A stream subobject: its type, then its description, pointer-aligned.
#[repr(C, align(8))]
struct Sub<T>(D3D12_PIPELINE_STATE_SUBOBJECT_TYPE, T);

fn stream_pipeline<S>(
    device: &ID3D12Device,
    stream: &mut S,
    name: &str,
    kind: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    /// The stream with a cached pipeline after its subobjects
    /// (`pipeline::blobs`).
    #[repr(C)]
    struct Cached<S> {
        stream: std::mem::ManuallyDrop<S>,
        cached: Sub<D3D12_CACHED_PIPELINE_STATE>,
    }
    let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
        SizeInBytes: size_of::<S>(),
        pPipelineStateSubobjectStream: std::ptr::from_mut(stream).cast(),
    };
    let cast;
    let device = match device2(device) {
        Some(device) => device,
        None => {
            cast = device.cast::<ID3D12Device2>()?;
            &cast
        }
    };
    super::blobs::pipeline(
        name,
        kind,
        |cached| match cached {
            // SAFETY: the stream holds whole subobjects pointing at live data.
            None => unsafe { device.CreatePipelineState(&desc) },
            Some(_) => {
                let mut with = std::mem::MaybeUninit::<Cached<S>>::zeroed();
                let ptr = with.as_mut_ptr();
                // SAFETY: `stream` holds subobjects of plain data and borrowed
                // pointers, copied byte-for-byte into zeroed memory and never
                // dropped; `cached` is initialized in place so all padding
                // bytes stay zeroed for driver `CachedPSO` validation.
                unsafe {
                    std::ptr::copy_nonoverlapping(
                        std::ptr::from_ref(stream).cast::<u8>(),
                        std::ptr::addr_of_mut!((*ptr).stream).cast::<u8>(),
                        size_of::<S>(),
                    );
                    write_sub!(ptr, cached, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_CACHED_PSO, cached_pso(cached));
                }
                let desc = D3D12_PIPELINE_STATE_STREAM_DESC {
                    SizeInBytes: size_of::<Cached<S>>(),
                    pPipelineStateSubobjectStream: ptr.cast(),
                };
                // SAFETY: as above; `with` and the cached blob outlive the call.
                unsafe { device.CreatePipelineState(&desc) }
            }
        },
    )
}

/// The host device's `ID3D12Device2`, asked of it once rather than at each
/// stream pipeline (mesh pipelines and those with the depth bounds test).
/// Shared between threads: D3D12 devices are free-threaded (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct Device2(ID3D12Device2);

/// The `ID3D12Device2` of `device` if it is the device the first stream
/// pipeline was made on and has one; `None` for any other (a test's second
/// device), whose caller asks it afresh. The kept interface holds a
/// reference on that device, so its address is never reused by another.
fn device2(device: &ID3D12Device) -> Option<&'static ID3D12Device2> {
    use windows::core::Interface;
    static DEVICE2: OnceLock<(usize, Option<Device2>)> = OnceLock::new();
    let raw = device.as_raw() as usize;
    let (saved, device2) = DEVICE2.get_or_init(|| (raw, device.cast::<ID3D12Device2>().ok().map(Device2)));
    if *saved == raw { device2.as_ref().map(|d| &d.0) } else { None }
}

/// A graphics pipeline enabling the depth bounds test: `D3D12_GRAPHICS_PIPELINE_STATE_DESC`
/// has no field for `DepthBoundsTestEnable`, so it is created and loaded as a
/// pipeline-state stream with `DEPTH_STENCIL1`.
fn graphics_depth_bounds_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    d: &D3D12_GRAPHICS_PIPELINE_STATE_DESC,
    depth: D3D12_DEPTH_STENCIL_DESC1,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream {
        root: Sub<*mut std::ffi::c_void>,
        vs: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D3D12_DEPTH_STENCIL_DESC1>,
        input: Sub<D3D12_INPUT_LAYOUT_DESC>,
        strip_cut: Sub<D3D12_INDEX_BUFFER_STRIP_CUT_VALUE>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
    }
    #[repr(C)]
    struct StreamGs {
        base: Stream,
        gs: Sub<D3D12_SHADER_BYTECODE>,
    }
    let targets = D3D12_RT_FORMAT_ARRAY {
        RTFormats: d.RTVFormats,
        NumRenderTargets: d.NumRenderTargets,
    };
    // SAFETY: `dst` points to zeroed storage for `Stream`; every field is
    // initialized in place so all subobject padding bytes remain zero.
    let init_base = |dst: *mut Stream| unsafe {
        write_sub!(dst, root, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw());
        write_sub!(dst, vs, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_VS, d.VS);
        write_sub!(dst, ps, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, d.PS);
        write_sub!(dst, blend, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, d.BlendState);
        write_sub!(dst, mask, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, d.SampleMask);
        write_sub!(dst, raster, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, d.RasterizerState);
        write_sub!(dst, depth, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1, depth);
        write_sub!(dst, input, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_INPUT_LAYOUT, d.InputLayout);
        write_sub!(dst, strip_cut, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_IB_STRIP_CUT_VALUE, d.IBStripCutValue);
        write_sub!(dst, topology, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY, d.PrimitiveTopologyType);
        write_sub!(dst, targets, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, targets);
        write_sub!(dst, dsv, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, d.DSVFormat);
        write_sub!(dst, samples, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, d.SampleDesc);
    };
    if d.GS.pShaderBytecode.is_null() {
        let mut stream = std::mem::MaybeUninit::<Stream>::zeroed();
        init_base(stream.as_mut_ptr());
        // SAFETY: `init_base` initialized every field of `Stream`.
        stream_pipeline(device, unsafe { stream.assume_init_mut() }, name, "graphics")
    } else {
        let mut stream = std::mem::MaybeUninit::<StreamGs>::zeroed();
        let ptr = stream.as_mut_ptr();
        // SAFETY: `ptr` points to zeroed `StreamGs`; every field is initialized in place.
        unsafe {
            init_base(std::ptr::addr_of_mut!((*ptr).base));
            write_sub!(ptr, gs, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_GS, d.GS);
        }
        // SAFETY: all fields of `StreamGs` are initialized.
        stream_pipeline(device, unsafe { stream.assume_init_mut() }, name, "graphics")
    }
}

/// A mesh pipeline from the title's graphics state: the pipeline-state
/// stream form (no input layout).
///
/// The stream names a triangle topology, which D3D12 does not need for a
/// mesh shader but the debug layer wants to agree with the shader (1323).
/// The translation makes triangle mesh shaders only (`mesh_prologue`
/// refuses others).
fn mesh_pipeline(
    device: &ID3D12Device,
    root: &ID3D12RootSignature,
    ms: D3D12_SHADER_BYTECODE,
    ps: D3D12_SHADER_BYTECODE,
    g: &GraphicsState,
    sample_mask: u32,
    depth_bounds: bool,
    name: &str,
) -> windows::core::Result<ID3D12PipelineState> {
    use windows::core::Interface;
    #[repr(C)]
    struct Stream<D> {
        root: Sub<*mut std::ffi::c_void>,
        ms: Sub<D3D12_SHADER_BYTECODE>,
        ps: Sub<D3D12_SHADER_BYTECODE>,
        blend: Sub<D3D12_BLEND_DESC>,
        mask: Sub<u32>,
        raster: Sub<D3D12_RASTERIZER_DESC>,
        depth: Sub<D>,
        targets: Sub<D3D12_RT_FORMAT_ARRAY>,
        dsv: Sub<DXGI_FORMAT>,
        samples: Sub<DXGI_SAMPLE_DESC>,
        topology: Sub<D3D12_PRIMITIVE_TOPOLOGY_TYPE>,
    }
    macro_rules! build_mesh_stream {
        ($depth_ty:ty, $depth_kind:expr, $depth_val:expr) => {{
            let mut stream = std::mem::MaybeUninit::<Stream<$depth_ty>>::zeroed();
            let ptr = stream.as_mut_ptr();
            // SAFETY: `ptr` points to zeroed `Stream<_>`; every field is written in
            // place so all subobject padding bytes stay zeroed for `CachedPSO`.
            unsafe {
                write_sub!(ptr, root, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_ROOT_SIGNATURE, root.as_raw());
                write_sub!(ptr, ms, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_MS, ms);
                write_sub!(ptr, ps, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PS, ps);
                write_sub!(ptr, blend, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_BLEND, host_blend(&g.blend, &g.targets));
                write_sub!(ptr, mask, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_MASK, sample_mask);
                write_sub!(ptr, raster, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RASTERIZER, g.rasterizer);
                write_sub!(ptr, depth, $depth_kind, $depth_val);
                write_sub!(ptr, targets, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_RENDER_TARGET_FORMATS, g.targets);
                write_sub!(ptr, dsv, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL_FORMAT, g.depth_format);
                write_sub!(ptr, samples, D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_SAMPLE_DESC, g.samples);
                write_sub!(
                    ptr,
                    topology,
                    D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_PRIMITIVE_TOPOLOGY,
                    D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE
                );
            }
            // SAFETY: all fields of `Stream<_>` were initialized above.
            stream_pipeline(device, unsafe { stream.assume_init_mut() }, name, "mesh")
        }};
    }
    if depth_bounds {
        build_mesh_stream!(
            D3D12_DEPTH_STENCIL_DESC1,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL1,
            g.depth1()
        )
    } else {
        build_mesh_stream!(
            D3D12_DEPTH_STENCIL_DESC,
            D3D12_PIPELINE_STATE_SUBOBJECT_TYPE_DEPTH_STENCIL,
            g.depth
        )
    }
}

/// The bytes of a stage's shader code, borrowed from its translation (none
/// for an absent stage): what [`HostPipeline::new`]'s `code` points the
/// description at.
fn code_slice(t: Option<&Translated>) -> &[u8] {
    t.map_or(&[], |t| &t.host.dxil[..])
}

/// Descriptor-range flags for a one-view descriptor table (`tabled == true`):
/// - `SLOT_TABLES` (`t252 space1`, SRV) points to our per-`HostList` bump-allocated
///   scratch chunk of table slot indices (`HostList::scratch_words`), populated
///   entirely on the CPU before `Close()` / `ExecuteCommandLists`, never written
///   by GPU shaders or copies, and held immutable until GPU completion
///   (`HostList::clear`). Under Root Signature 1.1,
///   `DESCRIPTORS_VOLATILE | DATA_STATIC_WHILE_SET_AT_EXECUTE` is valid for SRV
///   ranges and lets drivers cache table-list reads across draws without
///   volatile coherence overhead.
/// - Title root UAV tables (and any other tabled slot) stay
///   `DESCRIPTORS_VOLATILE | DATA_VOLATILE` (UAVs are shader-writable and
///   Root Signature 1.1 forbids `DATA_STATIC*` on UAV ranges).
fn descriptor_range_flags(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    slot: u8,
) -> D3D12_DESCRIPTOR_RANGE_FLAGS {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_SRV if slot == cesium_shader::emit::SLOT_TABLES => {
            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        _ => {
            D3D12_DESCRIPTOR_RANGE_FLAG_DESCRIPTORS_VOLATILE
                | D3D12_DESCRIPTOR_RANGE_FLAG_DATA_VOLATILE
        }
    }
}

/// Root-descriptor flags for a non-tabled root parameter:
/// - Provably read-only layer metadata root SRVs (`SLOT_STRIDES`, `SLOT_SHIFTS`)
///   use `DATA_STATIC_WHILE_SET_AT_EXECUTE` (never written by the GPU; entries
///   referenced by an executing draw cannot mutate while that draw's heap slot
///   is live), letting drivers cache metadata loads without volatile coherence
///   overhead.
/// - Title root CBVs (`D3D12_ROOT_PARAMETER_TYPE_CBV`) stay `DATA_VOLATILE`
///   because 256B-aligned title CBVs can bind GPU-owned `shadow.buffer` memory
///   written by compute/copies while graphics root CBVs stay bound across `Sent`
///   deduplication.
/// - `SLOT_MEMORY` (`t254`) stays `DATA_VOLATILE` because `memory.rs` mutates
///   the shared CPU-mapped directory buffer live via `fill`/`empty` while
///   earlier lists run and shaders read transitioning pages.
/// - Title root SRVs and ray-tracing TLAS SRVs (`SLOT_RTAS..+RTAS_VIEWS`) stay
///   `DATA_VOLATILE` because their backing buffers/TLASes can be written by
///   compute/copies/BLAS-TLAS builds within the same command list while bound
///   across `Sent` deduplication.
/// - All root UAVs (`SLOT_FAULTS`, `SLOT_RT_COUNTS`, `SLOT_POOL`,
///   `SLOT_INSTANCES + k`, and title UAVs) stay `DATA_VOLATILE` (Root Signature
///   1.1 forbids `DATA_STATIC*` flags on UAV root descriptors).
fn root_descriptor_flags(
    kind: D3D12_ROOT_PARAMETER_TYPE,
    slot: u8,
) -> D3D12_ROOT_DESCRIPTOR_FLAGS {
    match kind {
        D3D12_ROOT_PARAMETER_TYPE_SRV
            if matches!(
                slot,
                cesium_shader::emit::SLOT_STRIDES | cesium_shader::emit::SLOT_SHIFTS
            ) =>
        {
            D3D12_ROOT_DESCRIPTOR_FLAG_DATA_STATIC_WHILE_SET_AT_EXECUTE
        }
        _ => D3D12_ROOT_DESCRIPTOR_FLAG_DATA_VOLATILE,
    }
}

fn user_data_param(dwords: u32, visibility: D3D12_SHADER_VISIBILITY) -> D3D12_ROOT_PARAMETER1 {
    D3D12_ROOT_PARAMETER1 {
        ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
        Anonymous: D3D12_ROOT_PARAMETER1_0 {
            Constants: D3D12_ROOT_CONSTANTS {
                ShaderRegister: 0,
                RegisterSpace: USER_DATA_SPACE,
                Num32BitValues: dwords,
            },
        },
        ShaderVisibility: visibility,
    }
}

/// Pushes one user-data root constants parameter per stage of `stages`
/// (`(dwords, visibility)`, none where `dwords == 0`) onto `params`, before
/// any root view, and returns each stage's `(root index, dwords)`.
pub(crate) fn hoist_user_data(
    params: &mut Vec<D3D12_ROOT_PARAMETER1>,
    stages: &[(u32, D3D12_SHADER_VISIBILITY)],
) -> Vec<Option<(u32, u32)>> {
    stages
        .iter()
        .map(|&(dwords, visibility)| {
            (dwords > 0).then(|| {
                let at = params.len() as u32;
                params.push(user_data_param(dwords, visibility));
                (at, dwords)
            })
        })
        .collect()
}

/// On AMD (`is_amd()`), place every stage's user-data root constants ahead of
/// any stage's root views. Temporary A/B kill-switch `CESIUM_ROOT_CONSTANTS_FIRST=0`
/// disables this for comparison; remove the env var once RX 9070 XT A/B confirms
/// the win. Never enabled when `!is_amd`.
fn constants_first(is_amd: bool) -> bool {
    static DISABLED: OnceLock<bool> = OnceLock::new();
    is_amd && !*DISABLED.get_or_init(|| std::env::var_os("CESIUM_ROOT_CONSTANTS_FIRST").is_some_and(|v| v.to_str().is_some_and(|s| s.trim() == "0")))
}

/// Pure parser for the `CESIUM_ROOT_DENY_UNUSED` kill-switch: enabled unless
/// trimmed value equals `"0"`.
fn deny_unused_stages_enabled(env_val: Option<&str>) -> bool {
    !env_val.is_some_and(|s| s.trim() == "0")
}

/// Set `D3D12_ROOT_SIGNATURE_FLAG_DENY_*_SHADER_ROOT_ACCESS` for graphics
/// stages absent from the pipeline across all GPUs (AMD, NVIDIA, Intel).
/// Kill-switch `CESIUM_ROOT_DENY_UNUSED=0` disables this for A/B comparison.
fn deny_unused_stages(_is_amd: bool) -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let val = std::env::var_os("CESIUM_ROOT_DENY_UNUSED");
        deny_unused_stages_enabled(val.as_deref().and_then(|v| v.to_str()))
    })
}

/// Root dwords one AMD graphics stage can take before the driver spills the
/// rest of its root arguments to memory: an estimate of the user-data SGPRs
/// left after the ones the driver keeps for itself (heap bases, spill table
/// pointer), not a documented limit. It only drives the debug note in
/// `note_root_cost`.
const ROOT_DWORD_BUDGET: u32 = 13;

/// `(total_dwords, max_stage_dwords)` across `params` using D3D12 root cost
/// rules (constants = `Num32BitValues`, descriptor table = 1, root view = 2).
pub(crate) fn root_cost(params: &[D3D12_ROOT_PARAMETER1]) -> (u32, u32) {
    let mut total = 0u32;
    let mut all = 0u32;
    let mut vs = 0u32;
    let mut ms = 0u32;
    let mut ps = 0u32;
    for p in params {
        // SAFETY: `ParameterType` selects the active union field.
        let cost = unsafe {
            match p.ParameterType {
                D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => p.Anonymous.Constants.Num32BitValues,
                D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => 1,
                _ => 2,
            }
        };
        total += cost;
        match p.ShaderVisibility {
            D3D12_SHADER_VISIBILITY_ALL => all += cost,
            D3D12_SHADER_VISIBILITY_VERTEX => vs += cost,
            D3D12_SHADER_VISIBILITY_MESH => ms += cost,
            D3D12_SHADER_VISIBILITY_PIXEL => ps += cost,
            // Translated pipelines give geometry, hull, domain and
            // amplification no root parameter of their own, so the
            // per-stage maximum leaves them out; they still count in `total`.
            _ => {}
        }
    }
    let most = all + vs.max(ms).max(ps);
    (total, most)
}

fn note_root_cost(params: &[D3D12_ROOT_PARAMETER1]) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static PIPELINES: AtomicU64 = AtomicU64::new(0);
    static OVER_BUDGET: AtomicU64 = AtomicU64::new(0);
    let n = PIPELINES.fetch_add(1, Ordering::Relaxed) + 1;
    let (total, most) = root_cost(params);
    if most > ROOT_DWORD_BUDGET {
        let over = OVER_BUDGET.fetch_add(1, Ordering::Relaxed) + 1;
        if over.is_power_of_two() {
            tracing::debug!(
                total_dwords = total,
                max_stage_dwords = most,
                budget = ROOT_DWORD_BUDGET,
                over_budget = over,
                pipelines = n,
                "amd root signature exceeds 13-dword user-data budget"
            );
        }
    }
}

/// The stages a graphics root signature denies root access to: every stage
/// genuinely absent from `visible` (hull, domain, amplification, vertex, mesh,
/// pixel). Returns `NONE` if `ALL` visibility is present. Geometry access is
/// always kept because `rect_list_gs` may be attached after the root signature
/// is created.
pub(crate) fn denied_stages(visible: &[D3D12_SHADER_VISIBILITY]) -> D3D12_ROOT_SIGNATURE_FLAGS {
    if visible.contains(&D3D12_SHADER_VISIBILITY_ALL) {
        return D3D12_ROOT_SIGNATURE_FLAG_NONE;
    }
    let mut deny = D3D12_ROOT_SIGNATURE_FLAG_NONE;
    for (stage, flag) in [
        (D3D12_SHADER_VISIBILITY_HULL, D3D12_ROOT_SIGNATURE_FLAG_DENY_HULL_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_DOMAIN, D3D12_ROOT_SIGNATURE_FLAG_DENY_DOMAIN_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_AMPLIFICATION, D3D12_ROOT_SIGNATURE_FLAG_DENY_AMPLIFICATION_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_VERTEX, D3D12_ROOT_SIGNATURE_FLAG_DENY_VERTEX_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_MESH, D3D12_ROOT_SIGNATURE_FLAG_DENY_MESH_SHADER_ROOT_ACCESS),
        (D3D12_SHADER_VISIBILITY_PIXEL, D3D12_ROOT_SIGNATURE_FLAG_DENY_PIXEL_SHADER_ROOT_ACCESS),
    ] {
        if !visible.contains(&stage) {
            deny |= flag;
        }
    }
    deny
}

/// Top-level `D3D12_ROOT_SIGNATURE_FLAGS` for a host pipeline: compute and mesh
/// pipelines omit `ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT` (neither uses vertex
/// input layouts), and compute pipelines never set graphics stage-deny flags.
fn root_signature_flags(
    compute: bool,
    mesh: bool,
    deny: D3D12_ROOT_SIGNATURE_FLAGS,
) -> D3D12_ROOT_SIGNATURE_FLAGS {
    let input = if compute || mesh {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        D3D12_ROOT_SIGNATURE_FLAG_ALLOW_INPUT_ASSEMBLER_INPUT_LAYOUT
    };
    let deny = if compute {
        D3D12_ROOT_SIGNATURE_FLAG_NONE
    } else {
        deny
    };
    input
        | D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
        | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED
        | deny
}

/// Lossless canonical key for a `D3D12_ROOT_PARAMETER1` (every field preserved
/// verbatim so two entries compare equal if and only if they serialize to the
/// exact same root signature blob).
#[derive(Clone, PartialEq, Eq, Hash)]
enum RootParamKey {
    Constants {
        visibility: i32,
        register: u32,
        space: u32,
        dwords: u32,
    },
    Descriptor {
        kind: i32,
        visibility: i32,
        register: u32,
        space: u32,
        flags: i32,
    },
    Table {
        visibility: i32,
        ranges: Vec<(i32, u32, u32, u32, i32, u32)>,
    },
}

/// Lossless canonical key for a `D3D12_STATIC_SAMPLER_DESC` (floats compared
/// bitwise via `to_bits()` to preserve exact serialized bytes).
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StaticSamplerKey {
    filter: i32,
    address_u: i32,
    address_v: i32,
    address_w: i32,
    mip_lod_bias: u32,
    max_anisotropy: u32,
    comparison: i32,
    border: i32,
    min_lod: u32,
    max_lod: u32,
    register: u32,
    space: u32,
    visibility: i32,
}

#[derive(Clone, PartialEq, Eq, Hash)]
struct RootSigDescKey {
    flags: i32,
    params: Vec<RootParamKey>,
    samplers: Vec<StaticSamplerKey>,
}

impl RootSigDescKey {
    /// Builds a lossless canonical key from the live D3D12 root signature
    /// arrays prior to calling `D3D12SerializeVersionedRootSignature`.
    ///
    /// # Safety
    /// Every `DescriptorTable` parameter in `params` must have a valid
    /// `pDescriptorRanges` slice of `NumDescriptorRanges` elements.
    unsafe fn from_parts(
        flags: D3D12_ROOT_SIGNATURE_FLAGS,
        params: &[D3D12_ROOT_PARAMETER1],
        samplers: &[D3D12_STATIC_SAMPLER_DESC],
    ) -> Self {
        let params = params
            .iter()
            .map(|p| {
                // SAFETY: `p.ParameterType` selects the active union field.
                unsafe {
                    match p.ParameterType {
                        D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS => {
                            let c = p.Anonymous.Constants;
                            RootParamKey::Constants {
                                visibility: p.ShaderVisibility.0,
                                register: c.ShaderRegister,
                                space: c.RegisterSpace,
                                dwords: c.Num32BitValues,
                            }
                        }
                        D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE => {
                            let t = p.Anonymous.DescriptorTable;
                            let slice = if t.NumDescriptorRanges == 0 || t.pDescriptorRanges.is_null() {
                                &[]
                            } else {
                                std::slice::from_raw_parts(
                                    t.pDescriptorRanges,
                                    t.NumDescriptorRanges as usize,
                                )
                            };
                            RootParamKey::Table {
                                visibility: p.ShaderVisibility.0,
                                ranges: slice
                                    .iter()
                                    .map(|r| {
                                        (
                                            r.RangeType.0,
                                            r.NumDescriptors,
                                            r.BaseShaderRegister,
                                            r.RegisterSpace,
                                            r.Flags.0,
                                            r.OffsetInDescriptorsFromTableStart,
                                        )
                                    })
                                    .collect(),
                            }
                        }
                        other => {
                            let d = p.Anonymous.Descriptor;
                            RootParamKey::Descriptor {
                                kind: other.0,
                                visibility: p.ShaderVisibility.0,
                                register: d.ShaderRegister,
                                space: d.RegisterSpace,
                                flags: d.Flags.0,
                            }
                        }
                    }
                }
            })
            .collect();
        let samplers = samplers
            .iter()
            .map(|s| StaticSamplerKey {
                filter: s.Filter.0,
                address_u: s.AddressU.0,
                address_v: s.AddressV.0,
                address_w: s.AddressW.0,
                mip_lod_bias: s.MipLODBias.to_bits(),
                max_anisotropy: s.MaxAnisotropy,
                comparison: s.ComparisonFunc.0,
                border: s.BorderColor.0,
                min_lod: s.MinLOD.to_bits(),
                max_lod: s.MaxLOD.to_bits(),
                register: s.ShaderRegister,
                space: s.RegisterSpace,
                visibility: s.ShaderVisibility.0,
            })
            .collect();
        Self { flags: flags.0, params, samplers }
    }
}

fn root_signature(
    device: &ID3D12Device,
    params: &[D3D12_ROOT_PARAMETER1],
    samplers: &[D3D12_STATIC_SAMPLER_DESC],
    compute: bool,
    mesh: bool,
    deny: D3D12_ROOT_SIGNATURE_FLAGS,
) -> windows::core::Result<(ID3D12RootSignature, Arc<[u8]>)> {
    use windows::core::Interface;
    type DescRoots = HashMap<usize, HashMap<RootSigDescKey, (SharedRoot, Arc<[u8]>)>>;
    static DESC_ROOTS: LazyLock<RwLock<DescRoots>> = LazyLock::new(Default::default);

    let flags = root_signature_flags(compute, mesh, deny);
    let raw_device = device.as_raw() as usize;
    // SAFETY: `params` points to live descriptor ranges for this call.
    let key = unsafe { RootSigDescKey::from_parts(flags, params, samplers) };
    if let Some((root, blob)) = DESC_ROOTS
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .get(&raw_device)
        .and_then(|roots| roots.get(&key))
    {
        return Ok((root.0.clone(), Arc::clone(blob)));
    }

    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: windows::Win32::Graphics::Direct3D12::D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                NumParameters: params.len() as u32,
                pParameters: params.as_ptr(),
                NumStaticSamplers: samplers.len() as u32,
                pStaticSamplers: samplers.as_ptr(),
                Flags: flags,
            },
        },
    };
    // SAFETY: the description points at live arrays; the blob is read in
    // full before it is released.
    let (root, blob) = unsafe {
        let mut blob: Option<ID3DBlob> = None;
        let mut error: Option<ID3DBlob> = None;
        if let Err(e) = D3D12SerializeVersionedRootSignature(&desc, &mut blob, Some(&mut error)) {
            if let Some(error) = error {
                let text = std::slice::from_raw_parts(
                    error.GetBufferPointer().cast::<u8>(),
                    error.GetBufferSize(),
                );
                tracing::warn!("host root signature: not serialized: {}", String::from_utf8_lossy(text));
            }
            return Err(e);
        }
        let blob = blob.ok_or_else(windows::core::Error::empty)?;
        let bytes =
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        let shared_bytes: Arc<[u8]> = Arc::from(bytes);
        (cached_root(device, &shared_bytes)?, shared_bytes)
    };
    let mut cache = DESC_ROOTS.write().unwrap_or_else(|e| e.into_inner());
    let (kept_root, kept_blob) = cache
        .entry(raw_device)
        .or_default()
        .entry(key)
        .or_insert_with(|| (SharedRoot(root), blob));
    Ok((kept_root.0.clone(), Arc::clone(kept_blob)))
}

/// A root signature shared by every host pipeline whose serialized root
/// signature is the same. Made once, never changed after, and only read:
/// D3D12 root signatures are free-threaded immutable objects (as `make`'s
/// `Pending` relies on), and the binding marks the interface `Send + Sync`.
struct SharedRoot(ID3D12RootSignature);

/// The root signature `device` makes of the serialized `bytes`, made once
/// per device and bytes: many title pipelines translate to the same few
/// root signatures, and the host makes each anew otherwise. A failure is
/// not kept. Keyed by the device's address as well, so a second device (a
/// test's) never gets the first one's; the host itself makes one device for
/// the run (`crate::host::host`).
///
/// Keying by the raw address is sound although the map holds no reference
/// to the device itself: every root signature kept under an address is a
/// child of that device, and a D3D12 device child holds a reference on the
/// device that made it (`ID3D12DeviceChild::GetDevice` hands it back). The
/// entries are never removed, so a device with an entry here stays alive
/// for the process, and its address can never be freed and reused by
/// another device that would then be served the first one's root signatures.
fn cached_root(device: &ID3D12Device, bytes: &[u8]) -> windows::core::Result<ID3D12RootSignature> {
    use windows::core::Interface;
    type Roots = HashMap<usize, HashMap<Vec<u8>, SharedRoot>>;
    static ROOTS: LazyLock<RwLock<Roots>> = LazyLock::new(Default::default);
    let raw = device.as_raw() as usize;
    if let Some(root) = ROOTS.read().unwrap_or_else(|e| e.into_inner()).get(&raw).and_then(|roots| roots.get(bytes)) {
        return Ok(root.0.clone());
    }
    // Made outside the lock: the driver may take a while.
    // SAFETY: `bytes` is a whole serialized root signature.
    let made: ID3D12RootSignature = unsafe { device.CreateRootSignature(0, bytes)? };
    let mut roots = ROOTS.write().unwrap_or_else(|e| e.into_inner());
    // Another thread may have made the same one meanwhile: every caller
    // takes the one kept first.
    let kept = roots.entry(raw).or_default().entry(bytes.to_vec()).or_insert(SharedRoot(made));
    Ok(kept.0.clone())
}

#[cfg(test)]
mod cache_tests {
    use super::*;

    #[test]
    fn borrowed_code_names_blobs_as_copied_code_did() {
        let vs: Vec<u8> = (0..4096u32).map(|i| (i * 31 % 251) as u8).collect();
        let ps: Vec<u8> = (0..777u32).map(|i| (i * 7 % 13) as u8).collect();
        // The copies the names were made of before: a stage's bytes out of
        // its description, none for an absent stage.
        let copied = |code: Option<&[u8]>| -> Vec<u8> {
            let desc = code.map_or(D3D12_SHADER_BYTECODE::default(), |c| D3D12_SHADER_BYTECODE {
                pShaderBytecode: c.as_ptr().cast(),
                BytecodeLength: c.len(),
            });
            if desc.pShaderBytecode.is_null() {
                return Vec::new();
            }
            // SAFETY: points at `code`, alive here.
            unsafe { std::slice::from_raw_parts(desc.pShaderBytecode.cast::<u8>(), desc.BytecodeLength) }.to_vec()
        };
        let root = [9u8, 8, 7];
        let gs = [5u8; 33];
        let none = super::super::samplers::Places::none();
        for (kind, code, state) in [
            ("compute", vec![Some(&vs[..])], ""),
            ("graphics", vec![Some(&vs[..]), Some(&ps[..])], "state"),
            ("graphics", vec![Some(&vs[..]), None], "state"),
            ("mesh triangles", vec![Some(&ps[..]), Some(&vs[..])], "mesh state"),
        ] {
            let borrowed: Vec<&[u8]> = code.iter().map(|c| c.unwrap_or(&[])).collect();
            let copies: Vec<Vec<u8>> = code.iter().map(|&c| copied(c)).collect();
            let copies: Vec<&[u8]> = copies.iter().map(|c| &c[..]).collect();
            assert_eq!(
                super::super::blobs::name(kind, &root, &none, &borrowed, state),
                super::super::blobs::name(kind, &root, &none, &copies, state),
                "{kind}"
            );
            let mut with_gs = borrowed.clone();
            with_gs.push(&gs);
            let mut copies_gs = copies.clone();
            copies_gs.push(&gs);
            assert_eq!(
                super::super::blobs::name(kind, &root, &none, &with_gs, state),
                super::super::blobs::name(kind, &root, &none, &copies_gs, state),
            );
        }
        assert!(code_slice(None).is_empty());
    }

    /// A serialized root signature with `constants` root constants.
    fn serialized_root(constants: u32) -> Vec<u8> {
        let param = D3D12_ROOT_PARAMETER1 {
            ParameterType: D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            Anonymous: D3D12_ROOT_PARAMETER1_0 {
                Constants: D3D12_ROOT_CONSTANTS { ShaderRegister: 0, RegisterSpace: 0, Num32BitValues: constants },
            },
            ShaderVisibility: D3D12_SHADER_VISIBILITY_ALL,
        };
        let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
            Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
            Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
                Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 { NumParameters: 1, pParameters: &param, ..Default::default() },
            },
        };
        let mut blob: Option<ID3DBlob> = None;
        // SAFETY: the description points at `param`, alive here.
        unsafe {
            D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).expect("serialized");
            let blob = blob.expect("blob");
            std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize()).to_vec()
        }
    }

    #[test]
    #[ignore = "requires a D3D12 hardware adapter and WARP"]
    fn root_signatures_and_device2_are_kept_per_device() {
        use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
        use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
        use windows::core::Interface;
        let device = |adapter: Option<&windows::core::IUnknown>| {
            let mut device: Option<ID3D12Device> = None;
            // SAFETY: a plain device creation.
            unsafe { D3D12CreateDevice(adapter, D3D_FEATURE_LEVEL_11_0, &mut device) }.expect("device");
            device.expect("device")
        };
        let hardware = device(None);
        // SAFETY: plain DXGI calls.
        let warp: IDXGIAdapter = unsafe { CreateDXGIFactory1::<IDXGIFactory4>().expect("factory").EnumWarpAdapter() }
            .expect("WARP");
        let warp = device(Some(&warp.cast().expect("IUnknown")));
        // vkd3d-proton (cesium under Wine) hands back the hardware device for
        // the WARP adapter, so there is no second device to compare with.
        let two_devices = hardware.as_raw() != warp.as_raw();
        if !two_devices {
            eprintln!("WARP gave the hardware device itself; the cross-device checks are skipped");
        }

        let (four, eight) = (serialized_root(4), serialized_root(8));
        let a = cached_root(&hardware, &four).expect("made");
        let b = cached_root(&hardware, &four).expect("kept");
        assert_eq!(a.as_raw(), b.as_raw(), "one root signature per device and bytes");
        assert_ne!(a.as_raw(), cached_root(&hardware, &eight).expect("made").as_raw());
        if two_devices {
            let w = cached_root(&warp, &four).expect("made on WARP");
            assert_ne!(a.as_raw(), w.as_raw(), "another device makes its own");
            assert_eq!(
                w.as_raw(),
                cached_root(&warp, &four).expect("kept").as_raw()
            );
        }
        assert!(cached_root(&hardware, b"not a root signature").is_err());
        assert!(cached_root(&hardware, b"not a root signature").is_err(), "a failure is not kept");

        let first = device2(&hardware).expect("ID3D12Device2");
        assert!(std::ptr::eq(first, device2(&hardware).expect("kept")));
        if two_devices {
            assert!(device2(&warp).is_none(), "another device asks afresh");
        }
    }
}

#[cfg(test)]
mod quad_mask_tests {
    use super::*;

    /// A state that takes the quad mask: depth test on, depth format 20
    /// (`DXGI_FORMAT_D32_FLOAT_S8X24_UINT`), triangles, one sample.
    fn eligible() -> GraphicsState {
        let mut g = GraphicsState::default();
        g.depth.DepthEnable = true.into();
        g.depth_format = DXGI_FORMAT(20);
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(3);
        g.samples.Count = 1;
        g
    }

    #[test]
    fn takes_quad_mask_accepts_depth_tested_single_sample_triangles() {
        assert!(eligible().takes_quad_mask());
    }

    #[test]
    fn takes_quad_mask_rejects_each_other_case() {
        let mut g = eligible();
        g.depth.DepthEnable = false.into();
        assert!(!g.takes_quad_mask(), "depth test off");

        let mut g = eligible();
        g.depth_format = DXGI_FORMAT(40); // D32_FLOAT
        assert!(!g.takes_quad_mask(), "other depth format");
        g.depth_format = DXGI_FORMAT(0);
        assert!(!g.takes_quad_mask(), "no depth format");

        for topology in [0, 1, 2, 4] {
            let mut g = eligible();
            g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE(topology);
            assert!(!g.takes_quad_mask(), "topology type {topology}");
        }

        for count in [2, 4, 8] {
            let mut g = eligible();
            g.samples.Count = count;
            assert!(!g.takes_quad_mask(), "{count} samples");
        }
    }

    #[test]
    fn the_default_state_does_not_take_the_quad_mask() {
        // Topology undefined and no depth format: not prewarmed.
        assert!(!GraphicsState::default().takes_quad_mask());
    }
}

#[cfg(test)]
mod replacement_fallback_tests {
    use super::*;
    use cesium_shader::{HwStage, emit::{HostShader, UserData}};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::core::s;

    fn host_shader(stage: HwStage, dxil: Vec<u8>, user_data_count: u32) -> HostShader {
        HostShader {
            stage,
            dxil,
            user_data: (0..user_data_count)
                .map(|i| UserData {
                    index: i,
                    root: cesium_shader::RootType::Table,
                    slot: 0,
                    dword: i,
                })
                .collect(),
            samplers: Vec::new(),
            static_samplers: Vec::new(),
            root_cbvs: Vec::new(),
            root_srvs: Vec::new(),
            root_uavs: Vec::new(),
            root_indexed_views: Vec::new(),
            half_views: Vec::new(),
            half_accesses: 0,
            lds_meetings: [0; 2],
            constant_reads: Vec::new(),
            slot_views: Vec::new(),
        }
    }

    fn translated(stage: HwStage, dxil: Vec<u8>, user_data_count: u32, replaced: bool) -> Translated {
        Translated {
            host: host_shader(stage, dxil, user_data_count),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: false,
            depth_first: false,
            diag: None,
            threads: None,
            replaced,
        }
    }

    #[test]
    fn quad_mask_without_pixel_uses_fallback_vertex_translation() {
        let replaced_dxil = vec![1, 2, 3];
        let fallback_dxil = vec![4, 5, 6];
        // With no title pixel shader, quad=true synthesizes one from the
        // first (vertex/mesh) stage. Its source must follow that stage on retry.
        let vertex = Shader::for_test(
            "vertex",
            "0000000000000001",
            translated(HwStage::Vs, replaced_dxil.clone(), 0, true),
            Some(translated(HwStage::Vs, fallback_dxil.clone(), 0, false)),
        );
        assert_eq!(
            super::super::quad_mask_source(&vertex, false).unwrap().host.dxil,
            replaced_dxil
        );
        assert_eq!(
            super::super::quad_mask_source(&vertex, true).unwrap().host.dxil,
            fallback_dxil
        );
    }

    #[test]
    fn refused_replacement_falls_back_to_translated_stage_on_healthy_device() {
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the default adapter.
        if unsafe { D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("no D3D12 device: skipped");
            return;
        }
        let device = device.expect("device");
        let vs_code = crate::host::compile(
            "struct Out { float4 pos : SV_Position; float2 uv : TEXCOORD0; };
             Out main(uint id : SV_VertexID) {
                 Out o; o.pos = float4(0, 0, 0, 1); o.uv = float2(0, 0); return o;
             }",
            s!("main"),
            s!("vs_5_1"),
        )
        .expect("vs");
        let ps_original = crate::host::compile(
            "float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD0) : SV_Target {
                 return float4(uv, 0, 1);
             }",
            s!("main"),
            s!("ps_5_1"),
        )
        .expect("ps_original");
        let ps_mismatched = crate::host::compile(
            "float4 main(float4 pos : SV_Position, float2 uv : TEXCOORD1) : SV_Target {
                 return float4(uv, 0, 1);
             }",
            s!("main"),
            s!("ps_5_1"),
        )
        .expect("ps_mismatched");

        let vs = Shader::for_test("vertex", "0000000000000001", translated(HwStage::Vs, vs_code.clone(), 0, false), None);
        let ps = Shader::for_test(
            "pixel",
            "0000000000000002",
            translated(HwStage::Ps, ps_mismatched.clone(), 0, true),
            Some(translated(HwStage::Ps, ps_original.clone(), 1, false)),
        );

        let mut g = GraphicsState::default();
        g.topology = D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE;
        g.depth.DepthEnable = false.into();
        g.depth.DepthWriteMask = D3D12_DEPTH_WRITE_MASK_ZERO;
        g.targets.NumRenderTargets = 1;
        g.targets.RTFormats[0] = DXGI_FORMAT_R8G8B8A8_UNORM;

        // Distinct user_data size on the translated fallback proves the retry
        // rebuilds bindings, root signature, and blob identity from it.
        let fallback_pso = HostPipeline::make_on(
            &device,
            false,
            false,
            false,
            || {},
            &[vs.clone(), ps.clone()],
            Some(&g),
            false,
        )
        .expect("healthy device should fall back to translated PS after replacement is refused");
        let fallback_blob = super::super::blobs::take_last_name().expect("fallback blob name");

        assert!(!fallback_pso.stages[1].translated().replaced);
        assert_eq!(fallback_pso.stages[1].translated().host.dxil, ps_original);
        assert_eq!(fallback_pso.stages[1].user_data, Some((0, 4)));
        assert!(!fallback_pso.stages[1].heap_structures);
        let cached_fallback = ps.translate_unreplaced(false).expect("fallback translation cached on Shader");
        assert!(std::ptr::eq(fallback_pso.stages[1].translated(), cached_fallback));

        // A second distinct PSO for the same shader must share the cached translation.
        let original_sample_mask = g.sample_mask;
        g.sample_mask ^= 1;
        let repeated_pso = HostPipeline::make_on(
            &device,
            false,
            false,
            false,
            || {},
            &[vs.clone(), ps.clone()],
            Some(&g),
            false,
        )
        .expect("second PSO should reuse the cached fallback translation");
        assert!(std::ptr::eq(cached_fallback, repeated_pso.stages[1].translated()));
        g.sample_mask = original_sample_mask;

        // Compare against building directly with the unreplaced PS: blob identity must match.
        let direct_ps = Shader::for_test(
            "pixel",
            "0000000000000002",
            translated(HwStage::Ps, ps_original.clone(), 1, false),
            None,
        );
        let _direct_pso = HostPipeline::make_on(
            &device,
            false,
            false,
            false,
            || {},
            &[vs, direct_ps],
            Some(&g),
            false,
        )
        .expect("direct unreplaced PS builds");
        let direct_blob = super::super::blobs::take_last_name().expect("direct blob name");
        assert_eq!(fallback_blob, direct_blob, "fallback must use the translated stage's blob identity");

        // An unreplaced mismatch must not trigger a fallback translation.
        let unreplaced_ps = Shader::for_test(
            "pixel",
            "0000000000000003",
            translated(HwStage::Ps, ps_mismatched, 0, false),
            None,
        );
        let refused = HostPipeline::make_on(
            &device,
            false,
            false,
            false,
            || {},
            &[
                Shader::for_test("vertex", "0000000000000001", translated(HwStage::Vs, vs_code, 0, false), None),
                unreplaced_ps.clone(),
            ],
            Some(&g),
            false,
        );
        assert!(refused.is_none());
        assert!(unreplaced_ps.unreplaced.get().is_none(), "unreplaced mismatch must not attempt a fallback translation");
        assert!(!should_retry_without_replacement(false, true));
        assert!(!should_retry_without_replacement(true, false));
        assert!(should_retry_without_replacement(true, true));
    }

    #[test]
    fn stage_inlines_hot_translated_metadata_and_compute_group_base_matches() {
        use cesium_shader::emit::{USER_GROUP_BASE, UserData};
        use cesium_shader::RootType;

        let mut host = host_shader(HwStage::Cs, vec![1, 2, 3, 4], 3);
        host.user_data = vec![
            UserData { index: 0, slot: 0, root: RootType::Table, dword: 0 },
            UserData { index: 2, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 },
        ];
        host.half_views = vec![(0, 8)];
        let tr = Translated {
            host,
            used: Vec::new(),
            stores: true,
            stores_by_address: true,
            stores_images: false,
            depth_first: false,
            diag: None,
            threads: Some([8, 8, 1]),
            replaced: true,
        };
        let fallback_tr = Translated {
            host: host_shader(HwStage::Cs, vec![9, 9], 1),
            used: Vec::new(),
            stores: false,
            stores_by_address: false,
            stores_images: true,
            depth_first: false,
            diag: None,
            threads: Some([4, 4, 1]),
            replaced: false,
        };
        let shader = Shader::for_test("compute", "0000000000000042", tr, Some(fallback_tr));

        let primary = shader.translated().expect("primary translation");
        let stage = Stage::from_translated(shader.clone(), primary, Some((5, 3)), false, false);
        assert!(std::ptr::eq(stage.translated(), primary));
        assert!(stage.stores);
        assert!(stage.stores_by_address);
        assert!(!stage.stores_images);
        assert!(stage.replaced);
        assert!(stage.has_half_views);
        assert!(!stage.quad);
        assert_eq!(stage.threads, Some([8, 8, 1]));
        assert_eq!(stage.user_data_entries().len(), 2);
        assert_eq!(compute_group_base(&[stage]), Some((5, 2)));

        // Without `user_data` root param, `compute_group_base` returns `None`.
        let no_param = Stage::from_translated(shader.clone(), primary, None, true, false);
        assert!(no_param.quad);
        assert_eq!(compute_group_base(&[no_param]), None);

        // Fallback stage caches the unreplaced translation pointer and mirrors its fields.
        let unreplaced = shader.translate_unreplaced(false).expect("fallback translation");
        let fb_stage = Stage::from_translated(shader.clone(), unreplaced, Some((1, 1)), false, true);
        assert!(std::ptr::eq(fb_stage.translated(), unreplaced));
        assert!(!fb_stage.stores);
        assert!(!fb_stage.stores_by_address);
        assert!(fb_stage.stores_images);
        assert!(!fb_stage.replaced);
        assert!(!fb_stage.has_half_views);
        assert_eq!(fb_stage.threads, Some([4, 4, 1]));
        assert_eq!(compute_group_base(&[fb_stage]), None);
    }

    #[test]
    fn compile_user_data_coalesces_constants_elides_static_zeros_and_preserves_aliases() {
        use super::{OtherRootKind, UserDataOp, compile_user_data};
        use cesium_shader::RootType;
        use cesium_shader::emit::{
            USER_GROUP_BASE, USER_MEMORY_BASE, USER_QUAD_MASK, USER_VIEW_ADDRESS, USER_VIEW_BIAS,
            USER_ZERO, UserData, sites,
        };

        let entries = [
            // Static zero on unwritten index -> elided.
            UserData { index: 0, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 },
            UserData { index: 1, slot: 0, root: RootType::Other(USER_GROUP_BASE), dword: 0 },
            UserData { index: 2, slot: 0, root: RootType::Other(sites::USER_RTAS), dword: 0 },
            UserData { index: 7, slot: 0, root: RootType::Other(sites::USER_RTAS_HEAP), dword: 0 },
            // Table op.
            UserData { index: 3, slot: 4, root: RootType::Table, dword: 0 },
            // Contiguous 3-dword constant run -> single ConstantRun.
            UserData { index: 4, slot: 2, root: RootType::Constants, dword: 10 },
            UserData { index: 5, slot: 2, root: RootType::Constants, dword: 11 },
            UserData { index: 6, slot: 2, root: RootType::Constants, dword: 12 },
            // Non-contiguous constant -> single Constant.
            UserData { index: 8, slot: 2, root: RootType::Constants, dword: 20 },
            // Host-computed specials.
            UserData { index: 9, slot: 0, root: RootType::Other(USER_QUAD_MASK), dword: 0 },
            UserData { index: 10, slot: 0, root: RootType::Other(USER_MEMORY_BASE), dword: 0 },
            UserData { index: 11, slot: 5, root: RootType::Other(USER_VIEW_BIAS), dword: 0 },
            UserData { index: 12, slot: 6, root: RootType::Other(USER_VIEW_ADDRESS), dword: 8 },
            UserData { index: 13, slot: 6, root: RootType::Other(USER_VIEW_ADDRESS + 1), dword: 8 },
            // Zero aliasing previously written index 4 -> preserved as explicit Zero.
            UserData { index: 4, slot: 0, root: RootType::Other(USER_ZERO), dword: 0 },
            // Unknown other & unhandled root type.
            UserData { index: 14, slot: 0, root: RootType::Other(0xDEAD), dword: 0 },
            UserData { index: 15, slot: 7, root: RootType::ResourceHeap, dword: 0 },
        ];

        let ops = compile_user_data(&entries);
        assert_eq!(
            &*ops,
            &[
                UserDataOp::Table { index: 3, slot: 4 },
                UserDataOp::ConstantRun { index: 4, slot: 2, dword: 10, count: 3 },
                UserDataOp::Constant { index: 8, slot: 2, dword: 20 },
                UserDataOp::QuadMask { index: 9 },
                UserDataOp::MemoryBase { index: 10 },
                UserDataOp::ViewBias { index: 11, slot: 5 },
                UserDataOp::ViewAddress { index: 12, slot: 6, dword: 8, high: false },
                UserDataOp::ViewAddress { index: 13, slot: 6, dword: 8, high: true },
                UserDataOp::Zero { index: 4 },
                UserDataOp::UnknownOther { index: 14, kind: 0xDEAD },
                UserDataOp::OtherRoot { index: 15, slot: 7, root: OtherRootKind::ResourceHeap },
            ]
        );
    }
}
