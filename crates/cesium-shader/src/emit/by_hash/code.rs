// The entries of `by_hash::CODE`: data only, read by the code there (which says what
// an entry means); not part of the translator's identity (`crate::sources`): each
// program's cache key takes what applies to it (`crate::emit::rules_for`).
{
// Rasterizer-ordered pixel shading entry patch: substitutes the 9 console-only
// collision-wave-id / exiting-wave-id instructions with a constant wave id of 1
// (packer 0, no overlap) so overlapping pixel accesses rely on host ROV ordering
// (`by_hash::ORDERED_VIEWS`) without touching any surrounding shader instructions.
const POPS_NO_WAIT_EDITS: &[(usize, u32)] = &[
    (0x00, 0xBE81_0380), // s_mov_b32 s1, 0 (packer 0)
    (0x04, 0xBF80_0000), // s_nop 0 (clear literal word)
    (0x10, 0xBE82_0381), // s_mov_b32 s2, 1 (wave id 1)
    (0x14, 0xBF80_0000), // s_nop 0 (clear literal word)
    (0x28, 0xBE85_0380), // s_mov_b32 s5, 0 (newest overlapped wave 0)
    (0x2c, 0xBF80_0000), // s_nop 0 (clear literal word)
    (0x34, 0xBE80_0380), // s_mov_b32 s0, 0 (no overlap bit)
    (0x58, 0x8102_0481), // s_add_i32 s2, 1, s4 (substitute exiting wave id = 1)
    (0x88, 0x8100_0481), // s_add_i32 s0, 1, s4 (substitute exiting wave id = 1)
];

&[
    // Heap-defrag compute shader (two builds): thread groups of 128, two console waves, LDS.
    // Replaces the 64-lane cross-lane scan (0xcc..0x5dc) with clean-room single-lane
    // loops (`DEFRAG_SCAN`) on wave32 hosts so wave0 and wave1 produce identical LDS
    // block lists without cross-lane instructions or mismatched group barriers.
    // Container hash prefix 02384a60fda6f2d0.
    Code {
        len: 2880,
        fnv: 0xbb0a_7864_d480_5479,
        every_host: false,
        patch: CodePatch::Range {
            from: 0xcc,
            to: 0x5dc,
            words: DEFRAG_SCAN,
        },
    },
    // Second build of the same heap-defrag compute shader (22338086ea4c5364).
    Code {
        len: 2880,
        fnv: 0xd18d_1f34_9527_02ae,
        every_host: false,
        patch: CodePatch::Range {
            from: 0xcc,
            to: 0x5dc,
            words: DEFRAG_SCAN,
        },
    },
    // Tessellation chunk-offset compute pass (792af18f4ca4c474): writes (x, 1, 1, 0) instead
    // of (x, 0, 0, 0) for indirect DispatchMesh arguments so host D3D12 executes x*1*1 groups.
    Code {
        len: 768,
        fnv: 0x89a2_528d_b866_59d0,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x1c4,
            to: 0x1cc,
            words: &[
                0x7E0A_0281, // 1c4 v_mov_b32 v5, 1
                0x7E0C_0281, // 1c8 v_mov_b32 v6, 1
            ],
        },
    },
    // Ten rasterizer-ordered pixel shader builds (`LOAD_COLLISION_WAVEID` set):
    // patch only the 9 console-only POPS collision/exiting-wave-id words at runtime.
    // 8c5ae9ea0f2158eb
    Code {
        len: 12544,
        fnv: 0xc0b5_fee4_8189_eac6,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // a76619e2dcb45652
    Code {
        len: 12544,
        fnv: 0x0d3d_a701_c314_2bfc,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // aafcf40b30b9df18
    Code {
        len: 12544,
        fnv: 0x9dae_2159_b3ba_f2da,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // c1dacd75698a5db8
    Code {
        len: 12544,
        fnv: 0x360c_f888_fda3_ba53,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // c94ff21793ffd81e
    Code {
        len: 12544,
        fnv: 0xb9e3_5213_7512_6957,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // f0296ce9fbe481cb
    Code {
        len: 12544,
        fnv: 0x6e52_c079_642e_05b6,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2d3c,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // 09cee52e3ebbdf51
    Code {
        len: 13120,
        fnv: 0xafe8_a8de_c021_bf16,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2f94,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // 1b1bee1ab00a82b5
    Code {
        len: 13120,
        fnv: 0x666d_e27d_4f9d_bbb1,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2f94,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // 5ac9e7769a54e90c
    Code {
        len: 13120,
        fnv: 0x05f9_7ee1_33cf_94b3,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2f94,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // bb3f113d13bd2788
    Code {
        len: 13120,
        fnv: 0x3865_f318_9dcb_baa7,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2f94,
            edits: POPS_NO_WAIT_EDITS,
        },
    },
    // Visibility voxelization pixel pass (405bfb31f54125ae): moves scalar park from lane 3
    // (which held an earlier lane mask on a converging edge) to unused lane 5 in the single
    // `v_writelane_b32` (0x2df8, operand word at 0x2dfc) / `v_readlane_b32` (0x3184, operand
    // word at 0x3188) pair without copying any intervening instructions.
    Code {
        len: 17024,
        fnv: 0xa936_ffd2_ae90_59be,
        every_host: true,
        patch: CodePatch::Sparse {
            base: 0x2dfc,
            edits: &[
                (0x000, 0x0001_0A3B), // 0x2dfc: v_writelane_b32 v56, s59, 5 (was lane 3)
                (0x38c, 0x0001_0B38), // 0x3188: v_readlane_b32 s59, v56, 5 (was lane 3)
            ],
        },
    },
    // Tiled volumetric transmission pass (5dc3b25986622949): removes the thread-0-only guard
    // (`v_cmpx_eq_u32` at 0x224) before writing LDS[0]=0 / LDS[4]=-1 so active water lanes
    // initialize LDS even when thread 0 is inactive/dry.
    Code {
        len: 14528,
        fnv: 0xdd96_a4a9_16a1_62b7,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x224,
            to: 0x228,
            words: &[0xBF80_0000], // 224 s_nop 0
        },
    },
    // Tiled local-lights volumetric pass (6f225b641c5b0708): same LDS init guard removal.
    Code {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x238,
            to: 0x23c,
            words: &[0xBF80_0000], // 238 s_nop 0
        },
    },
    // Tiled local-lights volumetric pass (6f225b641c5b0708), wave32 fix: keeps the active light
    // bitmask in s88 directly instead of bouncing through v105 / v_readfirstlane_b32 where a
    // wave32 half without active lanes would read an unwritten VGPR.
    Code {
        len: 22592,
        fnv: 0x8ea4_3934_218a_8a8f,
        every_host: false,
        patch: CodePatch::Range {
            from: 0x3030,
            to: 0x3044,
            words: &[
                0xBED8_0300, // 3030 s_mov_b32 s88, s0
                0xBF82_0002, // 3034 s_branch 2 (to 0x3040)
                0xBED8_0306, // 3038 s_mov_b32 s88, s6
                // 303c s_nop 0; 3040 s_nop 0
            ],
        },
    },
    // Full-frame volumetric transmission pass (6871d6e4b3ac9a10): LDS init guard removal
    // on both water-path copies (0x1c0 and 0x58b8).
    Code {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x1c0,
            to: 0x1c4,
            words: &[0xBF80_0000], // 1c0 s_nop 0
        },
    },
    Code {
        len: 44800,
        fnv: 0x19f9_5310_bb6c_3a94,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x58b8,
            to: 0x58bc,
            words: &[0xBF80_0000], // 58b8 s_nop 0
        },
    },
    // Portal-only volumetric transmission pass (a10179ab7eda0dc3): same LDS init guard removal
    // on both water-path copies (0x1c0 and 0x5728).
    Code {
        len: 44032,
        fnv: 0x3167_8bb5_96b1_579e,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x1c0,
            to: 0x1c4,
            words: &[0xBF80_0000], // 1c0 s_nop 0
        },
    },
    Code {
        len: 44032,
        fnv: 0x3167_8bb5_96b1_579e,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x5728,
            to: 0x572c,
            words: &[0xBF80_0000], // 5728 s_nop 0
        },
    },
    // Volumetric fog tile-list pass (022eb4531da1421b): bounds-checks 2x2 tile coordinates
    // against grid dimensions so edge padding never claims a slot in the compacted lists.
    Code {
        len: 2240,
        fnv: 0x344d95a200f626b7,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x708,
            to: 0x718,
            words: &[
                0xBF88_002A,              // s_cbranch_execz 0x7b4 (same exit, after the last barrier)
                0xF424_0318, 0xFA00_0B90, // s_buffer_load_dwordx2 s[12:13], s[48:51], 0xb90
                0xBF8C_C07F,              // s_waitcnt lgkmcnt(0)
            ],
        },
    },
    Code {
        len: 2240,
        fnv: 0x344d95a200f626b7,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x750,
            to: 0x75c,
            words: include!("fog_tile_bounds.rs"),
        },
    },
    Code {
        len: 2240,
        fnv: 0x344d95a200f626b7,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x76c,
            to: 0x780,
            words: &[
                0xD501_0002, 0x0011_0081, // v_cndmask_b32 v2, 1, 0, s4 (fold the list-select XOR)
                0xD76F_0000, 0x0415_2100, // v_lshl_or_b32 v0, v0, 16, v5 (pack x:y)
                0x7E02_0280,              // v_mov_b32 v1, 0 (unused output channel)
            ],
        },
    },
    Code {
        len: 2240,
        fnv: 0x344d95a200f626b7,
        every_host: true,
        patch: CodePatch::Range {
            from: 0x798,
            to: 0x79c,
            words: &[0x9304_0D0C], // s_mul_i32 s4, s12, s13 (the list stride)
        },
    },
]
}
