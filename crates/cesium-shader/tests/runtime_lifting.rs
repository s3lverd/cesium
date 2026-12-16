//! Synthetic GFX10/IR regression tests for dynamic runtime BVH-walk lifting
//! (`emit/sites` + `emit/rayquery`).

use cesium_shader::emit::sites::{self, LiftOutcome, SLOT_RTAS, USER_RTAS};
use cesium_shader::native::{ComputeIo, StageIo};
use cesium_shader::{
    Container, FourCC, HwStage, LIFTER_VERSION, NativeProgram, RootParam, RootType, emit,
};

fn minimal_container(tag: u32) -> Vec<u8> {
    let part_data = tag.to_le_bytes();
    let part_len = part_data.len() as u32;
    let header_len = 32u32 + 4u32;
    let total_len = header_len + 8 + part_len;
    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]);
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&FourCC::DXIL.0);
    out.extend_from_slice(&part_len.to_le_bytes());
    out.extend_from_slice(&part_data);
    out
}

/// Encodes `s_load_dwordx4 s[dst..dst+3], s[base..base+1], offset` (SMEM op 2, soffset=NULL=125).
fn s_load_dwordx4(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000 | (2u32 << 18) | (u32::from(dst) << 6) | u32::from(base >> 1);
    let w1 = (125u32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

/// Encodes `v_mov_b32_e32 v<dst>, <src>` (VOP1 op 1). `src` is 128+k for inline const, 256+v for VGPR, s for SGPR.
fn v_mov_b32(dst: u8, src: u32) -> u32 {
    0x7E00_0000 | (u32::from(dst) << 17) | (1u32 << 9) | (src & 0x1FF)
}

/// Encodes `v_and_b32_e32 v<dst>, <src0>, v<vsrc1>` (VOP2 op 0x1B).
fn v_and_b32_lit(dst: u8, lit: u32, vsrc1: u8) -> [u32; 2] {
    let w0 = (0x1Bu32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | 255;
    [w0, lit]
}

/// Encodes `v_cmp_eq_u32_e32 vcc, <src0>, v<vsrc1>` (VOPC op 0xC2).
fn v_cmp_eq_u32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xC2u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `s_cbranch_vccz <simm16>` (SOPP op 6).
fn s_cbranch_vccz(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (6u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `s_branch <simm16>` (SOPP op 2).
fn s_branch(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (2u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `s_mov_b32 s<dst>, <src>` (SOP1 op 3).
fn s_mov_b32(dst: u8, src: u32) -> u32 {
    0xBE80_0000 | (u32::from(dst) << 16) | (3u32 << 8) | (src & 0xFF)
}

/// Encodes `s_mov_b64 s[dst..dst+1], <src>` (SOP1 op 4).
fn s_mov_b64(dst: u8, src: u32) -> u32 {
    0xBE80_0000 | (u32::from(dst) << 16) | (4u32 << 8) | (src & 0xFF)
}

/// Encodes `image_bvh64_intersect_ray v[vdata..vdata+3], v[vaddr..vaddr+11], s[srsrc..srsrc+3]`
/// (MIMG op 0xE7 => bit 7 in w0[0], op[6:0]=0x67 in w0[24:18], dmask=0xF in w0[11:8]).
fn image_bvh64(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = 0xF000_0000 | (0x67u32 << 18) | (0xFu32 << 8) | 1u32;
    let w1 = u32::from(vaddr) | (u32::from(vdata) << 8) | (u32::from(srsrc >> 2) << 16);
    [w0, w1]
}

const S_ENDPGM: u32 = 0xBF81_0000;
const EXEC_LO: u32 = 126;

fn to_bytes(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|w| w.to_le_bytes()).collect()
}

fn synthetic_cs(words: &[u32], wave64: bool) -> NativeProgram {
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 32,
        code: to_bytes(words),
        layout: vec![
            RootParam {
                slot: 0,
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 0,
            },
            RootParam {
                slot: 1,
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 2,
            },
        ],
        used: Vec::new(),
        io: StageIo::Cs(ComputeIo {
            rsrc2: (4u32 << 1), // 4 user SGPRs
            threads: [if wave64 { 64 } else { 32 }, 1, 1],
        }),
    }
}

/// Builds a synthetic 64-bit BVH walk loop:
/// - Entry prologue loads structure view from table 0 +0x20 into s[4:7], initializes ray
///   registers v[10..20] (tmax, origin, dir, inv_dir), node ptr v[8..9] from s[4..5],
///   committed hit v24 = 0, saves EXEC, enters walk loop E.
/// - Walk loop E runs `image_bvh64_intersect_ray v[24..27], v[8..19], s[4..7]`,
///   tests instance mask `0x4000_0000`, compares hit v24 == 0, branches back to E if vccz.
/// - Exit block X restores EXEC, tests committed status `v_cmp_eq_u32 vcc, 0, v24`, ends.
fn build_single_bvh64_walk(wave64: bool) -> Vec<u32> {
    let mut w = Vec::new();
    // High 32 bits of descriptor table pointer s[0:1] = 0 (console 32-bit table base in s0).
    w.push(s_mov_b32(1, 128));
    // s_load_dwordx4 s[4:7], s[0:1], 0x20  (table 0, dword 8)
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    // Node pointer in v8..v9 derived from view s4..s5
    w.push(v_mov_b32(8, 4)); // v8 = s4
    w.push(v_mov_b32(9, 5)); // v9 = s5
    // Ray inputs: tmax=v10 (1.0=242), origin=v11..v13 (0=128), dir=v14..v16 (0,0,1), inv=v17..v19
    w.push(v_mov_b32(10, 242)); // tmax = 1.0
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128)); // 0
    }
    w.push(v_mov_b32(16, 242)); // dir.z = 1.0
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    // Committed hit output v24 = 0 before walk
    w.push(v_mov_b32(24, 128));
    // Save EXEC into s8 (or s[8:9] in wave64)
    if wave64 {
        w.push(s_mov_b64(8, EXEC_LO));
    } else {
        w.push(s_mov_b32(8, EXEC_LO));
    }
    // Jump into walk loop header E (next instruction, separates prologue block from loop header)
    w.push(s_branch(0));

    // Walk loop E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Instance mask test: 0x40 << 24 = 0x4000_0000
    w.extend_from_slice(&v_and_b32_lit(28, 0x4000_0000, 25));
    // Compare v24 == 0; back-edge to loop_start if vccz
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restore EXEC, test v24 == 0 (status_test), end.
    if wave64 {
        w.push(s_mov_b64(EXEC_LO as u8, 8));
    } else {
        w.push(s_mov_b32(EXEC_LO as u8, 8));
    }
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);
    w
}

/// Builds a shader with TWO disjoint chained near/far 64-bit BVH walk loops
/// tracing two distinct structure views (`+0x20` and `+0x40`).
fn build_chained_near_far_bvh64() -> Vec<u32> {
    let mut w = Vec::new();
    // High 32 bits of descriptor table pointer s[0:1] = 0.
    w.push(s_mov_b32(1, 128));
    // View 0 at table 0 +0x20 -> s[4:7], View 1 at table 0 +0x40 -> s[12:15]
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.extend_from_slice(&s_load_dwordx4(12, 0, 0x40));
    // Site 0 (near): node ptr v[8:9] from s[4:5], ray v[10..19], hit v24
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Near walk E0
    let loop0 = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let rel0 = (loop0 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel0));

    // X0: restore EXEC, test near hit, set up far site 1
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_mov_b32(8, 12)); // node ptr from view 1 s[12:13]
    w.push(v_mov_b32(9, 13));
    w.push(v_mov_b32(25, 128));
    w.push(s_mov_b32(9, EXEC_LO));
    w.push(s_branch(0));

    // Far walk E1
    let loop1 = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 12));
    w.push(v_cmp_eq_u32(128, 25));
    let rel1 = (loop1 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel1));

    // X1: restore EXEC, test far hit, end
    w.push(s_mov_b32(EXEC_LO as u8, 9));
    w.push(v_cmp_eq_u32(128, 25));
    w.push(S_ENDPGM);
    w
}

#[test]
fn lifter_version_is_nonzero() {
    assert!(LIFTER_VERSION >= 1);
}

#[test]
fn dynamic_lifter_lifts_single_bvh64_walk_wave32() {
    let words = build_single_bvh64_walk(false);
    let native = synthetic_cs(&words, false);
    let bytes = minimal_container(0x1111_0001);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("dynamic BVH64 walk should translate to DXIL");

    let report = sites::last_lift_report().expect("lift report recorded");
    assert_eq!(report.hash, hash);
    assert_eq!(
        report.outcome,
        LiftOutcome::LiftedDynamic {
            sites: 1,
            has_bodies: false,
            wave64: false,
            heap_views: false,
            positions: false,
        }
    );
    assert!(
        host.root_srvs.contains(&SLOT_RTAS),
        "lifted shader must declare host RTAS root SRV t{SLOT_RTAS}: {:?}",
        host.root_srvs
    );
    assert!(
        host.user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_RTAS) && u.slot == 0 && u.dword == 8),
        "lifted shader must record USER_RTAS view binding (slot 0, dword 8): {:?}",
        host.user_data
    );
}

#[test]
fn dynamic_lifter_lifts_wave64_bvh64_walk() {
    let words = build_single_bvh64_walk(true);
    let native = synthetic_cs(&words, true);
    let bytes = minimal_container(0x1111_0002);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("wave64 BVH64 walk should translate to DXIL");

    let report = sites::last_lift_report().expect("lift report recorded");
    assert_eq!(
        report.outcome,
        LiftOutcome::LiftedDynamic {
            sites: 1,
            has_bodies: false,
            wave64: true,
            heap_views: false,
            positions: false,
        }
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_chained_near_far_walks_with_two_rtas_slots() {
    let words = build_chained_near_far_bvh64();
    let native = synthetic_cs(&words, false);
    let bytes = minimal_container(0x1111_0003);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("chained near/far BVH64 walks should translate to DXIL");

    let report = sites::last_lift_report().expect("lift report recorded");
    assert_eq!(
        report.outcome,
        LiftOutcome::LiftedDynamic {
            sites: 2,
            has_bodies: false,
            wave64: false,
            heap_views: false,
            positions: false,
        }
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS), "near view t248");
    assert!(host.root_srvs.contains(&(SLOT_RTAS + 1)), "far view t249");
    assert!(
        host.user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_RTAS) && u.dword == 8),
        "near view at dword 8"
    );
    assert!(
        host.user_data
            .iter()
            .any(|u| u.root == RootType::Other(USER_RTAS + 1) && u.dword == 16),
        "far view at dword 16"
    );
}

#[test]
fn dynamic_lifter_falls_back_safely_when_walk_has_no_loop() {
    // Straight-line BVH test with no enclosing walk loop: lifter must never panic
    // and must record a clean Fallback outcome rather than miscompiling.
    let mut w = Vec::new();
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    for r in 10..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x1111_0004);
    let c = Container::parse(&bytes).unwrap();
    let _hash = emit::container_hash(&c);

    let p = cesium_shader::spill::build(&native).unwrap();
    let res = sites::substituted(&c, &native, &p);
    assert!(res.is_none(), "unrecognized walk must fall back cleanly");
    let report = sites::last_lift_report().expect("fallback report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::Fallback { bvh_tests: 1, .. }),
        "expected Fallback report, got {:?}",
        report.outcome
    );
}

/// Encodes `s_sendmsg 0` (SOPP op 16): a forbidden side effect inside a BVH walk.
const S_SENDMSG: u32 = 0xBF90_0000;

#[test]
fn dynamic_lifter_refuses_walk_with_side_effect() {
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    for r in 10..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Forbidden side effect inside walk loop:
    w.push(S_SENDMSG);
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x1111_0005);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk with s_sendmsg must be refused and fall back safely"
    );
    let report = sites::last_lift_report().expect("fallback report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::Fallback { bvh_tests: 1, .. }),
        "expected Fallback report for side-effecting walk, got {:?}",
        report.outcome
    );
}

/// Encodes `v_cndmask_b32_e32 v<dst>, <src0>, v<vsrc1>, vcc` (VOP2 op 1).
fn v_cndmask_b32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (1u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_add_nc_u32_e32 v<dst>, <src0>, v<vsrc1>` (VOP2 op 0x25).
fn v_add_nc_u32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x25u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_min_u32_e32 v<dst>, <src0>, v<vsrc1>` (VOP2 op 0x13).
fn v_min_u32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x13u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_lshrrev_b32_e32 v<dst>, <src0>, v<vsrc1>` (VOP2 op 0x16).
fn v_lshrrev_b32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x16u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_cmp_ne_u32_e32 vcc, <src0>, v<vsrc1>` (VOPC op 0xC5).
fn v_cmp_ne_u32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xC5u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_cmp_lt_u32_e32 vcc, <src0>, v<vsrc1>` (VOPC op 0xC1).
fn v_cmp_lt_u32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xC1u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `s_cbranch_vccnz <simm16>` (SOPP op 7).
fn s_cbranch_vccnz(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (7u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `s_load_dword s<dst>, s[base..base+1], offset` (SMEM op 0, soffset=NULL=125).
fn s_load_dword(dst: u8, base: u8, offset: u32) -> [u32; 2] {
    let w0 = 0xF400_0000 | (u32::from(dst) << 6) | u32::from(base >> 1);
    let w1 = (125u32 << 25) | (offset & 0x001F_FFFF);
    [w0, w1]
}

/// Encodes `global_load_dword v<dst>, v<addr>, s[saddr..saddr+1] offset:<off>` (GLOBAL op 0x0C).
fn global_load_dword(dst: u8, addr: u8, saddr: u8, offset: i16) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (0x0Cu32 << 18) | (2u32 << 14) | ((offset as u32) & 0xFFF);
    let w1 = (u32::from(dst) << 24) | (u32::from(saddr) << 16) | u32::from(addr);
    [w0, w1]
}

#[test]
fn dynamic_lifter_lifts_multi_exit_walk_converging_at_x() {
    // Walk loop with an abort-cap exit stub that jumps to X: the natural loop has
    // 2 outside exit targets (abort_stub and X), both converging at single exit X.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit
    w.push(v_mov_b32(28, 128)); // iteration cap flag
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Walk header E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 25)); // abort condition -> branch to abort_stub
    let br_abort = w.len();
    w.push(0); // placeholder for s_cbranch_vccnz -> abort_stub

    // Normal loop continuation / normal exit to X
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));
    let br_to_x = w.len();
    w.push(0); // placeholder for s_branch -> X

    // abort_stub (NOT in the natural loop because it cannot reach loop_start):
    let abort_stub = w.len();
    w.push(v_mov_b32(28, 129)); // cap flag = 1
    // falls through to X

    // Exit block X:
    let exit_x = w.len();
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_cmp_eq_u32(128, 28));
    w.push(S_ENDPGM);

    w[br_abort] = s_cbranch_vccnz((abort_stub as isize - (br_abort as isize + 1)) as i16);
    w[br_to_x] = s_branch((exit_x as isize - (br_to_x as isize + 1)) as i16);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0001);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("multi-exit SESE walk converging at X must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_walk_inside_store_free_outer_loop() {
    // Two BVH64 walks inside a store-free outer loop: lifter must pick each tight
    // inner BVH walk rather than swallowing the outer loop (which has 2 BVH64 tests).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(29, 128)); // outer loop counter
    w.push(s_branch(0));

    // Outer loop header (store-free):
    let outer_start = w.len();
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Inner walk 0:
    let walk0 = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let rel0 = (walk0 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel0));

    // Between walks:
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_mov_b32(25, 128));
    w.push(s_mov_b32(9, EXEC_LO));
    w.push(s_branch(0));

    // Inner walk 1:
    let walk1 = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4));
    w.push(v_cmp_eq_u32(128, 25));
    let rel1 = (walk1 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel1));

    // After walk 1, outer loop latch:
    w.push(s_mov_b32(EXEC_LO as u8, 9));
    w.push(v_cmp_eq_u32(128, 25));
    w.push(v_add_nc_u32(29, 129, 29));
    w.push(v_cmp_eq_u32(130, 29));
    let rel_outer = (outer_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel_outer));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0002);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("walks inside store-free outer loop must lift individually");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 2, .. }),
        "expected LiftedDynamic(2), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_handles_reused_candidate_vgpr_and_commit_select_src_order() {
    // Reproduces `meanings: vN is both an output and a candidate register`:
    // 1. Walk contains `v_cndmask_b32 v24, v24, v25, vcc` where src[0] == dst (output v24)
    //    and src[1] is the candidate (v25).
    // 2. After X, v25 is OVERWRITTEN before being read (register reuse after X), so v25
    //    is NOT a live-out output of the walk!
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit output v24
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Walk header E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4)); // writes candidate v25..v28
    w.push(s_branch(0)); // separate block for commit select (not in E)

    // Body + commit block inside W (not E):
    w.push(v_mov_b32(30, 129)); // decision v30 = 1
    w.push(v_cmp_eq_u32(129, 30)); // vcc = (v30 == 1)
    // Commit select: dst = v24, src0 = v24 (old committed), src1 = v25 (candidate)!
    w.push(v_cndmask_b32(24, 256 + 24, 25));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restore EXEC, status-test v24, and REUSE v25 (overwrite then read)!
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_mov_b32(25, 130)); // kills v25!
    w.push(v_add_nc_u32(26, 256 + 25, 25)); // reads overwritten v25
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0003);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("walk with v_cndmask_b32(out, out, cand) and post-X reg reuse must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_picks_pointer_clean_hit_register_not_lowest_zero_tested_reg() {
    // Reproduces `hit output V(8) may be read after X other than by the committed-status test`
    // when a lower-numbered VGPR (v20) is BOTH zero-compared AND used in arithmetic after X,
    // while the true hit pointer (v24) is ONLY status-tested after X.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(20, 128)); // iteration counter (lower reg number than v24!)
    w.push(v_mov_b32(24, 128)); // true committed hit pointer
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_add_nc_u32(20, 129, 20)); // increment iteration counter
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: v20 is zero-compared AND incremented; v24 is ONLY status-tested.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 20));
    w.push(v_add_nc_u32(21, 129, 20)); // non-status-test read of v20!
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0004);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("lifter must select v24 as Hit and v20 as Zero");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_opaque_walk_with_committed_field_load() {
    // Opaque walk (no candidate body) that reads CommittedGeometryIndex (triangle +48 >> 8)
    // through the committed hit pointer after X.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit pointer
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: status-test v24, then load triangle +48 via (s[4:5] + v24) and shift >> 8
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.extend_from_slice(&global_load_dword(28, 24, 4, 48));
    w.push(v_lshrrev_b32(29, 128 + 8, 28)); // drops unknown bit 0 of Geometry field
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0005);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("opaque walk with committed field load after X must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(
            report.outcome,
            LiftOutcome::LiftedDynamic {
                sites: 1,
                has_bodies: false,
                ..
            }
        ),
        "expected opaque LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_accepts_min_u32_and_lt_u32_and_mov_copy_status_tests() {
    // Hit pointer v24 tested via `v_min_u32 v29, 1, v24`, copied to v28 (not written in walk),
    // and tested via `v_cmp_lt_u32 vcc, 0, v28` (0 < v28 <=> hit != 0).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: test v24 via v_min_u32(1, v24), copy v24 -> v28, test 0 < v28.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_min_u32(29, 129, 24));
    w.push(v_mov_b32(28, 256 + 24));
    w.push(v_cmp_lt_u32(128, 28));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0006);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("v_mov_b32 copy, v_min_u32(1, hit), and 0 < hit status tests must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_does_not_duplicate_shared_root_load_across_two_sites() {
    // Two sites sharing the same structure view load s[4:7] with one root pointer load
    // `s_load_dword s10, s[4:5], 48` outside both walks must not fail with "listed twice".
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    // Root pointer load from header +48 outside both walks:
    w.extend_from_slice(&s_load_dword(10, 4, 48));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop0 = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let rel0 = (loop0 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel0));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_mov_b32(25, 128));
    w.push(s_mov_b32(9, EXEC_LO));
    w.push(s_branch(0));

    let loop1 = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4));
    w.push(v_cmp_eq_u32(128, 25));
    let rel1 = (loop1 as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(rel1));

    w.push(s_mov_b32(EXEC_LO as u8, 9));
    w.push(v_cmp_eq_u32(128, 25));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0007);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("two sites sharing one view and one root load must lift without duplicate load error");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 2, .. }),
        "expected LiftedDynamic(2), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_real_candidate_body_with_candidate_and_committed_loads() {
    // Real non-opaque candidate body:
    // - Body reads candidate triangle +48 (Geometry << 8), shifts >> 8 into decision v30,
    //   compares v30 != 0, and commits v25 (candidate hit) -> v24 (committed hit) and
    //   v26 (candidate t) -> v10 (committed tmax) using the same mask.
    // - After X, v25 (candidate reg) is overwritten then read (register reuse),
    //   v24 is status-tested and used to load committed triangle +48 (Geometry >> 8),
    //   and v10 (committed tmax) is read.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242)); // tmax
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit output
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Walk header E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4)); // writes candidate v[25..28]
    w.push(s_branch(0)); // enter candidate body block (separate from E)

    // Candidate body C..J:
    // Load candidate triangle +48 (Geometry << 8) via s[4:5] + v25:
    w.extend_from_slice(&global_load_dword(29, 25, 4, 48));
    w.push(v_lshrrev_b32(30, 128 + 8, 29)); // decision v30 = candidate geometry index
    w.push(v_cmp_ne_u32(128, 30)); // vcc = (v30 != 0)
    // J: commit selects for hit (v24 <- v25) and tmax (v10 <- v26):
    w.push(v_cndmask_b32(24, 256 + 24, 25));
    w.push(v_cndmask_b32(10, 256 + 10, 26));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restore EXEC, reuse v25 (overwrite then read), status-test v24,
    // load committed triangle +48 (Geometry >> 8), and read committed tmax v10.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_mov_b32(25, 130)); // kills candidate v25
    w.push(v_add_nc_u32(27, 256 + 25, 25));
    w.push(v_cmp_eq_u32(128, 24));
    w.extend_from_slice(&global_load_dword(31, 24, 4, 48));
    w.push(v_lshrrev_b32(31, 128 + 8, 31));
    w.push(v_add_nc_u32(31, 256 + 10, 31));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0008);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("real non-opaque candidate body with candidate+committed loads must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(
            report.outcome,
            LiftOutcome::LiftedDynamic {
                sites: 1,
                has_bodies: true,
                ..
            }
        ),
        "expected LiftedDynamic(1, has_bodies: true), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_console_latch_before_entry_and_nested_box_loop() {
    // Console walk pattern:
    // - Prologue branches over the EXEC-restore latch H directly into E.
    // - Inside the walk, an inner box-traversal loop repeats `image_bvh64_intersect_ray`,
    //   then exits to triangle commit in the outer walk loop, which branches back to H -> E.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    let br_entry = w.len();
    w.push(0); // placeholder: s_branch -> E (skipping latch H!)

    // Latch H (placed before E in code order, entered only from back-edge):
    let latch_h = w.len();
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    // falls through to E

    // Walk entry E:
    let entry_e = w.len();
    w.push(v_mov_b32(29, 128));
    w.push(s_branch(0));

    // Inner box loop (contains image_bvh64_intersect_ray):
    let inner_box = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4));
    w.push(v_cmp_eq_u32(128, 25));
    let inner_back = (inner_box as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(inner_back));

    // Outer walk triangle commit consuming raw BVH output v25 (belongs to same walk!):
    w.push(v_add_nc_u32(24, 256 + 25, 29));
    w.push(v_cmp_eq_u32(128, 24));
    let outer_back = (latch_h as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(outer_back));

    // Exit block X:
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    w[br_entry] = s_branch((entry_e as isize - (br_entry as isize + 1)) as i16);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0009);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("console latch-before-entry walk with nested box loop must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_still_rejects_leaked_hit_pointer_used_in_branch_after_x() {
    // Negative soundness control: hit pointer v24 is compared against non-zero constant 42
    // and branched on after X — must NOT be lifted as a 0/1 host ray query!
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: compares raw hit pointer against 42 and branches on it!
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128 + 42, 24));
    w.push(s_cbranch_vccz(1));
    w.push(v_mov_b32(28, 129));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000A);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk whose raw hit pointer is compared against 42 and branched on must be rejected"
    );
    let report = sites::last_lift_report().expect("fallback report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::Fallback { bvh_tests: 1, .. }),
        "expected Fallback report, got {:?}",
        report.outcome
    );
}

/// Encodes `image_bvh_intersect_ray v[vdata..vdata+3], v[vaddr..vaddr+10], s[srsrc..srsrc+3]`
/// (32-bit node ptr form, MIMG op 0xE6 => bit 7 in w0[0], op[6:0]=0x66 in w0[24:18], dmask=0xF).
fn image_bvh32(vdata: u8, vaddr: u8, srsrc: u8) -> [u32; 2] {
    let w0 = 0xF000_0000 | (0x66u32 << 18) | (0xFu32 << 8) | 1u32;
    let w1 = u32::from(vaddr) | (u32::from(vdata) << 8) | (u32::from(srsrc >> 2) << 16);
    [w0, w1]
}

/// Encodes `s_add_u32 s<dst>, <src0>, <src1>` (SOP2 op 0).
fn s_add_u32(dst: u8, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | (u32::from(dst) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

/// Encodes `s_or_b32 s<dst>, <src0>, <src1>` (SOP2 op 0x10).
fn s_or_b32(dst: u8, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | (0x10u32 << 23) | (u32::from(dst) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

/// Encodes `s_andn2_b32 s<dst>, <src0>, <src1>` (SOP2 op 0x14).
fn s_andn2_b32(dst: u8, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | (0x14u32 << 23) | (u32::from(dst) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

/// Encodes `s_and_saveexec_b32 s<dst>, <src0>` (SOP1 op 0x3C).
fn s_and_saveexec_b32(dst: u8, src0: u32) -> u32 {
    0xBE80_0000 | (u32::from(dst) << 16) | (0x3Cu32 << 8) | (src0 & 0xFF)
}

/// Encodes `s_cbranch_execz <simm16>` (SOPP op 8).
fn s_cbranch_execz(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (8u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `s_cbranch_execnz <simm16>` (SOPP op 9).
fn s_cbranch_execnz(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (9u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `v_readfirstlane_b32 s<dst>, v<vsrc>` (VOP1 op 2).
fn v_readfirstlane_b32(sdst: u8, vsrc: u8) -> u32 {
    0x7E00_0000 | (u32::from(sdst) << 17) | (2u32 << 9) | (256 + u32::from(vsrc))
}

#[test]
fn dynamic_lifter_lifts_32bit_dual_bvh_walk_with_outer_bottom_consumer() {
    // Regression for: `dynamic lifter: walk at 0x... has only one 32-bit image_bvh_intersect_ray`.
    // In a 32-bit walk with both top-level and bottom-level `image_bvh_intersect_ray`, an outer
    // commit block consumes the bottom-level test's raw output (not the top-level's). Both tests
    // must agree on the same enclosing walk region and pair into a single 32-bit site.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20)); // top-level view s[4:7]
    // Bottom-level descriptor s[12:15] (separate from view s[4:7])
    for s in 12..=15 {
        w.push(s_mov_b32(s, 128));
    }
    // 32-bit BVH operands: v9 (1-dword node ptr), v[10..16] (tmax, orig, dir), v[17..19] (inv_dir)
    w.push(v_mov_b32(9, 128));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Outer walk entry E:
    let outer_e = w.len();
    w.push(v_mov_b32(29, 128));
    w.push(s_branch(0));

    // Inner loop containing BOTH 32-bit top-level and bottom-level BVH tests:
    let inner_loop = w.len();
    w.extend_from_slice(&image_bvh32(20, 9, 4)); // top-level test (rsrc = s[4:7])
    w.extend_from_slice(&image_bvh32(25, 9, 12)); // bottom-level test (rsrc = s[12:15])
    w.push(v_cmp_eq_u32(128, 25));
    let inner_back = (inner_loop as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(inner_back));

    // Outer commit block consuming ONLY the bottom-level output v25 (not top-level v20!):
    w.push(v_add_nc_u32(24, 256 + 25, 29));
    w.push(v_cmp_eq_u32(128, 24));
    let outer_back = (outer_e as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(outer_back));

    // Exit block X:
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000B);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("32-bit dual-test walk with outer bottom-output consumer must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_walk_when_e_merges_sgpr_phi_from_outside_preds() {
    // Regression for: `live out: S(9), which the walk defines, may be read after X and is not listed`.
    // Two outside predecessors define s9 differently and jump to E, creating a Phi(S(9)) at E
    // even though no instruction inside the walk ever writes s9.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(v_cmp_eq_u32(128, 10));
    let br_else = w.len();
    w.push(0); // s_cbranch_vccz -> else

    // Then-branch: sets s9 = 1, jumps to E
    w.push(s_mov_b32(9, 129));
    let br_e = w.len();
    w.push(0); // s_branch -> E

    // Else-branch: sets s9 = 2, falls into E
    let else_lbl = w.len();
    w.push(s_mov_b32(9, 130));

    // Walk header E (merge of then + else + back-edge => has Phi(S(9))!):
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restores EXEC, reads s9 (from the pre-E phi!), status-tests v24.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_mov_b32(28, 9));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    w[br_else] = s_cbranch_vccz((else_lbl as isize - (br_else as isize + 1)) as i16);
    w[br_e] = s_branch((loop_start as isize - (br_e as isize + 1)) as i16);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000C);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("walk whose E merges an unmodified SGPR phi from outside preds must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_preserves_pure_scalar_def_and_exec_copy_live_out_at_x() {
    // Regression for: `live out: S(29), which the walk defines, may be read after X and is not listed`.
    // Inside E, the compiler scheduled both a pure scalar op (`s_add_u32 s29, s0, 4`) and a
    // walk EXEC save (`s_mov_b32 s8, exec_lo`), both read after X. Both must be preserved cleanly.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_branch(0));

    // Walk header E: defines pure scalar s29 = s0 + 4 AND saves EXEC into s8!
    let loop_start = w.len();
    w.push(s_add_u32(29, 0, 128 + 4));
    w.push(s_mov_b32(8, EXEC_LO));
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restores EXEC from s8 and uses s29!
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_mov_b32(28, 29));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000D);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("walk with pure scalar def and EXEC save live-out at X must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_lifts_walk_with_if_merge_s_or_exec_restore() {
    // Console `if (valid_ray)` guard before walk: `s_and_saveexec_b32 s6, vcc_lo; s_cbranch_execz X`,
    // walk loop clears finished lanes with `s_andn2_b32 exec_lo, exec_lo, vcc_lo`, and X restores
    // EXEC via `s_or_b32 exec_lo, exec_lo, s6`. Must lift the inner walk without swallowing `s6`.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(v_cmp_ne_u32(128, 10));
    w.push(s_and_saveexec_b32(10, 106)); // s10 = old_exec, exec = old_exec & vcc
    let br_skip = w.len();
    w.push(0); // s_cbranch_execz -> X

    // Walk loop E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_ne_u32(128, 24));
    w.push(s_andn2_b32(EXEC_LO as u8, EXEC_LO, 106));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_execnz(back_rel));

    // Exit merge X: restores EXEC with `s_or_b32 exec_lo, exec_lo, s10`
    let exit_x = w.len();
    w.push(s_or_b32(EXEC_LO as u8, EXEC_LO, 10));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    w[br_skip] = s_cbranch_execz((exit_x as isize - (br_skip as isize + 1)) as i16);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000E);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("guarded walk with pure if-merge s_or_b32 exec restore must lift");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_skips_vcc_consuming_setup_at_top_of_candidate_body() {
    // Regression for: `live into the body: S(106), which the walk defines, is read in the body
    // and is not a candidate register`.
    // The walk writes VCC (`S(106)`) before the candidate block, and the first instruction of
    // the candidate block computes HitKind from VCC (`v_cndmask_b32 v27, 0xfe, 0xff, vcc_lo`)
    // right before the true candidate body C..J. The lifter must advance C past the VCC consumer
    // so S(106) is not live into the body and v27 becomes a clean HitKind candidate register.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242)); // tmax
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit output
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Walk header E: runs BVH test, sets VCC (`S(106)`), jumps to candidate block.
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(25, 8, 4)); // writes candidate v[25..28]
    w.push(v_cmp_eq_u32(128, 28)); // writes VCC (S(106))!
    w.push(s_branch(0));

    // Candidate block starts with walk-side HitKind select consuming VCC (`S(106)`):
    // `v_cndmask_b32 v27, 0xfe, v28, vcc_lo` (reads S(106)!)
    w.push(v_cndmask_b32(27, 255, 28));
    w.push(0xFE);
    // True candidate body C starts HERE: reads candidate geometry +48 and HitKind v27:
    w.extend_from_slice(&global_load_dword(29, 25, 4, 48));
    w.push(v_lshrrev_b32(30, 128 + 8, 29));
    w.push(v_add_nc_u32(30, 256 + 30, 27));
    w.push(v_cmp_ne_u32(128, 30)); // decision v30 != 0
    // J: commit selects for hit (v24 <- v25) and tmax (v10 <- v26):
    w.push(v_cndmask_b32(24, 256 + 24, 25));
    w.push(v_cndmask_b32(10, 256 + 10, 26));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X:
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_000F);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("candidate body preceded by VCC-consuming HitKind setup must lift cleanly");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(
            report.outcome,
            LiftOutcome::LiftedDynamic {
                sites: 1,
                has_bodies: true,
                ..
            }
        ),
        "expected LiftedDynamic(1, has_bodies: true), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_rejects_walk_dependent_sgpr_live_out_at_x() {
    // Negative soundness control: walk writes s9 from a BVH-dependent VGPR (`v_readfirstlane_b32`)
    // and code after X reads s9 — must NOT be lifted!
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_readfirstlane_b32(9, 25)); // walk-dependent SGPR s9!
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: reads s9!
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_mov_b32(28, 9));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0010);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk defining a BVH-dependent SGPR read after X must be rejected"
    );
    let report = sites::last_lift_report().expect("fallback report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::Fallback { bvh_tests: 1, .. }),
        "expected Fallback report, got {:?}",
        report.outcome
    );
}

#[test]
fn user_rtas_heap_does_not_collide_with_user_quad_mask_or_user_zero() {
    use cesium_shader::emit::{HostShader, USER_GROUP_BASE, USER_QUAD_MASK, USER_ZERO, UserData};
    assert_ne!(sites::USER_RTAS_HEAP, USER_QUAD_MASK);
    assert_ne!(sites::USER_RTAS_HEAP, USER_ZERO);
    assert_ne!(sites::USER_RTAS_HEAP, USER_GROUP_BASE);
    assert!(sites::USER_RTAS_HEAP >= USER_RTAS + u32::from(sites::RTAS_VIEWS));

    // A quad-mask-only pixel shader must NOT be flagged as using heap RTAS structures.
    let ps = HostShader {
        stage: HwStage::Ps,
        dxil: Vec::new(),
        user_data: vec![UserData {
            index: 0,
            slot: 0,
            root: RootType::Other(USER_QUAD_MASK),
            dword: 0,
        }],
        samplers: Vec::new(),
        static_samplers: Vec::new(),
        root_cbvs: Vec::new(),
        root_srvs: Vec::new(),
        root_uavs: Vec::new(),
        root_indexed_views: Vec::new(),
        half_views: Vec::new(),
        half_accesses: 0,
        constant_reads: Vec::new(),
        slot_views: Vec::new(),
        lds_meetings: [0; 2],
    };
    assert!(
        !ps.uses_heap_structures(),
        "quad-masked pixel shader (USER_QUAD_MASK) must not report uses_heap_structures() == true"
    );
    let mut rt = ps;
    rt.user_data[0].root = RootType::Other(sites::USER_RTAS_HEAP);
    assert!(
        rt.uses_heap_structures(),
        "shader with USER_RTAS_HEAP must report uses_heap_structures() == true"
    );
}

#[test]
fn dynamic_lifter_rejects_unknown_computed_vgpr_live_out_instead_of_zeroing() {
    // Negative soundness control: walk computes a non-constant VGPR v29 (`v_add_nc_u32 v29, 5, v12`)
    // that is live-out at X (used in integer math, not a status/pointer/barycentric/zero flag).
    // The lifter must NOT silently assign `Meaning::Zero` to v29; it must fall back cleanly.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(v_mov_b32(29, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_add_nc_u32(29, 128 + 5, 29)); // non-constant accumulator live-out!
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: reads v29 in arithmetic!
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_add_nc_u32(30, 128 + 1, 29));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0011);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk with unknown computed live-out VGPR must be rejected instead of zeroed"
    );
}

/// Encodes `s_and_b32 s<dst>, <src0>, <src1>` (SOP2 op 0x0E).
fn s_and_b32(dst: u8, src0: u32, src1: u32) -> u32 {
    0x8000_0000 | (0x0Eu32 << 23) | (u32::from(dst) << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

/// Encodes `s_ff1_i32_b32 s<dst>, <src0>` (SOP1 op 0x13).
fn s_ff1_i32_b32(dst: u8, src0: u32) -> u32 {
    0xBE80_0000 | (u32::from(dst) << 16) | (0x13u32 << 8) | (src0 & 0xFF)
}

/// Encodes `s_cmp_lg_u32 <src0>, <src1>` (SOPC op 7).
fn s_cmp_lg_u32(src0: u32, src1: u32) -> u32 {
    0xBF00_0000 | (7u32 << 16) | ((src1 & 0xFF) << 8) | (src0 & 0xFF)
}

/// Encodes `s_cbranch_scc0 <simm16>` (SOPP op 4).
fn s_cbranch_scc0(rel_dwords: i16) -> u32 {
    0xBF80_0000 | (4u32 << 16) | (rel_dwords as u16 as u32)
}

/// Encodes `v_cmpx_eq_u32_e32 exec, <src0>, v<vsrc1>` (VOPC op 0xD2).
fn v_cmpx_eq_u32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD2u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_cmpx_ne_u32_e32 exec, <src0>, v<vsrc1>` (VOPC op 0xD5).
fn v_cmpx_ne_u32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0xD5u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_readlane_b32 s<sdst>, v<vsrc0>, <ssrc1>` (VOP3 op 0x360).
fn v_readlane_b32(sdst: u8, vsrc0: u8, ssrc1: u32) -> [u32; 2] {
    let w0 = 0xD400_0000 | (0x360u32 << 16) | u32::from(sdst);
    let w1 = ((ssrc1 & 0x1FF) << 9) | (256 + u32::from(vsrc0));
    [w0, w1]
}

/// Encodes `v_writelane_b32 v<vdst>, <src0>, <ssrc1>` (VOP3 op 0x361).
fn v_writelane_b32(vdst: u8, src0: u32, ssrc1: u32) -> [u32; 2] {
    let w0 = 0xD400_0000 | (0x361u32 << 16) | u32::from(vdst);
    let w1 = ((ssrc1 & 0x1FF) << 9) | (src0 & 0x1FF);
    [w0, w1]
}

/// Encodes `global_load_dwordx4 v[dst..dst+3], v<addr>, s[saddr..saddr+1] offset:<off>` (GLOBAL op 0x0E).
fn global_load_dwordx4(dst: u8, addr: u8, saddr: u8, offset: i16) -> [u32; 2] {
    let w0 = (0x37u32 << 26) | (0x0Eu32 << 18) | (2u32 << 14) | ((offset as u32) & 0xFFF);
    let w1 = (u32::from(dst) << 24) | (u32::from(saddr) << 16) | u32::from(addr);
    [w0, w1]
}

/// Encodes `v_mov_b32 v<dst>, v<vsrc> quad_perm:[1,0,3,2] bound_ctrl:1 fi:1` (VOP1 DPP).
fn v_mov_b32_dpp_quad_perm(dst: u8, vsrc: u8) -> [u32; 2] {
    let w0 = 0x7E00_0000 | (u32::from(dst) << 17) | (1u32 << 9) | 0xFA;
    let w1 = 0xFF0C_B100 | u32::from(vsrc);
    [w0, w1]
}

#[test]
fn dynamic_lifter_lifts_committed_object_to_world_3x4_rows() {
    // Opaque walk outputting Hit (v24) and Instance (v25); after X, reads all three rows
    // of the instance's ObjectToWorld3x4 matrix via `global_load_dwordx4` at +0, +16, +32.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit pointer
    w.push(v_mov_b32(25, 128)); // committed instance pointer
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: status-test v24, read instance +112 (InstanceIndex) so v25 is classified
    // as Instance, plus ObjectToWorld3x4 rows at +0, +16, +32.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.extend_from_slice(&global_load_dword(26, 25, 4, 112));
    w.extend_from_slice(&global_load_dwordx4(28, 25, 4, 0));
    w.extend_from_slice(&global_load_dwordx4(32, 25, 4, 16));
    w.extend_from_slice(&global_load_dwordx4(36, 25, 4, 32));
    w.push(v_add_nc_u32(26, 256 + 26, 28));
    w.push(v_add_nc_u32(26, 256 + 26, 32));
    w.push(v_add_nc_u32(26, 256 + 26, 36));
    w.push(S_ENDPGM);

    let mut native = synthetic_cs(&w, false);
    native.vgprs = 64;
    let bytes = minimal_container(0x2222_0012);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("committed ObjectToWorld3x4 global_load_dwordx4 rows must lift and emit DXIL");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
    assert!(!host.dxil.is_empty());
}

#[test]
fn dynamic_lifter_lifts_active_readlane_after_walk_overwrite_and_rejects_top_lane_write() {
    let build = |write_lane: u32| -> Vec<u32> {
        let mut w = Vec::new();
        w.push(s_mov_b32(1, 128));
        w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
        w.push(v_mov_b32(8, 4));
        w.push(v_mov_b32(9, 5));
        w.push(v_mov_b32(10, 242));
        for r in 11..=15 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(16, 242));
        for r in 17..=19 {
            w.push(v_mov_b32(r, 242));
        }
        w.push(v_mov_b32(24, 128));
        w.push(v_mov_b32(29, 128));
        // Narrow EXEC to a lane subset before the walk so TOP_LANE (31) may be inactive when
        // `v_mov_b32 v29, 0` executes after X, making a walk-side `v_writelane` to lane 31 observable.
        w.push(v_cmp_ne_u32(128, 0));
        w.push(s_and_saveexec_b32(9, 106)); // s106 = vcc_lo
        w.push(s_mov_b32(8, EXEC_LO));
        w.push(s_branch(0));

        // Walk loop: writes v29 at a single lane via `v_writelane_b32` (non-top vs top lane 31).
        let loop_start = w.len();
        w.extend_from_slice(&image_bvh64(24, 8, 4));
        w.extend_from_slice(&v_writelane_b32(29, 128 + 5, 128 + write_lane));
        w.push(v_cmp_eq_u32(128, 24));
        let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
        w.push(s_cbranch_vccz(back_rel));

        // Exit block X: overwrites v29 for active lanes (same narrowed EXEC as entry), then reads
        // v29 via `s_and_b32 s10, s11, exec_lo; s_ff1_i32_b32 s10, s10; v_readlane_b32 s12, v29, s10`.
        // When `s11 & exec_lo == 0`, `s_ff1_i32_b32` returns -1 (lane 31 = TOP_LANE).
        w.push(s_mov_b32(EXEC_LO as u8, 8));
        w.push(v_mov_b32(29, 128));
        w.push(s_and_b32(10, 11, EXEC_LO));
        w.push(s_ff1_i32_b32(10, 10));
        w.extend_from_slice(&v_readlane_b32(12, 29, 10));
        w.push(v_mov_b32(30, 12));
        w.push(v_cmp_eq_u32(128, 24));
        w.push(s_mov_b32(EXEC_LO as u8, 9));
        w.push(S_ENDPGM);
        w
    };

    // Lane 12 (not TOP_LANE 31): safe to lift because active lanes are overwritten and TOP_LANE
    // was never modified inside the walk.
    let native_ok = synthetic_cs(&build(12), false);
    let bytes_ok = minimal_container(0x2222_0013);
    let c_ok = Container::parse(&bytes_ok).unwrap();
    let p_ok = cesium_shader::spill::build(&native_ok).unwrap();
    assert!(
        sites::substituted(&c_ok, &native_ok, &p_ok).is_some(),
        "v_writelane to non-top lane 12 followed by active overwrite and ff1(s&exec) readlane must lift"
    );

    // Negative control: lane 31 (TOP_LANE) written inside the walk can be observed if `s11 & exec == 0`.
    let native_bad = synthetic_cs(&build(31), false);
    let bytes_bad = minimal_container(0x2222_0014);
    let c_bad = Container::parse(&bytes_bad).unwrap();
    let p_bad = cesium_shader::spill::build(&native_bad).unwrap();
    assert!(
        sites::substituted(&c_bad, &native_bad, &p_bad).is_none(),
        "v_writelane to top lane 31 read by partial ff1(s&exec) readlane must fall back"
    );
}

#[test]
fn dynamic_lifter_scopes_base_load_taint_to_active_lanes() {
    // Regression for `Field::Base` seeding in `memory_check` / `pointer_uses`:
    // Inside a hit-only narrowed EXEC block, load `Field::Base` (instance +60) into v22,
    // use it for a listed geometry load, overwrite v22 with 0 inside the hit block, widen EXEC
    // back to outer s8, and test `v_cmpx_eq_u32 exec_lo, 0, v22`. Lanes that missed never ran
    // the base load, so v22 must NOT carry `inexact` taint into `v_cmpx_eq_u32`.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(22, 128)); // untainted 0 before walk
    w.push(v_mov_b32(24, 128)); // committed hit
    w.push(v_mov_b32(25, 128)); // committed instance
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: narrow EXEC to hit lanes (v24 != 0), load Base (+60) into v22,
    // overwrite v22 = 0 inside the hit branch, restore outer EXEC = s8, test `v_cmpx_eq_u32 0, v22`.
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(s_mov_b32(9, EXEC_LO));
    w.push(v_cmpx_ne_u32(128, 24));
    w.extend_from_slice(&global_load_dword(26, 25, 4, 48)); // classify v25 as Instance
    w.extend_from_slice(&v_and_b32_lit(26, 0x00FF_FFFF, 26));
    w.extend_from_slice(&global_load_dword(22, 25, 4, 60)); // Field::Base into v22
    w.push(v_add_nc_u32(27, 256 + 24, 22));
    w.extend_from_slice(&global_load_dword(28, 27, 4, 48)); // listed Geometry load via Base
    w.push(v_lshrrev_b32(28, 128 + 8, 28));
    w.push(v_mov_b32(22, 128)); // clear v22 inside hit block
    w.push(s_mov_b32(EXEC_LO as u8, 9)); // widen EXEC back
    w.push(v_cmpx_eq_u32(128, 22)); // must NOT see inexact taint on missed lanes
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0015);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);

    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("lane-scoped Field::Base overwritten before EXEC widen must lift cleanly");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_kills_dpp_live_out_after_uniform_branch_overwrite_and_rejects_bypass() {
    let build = |bypass_overwrite: bool| -> Vec<u32> {
        let mut w = Vec::new();
        w.push(s_mov_b32(1, 128));
        w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
        w.push(v_mov_b32(8, 4));
        w.push(v_mov_b32(9, 5));
        w.push(v_mov_b32(10, 242));
        for r in 11..=15 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(16, 242));
        for r in 17..=19 {
            w.push(v_mov_b32(r, 242));
        }
        w.push(v_mov_b32(24, 128));
        w.push(v_mov_b32(29, 128)); // scratch register mutated inside walk (non-counter step +5)
        // Narrow EXEC before the walk so the post-walk overwrite is partial-wave (must cover all
        // walk-active lanes, not just full-wave).
        w.push(v_cmp_ne_u32(128, 0));
        w.push(s_and_saveexec_b32(9, 106));
        w.push(s_mov_b32(8, EXEC_LO));
        w.push(s_branch(0));

        let loop_start = w.len();
        w.extend_from_slice(&image_bvh64(24, 8, 4));
        w.push(v_add_nc_u32(29, 128 + 5, 29));
        w.push(v_cmp_eq_u32(128, 24));
        let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
        w.push(s_cbranch_vccz(back_rel));

        // Exit block X: uniform scalar branch `s_cmp_lg_u32 s2, 0; s_cbranch_scc0 target`.
        w.push(s_mov_b32(EXEC_LO as u8, 8));
        w.push(v_cmp_eq_u32(128, 24));
        w.push(s_cmp_lg_u32(2, 128));
        let branch_idx = w.len();
        w.push(s_cbranch_scc0(0)); // patched below

        // Taken/fallthrough arm: overwrites v29 for all active lanes.
        w.push(v_mov_b32(29, 128));
        if !bypass_overwrite {
            // DPP read is strictly AFTER the overwrite on the only path that reaches it;
            // the `scc0` branch skips directly to S_ENDPGM.
            w.extend_from_slice(&v_mov_b32_dpp_quad_perm(30, 29));
            let end_idx = w.len();
            w[branch_idx] = s_cbranch_scc0((end_idx as isize - (branch_idx as isize + 1)) as i16);
            w.push(S_ENDPGM);
        } else {
            // Negative control: `scc0` branch skips the overwrite and merges right before DPP read!
            let merge_idx = w.len();
            w[branch_idx] = s_cbranch_scc0((merge_idx as isize - (branch_idx as isize + 1)) as i16);
            w.extend_from_slice(&v_mov_b32_dpp_quad_perm(30, 29));
            w.push(S_ENDPGM);
        }
        w
    };

    let native_ok = synthetic_cs(&build(false), false);
    let bytes_ok = minimal_container(0x2222_0016);
    let c_ok = Container::parse(&bytes_ok).unwrap();
    let p_ok = cesium_shader::spill::build(&native_ok).unwrap();
    assert!(
        sites::substituted(&c_ok, &native_ok, &p_ok).is_some(),
        "DPP read strictly dominated by active overwrite on uniform arm (other arm exits) must lift"
    );

    let native_bad = synthetic_cs(&build(true), false);
    let bytes_bad = minimal_container(0x2222_0017);
    let c_bad = Container::parse(&bytes_bad).unwrap();
    let p_bad = cesium_shader::spill::build(&native_bad).unwrap();
    assert!(
        sites::substituted(&c_bad, &native_bad, &p_bad).is_none(),
        "DPP read reachable along a uniform branch that bypasses the overwrite must fall back"
    );
}

#[test]
fn dynamic_lifter_refines_constant_flag_compare_and_rejects_tainted_flag_path() {
    let build = |set_flag_before_branch: bool| -> Vec<u32> {
        let mut w = Vec::new();
        w.push(s_mov_b32(1, 128));
        w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
        w.push(v_mov_b32(8, 4));
        w.push(v_mov_b32(9, 5));
        w.push(v_mov_b32(10, 242));
        for r in 11..=15 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(16, 242));
        for r in 17..=19 {
            w.push(v_mov_b32(r, 242));
        }
        w.push(v_mov_b32(24, 128)); // committed hit
        w.push(v_mov_b32(25, 128)); // committed instance
        w.push(s_mov_b32(8, EXEC_LO));
        w.push(s_branch(0));

        let loop_start = w.len();
        w.extend_from_slice(&image_bvh64(24, 8, 4));
        w.push(v_cmp_eq_u32(128, 24));
        let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
        w.push(s_cbranch_vccz(back_rel));

        // Exit block X: restore EXEC, test committed hit (v24 == 0 => skip to end).
        w.push(s_mov_b32(EXEC_LO as u8, 8));
        w.push(v_cmp_eq_u32(128, 24));
        let miss_branch = w.len();
        w.push(s_cbranch_vccnz(0)); // patched to end

        // Post-X hit block: load Base (+60) into v22 (tainted in active lanes) and initialize
        // flag v29 = 0 (or -1 in negative control).
        w.extend_from_slice(&global_load_dword(26, 25, 4, 48)); // classify v25 as Instance
        w.extend_from_slice(&v_and_b32_lit(26, 0x00FF_FFFF, 26));
        w.extend_from_slice(&global_load_dword(22, 25, 4, 60)); // tainted Base in v22
        w.push(v_add_nc_u32(27, 256 + 24, 22));
        w.extend_from_slice(&global_load_dword(28, 27, 4, 48)); // listed Geometry load
        w.push(v_lshrrev_b32(28, 128 + 8, 28));

        w.push(v_mov_b32(29, if set_flag_before_branch { 193 } else { 128 }));
        w.push(s_mov_b32(9, EXEC_LO));
        w.push(v_cmpx_ne_u32(128, 0)); // conditional branch on v0 != 0
        let skip_idx = w.len();
        w.push(s_cbranch_execz(0)); // patched to merge

        // Inside v0 != 0: overwrite v22 with untainted constant 1.0 and set flag v29 = -1.
        w.push(v_mov_b32(22, 242));
        w.push(v_mov_b32(29, 193));

        // Merge: restore EXEC, branch on flag v29 == -1, then perform a non-status compare on v22.
        let merge_idx = w.len();
        w[skip_idx] = s_cbranch_execz((merge_idx as isize - (skip_idx as isize + 1)) as i16);
        w.push(s_mov_b32(EXEC_LO as u8, 9));
        w.push(v_cmpx_eq_u32(193, 29));
        let end_idx_branch = w.len();
        w.push(s_cbranch_execz(0)); // patched to end

        w.push(v_cmpx_eq_u32(128, 22)); // non-status compare on v22!
        let end_idx = w.len();
        w[miss_branch] = s_cbranch_vccnz((end_idx as isize - (miss_branch as isize + 1)) as i16);
        w[end_idx_branch] = s_cbranch_execz((end_idx as isize - (end_idx_branch as isize + 1)) as i16);
        w.push(S_ENDPGM);
        w
    };

    let native_ok = synthetic_cs(&build(false), false);
    let bytes_ok = minimal_container(0x2222_0018);
    let c_ok = Container::parse(&bytes_ok).unwrap();
    let hash_ok = emit::container_hash(&c_ok);
    let (host, _) = emit::translate_native(&c_ok, hash_ok, &native_ok, false, false)
        .expect("flag-guarded untainted overwrite must lift cleanly");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));

    let native_bad = synthetic_cs(&build(true), false);
    let bytes_bad = minimal_container(0x2222_0019);
    let c_bad = Container::parse(&bytes_bad).unwrap();
    let p_bad = cesium_shader::spill::build(&native_bad).unwrap();
    assert!(
        sites::substituted(&c_bad, &native_bad, &p_bad).is_none(),
        "when the flag is already -1 on the skip edge, tainted v22 reaches the compare and must fall back"
    );
}

#[test]
fn dynamic_lifter_does_not_set_accept_first_hit_on_closest_hit_exec_retirement_loop() {
    // Regression test for the RTGI / RT reflection shimmering bug:
    // A closest-hit walk shortens `tmax` (v10 = ray[0]) on hit and retires finished lanes
    // via `s_andn2_b32 exec, exec, vcc` + `s_cbranch_execz exit`.
    // The lifter MUST NOT set `RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH` (0x4).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242)); // tmax = 1.0 (ray[0])
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128)); // committed hit
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Loop header (E):
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Shorten tmax (v10) from triangle hit t (v24) -> closest-hit walk!
    w.push(v_mov_b32(10, 256 + 24));
    // Normal BVH stack-empty lane retirement via s_andn2_b32 exec + s_cbranch_execz exit:
    w.push(v_cmp_eq_u32(193, 25)); // node == -1
    // s_andn2_b32 exec_lo, exec_lo, vcc_lo (SOP2 op 0x10)
    w.push(0x8000_0000 | (0x10u32 << 23) | (u32::from(EXEC_LO as u8) << 16) | (106u32 << 8) | (EXEC_LO as u32));
    let exit_br = w.len();
    w.push(s_cbranch_execz(0)); // patched to exit
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_branch(back_rel));

    // Exit block X: reads both hit (v24) and committed tmax (v10).
    let exit_idx = w.len();
    w[exit_br] = s_cbranch_execz((exit_idx as isize - (exit_br as isize + 1)) as i16);
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(v_mov_b32(30, 256 + 10)); // keep committed t live!
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0020);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    let (_sub, _guard) = sites::substitute_active(&c, &native, &p)
        .expect("closest-hit walk must lift cleanly");
    let flags = sites::active_site_flags();
    assert_eq!(flags.len(), 1);
    assert_eq!(
        flags[0] & 0x4,
        0,
        "closest-hit walk retiring lanes via s_andn2 exec + s_cbranch_execz MUST NOT set RAY_FLAG_ACCEPT_FIRST_HIT_AND_END_SEARCH (got flags={:#x})",
        flags[0]
    );
    drop(_guard);
    let hash = emit::container_hash(&c);
    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("closest-hit walk must translate cleanly");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, .. }),
        "expected LiftedDynamic(1), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_preserves_cull_non_opaque_when_opaque_bit_tested_without_body() {
    // Regression test: a walk with no candidate body that tests bit 0 of Triangle +48
    // (the geometry opaque flag) must emit `RAY_FLAG_CULL_NON_OPAQUE` (0x80), NEVER
    // `RAY_FLAG_FORCE_OPAQUE` (0x1).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Load Triangle +48 and test bit 0 (geometry opaque flag) without any candidate body:
    w.extend_from_slice(&global_load_dword(26, 24, 4, 48));
    w.extend_from_slice(&v_and_b32_lit(26, 1, 26));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0022);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    let (_sub, _guard) = sites::substitute_active(&c, &native, &p)
        .expect("opaque-bit-testing walk must lift cleanly");
    let flags = sites::active_site_flags();
    assert_eq!(flags.len(), 1);
    assert_ne!(
        flags[0] & 0x80,
        0,
        "walk testing Triangle +48 bit 0 without candidate body must set RAY_FLAG_CULL_NON_OPAQUE (got flags={:#x})",
        flags[0]
    );
    assert_eq!(
        flags[0] & 0x1,
        0,
        "RAY_FLAG_CULL_NON_OPAQUE must NEVER be combined with RAY_FLAG_FORCE_OPAQUE (got flags={:#x})",
        flags[0]
    );
}

#[test]
fn dynamic_lifter_rejects_walk_with_unmatched_non_bvh_buffer_load() {
    // Regression test: if a walk contains non-BVH buffer/texture reads (e.g. an alpha-test
    // candidate body) and candidate-body discovery returns None, the lifter MUST fail closed
    // rather than silently deleting the body and forcing `RAY_FLAG_FORCE_OPAQUE`.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.extend_from_slice(&s_load_dwordx4(12, 0, 0x40));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // MUBUF buffer_load_dword v29, v0, s[12:15], 0 (op 0x0C, encoding 0x38):
    w.push((0x38u32 << 26) | (0x0Cu32 << 18));
    w.push((29u32 << 8) | ((12u32 / 4) << 16) | (128u32 << 24));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0021);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk with unmatched non-BVH buffer_load must fail closed instead of dropping alpha test"
    );
}

/// Encodes `v_cmp_lt_f32_e32 vcc, <src0>, v<vsrc1>` (VOPC op 0x01).
fn v_cmp_lt_f32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0x01u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_cmp_gt_f32_e32 vcc, <src0>, v<vsrc1>` (VOPC op 0x04).
fn v_cmp_gt_f32(src0: u32, vsrc1: u8) -> u32 {
    0x7C00_0000 | (0x04u32 << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

/// Encodes `v_cndmask_b32_e64 v<dst>, <src0>, <src1>, <src2>` (VOP3 op 0x101).
fn v_cndmask_b32_e64(dst: u8, src0: u32, src1: u32, src2: u32) -> [u32; 2] {
    let w0 = 0xD400_0000 | (0x101u32 << 16) | u32::from(dst);
    let w1 = ((src2 & 0x1FF) << 18) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF);
    [w0, w1]
}

/// Encodes `v_mul_f32_e64 v<dst>, <src0>, <src1>` with VOP3 `neg` mask in `w1[31:29]` (VOP3 op 0x108).
fn v_mul_f32_e64_neg(dst: u8, src0: u32, src1: u32, neg: u8) -> [u32; 2] {
    let w0 = 0xD400_0000 | (0x108u32 << 16) | u32::from(dst);
    let w1 = (u32::from(neg & 7) << 29) | ((src1 & 0x1FF) << 9) | (src0 & 0x1FF);
    [w0, w1]
}

/// Encodes `v_rcp_f32_e32 v<dst>, <src0>` (VOP1 op 0x2A).
fn v_rcp_f32(dst: u8, src0: u32) -> u32 {
    0x7E00_0000 | (u32::from(dst) << 17) | (0x2Au32 << 9) | (src0 & 0x1FF)
}

/// Encodes `v_mul_f32_e32 v<dst>, <src0>, v<vsrc1>` (VOP2 op 0x08).
fn v_mul_f32(dst: u8, src0: u32, vsrc1: u8) -> u32 {
    (0x08u32 << 25) | (u32::from(dst) << 17) | (u32::from(vsrc1) << 9) | (src0 & 0x1FF)
}

#[test]
fn dynamic_lifter_does_not_mistake_sgpr_tmax_for_tmin() {
    // Regression test: when `ray[0]` (`tmax`) is copied from an unmodified SGPR `s2` before `E`
    // and the walk's triangle test compares `t < s2` (the upper bound!) alongside `t >= 0.0`,
    // `infer_tmin` MUST NOT classify `s2` as `TMin` (which produced zero-length rays `TMin = TMax`).
    let build = |with_real_tmin_sgpr: bool| -> Vec<u32> {
        let mut w = Vec::new();
        w.push(s_mov_b32(1, 128));
        w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
        w.extend_from_slice(&s_load_dword(2, 0, 0x10)); // s2 = ray tmax
        w.extend_from_slice(&s_load_dword(3, 0, 0x14)); // s3 = real tmin
        w.push(v_mov_b32(8, 4));
        w.push(v_mov_b32(9, 5));
        w.push(v_mov_b32(10, 2)); // ray[0] (tmax) = s2
        for r in 11..=15 {
            w.push(v_mov_b32(r, 128));
        }
        w.push(v_mov_b32(16, 242));
        for r in 17..=19 {
            w.push(v_mov_b32(r, 242));
        }
        w.push(v_mov_b32(24, 128));
        w.push(s_mov_b32(8, EXEC_LO));
        w.push(s_branch(0));

        let loop_start = w.len();
        w.extend_from_slice(&image_bvh64(24, 8, 4));
        // Compute candidate hit distance v28 = v24 * rcp(v25)
        w.push(v_rcp_f32(29, 256 + 25));
        w.push(v_mul_f32(28, 256 + 24, 29));
        // Upper-bound compare against unmodified tmax alias `s2`: `s2 > v28` (i.e. `v28 < s2`).
        w.push(v_cmp_gt_f32(2, 28));
        if with_real_tmin_sgpr {
            // Real lower-bound compare: `s3 < v28` (i.e. `v28 > s3`).
            w.push(v_cmp_lt_f32(3, 28));
        } else {
            // Lower-bound compare against 0.0: `0.0 < v28` (i.e. `v28 > 0.0`).
            w.push(v_cmp_lt_f32(128, 28));
        }
        w.push(v_cmp_eq_u32(128, 24));
        let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
        w.push(s_cbranch_vccz(back_rel));

        w.push(s_mov_b32(EXEC_LO as u8, 8));
        w.push(v_cmp_eq_u32(128, 24));
        w.push(S_ENDPGM);
        w
    };

    // Case 1: only `t < s2` (tmax alias) and `t > 0.0` -> TMin MUST be Const(0.0), NEVER SReg(2)!
    let native0 = synthetic_cs(&build(false), false);
    let bytes0 = minimal_container(0x2222_0023);
    let c0 = Container::parse(&bytes0).unwrap();
    let p0 = cesium_shader::spill::build(&native0).unwrap();
    let (_sub0, _guard0) =
        sites::substitute_active(&c0, &native0, &p0).expect("walk with tmax SGPR must lift");
    assert_eq!(
        sites::active_site_tmins(),
        vec![(Some(0.0), None, None)],
        "unmodified SGPR alias of ray[0] (tmax) must NEVER be inferred as TMin"
    );
    drop(_guard0);

    // Case 2: real lower-bound compare `t > s3` alongside `t < s2` -> TMin MUST be SReg(3).
    let native1 = synthetic_cs(&build(true), false);
    let bytes1 = minimal_container(0x2222_0024);
    let c1 = Container::parse(&bytes1).unwrap();
    let p1 = cesium_shader::spill::build(&native1).unwrap();
    let (_sub1, _guard1) =
        sites::substitute_active(&c1, &native1, &p1).expect("walk with real tmin SGPR must lift");
    assert_eq!(
        sites::active_site_tmins(),
        vec![(None, None, Some(3))],
        "lower-bound SGPR s3 must be inferred as TMin while upper-bound s2 is ignored"
    );
}

#[test]
fn dynamic_lifter_does_not_conflate_instance_48_with_triangle_opaque_bit() {
    // Regression test: an opaque walk loading `Instance +48` (where the high byte is the
    // 8-bit instance mask `0xFF00_0000` and low 24 bits are InstanceID) and testing a low bit
    // of that Instance +48 word must NOT trigger `RAY_FLAG_CULL_NON_OPAQUE` (0x80).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Instance node check `(v25 & 7) == 6` then load Instance +48 and test both the mask
    // byte (`0x4000_0000`) and bit 0 of InstanceID (`& 1`).
    w.extend_from_slice(&v_and_b32_lit(27, 7, 25));
    w.push(v_cmp_eq_u32(128 + 6, 27));
    w.extend_from_slice(&global_load_dword(26, 25, 4, 48));
    w.extend_from_slice(&v_and_b32_lit(28, 0x4000_0000, 26));
    w.extend_from_slice(&v_and_b32_lit(29, 1, 26));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0025);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    let (_sub, _guard) =
        sites::substitute_active(&c, &native, &p).expect("instance +48 walk must lift cleanly");
    let flags = sites::active_site_flags();
    assert_eq!(flags.len(), 1);
    assert_eq!(
        flags[0] & 0x80,
        0,
        "Instance +48 bit test must NOT set RAY_FLAG_CULL_NON_OPAQUE (got flags={:#x})",
        flags[0]
    );
    assert_ne!(
        flags[0] & 0x1,
        0,
        "opaque walk without Triangle +48 opaque-bit test must keep RAY_FLAG_FORCE_OPAQUE (got flags={:#x})",
        flags[0]
    );
}

#[test]
fn dynamic_lifter_respects_vop3_neg_on_cull_multiplier() {
    // Regression test: multiplying triangle determinant `v25` by VOP3-negated `+1.0` (`neg` bit
    // set on operand 1) must infer `RAY_FLAG_CULL_FRONT_FACING_TRIANGLES` (0x20), never
    // `RAY_FLAG_CULL_BACK_FACING_TRIANGLES` (0x10).
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // v29 = v25 * (-1.0) encoded via VOP3 neg bit 1 on inline const +1.0 (242)!
    w.extend_from_slice(&v_mul_f32_e64_neg(29, 256 + 25, 242, 0b10));
    w.push(v_cmp_lt_f32(128, 29));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0026);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    let (_sub, _guard) =
        sites::substitute_active(&c, &native, &p).expect("VOP3-negated cull walk must lift");
    let flags = sites::active_site_flags();
    assert_eq!(flags.len(), 1);
    assert_ne!(
        flags[0] & 0x20,
        0,
        "VOP3-negated +1.0 cull multiplier must set RAY_FLAG_CULL_FRONT_FACING_TRIANGLES (got flags={:#x})",
        flags[0]
    );
    assert_eq!(
        flags[0] & 0x10,
        0,
        "VOP3-negated +1.0 cull multiplier must NOT set RAY_FLAG_CULL_BACK_FACING_TRIANGLES (got flags={:#x})",
        flags[0]
    );
}

#[test]
fn dynamic_lifter_lifts_distance_and_float_cmp_candidate_body() {
    // Regression test for distance-only / alpha-test shadow-ray walks (`RTDistantShadowTrace*`
    // and similar): a candidate body gated by `s_cbranch_execz` that performs a non-BVH buffer
    // load, compares float alpha (`v_cmp_ge_f32 vcc, v_alpha, 0.5`), masks with `s_and_b32 s9,
    // vcc, exec_lo`, and commits candidate distance into `ray[0]` (`v10`) without needing a
    // candidate triangle pointer VGPR must lift with `has_bodies: true` and emit valid DXIL.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));  // RTAS view
    w.extend_from_slice(&s_load_dwordx4(12, 0, 0x40)); // material buffer SRV
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242)); // tmax = 1.0 (ray[0])
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Walk header E:
    let loop_start = w.len();
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    // Candidate distance v28 = v24 * rcp(v25)
    w.push(v_rcp_f32(27, 256 + 25));
    w.push(v_mul_f32(28, 256 + 24, 27));
    // Non-opaque candidate branch: save EXEC to s10, mask active lanes, skip body if execz
    w.push(s_mov_b32(10, EXEC_LO));
    w.push(v_cmpx_ne_u32(128, 24));
    let skip_body = w.len();
    w.push(s_cbranch_execz(0)); // patched to J

    // Candidate body C..J (runs under narrowed EXEC; skipped by `s_cbranch_execz` to `after_body`):
    // Non-BVH MUBUF load of float alpha into v29
    w.push((0x38u32 << 26) | (0x0Cu32 << 18));
    w.push((29u32 << 8) | ((12u32 / 4) << 16) | (128u32 << 24));
    // J: compare float v29 >= 0.5 (`0.5 <= v29`), mask with EXEC, and commit candidate distance
    // v28 into `ray[0]` (`v10`).
    w.push(0x7C00_0000 | (0x03u32 << 17) | (29u32 << 9) | 240u32); // v_cmp_le_f32 vcc, 0.5, v29
    w.push(s_and_b32(9, 106, EXEC_LO)); // s9 = vcc_lo & exec_lo
    w.extend_from_slice(&v_cndmask_b32_e64(10, 256 + 10, 256 + 28, 9));
    // Post-body EXEC restore + loop back-edge:
    let after_body = w.len();
    w[skip_body] = s_cbranch_execz((after_body as isize - (skip_body as isize + 1)) as i16);
    w.push(s_mov_b32(EXEC_LO as u8, 10));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    // Exit block X: restore EXEC, use committed tmax v10
    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_mov_b32(30, 256 + 10));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0027);
    let c = Container::parse(&bytes).unwrap();
    let hash = emit::container_hash(&c);
    let (host, _) = emit::translate_native(&c, hash, &native, false, false)
        .expect("distance-only float-compare candidate body must lift and lower cleanly");
    let report = sites::last_lift_report().expect("lift report recorded");
    assert!(
        matches!(report.outcome, LiftOutcome::LiftedDynamic { sites: 1, has_bodies: true, .. }),
        "expected LiftedDynamic(1, has_bodies: true), got {:?}",
        report.outcome
    );
    assert!(host.root_srvs.contains(&SLOT_RTAS));
}

#[test]
fn dynamic_lifter_rejects_ray_register_written_in_e_before_test() {
    // Regression test: if `entry_block` (`E`) mutates a ray input VGPR (`ray[0..7]`) before
    // `image_bvh64_intersect_ray`, `E`'s ray-query injection would read the pre-mutation value
    // instead of what `site.test` actually saw; `check_site` must fail closed.
    let mut w = Vec::new();
    w.push(s_mov_b32(1, 128));
    w.extend_from_slice(&s_load_dwordx4(4, 0, 0x20));
    w.push(v_mov_b32(8, 4));
    w.push(v_mov_b32(9, 5));
    w.push(v_mov_b32(10, 242));
    for r in 11..=15 {
        w.push(v_mov_b32(r, 128));
    }
    w.push(v_mov_b32(16, 242));
    for r in 17..=19 {
        w.push(v_mov_b32(r, 242));
    }
    w.push(v_mov_b32(24, 128));
    w.push(s_mov_b32(8, EXEC_LO));
    w.push(s_branch(0));

    // Entry block E mutates ray[1] (v11 = origin.x) BEFORE `image_bvh64_intersect_ray`!
    let loop_start = w.len();
    w.push(v_mov_b32(11, 242));
    w.extend_from_slice(&image_bvh64(24, 8, 4));
    w.push(v_cmp_eq_u32(128, 24));
    let back_rel = (loop_start as isize - (w.len() as isize + 1)) as i16;
    w.push(s_cbranch_vccz(back_rel));

    w.push(s_mov_b32(EXEC_LO as u8, 8));
    w.push(v_cmp_eq_u32(128, 24));
    w.push(S_ENDPGM);

    let native = synthetic_cs(&w, false);
    let bytes = minimal_container(0x2222_0028);
    let c = Container::parse(&bytes).unwrap();
    let p = cesium_shader::spill::build(&native).unwrap();
    assert!(
        sites::substituted(&c, &native, &p).is_none(),
        "walk whose entry block writes a ray register before site.test must fail closed"
    );
}




