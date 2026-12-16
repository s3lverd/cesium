use std::time::Instant;

use cesium_shader::dxbc::{Container, FourCC, Part};
use cesium_shader::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use cesium_shader::{emit, io, ir, resource, structure};

const S_ENDPGM: u32 = 0xBF81_0000;
const VCC_LO: u32 = 106;
const EXEC_LO: u32 = 126;

const fn s_mov_b32(sdst: u8, src0: u8) -> u32 {
    0xBE80_0000 | (sdst as u32) << 16 | 0x03 << 8 | src0 as u32
}

const fn s_add_i32(sdst: u8, src0: u8, src1: u8) -> u32 {
    0x8000_0000 | 0x02 << 23 | (sdst as u32) << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cmp_lt_i32(src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | 0x04 << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cmp_eq_u32(src0: u8, src1: u8) -> u32 {
    0xBF00_0000 | 0x06 << 16 | (src1 as u32) << 8 | src0 as u32
}

const fn s_cbranch_scc0(rel: i16) -> u32 {
    0xBF80_0000 | 0x04 << 16 | (rel as u16) as u32
}

const fn s_cbranch_scc1(rel: i16) -> u32 {
    0xBF80_0000 | 0x05 << 16 | (rel as u16) as u32
}

const fn s_cbranch_execz(rel: i16) -> u32 {
    0xBF80_0000 | 0x08 << 16 | (rel as u16) as u32
}

const fn s_and_saveexec_vcc(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x3C << 8 | VCC_LO
}

const fn s_or_exec(s: u32) -> u32 {
    0x8000_0000 | 0x10 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
}

const fn s_and_saveexec_vcc64(sdst: u32) -> u32 {
    0xBE80_0000 | sdst << 16 | 0x24 << 8 | VCC_LO
}

const fn s_or_exec64(s: u32) -> u32 {
    0x8000_0000 | 0x11 << 23 | EXEC_LO << 16 | s << 8 | EXEC_LO
}

const fn s_load_dwordx4(dst: u8, base: u8) -> [u32; 2] {
    [
        0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
        125 << 25,
    ]
}

const fn vop1(op: u16, vdst: u8, src0: u16) -> u32 {
    0x7E00_0000 | (vdst as u32) << 17 | (op as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop2(op: u8, vdst: u8, vsrc1: u8, src0: u16) -> u32 {
    (op as u32) << 25 | (vdst as u32) << 17 | (vsrc1 as u32) << 9 | (src0 as u32 & 0x1FF)
}

const fn vop3(op: u16, vdst: u8, src0: u16, src1: u16, src2: u16) -> [u32; 2] {
    [
        0x35 << 26 | (op as u32 & 0x3FF) << 16 | vdst as u32,
        (src2 as u32 & 0x1FF) << 18 | (src1 as u32 & 0x1FF) << 9 | (src0 as u32 & 0x1FF),
    ]
}

const fn v_cmp_eq_v0(k: u32) -> u32 {
    0x7C00_0000 | 0xC2 << 17 | (128 + k)
}

const fn buffer_load_dword(vdata: u8, vaddr: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x0C << 18 | 1 << 12 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8 | vaddr as u32,
    ]
}

const fn buffer_store_dword(vdata: u8, srsrc: u8, byte_off: u16) -> [u32; 2] {
    [
        0x38 << 26 | 0x1C << 18 | (byte_off as u32 & 0xFFF),
        0x80 << 24 | ((srsrc as u32 >> 2) & 0x1F) << 16 | (vdata as u32) << 8,
    ]
}

fn build_compute(body: &[u32], threads: [u32; 3], wave64: bool) -> NativeProgram {
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_dwordx4(8, 4));
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, i as u16));
    }
    words.extend_from_slice(body);
    words.extend_from_slice(&buffer_store_dword(0, 8, 0));
    words.push(S_ENDPGM);
    NativeProgram {
        stage: HwStage::Cs,
        wave64,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![UsedResource {
            kind: ResourceType::Uav,
            root: RootType::Table,
            table_offset_dwords: 0,
            lower_bound: 0,
            stride: 0,
            dwords: 4,
            user_data: 4,
            slot: 1,
        }],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads,
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

fn build_pixel(wave64: bool) -> (NativeProgram, Vec<u8>) {
    let mut words = Vec::new();
    // v_mbcnt_lo_u32_b32 v4, -1, 0
    words.extend_from_slice(&vop3(0x365, 4, 193, 128, 128));
    if wave64 {
        // v_mbcnt_hi_u32_b32 v4, -1, v4
        words.extend_from_slice(&vop3(0x366, 4, 193, 256 + 4, 128));
    }
    // v_cvt_f32_u32 v4, v4; v_mul_f32 v4, v4, 0.5; exp mrt0 v4,v4,v4,v4 done vm
    words.push(vop1(0x006, 4, 256 + 4));
    words.push(vop2(0x08, 4, 4, 240));
    words.extend_from_slice(&[0xF800_180F, 0x0404_0404, S_ENDPGM]);

    let native = NativeProgram {
        stage: HwStage::Ps,
        wave64,
        vgprs: 8,
        layout: Vec::new(),
        used: Vec::new(),
        io: StageIo::Ps {
            inputs: Vec::new(),
            input_addr: 0,
            db_shader_control: 0,
            cb_shader_mask: 0xf,
            patches: Vec::new(),
        },
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let mut osg1 = Vec::new();
    osg1.extend_from_slice(&1u32.to_le_bytes()); // count
    osg1.extend_from_slice(&8u32.to_le_bytes()); // base
    osg1.extend_from_slice(&0u32.to_le_bytes()); // stream
    osg1.extend_from_slice(&40u32.to_le_bytes()); // name_at
    osg1.extend_from_slice(&0u32.to_le_bytes()); // index
    osg1.extend_from_slice(&66u32.to_le_bytes()); // kind = SV_Target
    osg1.extend_from_slice(&3u32.to_le_bytes()); // comp = float
    osg1.extend_from_slice(&0u32.to_le_bytes()); // register
    osg1.extend_from_slice(&0xFu32.to_le_bytes()); // mask
    osg1.extend_from_slice(&0u32.to_le_bytes()); // min_prec
    osg1.extend_from_slice(b"SV_Target\0");
    (native, osg1)
}

fn translate_fixture(native: &NativeProgram, osg1: &[u8]) -> emit::HostShader {
    let p = ir::build(&native.code, native.wave64, native.vgprs).expect("ir::build");
    let st = structure::structure(&p).expect("structure");
    let res = resource::track(&p, &native.layout, native.stage, Some(&st)).expect("resource::track");
    let io = io::raise(&p, native).expect("io::raise");
    let parts = if osg1.is_empty() {
        Vec::new()
    } else {
        vec![Part {
            fourcc: FourCC::OSG1,
            offset: 0,
            data: osg1,
        }]
    };
    let c = Container {
        digest: [0; 16],
        version: (0, 0),
        size: 0,
        parts,
        raw: &[],
    };
    emit::emit(&c, native, &p, &st, &io, &res).expect("emit")
}

fn fixtures() -> Vec<(&'static str, u32, NativeProgram, Vec<u8>)> {
    // 1. Wave32 loop + branch + buffer load + cndmask + VALU
    let mut cs_w32_loop = Vec::new();
    cs_w32_loop.push(s_mov_b32(12, 128)); // s12 = 0
    cs_w32_loop.push(vop1(0x001, 0, 128)); // v0 = 0
    let loop_start = cs_w32_loop.len();
    cs_w32_loop.extend_from_slice(&buffer_load_dword(5, 0, 8, 0));
    cs_w32_loop.push(vop2(0x03, 0, 5, 256 + 1)); // v_add_f32 v0, v1, v5
    cs_w32_loop.push(vop2(0x08, 0, 0, 256 + 2)); // v_mul_f32 v0, v2, v0
    cs_w32_loop.push(v_cmp_eq_v0(0));
    cs_w32_loop.push(vop2(0x01, 0, 3, 256 + 0)); // v_cndmask_b32 v0, v0, v3, vcc
    cs_w32_loop.push(s_add_i32(12, 12, 129));
    cs_w32_loop.push(s_cmp_lt_i32(12, 136));
    let rel = -((cs_w32_loop.len() - loop_start + 1) as i16);
    cs_w32_loop.push(s_cbranch_scc1(rel));

    // 2. Wave32 per-lane skip + descriptor join
    let mut cs_w32_skip = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc(20), s_cbranch_execz(2)];
    cs_w32_skip.extend_from_slice(&s_load_dwordx4(8, 4));
    cs_w32_skip.push(s_or_exec(20));
    cs_w32_skip.push(vop2(0x03, 0, 2, 256 + 1));

    // 3. Wave64 per-lane skip + descriptor join + readfirstlane
    let mut cs_w64_skip = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(2)];
    cs_w64_skip.extend_from_slice(&s_load_dwordx4(8, 4));
    cs_w64_skip.push(s_or_exec64(20));
    cs_w64_skip.extend_from_slice(&vop3(0x365, 5, 193, 128, 128));
    cs_w64_skip.extend_from_slice(&vop3(0x366, 5, 193, 256 + 5, 128));
    cs_w64_skip.push(vop2(0x25, 0, 5, 256 + 1)); // v_add_nc_u32

    // 4. Wave64 early-out -> trailing s_endpgm (tests lazy forms[1] when forms[0] succeeds)
    let mut cs_w64_early = vec![v_cmp_eq_v0(0), s_and_saveexec_vcc64(20), s_cbranch_execz(8)];
    cs_w64_early.extend_from_slice(&vop3(0x365, 5, 193, 128, 128));
    cs_w64_early.extend_from_slice(&vop3(0x366, 5, 193, 256 + 5, 128));
    cs_w64_early.push(vop2(0x03, 0, 5, 256 + 1));
    cs_w64_early.push(s_or_exec64(20));

    // 5. Large Wave32 compute (600+ insts across branches)
    let mut cs_w32_large = vec![vop1(0x001, 0, 256 + 1)];
    for k in 0..150u8 {
        let r = (k % 8) + 4;
        cs_w32_large.push(vop2(0x03, r, 1, 256 + u16::from((r + 1) % 8 + 4)));
        cs_w32_large.push(vop2(0x08, r, 2, 256 + u16::from(r)));
        cs_w32_large.push(vop2(0x1B, r, 3, 256 + u16::from(r)));
        if k % 15 == 0 {
            cs_w32_large.push(s_cmp_eq_u32(0, 128));
            cs_w32_large.push(s_cbranch_scc0(2));
            cs_w32_large.extend_from_slice(&buffer_load_dword(0, r, 8, 0));
        }
    }

    // 6. Large Wave64 compute (600+ insts with wave64 skips + cross-lane)
    let mut cs_w64_large = vec![vop1(0x001, 0, 256 + 1)];
    for k in 0..120u8 {
        let r = (k % 8) + 4;
        cs_w64_large.push(vop2(0x03, r, 1, 256 + u16::from((r + 1) % 8 + 4)));
        cs_w64_large.push(vop2(0x08, r, 2, 256 + u16::from(r)));
        if k % 20 == 0 {
            cs_w64_large.push(v_cmp_eq_v0(0));
            cs_w64_large.push(s_and_saveexec_vcc64(20));
            cs_w64_large.push(s_cbranch_execz(2));
            cs_w64_large.extend_from_slice(&buffer_load_dword(0, r, 8, 0));
            cs_w64_large.push(s_or_exec64(20));
        }
    }

    let (ps32, osg32) = build_pixel(false);
    let (ps64, osg64) = build_pixel(true);

    vec![
        ("cs_w32_loop", 32, build_compute(&cs_w32_loop, [64, 1, 1], false), Vec::new()),
        ("cs_w32_skip_join", 32, build_compute(&cs_w32_skip, [32, 1, 1], false), Vec::new()),
        ("cs_w64_skip_join_h32", 32, build_compute(&cs_w64_skip, [64, 1, 1], true), Vec::new()),
        ("cs_w64_skip_join_h64", 64, build_compute(&cs_w64_skip, [64, 1, 1], true), Vec::new()),
        ("cs_w64_early_out_h32", 32, build_compute(&cs_w64_early, [64, 1, 1], true), Vec::new()),
        ("cs_w32_large", 32, build_compute(&cs_w32_large, [64, 1, 1], false), Vec::new()),
        ("cs_w64_large_h32", 32, build_compute(&cs_w64_large, [64, 1, 1], true), Vec::new()),
        ("ps_w32_lane", 32, ps32, osg32),
        ("ps_w64_lane", 32, ps64, osg64),
    ]
}

#[test]
fn wave32_and_wave64_dxil_parity() {
    // Compute fixtures take their raw views through a RootType::Table UAV,
    // so reading raw-view shifts from t253 instead of stale packed t252 bits
    // adds one t253 load per view; pixel fixtures have no tabled raw view.
    const EXPECTED: &[(&str, usize, &str)] = &[
        ("cs_w32_loop", 2652, "2a40c845513a606c43845515ce6b97e7591bd487fe6ba61e5fb380b5464ea812"),
        ("cs_w32_skip_join", 2512, "3f87bf26e5cc6c8ef686b4a6a8441d9f00e5e359dae7c3db2ff021851984f5fd"),
        ("cs_w64_skip_join_h32", 2588, "8a5a9810001eca9f7bbaa31608eb2ca23c7aa65bf54163a95224338e8cd00c68"),
        ("cs_w64_skip_join_h64", 2556, "5520b6d30980d1fac29b114695df9039ad09f2e72cc6fcd6e6fa5a9689323396"),
        // `simplify_int_ranges` proves the upper paired lane `n + 32 >= 32` (cannot wrap),
        // folding `UMin(n + 32, 32) -> 32` and `IULT(n + 32, 32) -> false` (-32 bytes).
        ("cs_w64_early_out_h32", 2752, "e9ea86ce6c763fd60cf25a02a5f1e2fcbfc457e2b956f90ecf47ab8055dc34a5"),
        ("cs_w32_large", 4192, "2424b24a9ea2ad2570aa28f60fcd5a61340e9e50d3c7726f2fdb1a1cd9525238"),
        ("cs_w64_large_h32", 3248, "542d4dab70773b2bcc6b6975d3dd2e3faac2df2944ea43061867eda1b4bba661"),
        ("ps_w32_lane", 1494, "7ea1f421d67c8b03ee85c6e961cfd1dd85709b2c534544eb3867b99d95062650"),
        ("ps_w64_lane", 1502, "da80c6c5c1b56b2bdb265e1feccb04161b94e1801fe8d0e1243fee379ae98f45"),
    ];
    let dump_dir = std::env::var_os("CESIUM_DUMP_PARITY_DXIL").map(std::path::PathBuf::from);
    if let Some(dir) = &dump_dir {
        std::fs::create_dir_all(dir).expect("create CESIUM_DUMP_PARITY_DXIL dir");
    }
    let mut failures = Vec::new();
    for ((name, host_wave, native, osg1), &(exp_name, exp_len, exp_hash)) in
        fixtures().into_iter().zip(EXPECTED)
    {
        assert_eq!(name, exp_name);
        emit::set_host_max_wave(host_wave);
        let shader = translate_fixture(&native, &osg1);
        if let Some(dir) = &dump_dir {
            std::fs::write(dir.join(format!("{name}.dxil")), &shader.dxil)
                .expect("write parity dxil");
        }
        let hash = blake3::hash(&shader.dxil);
        let hex = hash.to_hex();
        println!("PARITY {name}: len={} blake3={hex}", shader.dxil.len());
        if shader.dxil.len() != exp_len || hex.as_str() != exp_hash {
            failures.push(format!(
                "{name}: got len={} blake3={hex}, expected len={exp_len} blake3={exp_hash}",
                shader.dxil.len()
            ));
        }
    }
    assert!(failures.is_empty(), "DXIL drift:\n{}", failures.join("\n"));
}

#[test]
fn wave4b_bit_exact_dxil_lowering_smoke() {
    let dump_dir = std::env::var_os("CESIUM_DUMP_PARITY_DXIL").map(std::path::PathBuf::from);
    if let Some(dir) = &dump_dir {
        std::fs::create_dir_all(dir).expect("create CESIUM_DUMP_PARITY_DXIL dir");
    }
    let ds = |opcode: u32, offset: u16, addr: u8, data0: u8, vdst: u8| -> [u32; 2] {
        [
            (0x36 << 26) | (opcode << 18) | u32::from(offset),
            (u32::from(vdst) << 24) | (u32::from(data0) << 8) | u32::from(addr),
        ]
    };
    let buf_op = |opcode: u32, offen: bool, vdata: u8, vaddr: u8, srsrc: u8, byte_off: u16| -> [u32; 2] {
        [
            (0x38 << 26) | (opcode << 18) | (u32::from(offen) << 12) | u32::from(byte_off & 0xFFF),
            (0x80 << 24) | ((u32::from(srsrc) >> 2) & 0x1F) << 16 | (u32::from(vdata) << 8) | u32::from(vaddr),
        ]
    };
    let s_load = |opcode: u32, dst: u8, base: u8| -> [u32; 2] {
        [
            (0x3D << 26) | (opcode << 18) | (u32::from(dst) << 6) | (u32::from(base) >> 1),
            125 << 25,
        ]
    };

    // 1. v_bfe_u32, v_bfe_i32, v_mul_u32_u24, v_mad_u32_u24, v_min/max_u32/i32, v_med3_i32, v_cvt_pkrtz_f16_f32
    let mut alu = Vec::new();
    alu.extend_from_slice(&vop3(0x148, 5, 256 + 1, 256 + 2, 256 + 3)); // v_bfe_u32 v5, v1, v2, v3
    alu.extend_from_slice(&vop3(0x149, 6, 256 + 1, 132, 136)); // v_bfe_i32 v6, v1, 4, 8
    alu.push(vop2(0x0B, 7, 2, 256 + 1)); // v_mul_u32_u24 v7, v1, v2
    alu.extend_from_slice(&vop3(0x143, 8, 256 + 5, 256 + 6, 256 + 7)); // v_mad_u32_u24 v8, v5, v6, v7
    alu.push(vop2(0x11, 9, 8, 256 + 1)); // v_min_i32 v9, v1, v8
    alu.push(vop2(0x12, 9, 9, 256 + 2)); // v_max_i32 v9, v2, v9
    alu.push(vop2(0x13, 10, 8, 256 + 3)); // v_min_u32 v10, v3, v8
    alu.push(vop2(0x14, 10, 10, 256 + 4)); // v_max_u32 v10, v4, v10
    alu.extend_from_slice(&vop3(0x158, 11, 256 + 9, 256 + 10, 256 + 1)); // v_med3_i32 v11, v9, v10, v1
    alu.push(vop2(0x2F, 12, 2, 256 + 1)); // v_cvt_pkrtz_f16_f32 v12, v1, v2
    alu.push(vop2(0x25, 0, 11, 256 + 12)); // v_add_nc_u32 v0, v12, v11
    let mut p_alu = build_compute(&alu, [64, 1, 1], false);
    p_alu.vgprs = 16;

    // 2. ds_write_b128 + ds_read_b128
    let mut ds_body = Vec::new();
    ds_body.push(vop2(0x1A, 5, 0, 132)); // v_lshlrev_b32 v5, 4, v0 (tid << 4)
    ds_body.extend_from_slice(&ds(0xDF, 16, 5, 1, 0)); // ds_write_b128 v5, v[1:4] offset:16
    ds_body.extend_from_slice(&ds(0xFF, 16, 5, 0, 8)); // ds_read_b128 v[8:11], v5 offset:16
    ds_body.push(vop2(0x25, 0, 8, 256 + 11)); // v_add_nc_u32 v0, v11, v8
    let mut p_ds = build_compute(&ds_body, [64, 1, 1], false);
    p_ds.vgprs = 16;
    if let StageIo::Cs(ref mut cs) = p_ds.io {
        cs.rsrc2 |= 8 << 15; // 4 KiB LDS
    }

    // 3. buffer_load_ushort (aligned << 1 vs unaligned) + 16B-aligned dwordx4 load/store
    let mut buf_body = Vec::new();
    buf_body.push(vop2(0x1A, 5, 0, 129)); // v_lshlrev_b32 v5, 1, v0 (2-byte aligned)
    buf_body.push(vop2(0x1A, 6, 0, 132)); // v_lshlrev_b32 v6, 4, v0 (16-byte aligned)
    buf_body.extend_from_slice(&buf_op(0x0A, true, 7, 5, 8, 0)); // buffer_load_ushort aligned
    buf_body.extend_from_slice(&buf_op(0x0A, true, 8, 1, 8, 0)); // buffer_load_ushort unaligned
    buf_body.extend_from_slice(&buf_op(0x0E, true, 9, 6, 8, 0)); // buffer_load_dwordx4 aligned16
    buf_body.push(vop2(0x25, 9, 9, 256 + 7));
    buf_body.push(vop2(0x25, 10, 10, 256 + 8));
    buf_body.extend_from_slice(&buf_op(0x1E, true, 9, 6, 8, 0)); // buffer_store_dwordx4 aligned16
    buf_body.push(vop2(0x25, 0, 9, 256 + 12));
    let mut p_buf = build_compute(&buf_body, [64, 1, 1], false);
    p_buf.vgprs = 16;

    // 4. s_load_dwordx8 + s_load_dwordx16 from 40-bit memory (root constants s0:s1 as addr)
    let mut smem_body = Vec::new();
    smem_body.extend_from_slice(&s_load(0x03, 16, 0)); // s_load_dwordx8 s[16:23], s[0:1], 0
    smem_body.extend_from_slice(&s_load(0x04, 24, 0)); // s_load_dwordx16 s[24:39], s[0:1], 0
    smem_body.push(s_add_i32(16, 16, 23));
    smem_body.push(s_add_i32(16, 16, 39));
    smem_body.push(vop1(0x001, 0, 16)); // v_mov_b32 v0, s16
    let p_smem = build_compute(&smem_body, [64, 1, 1], false);

    // 5. Wave64 with 2 consecutive varying v_readfirstlane_b32 + v_mbcnt + LDS
    //    (forces exchange_halves double-buffering + lane-0 store guard on host32!)
    let mut w64_ex = Vec::new();
    w64_ex.push(vop2(0x1A, 5, 0, 130)); // v_lshlrev_b32 v5, 2, v0
    w64_ex.extend_from_slice(&ds(0x0D, 0, 5, 1, 0)); // ds_write_b32 v5, v1
    w64_ex.extend_from_slice(&vop3(0x365, 6, 193, 128, 128)); // v_mbcnt_lo_u32_b32 v6, -1, 0
    w64_ex.extend_from_slice(&vop3(0x366, 6, 193, 256 + 6, 128)); // v_mbcnt_hi_u32_b32 v6, -1, v6
    w64_ex.push(vop2(0x25, 7, 6, 256 + 1)); // v_add_nc_u32 v7, v1, v6 (varying)
    w64_ex.push(vop1(0x002, 16, 256 + 6)); // v_readfirstlane_b32 s16, v6
    w64_ex.push(vop1(0x002, 17, 256 + 7)); // v_readfirstlane_b32 s17, v7
    w64_ex.push(s_add_i32(16, 16, 17));
    w64_ex.push(vop1(0x001, 0, 16));
    let mut p_w64_ex = build_compute(&w64_ex, [128, 1, 1], true);
    p_w64_ex.vgprs = 16;
    if let StageIo::Cs(ref mut cs) = p_w64_ex.io {
        cs.rsrc2 |= 4 << 15; // 2 KiB LDS (several waves -> exchange_halves, not pair_lanes)
    }

    emit::set_host_max_wave(32);
    for (name, prog) in [
        ("w4b_bfe_u24_minmax", p_alu),
        ("w4b_ds_vec128", p_ds),
        ("w4b_ushort_and_align16", p_buf),
        ("w4b_smem_x8_x16", p_smem),
        ("w4b_wave64_exchange", p_w64_ex),
    ] {
        let shader = translate_fixture(&prog, &[]);
        assert!(!shader.dxil.is_empty(), "{name} produced empty DXIL");
        if let Some(dir) = &dump_dir {
            std::fs::write(dir.join(format!("{name}.dxil")), &shader.dxil)
                .expect("write wave4b dxil");
        }
    }
}

#[test]
fn wave5b_bit_exact_dxil_opt_smoke() {
    let dump_dir = std::env::var_os("CESIUM_DUMP_PARITY_DXIL").map(std::path::PathBuf::from);
    if let Some(dir) = &dump_dir {
        std::fs::create_dir_all(dir).expect("create CESIUM_DUMP_PARITY_DXIL dir");
    }
    let s_load_x4_off = |dst: u8, base: u8, byte_off: u32| -> [u32; 2] {
        [
            0x3D << 26 | 0x02 << 18 | (dst as u32) << 6 | (base as u32 >> 1),
            125 << 25 | (byte_off & 0x1F_FFFF),
        ]
    };
    let buf_store_offen = |vdata: u8, vaddr: u8, srsrc: u8, byte_off: u16| -> [u32; 2] {
        [
            (0x38 << 26) | (0x1C << 18) | (1 << 12) | u32::from(byte_off & 0xFFF),
            (0x80 << 24)
                | ((u32::from(srsrc) >> 2) & 0x1F) << 16
                | (u32::from(vdata) << 8)
                | u32::from(vaddr),
        ]
    };
    // 1. 4 adjacent scalar buffer_load_dword from title raw SRV + 4 adjacent scalar
    //    buffer_store_dword to raw UAV (with pure ALU between stores) -> coalesces to
    //    1x rawBufferLoad(mask=15, align=16) and 1x rawBufferStore(mask=15, align=16)!
    let mut words = vec![s_mov_b32(5, 0x80)];
    words.extend_from_slice(&s_load_x4_off(8, 4, 0)); // s[8:11] = UAV
    words.extend_from_slice(&s_load_x4_off(12, 4, 16)); // s[12:15] = SRV
    for i in 0..4u8 {
        words.push(vop1(0x001, i + 1, i as u16));
    }
    words.push(vop2(0x1A, 5, 0, 132)); // v_lshlrev_b32 v5, 4, v0 (tid << 4, 16B aligned)
    // 4 scalar raw SRV loads at v5 + {0, 4, 8, 12}
    words.extend_from_slice(&buffer_load_dword(6, 5, 12, 0));
    words.extend_from_slice(&buffer_load_dword(7, 5, 12, 4));
    words.extend_from_slice(&buffer_load_dword(8, 5, 12, 8));
    words.extend_from_slice(&buffer_load_dword(9, 5, 12, 12));
    // 4 scalar raw UAV stores at v5 + {0, 4, 8, 12} with pure ALU between them
    words.push(vop2(0x25, 10, 6, 256 + 1)); // v10 = v6 + v1
    words.extend_from_slice(&buf_store_offen(10, 5, 8, 0));
    words.push(vop2(0x25, 11, 7, 256 + 2)); // v11 = v7 + v2
    words.extend_from_slice(&buf_store_offen(11, 5, 8, 4));
    words.push(vop2(0x25, 12, 8, 256 + 3)); // v12 = v8 + v3
    words.extend_from_slice(&buf_store_offen(12, 5, 8, 8));
    words.push(vop2(0x25, 13, 9, 256 + 4)); // v13 = v9 + v4
    words.extend_from_slice(&buf_store_offen(13, 5, 8, 12));
    words.push(S_ENDPGM);
    let p_coalesce = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 16,
        layout: vec![
            RootParam {
                root: RootType::Constants,
                table_offset_dwords: 0,
                sgprs: 4,
                base_register: 0,
                user_data: 0,
                slot: 0,
            },
            RootParam {
                root: RootType::Table,
                table_offset_dwords: 0,
                sgprs: 1,
                base_register: 0,
                user_data: 4,
                slot: 1,
            },
        ],
        used: vec![
            UsedResource {
                kind: ResourceType::Uav,
                root: RootType::Table,
                table_offset_dwords: 0,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
            UsedResource {
                kind: ResourceType::Srv,
                root: RootType::Table,
                table_offset_dwords: 4,
                lower_bound: 0,
                stride: 0,
                dwords: 4,
                user_data: 4,
                slot: 1,
            },
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 5 << 1,
            threads: [64, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };

    // 2. Finite-input v_med3_f32 (3x v_cvt_f32_u32 -> all provably finite!)
    let mut med_body = Vec::new();
    med_body.push(vop1(0x006, 5, 256 + 1)); // v_cvt_f32_u32 v5, v1
    med_body.push(vop1(0x006, 6, 256 + 2)); // v_cvt_f32_u32 v6, v2
    med_body.push(vop1(0x006, 7, 256 + 3)); // v_cvt_f32_u32 v7, v3
    med_body.extend_from_slice(&vop3(0x157, 0, 256 + 5, 256 + 6, 256 + 7)); // v_med3_f32 v0, v5, v6, v7
    let p_med3_finite = build_compute(&med_body, [64, 1, 1], false);

    emit::set_host_max_wave(32);
    for (name, prog) in [
        ("w5b_srv_uav_coalesce", p_coalesce),
        ("w5b_med3_finite", p_med3_finite),
    ] {
        let shader = translate_fixture(&prog, &[]);
        assert!(!shader.dxil.is_empty(), "{name} produced empty DXIL");
        if let Some(dir) = &dump_dir {
            std::fs::write(dir.join(format!("{name}.dxil")), &shader.dxil)
                .expect("write wave5b dxil");
        }
    }
}

#[test]
#[ignore = "benchmark"]
fn benchmark_end_to_end_wave32_and_wave64() {
    let cases = fixtures();
    let iters = 80usize;
    let t0 = Instant::now();
    let mut total_bytes = 0usize;
    for _ in 0..iters {
        for (_, host_wave, native, osg1) in &cases {
            emit::set_host_max_wave(*host_wave);
            let shader = std::hint::black_box(translate_fixture(native, osg1));
            total_bytes += shader.dxil.len();
        }
    }
    let dt = t0.elapsed();
    println!(
        "END_TO_END ({iters} x {} shaders): {:.2} ms ({:.2} us/shader, {total_bytes} bytes)",
        cases.len(),
        dt.as_secs_f64() * 1e3,
        dt.as_secs_f64() * 1e6 / (iters * cases.len()) as f64,
    );
}
