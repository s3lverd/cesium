//! Regression tests for runtime lowering of the sun shadow tile classifiers
//! (`eae3498e6553afa8`, `b8f3f7979d6bbc50`, `191ecaed66eea3b1`) and the RADV
//! typed-UAV coherence pass (`0aa7934094794dbf`), verifying they are handled
//! purely by runtime `cesium-shader` rules without any bundled `.hlsl` files.

use cesium_shader::emit::{CodeKey, ProgramFacts, rules_for_with_code};
use cesium_shader::{Container, FourCC};

fn minimal_container(tag: u32) -> Vec<u8> {
    // Build a minimal valid DXBC container whose BLAKE3 hash is deterministic.
    let mut part_data = Vec::new();
    part_data.extend_from_slice(&tag.to_le_bytes());
    let part_len = part_data.len() as u32;
    let header_len = 32u32 + 4u32; // DXBC header (32 bytes) + 1 chunk offset (4 bytes)
    let total_len = header_len + 8 + part_len;

    let mut out = Vec::with_capacity(total_len as usize);
    out.extend_from_slice(b"DXBC");
    out.extend_from_slice(&[0u8; 16]); // digest
    out.extend_from_slice(&1u32.to_le_bytes()); // major/minor
    out.extend_from_slice(&total_len.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // part count
    out.extend_from_slice(&header_len.to_le_bytes());
    out.extend_from_slice(&FourCC::DXIL.0);
    out.extend_from_slice(&part_len.to_le_bytes());
    out.extend_from_slice(&part_data);
    out
}

#[test]
fn shadow_tile_classifiers_and_formula_op_have_distinct_runtime_rule_digests() {
    let bytes = minimal_container(0x55AA_1234);
    let c = Container::parse(&bytes).expect("valid synthetic DXBC container");
    let plain_hash = 0xDEAD_BEEF_CAFE_0099u64;
    let plain_digest = rules_for_with_code(&c, plain_hash, None::<CodeKey>, ProgramFacts::from_bits(0).unwrap());

    // All 6 tiled shadow list / raster classifiers must carry their R32_UINT
    // typed-buffer lowering rule (`uint_buffer = Some((4, 480))`).
    for hash in [
        0x191e_caed_66ee_a3b1u64, // tiled cascade shadow pass
        0xb8f3_f797_9d6b_bc50u64, // raster classification write pass
        0xeae3_498e_6553_afa8u64, // raster classification count pass
        0x9991_e29f_eaa2_6e3eu64,
        0x6735_3810_417f_6c19u64,
        0x4e9b_58cc_637d_9272u64,
    ] {
        let digest = rules_for_with_code(&c, hash, None::<CodeKey>, ProgramFacts::from_bits(0).unwrap());
        assert_ne!(
            digest, plain_digest,
            "{hash:016x} must carry non-default runtime lowering rules"
        );
    }

    // Compute pass `0aa7934094794dbf` must carry `force_coherent_views`.
    let formula_digest =
        rules_for_with_code(&c, 0x0aa7_9340_9479_4dbf, None::<CodeKey>, ProgramFacts::from_bits(0).unwrap());
    assert_ne!(
        formula_digest, plain_digest,
        "0aa7934094794dbf must carry force_coherent_views runtime rule"
    );

    // Single-wave 64-lane spatial filter passes carry `Rule::WaveWide`.
    for hash in [0xb1eb_5db3_61c1_0621u64, 0xc078_2359_1d4c_66c0u64] {
        let digest = rules_for_with_code(&c, hash, None::<CodeKey>, ProgramFacts::from_bits(0).unwrap());
        assert_ne!(
            digest, plain_digest,
            "{hash:016x} must carry WaveWide runtime rule"
        );
    }
}
