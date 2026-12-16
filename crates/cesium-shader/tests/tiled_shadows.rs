//! The rules by hash of the tiled shadow programs, read from their data files as
//! `emit::by_hash` reads them (`include!`).
//!
//! Here, not in `src/emit/by_hash.rs`: that file is among the translator's sources
//! (`cesium_shader::sources`), and a test added to it would change the key of every kept
//! translation. The data files are not.

/// The names the entries of `WHOLE` give their rule by (`by_hash::Rule`, which is the
/// crate's own).
#[allow(dead_code)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Rule {
    WaveWide,
    LanePairs,
    ConsoleBranches,
    WaveWideMade,
    LocalWaves,
}

const WHOLE: &[(u64, Rule)] = include!("../src/emit/by_hash/whole.rs");
const STRIPPED_GONE: &[u64] = include!("../src/emit/by_hash/stripped_gone.rs");

/// The tiled shadow variants with no code that moves values between lanes: on a host of
/// 32-lane waves, in lane pairs before any other form (`by_hash::rule_of` is `WHOLE`'s
/// first entry for the hash). Each also stays in `STRIPPED_GONE`: `emit_forms` goes on to
/// the stripped forms when lane pairs refuse a program, and those keep their marks only
/// for the programs that list names.
///
/// Only these: the form of the other tiled shadow programs is not this test's to decide.
#[test]
fn tiled_shadows_without_cross_lane_code_are_lane_pairs() {
    let programs: [(u64, &str); 11] = [
        (0x804b342cb4b9d1e9, "tiled-shadow-misc-cb"),
        (0x65de113e23fa4fdd, "tiled-shadow-misc"),
        (0x466ec41d3f9d24c0, "tiled-shadow-misc-pppc"),
        (0x56f3bf2d9388e5a7, "tiled-shadow-misc-cb-pppc"),
        (0x31d703207b51549a, "tiled-shadow-misc-alpha"),
        (0x240cb516c1af0bc3, "tiled-shadow-misc-hair"),
        (0x1d44a723bdebbf27, "tiled-shadow-misc-hair-alpha"),
        (0xb4b0427232707598, "tiled-shadow-misc-hair-pppc"),
        (0xabd7a22106898c66, "tiled-shadow-misc-hair-alpha-pppc"),
        (0xab5455fc6abb804f, "tiled-shadow-cascades-alpha"),
        (0xd7db57731ada919b, "tiled-shadow-cascades-alpha-pppc"),
    ];
    for (hash, name) in programs {
        let rule = WHOLE.iter().find(|e| e.0 == hash).map(|e| e.1);
        assert_eq!(rule, Some(Rule::LanePairs), "{name} ({hash:016x})");
        assert!(
            STRIPPED_GONE.contains(&hash),
            "{name} ({hash:016x}): its stripped form would lose its marks"
        );
    }
}
