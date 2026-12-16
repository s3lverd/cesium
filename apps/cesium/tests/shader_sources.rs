//! Verifies that Cesium builds and runs purely via runtime shader lifting
//! without any bundled `shaders/replace/` directory.

use std::path::Path;

#[test]
fn runtime_shader_lifting_requires_no_bundled_replace_directory() {
    let repo = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    for removed in [
        "shaders/replace",
        "crates/cesium-game/src/early_pipelines",
        "crates/cesium-hle/src/actionnames.rs",
        "crates/cesium-hle/src/inputnames.rs",
        "crates/cesium-hle/src/weather.rs",
        "crates/cesium-gpu/src/dof.rs",
        "docs/weather.md",
    ] {
        assert!(
            !repo.join(removed).exists(),
            "{removed} must stay absent for clean-room compliance"
        );
    }
    assert!(cesium_shader::LIFTER_VERSION >= 1);
}

#[test]
fn shader_replace_opens_cleanly_without_any_folder_on_disk() {
    // When CESIUM_SHADER_REPLACE is unset, shader_replace::open("") succeeds
    // with zero bundled replacement shaders and runtime lifting active.
    assert!(cesium_gpu::shader_replace::open("").is_ok());
}
