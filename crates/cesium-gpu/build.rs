//! Compiles D3D12 Memory Allocator and the layer's two C functions over it (`d3d12ma/`), for
//! `src/texheap.rs`. Only a Windows target has D3D12.

fn main() {
    println!("cargo:rerun-if-changed=d3d12ma");
    // The directory line covers files added or removed; these name the files
    // compiled below and the header both of them include, so an edit of one
    // reruns the build even where a directory timestamp would not.
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.cpp");
    println!("cargo:rerun-if-changed=d3d12ma/D3D12MemAlloc.h");
    println!("cargo:rerun-if-changed=d3d12ma/shim.cpp");
    println!("cargo:rerun-if-env-changed=RUSTC");
    println!("cargo:rerun-if-changed=../../Cargo.lock");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
    let rustc_ver = std::process::Command::new(rustc)
        .args(["--version", "--verbose"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| {
            String::from_utf8_lossy(&o.stdout)
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" | ")
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo:rustc-env=CESIUM_RUSTC_VERSION={rustc_ver}");
    println!("cargo:rustc-env=CESIUM_BUILD_CONFIG={}", build_config());
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }
    let gnu = std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("gnu");
    let mut build = cc::Build::new();
    build
        .cpp(true)
        .std("c++17")
        .include("d3d12ma")
        .file("d3d12ma/D3D12MemAlloc.cpp")
        .file("d3d12ma/shim.cpp")
        .warnings(false);
    if gnu {
        // Link libstdc++ statically on MinGW so Windows binaries have no
        // external libstdc++-6.dll dependency, and link libuuid for IID_IUnknown.
        build
            .flag("-fno-exceptions")
            .flag("-fno-rtti")
            .cpp_link_stdlib(None);
    }
    build.compile("cesium_d3d12ma");
    if gnu {
        if let Ok(out) = build
            .get_compiler()
            .to_command()
            .arg("-print-file-name=libstdc++.a")
            .output()
            && out.status.success()
        {
            let path = std::path::PathBuf::from(String::from_utf8_lossy(&out.stdout).trim());
            if let Some(dir) = path.parent()
                && path.is_file()
            {
                println!("cargo:rustc-link-search=native={}", dir.display());
                println!("cargo:rustc-link-lib=static=stdc++");
            } else {
                println!("cargo:rustc-link-lib=stdc++");
            }
        } else {
            println!("cargo:rustc-link-lib=stdc++");
        }
        println!("cargo:rustc-link-lib=uuid");
    }
}

/// The build's configuration beyond the sources and `rustc`, for the pipeline
/// warm manifest's identity (`src/pipeline/manifest.rs`): the active features,
/// the target and its features, the profile, the opt-level and the flags given
/// to `rustc`. One line, the same for the same configuration. The flags go in
/// as a digest: they can hold local paths (`--remap-path-prefix`), which are
/// not to be written into the binary.
fn build_config() -> String {
    const VARS: [&str; 5] = [
        "TARGET",
        "PROFILE",
        "OPT_LEVEL",
        "CARGO_CFG_TARGET_FEATURE",
        "CARGO_ENCODED_RUSTFLAGS",
    ];
    for var in VARS {
        println!("cargo:rerun-if-env-changed={var}");
    }
    let var = |name: &str| std::env::var(name).unwrap_or_default();
    let mut features: Vec<String> = std::env::vars_os()
        .filter_map(|(k, _)| {
            k.to_str()
                .and_then(|s| s.strip_prefix("CARGO_FEATURE_"))
                .map(str::to_ascii_lowercase)
        })
        .collect();
    features.sort();
    let mut target_features: Vec<String> = var("CARGO_CFG_TARGET_FEATURE")
        .split(',')
        .filter(|f| !f.is_empty())
        .map(str::to_owned)
        .collect();
    target_features.sort();
    format!(
        "features={};target={};profile={};opt-level={};target-features={};rustflags={:032x}",
        features.join(","),
        var("TARGET"),
        var("PROFILE"),
        var("OPT_LEVEL"),
        target_features.join(","),
        fnv1a_128(var("CARGO_ENCODED_RUSTFLAGS").as_bytes()),
    )
}

/// FNV-1a, 128 bits: a stable digest without a build dependency.
fn fnv1a_128(bytes: &[u8]) -> u128 {
    const OFFSET: u128 = 0x6c62272e07bb014262b821756295c58d;
    const PRIME: u128 = 0x0000000001000000000000000000013b;
    bytes
        .iter()
        .fold(OFFSET, |h, &b| (h ^ u128::from(b)).wrapping_mul(PRIME))
}
