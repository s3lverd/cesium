//! Prints the launcher state and tools as JSON for a throwaway install dir.
//! `cargo run -p cesium-launcher-core --example dump_state`
fn main() {
    let dir = std::env::temp_dir().join(format!("cesium-dump-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("bin")).unwrap();
    let build = cesium_launcher_api::BuildInfo { version: "1".into(), commit: "abc".into(), branch: "perf/work".into(), built_at: String::new() };
    let l = cesium_launcher_core::Launcher::new(dir.clone(), build);
    let state = l.state(false);
    println!("{}", serde_json::to_string_pretty(&state).unwrap());
    println!("{}", serde_json::to_string_pretty(&l.tools()).unwrap());
    let _ = std::fs::remove_dir_all(dir);
}
