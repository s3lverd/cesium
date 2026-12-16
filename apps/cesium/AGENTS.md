# Launcher

- Start with [the CLI](src/main.rs) for argument parsing and
  [startup](src/run.rs) for image mapping, import binding, and execution.
  `cesium run` can exercise mapping and binding without running the title.
  The execution path is selected by `--execute`.
- For changes to paths or defaults, check the CLI and environment precedence.
  Keep caches, captures, and other derived outputs outside source checkouts.
  The workspace policy lives in [cesium-core](../../crates/cesium-core/src/policy.rs).
- [The build script](build.rs) locates `dxc.exe` and wires shader source metadata.
  Shader lifting runs at runtime with zero bundled replacement shaders.
