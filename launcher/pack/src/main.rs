mod packer;

use std::env;
use std::path::PathBuf;
use std::process::ExitCode;

use anyhow::{Result, bail};
use packer::{PackBuildInfo, PackOptions, pack_setup};

fn usage() -> &'static str {
    "Usage: cesium-pack \\
  --stub <Cesium.exe> \\
  --runtime <runtime-dir> \\
  --out <Cesium-Setup.exe> \\
  --version <dotted-numeric> \\
  --commit <sha> \\
  --branch <name> \\
  --built-at <rfc3339>"
}

fn parse_args() -> Result<Option<PackOptions>> {
    let mut args = env::args().skip(1);
    let mut stub: Option<PathBuf> = None;
    let mut runtime: Option<PathBuf> = None;
    let mut out: Option<PathBuf> = None;
    let mut version: Option<String> = None;
    let mut commit: Option<String> = None;
    let mut branch: Option<String> = None;
    let mut built_at: Option<String> = None;

    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                println!("{}", usage());
                return Ok(None);
            }
            "--stub" => stub = Some(PathBuf::from(next_value(&mut args, "--stub")?)),
            "--runtime" => runtime = Some(PathBuf::from(next_value(&mut args, "--runtime")?)),
            "--out" => out = Some(PathBuf::from(next_value(&mut args, "--out")?)),
            "--version" => version = Some(next_value(&mut args, "--version")?),
            "--commit" => commit = Some(next_value(&mut args, "--commit")?),
            "--branch" => branch = Some(next_value(&mut args, "--branch")?),
            "--built-at" => built_at = Some(next_value(&mut args, "--built-at")?),
            other => bail!("unknown argument: {other}\n\n{}", usage()),
        }
    }

    let req = |val: Option<String>, flag: &str| -> Result<String> {
        val.ok_or_else(|| anyhow::anyhow!("missing required argument {flag}\n\n{}", usage()))
    };
    let req_path = |val: Option<PathBuf>, flag: &str| -> Result<PathBuf> {
        val.ok_or_else(|| anyhow::anyhow!("missing required argument {flag}\n\n{}", usage()))
    };

    Ok(Some(PackOptions {
        stub: req_path(stub, "--stub")?,
        runtime: req_path(runtime, "--runtime")?,
        out: req_path(out, "--out")?,
        build: PackBuildInfo {
            version: req(version, "--version")?,
            commit: req(commit, "--commit")?,
            branch: req(branch, "--branch")?,
            built_at: req(built_at, "--built-at")?,
        },
    }))
}

fn next_value(args: &mut impl Iterator<Item = String>, flag: &str) -> Result<String> {
    args.next()
        .ok_or_else(|| anyhow::anyhow!("expected a value after {flag}"))
}

fn format_mib(bytes: u64) -> String {
    if bytes >= 1024 * 1024 {
        format!("{:.2} MiB", bytes as f64 / (1024.0 * 1024.0))
    } else if bytes >= 1024 {
        format!("{:.1} KiB", bytes as f64 / 1024.0)
    } else {
        format!("{bytes} B")
    }
}

fn run() -> Result<()> {
    let Some(opts) = parse_args()? else {
        return Ok(());
    };
    let summary = pack_setup(&opts)?;
    println!("Packed {}", summary.out_path.display());
    println!("  Version:    {}", summary.version);
    println!("  Stub:       {} ({} bytes)", format_mib(summary.stub_bytes), summary.stub_bytes);
    println!(
        "  Runtime:    {} files, {} uncompressed ({} skipped)",
        summary.file_count,
        format_mib(summary.runtime_bytes),
        summary.skipped_count
    );
    println!("  Payload:    {} ({} bytes)", format_mib(summary.zip_bytes), summary.zip_bytes);
    println!("  Total exe:  {} ({} bytes)", format_mib(summary.total_bytes), summary.total_bytes);
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e:#}");
            ExitCode::FAILURE
        }
    }
}
