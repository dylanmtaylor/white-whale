use std::{env, ffi::OsString, fs, path::PathBuf, process::Command};
// The engine's `WW_*` env helper with the legacy-prefix alias (std-only), shared with the binary.
#[path = "src/env.rs"]
mod ww_env;

/// A build-time `WW_*` variable with the legacy fallback; both spellings trigger a rebuild, and a
/// legacy hit or a conflict is shown as a cargo warning.
fn build_var(name: &str) -> Option<OsString> {
    println!("cargo:rerun-if-env-changed={name}");
    if let Some(legacy) = ww_env::legacy_name(name) {
        println!("cargo:rerun-if-env-changed={legacy}");
    }
    let r = ww_env::resolve(name, |n| env::var_os(n));
    if let Some(line) = ww_env::message(name, r.source) {
        println!("cargo:warning={line}");
    }
    r.value
}

/// `/metrics` `build.revision` fallback: the checkout's `git rev-parse --short=12 HEAD`, else
/// "unknown". Not watched (a rerun recompiles every native kernel), so it is the revision of the
/// last build-script run; images set the exact value at runtime (`WW_BUILD_REVISION`, Dockerfiles).
fn git_revision() -> String {
    Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "unknown".into())
}

fn main() {
    println!("cargo:rustc-env=WHITE_WHALE_GIT_REVISION={}", git_revision());
    // Tests that need the model pack's tokenizer (src/chat.rs, src/tokenizer_mode.rs) are compiled as `#[ignore]`
    // with the reason when it is absent, so a run without the pack reports them as ignored instead of passing them
    // (ops review M13). Decided when this script runs (WW_PACK changes rerun it; a pack mounted later needs a rebuild
    // or `-- --include-ignored`). Not rerun-if-changed on the file: a missing path would rerun nvcc on every build.
    println!("cargo:rustc-check-cfg=cfg(ww_pack)");
    let pack = PathBuf::from(build_var("WW_PACK").unwrap_or("/mnt/models/dsv41-flash-exl3".into()));
    if pack.join("tokenizer.json").is_file() {
        println!("cargo:rustc-cfg=ww_pack");
    }
    let cuda = PathBuf::from(env::var_os("CUDA_HOME").unwrap_or("/usr/local/cuda".into()));
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-changed=native");
    // The workstation is fixed to Blackwell. The family ISA includes native
    // packed FP8-to-BF16 conversion for the W8A16 tensor-core kernels.
    let arch = build_var("WW_CUDA_ARCH")
        .map(|v| v.into_string().expect("WW_CUDA_ARCH is not unicode"))
        .unwrap_or_else(|| "sm_120f".into());
    assert!(
        matches!(arch.as_str(), "sm_120" | "sm_120f" | "sm_120a"),
        "unsupported Blackwell ISA"
    );
    let recipe_dir = build_var("WW_RECIPE_DIR");
    let mut recipe_flags = Vec::new();
    if env::var_os("CARGO_FEATURE_RECIPE_PREFILL").is_some() {
        let root = PathBuf::from(
            recipe_dir.unwrap_or("/mnt/models/dsv41-flash-exl3/recipe".into()),
        );
        let kernel = root.join("kernels/xmoe_do_i8/dof_gemm.cu");
        let includes = root.join("kernels/xmoe");
        println!("cargo:rerun-if-changed={}", kernel.display());
        println!("cargo:rerun-if-changed={}", includes.display());
        println!("cargo:rerun-if-changed=tools/prepare_recipe_kernel.py");
        assert!(
            Command::new("python3")
                .arg("tools/prepare_recipe_kernel.py")
                .arg(&kernel)
                .arg(out.join("diffbot_device.cuh"))
                .status()
                .unwrap()
                .success(),
            "failed to prepare the pinned Diffbot kernel"
        );
        recipe_flags = vec![
            "-DDS4_RECIPE_PREFILL".into(),
            format!("-I{}", out.display()),
            format!("-I{}", includes.display()),
        ];
    }
    let flash = env::var_os("CARGO_FEATURE_FLASHINFER_PREFILL").is_some();
    let mut flash_flags = Vec::new();
    if flash {
        let root = PathBuf::from(build_var("WW_FLASHINFER_DIR").expect(
            "flashinfer-prefill needs WW_FLASHINFER_DIR pointing to FlashInfer's csrc and include",
        ));
        let manifest = PathBuf::from(env::var_os("CARGO_MANIFEST_DIR").unwrap())
            .join("tools/flashinfer-sm120.sha256");
        println!("cargo:rerun-if-changed={}", manifest.display());
        for line in fs::read_to_string(&manifest).unwrap().lines() {
            let file = line.split_once("  ").unwrap().1;
            println!("cargo:rerun-if-changed={}", root.join(file).display());
        }
        assert!(
            Command::new("sha256sum")
                .args(["--check", "--status"])
                .arg(&manifest)
                .current_dir(&root)
                .status()
                .unwrap()
                .success(),
            "FlashInfer prefill sources differ from 946200de"
        );
        // Retain the unmodified device kernels and raw launch templates. The
        // general dispatcher instantiates unused architectures and head counts.
        let source = fs::read_to_string(root.join("csrc/sparse_mla_sm120_prefill.cu")).unwrap();
        let launchers = source
            .split_once("// swapAB (warp specialized, 64 heads/CTA), DSV3_2 family.")
            .unwrap()
            .0;
        fs::write(
            out.join("flashinfer_launchers.cuh"),
            format!("{launchers}\n}} }}\n"),
        )
        .unwrap();
        flash_flags = vec![
            format!("-I{}", root.join("include").display()),
            format!("-I{}", out.display()),
            "--expt-relaxed-constexpr".into(),
            "--use_fast_math".into(),
            "-DNDEBUG".into(),
        ];
    }
    let pdl_check = env::var_os("CARGO_FEATURE_PDL_CHECK").is_some();
    let mut objects = Vec::new();
    for entry in fs::read_dir("native").unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_none_or(|s| s != "cu") {
            continue;
        }
        if path.ends_with("flash_mla.cu") && !flash {
            continue;
        }
        // Architecture-specific instructions in the prefill kernel require
        // family ISA code only. The default -arch shorthand also emits plain sm_120.
        let target = if path.ends_with("flash_mla.cu") {
            "-gencode=arch=compute_120f,code=sm_120f".to_owned()
        } else {
            format!("-arch={arch}")
        };
        let object = out.join(path.file_stem().unwrap()).with_extension("o");
        assert!(
            Command::new(cuda.join("bin/nvcc"))
                .args(["-std=c++17", "-O3", &target, "-Xcompiler", "-fPIC", "-c"])
                // Record every native device allocation and release (see release_trace.cuh).
                .args(["-include", "native/release_trace.cuh"])
                .args(
                    if matches!(
                        path.file_name().and_then(|x| x.to_str()),
                        Some("moe.cu" | "recipe_prefill.cu")
                    ) {
                        &recipe_flags[..]
                    } else {
                        &[]
                    }
                )
                .args(
                    if path.ends_with("recipe_prefill.cu") && !recipe_flags.is_empty() {
                        &["--expt-relaxed-constexpr", "--use_fast_math"][..]
                    } else {
                        &[]
                    }
                )
                .args(if path.ends_with("flash_mla.cu") {
                    &flash_flags[..]
                } else {
                    &[][..]
                })
                // `pdl-check`: the `WW_PDL=check` race amplifier (native/pdl.cuh);
                // without it no kernel carries any check-mode code.
                .args(if pdl_check { &["-DWW_PDL_CHECK"][..] } else { &[][..] })
                .args(if path.ends_with("attention.cu") && flash {
                    &["-DDS4_FLASHINFER_PREFILL"][..]
                } else {
                    &[][..]
                })
                .arg(&path)
                .arg("-o")
                .arg(&object)
                .status()
                .unwrap()
                .success(),
            "nvcc failed for {}",
            path.display()
        );
        objects.push(object);
    }
    if !objects.is_empty() {
        let lib = out.join("libwhitewhale.a");
        let _ = fs::remove_file(&lib);
        assert!(Command::new("ar")
            .arg("crs")
            .arg(lib)
            .args(objects)
            .status()
            .unwrap()
            .success());
        println!("cargo:rustc-link-search=native={}", out.display());
        println!("cargo:rustc-link-lib=static=whitewhale");
    }
    println!("cargo:rustc-link-search=native={}/lib64", cuda.display());
    println!("cargo:rustc-link-arg=-Wl,-rpath,{}/lib64", cuda.display());
    for lib in ["cudart", "cublas", "cublasLt", "stdc++"] {
        println!("cargo:rustc-link-lib={lib}");
    }
}
