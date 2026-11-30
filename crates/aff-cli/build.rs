use std::env;
use std::path::Path;

fn main() {
    println!("cargo:rerun-if-env-changed=AFF_GPU_LIB_DIR");
    println!("cargo:rerun-if-env-changed=AFF_ROCM_LIB_DIR");
    println!("cargo:rerun-if-env-changed=AFF_VERSION");
    println!("cargo:rerun-if-env-changed=AFF_GIT_SHA");
    println!("cargo:rerun-if-env-changed=AFF_BUILD_STAMP");
    println!("cargo:rerun-if-env-changed=AFF_BUILD_ID");

    let version = env::var("AFF_VERSION").unwrap_or_else(|_| "v6.0.0".to_string());
    let git_sha = env::var("AFF_GIT_SHA").unwrap_or_else(|_| "unknown".to_string());
    let build_stamp = env::var("AFF_BUILD_STAMP").unwrap_or_else(|_| "unknown".to_string());
    let build_id = env::var("AFF_BUILD_ID").unwrap_or_else(|_| git_sha.clone());

    println!("cargo:rustc-env=AFF_VERSION={version}");
    println!("cargo:rustc-env=AFF_GIT_SHA={git_sha}");
    println!("cargo:rustc-env=AFF_BUILD_STAMP={build_stamp}");
    println!("cargo:rustc-env=AFF_BUILD_ID={build_id}");

    // Only emit HIP/C++ static library link arguments for the `affinity` binary when CMake
    // provides `AFF_GPU_LIB_DIR` (and the `hip-link` feature is active).
    if env::var_os("CARGO_FEATURE_HIP_LINK").is_none() {
        return;
    }
    let Ok(gpu_lib_dir) = env::var("AFF_GPU_LIB_DIR") else {
        return;
    };
    if gpu_lib_dir.is_empty() {
        return;
    }

    let rocm_lib_dir = env::var("AFF_ROCM_LIB_DIR").unwrap_or_else(|_| "/opt/rocm/lib".to_string());
    let gpu_a = Path::new(&gpu_lib_dir).join("libaff_gpu.a");
    let fmt_a = Path::new(&gpu_lib_dir).join("libaff_format.a");
    let ui_a = Path::new(&gpu_lib_dir).join("libaff_ui.a");

    // Watch the archives so relinking happens when C++ / HIP code changes.
    println!("cargo:rerun-if-changed={}", gpu_a.display());
    println!("cargo:rerun-if-changed={}", fmt_a.display());
    println!("cargo:rerun-if-changed={}", ui_a.display());

    // CRITICAL: Wrap `libaff_gpu.a` in `--whole-archive` / `--no-whole-archive` so Rust's
    // `--gc-sections` does NOT strip `.hip_fatbin` code objects or `__hipRegisterFatBinary`
    // global constructors.
    println!("cargo:rustc-link-arg-bin=affinity=-Wl,--whole-archive");
    println!("cargo:rustc-link-arg-bin=affinity={}", gpu_a.display());
    println!("cargo:rustc-link-arg-bin=affinity=-Wl,--no-whole-archive");

    // Resolve mutual references across C++ support libraries cleanly.
    println!("cargo:rustc-link-arg-bin=affinity=-Wl,--start-group");
    println!("cargo:rustc-link-arg-bin=affinity={}", fmt_a.display());
    println!("cargo:rustc-link-arg-bin=affinity={}", ui_a.display());
    println!("cargo:rustc-link-arg-bin=affinity=-Wl,--end-group");

    println!("cargo:rustc-link-arg-bin=affinity=-L{rocm_lib_dir}");
    println!("cargo:rustc-link-arg-bin=affinity=-Wl,-rpath,{rocm_lib_dir}");
    println!("cargo:rustc-link-arg-bin=affinity=-lamdhip64");
    println!("cargo:rustc-link-arg-bin=affinity=-lstdc++");
    println!("cargo:rustc-link-arg-bin=affinity=-lm");
    println!("cargo:rustc-link-arg-bin=affinity=-lpthread");
    println!("cargo:rustc-link-arg-bin=affinity=-ldl");
}
