use std::env;
use std::path::{Path, PathBuf};

fn first_existing(candidates: &[PathBuf]) -> Option<PathBuf> {
    candidates.iter().find(|p| p.is_dir()).cloned()
}

fn require_file(path: &Path, what: &str, hint: &str) {
    if !path.is_file() {
        panic!("{what} not found at {} ({hint})", path.display());
    }
}

fn require_library(dir: &Path, name: &str, hint: &str) {
    let found = dir.join(format!("lib{name}.so")).is_file() || dir.join(format!("lib{name}.a")).is_file();
    if !found {
        panic!("lib{name}.so not found in {} ({hint})", dir.display());
    }
}

fn main() {
    println!("cargo:rerun-if-env-changed=TENSORRT_ROOT");
    println!("cargo:rerun-if-env-changed=TENSORRT_INCLUDE_DIR");
    println!("cargo:rerun-if-env-changed=TENSORRT_LIB_DIR");
    println!("cargo:rerun-if-env-changed=CUDA_ROOT");
    println!("cargo:rerun-if-env-changed=CUDA_HOME");
    println!("cargo:rerun-if-env-changed=CUDA_LIB_DIR");

    // TensorRT ships either `<root>/include/x86_64-linux-gnu` (deb/rpm) or a
    // flat `<root>/include` (pip wheels, tarballs, aarch64 layouts).
    let trt_root = PathBuf::from(env::var("TENSORRT_ROOT").unwrap_or_else(|_| "/usr".into()));
    let arch = std::env::consts::ARCH;
    let trt_include = match env::var("TENSORRT_INCLUDE_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => first_existing(&[
            trt_root.join("include").join(format!("{arch}-linux-gnu")),
            trt_root.join("include").join(arch),
            trt_root.join("include"),
        ])
        .unwrap_or_else(|| trt_root.join("include")),
    };
    let trt_lib = match env::var("TENSORRT_LIB_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => first_existing(&[
            trt_root.join("lib").join(format!("{arch}-linux-gnu")),
            trt_root.join("lib").join(arch),
            trt_root.join("lib64"),
            trt_root.join("lib"),
        ])
        .unwrap_or_else(|| trt_root.join("lib64")),
    };

    // CUDA: CUDA_LIB_DIR wins, then probe `lib64` (x86_64 layout) and `lib`
    // (aarch64/alt layouts) under CUDA_ROOT / CUDA_HOME.
    let cuda_root = PathBuf::from(
        env::var("CUDA_ROOT")
            .or_else(|_| env::var("CUDA_HOME"))
            .unwrap_or_else(|_| "/usr/local/cuda".into()),
    );
    let cuda_lib = match env::var("CUDA_LIB_DIR") {
        Ok(dir) => PathBuf::from(dir),
        Err(_) => first_existing(&[cuda_root.join("lib64"), cuda_root.join("lib")])
            .unwrap_or_else(|| cuda_root.join("lib64")),
    };

    require_file(
        &trt_include.join("NvInfer.h"),
        "TensorRT header NvInfer.h",
        "set TENSORRT_ROOT or TENSORRT_INCLUDE_DIR",
    );
    require_file(
        &cuda_root.join("include").join("cuda_runtime_api.h"),
        "CUDA header cuda_runtime_api.h",
        "set CUDA_ROOT or CUDA_HOME",
    );
    require_library(&trt_lib, "nvinfer", "set TENSORRT_ROOT or TENSORRT_LIB_DIR");
    require_library(&cuda_lib, "cudart", "set CUDA_ROOT, CUDA_HOME or CUDA_LIB_DIR");

    println!("cargo:rustc-link-search=native={}", trt_lib.display());
    println!("cargo:rustc-link-search=native={}", cuda_lib.display());
    println!("cargo:rustc-link-lib=dylib=nvinfer");
    println!("cargo:rustc-link-lib=dylib=cudart");

    // Optimization level follows the cargo profile via cc-rs' OPT_LEVEL
    // handling (debug builds get -O0, release -O3); do not force -O2 here.
    cc::Build::new()
        .cpp(true)
        .file("csrc/wrapper.cpp")
        .include(&trt_include)
        .include(cuda_root.join("include"))
        .flag_if_supported("-std=c++17")
        .compile("rstrt_wrappers");

    println!("cargo:rerun-if-changed=csrc/wrapper.cpp");
    println!("cargo:rerun-if-changed=csrc/wrapper.h");
}
