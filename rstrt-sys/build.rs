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
    let found =
        dir.join(format!("lib{name}.so")).is_file() || dir.join(format!("lib{name}.a")).is_file();
    if !found {
        panic!("lib{name}.so not found in {} ({hint})", dir.display());
    }
}

// Reads NV_TENSORRT_{MAJOR,MINOR,PATCH} from NvInferVersion.h.
fn parse_trt_version(header: &Path) -> (u32, u32, u32) {
    let text = std::fs::read_to_string(header)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", header.display()));
    let keys = [
        "NV_TENSORRT_MAJOR",
        "NV_TENSORRT_MINOR",
        "NV_TENSORRT_PATCH",
    ];
    let mut parts = [0u32; 3];
    let mut found = [false; 3];
    for line in text.lines() {
        let mut tokens = line.split_whitespace();
        if tokens.next() != Some("#define") {
            continue;
        }
        let Some(name) = tokens.next() else { continue };
        if let Some(i) = keys.iter().position(|k| *k == name) {
            parts[i] = tokens
                .next()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| panic!("malformed {name} in {}", header.display()));
            found[i] = true;
        }
    }
    if !found.iter().all(|&f| f) {
        panic!(
            "NV_TENSORRT_MAJOR/MINOR/PATCH not found in {}",
            header.display()
        );
    }
    (parts[0], parts[1], parts[2])
}

fn main() {
    // Only Linux is supported: the C wrapper links Linux shared objects and
    // the TensorRT/CUDA layouts probed below are Linux-specific. Fail before
    // the header/library checks so non-Linux builds get an accurate message.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os != "linux" {
        panic!(
            "rstrt only supports Linux targets (got \"{target_os}\"); \
             TensorRT and CUDA are linked via Linux library layouts"
        );
    }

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
    // The wrapper uses the TensorRT 10 C++ API (v3 enqueue, tensor-address
    // bindings, getNbIOTensors); fail fast with a clear message otherwise.
    const REQUIRED_TRT_MAJOR: u32 = 10;
    let version_h = trt_include.join("NvInferVersion.h");
    require_file(
        &version_h,
        "TensorRT header NvInferVersion.h",
        "set TENSORRT_ROOT or TENSORRT_INCLUDE_DIR",
    );
    let (major, minor, patch) = parse_trt_version(&version_h);
    if major != REQUIRED_TRT_MAJOR {
        panic!(
            "TensorRT {major}.{minor}.{patch} found at {}; rstrt-sys requires TensorRT \
             {REQUIRED_TRT_MAJOR}.x (set TENSORRT_ROOT or TENSORRT_INCLUDE_DIR to a \
             {REQUIRED_TRT_MAJOR}.x install)",
            trt_include.display()
        );
    }
    require_file(
        &cuda_root.join("include").join("cuda_runtime_api.h"),
        "CUDA header cuda_runtime_api.h",
        "set CUDA_ROOT or CUDA_HOME",
    );
    require_library(&trt_lib, "nvinfer", "set TENSORRT_ROOT or TENSORRT_LIB_DIR");
    require_library(
        &cuda_lib,
        "cudart",
        "set CUDA_ROOT, CUDA_HOME or CUDA_LIB_DIR",
    );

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
