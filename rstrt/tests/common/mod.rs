//! Shared helpers for the integration tests.
//!
//! The sample engine lives in the repo (excluded from the crates.io package),
//! so tests skip gracefully when it is absent. Override the location with
//! `RSTRT_PLAN`. Tests also skip when no NVIDIA GPU device is present (e.g.
//! on CPU-only CI runners), since TensorRT cannot initialize without one.

use std::path::{Path, PathBuf};

fn gpu_available() -> bool {
    std::fs::read_dir("/dev")
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .any(|e| e.file_name().to_string_lossy().starts_with("nvidia"))
        })
        .unwrap_or(false)
}

pub fn plan_path() -> Option<PathBuf> {
    if !gpu_available() {
        return None;
    }
    if let Ok(p) = std::env::var("RSTRT_PLAN") {
        let p = PathBuf::from(p);
        return p.exists().then_some(p);
    }
    let p = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../2025Q1-stage2-selfattn-2o-onnx/model.fp16.plan");
    p.canonicalize().ok()
}
