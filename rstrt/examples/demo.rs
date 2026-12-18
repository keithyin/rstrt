//! Minimal demo: single-thread and multi-thread inference with `rstrt`.
//!
//! Run:
//!   cargo run -p rstrt --example demo
//!   cargo run -p rstrt --example demo 4
//!   RSTRT_PLAN=/path/to/model.plan cargo run -p rstrt --example demo 4

use std::path::{Path, PathBuf};
use std::thread;
use std::time::Instant;

use rstrt::TrtInfer;

const B: usize = 128;
const T: usize = 200;
const F: usize = 61;

fn plan_path() -> PathBuf {
    if let Ok(p) = std::env::var("RSTRT_PLAN") {
        return PathBuf::from(p);
    }
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../2025Q1-stage2-selfattn-2o-onnx/model.fp16.plan")
}

/// Load the plan, allocate the three I/O buffers, and fill inputs.
fn make_infer(plan: &Path) -> Result<TrtInfer, rstrt::Error> {
    let mut infer = TrtInfer::new(plan)?;

    // Allocate pinned + device buffers. Shapes are concrete because the plan is static.
    infer.allocate_memory_for("feature", &[B as i64, T as i64, F as i64])?;
    infer.allocate_memory_for("length", &[B as i64])?;
    infer.allocate_memory_for("probs", &[(B * T) as i64, 2])?;

    // Borrow ends at the closing brace: `infer()` takes `&mut self`.
    {
        let mut feat = infer.pinned_view_mut::<f32>("feature")?;
        for (i, v) in feat.iter_mut().enumerate() {
            *v = 0.001f32 * (((i * 31) % 1000) as f32) - 0.5f32;
        }
    }
    {
        let mut len = infer.pinned_view_mut::<i64>("length")?;
        len.fill(T as i64);
    }

    Ok(infer)
}

/// Run one inference and copy `probs` out of the pinned output buffer.
fn run_one(infer: &mut TrtInfer) -> Result<Vec<f32>, rstrt::Error> {
    infer.infer()?;
    Ok(infer.pinned_view::<f32>("probs")?.to_vec())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let plan = plan_path();
    if !plan.exists() {
        eprintln!(
            "engine not found at {}; set RSTRT_PLAN to the .plan file",
            plan.display()
        );
        std::process::exit(1);
    }

    let n: usize = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(2);

    // ---- single thread: one TrtInfer owned by the main thread ----
    let t0 = Instant::now();
    let mut infer = make_infer(&plan)?;
    let probs = run_one(&mut infer)?;
    println!(
        "single-thread: {:.2?}  probs[0]={}  probs[1]={}",
        t0.elapsed(),
        probs[0],
        probs[1]
    );

    // ---- multi thread: one TrtInfer per thread (TrtInfer is Send, not Sync) ----
    let t0 = Instant::now();
    let handles: Vec<_> = (0..n)
        .map(|_| {
            let plan = plan.clone();
            thread::spawn(move || -> Result<Vec<f32>, rstrt::Error> {
                let mut infer = make_infer(&plan)?;
                run_one(&mut infer)
            })
        })
        .collect();

    let outputs = handles
        .into_iter()
        .map(|h| h.join().expect("worker thread panicked"))
        .collect::<Result<Vec<_>, _>>()?;

    let consistent = outputs
        .iter()
        .all(|p| (p[1] - outputs[0][1]).abs() < 1e-4);
    println!(
        "multi-thread ({n} threads): {:.2?}  probs[1]={}  consistent={}",
        t0.elapsed(),
        outputs[0][1],
        consistent
    );

    Ok(())
}
