//! CLI entry point for the ONNX vs rstrt/TensorRT consistency verifier.

mod compare;
mod dataset;
mod runner;

use std::panic::AssertUnwindSafe;
use std::path::PathBuf;
use std::sync::{Barrier, Condvar, Mutex};
use std::time::{Duration, Instant};

use crate::compare::{
    CaseStats, CompareConfig, ViolationDetail, ViolationKind, compare_case, compare_cross_thread,
};
use crate::dataset::{Dataset, load_dataset};
use crate::runner::Runner;

const DEFAULT_PLAN: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../2025Q1-stage2-selfattn-2o-onnx/model.fp16.plan"
);
const DEFAULT_DATASET: &str = "/data1/ccs_data/rstrt-verify/dataset.bin";
const DEFAULT_THREADS: usize = 1;
const MAX_THREADS: usize = 8;
const DEFAULT_REPEATS: usize = 1;
const DEFAULT_ATOL: f32 = 0.05;
const DEFAULT_MARGIN_EPS: f32 = 0.08;
const DEFAULT_MAX_REPORT: usize = 20;

const VIOLATION_KINDS: [ViolationKind; 5] = [
    ViolationKind::ConfidenceDiff,
    ViolationKind::HighMarginMismatch,
    ViolationKind::NonFinite,
    ViolationKind::InvalidClass,
    ViolationKind::LengthMismatch,
];

#[derive(Debug, Clone, PartialEq)]
struct Args {
    plan: String,
    dataset: PathBuf,
    threads: usize,
    repeats: usize,
    atol: f32,
    margin_eps: f32,
    max_report: usize,
}

#[derive(Debug, PartialEq)]
enum ParsedArgs {
    Run(Args),
    Help,
}

fn usage() -> String {
    format!(
        "Usage: rstrt-verify [OPTIONS]

Options:
  --plan <PATH>        TensorRT engine plan (default: {DEFAULT_PLAN})
  --dataset <PATH>     dataset.bin produced by groundtruth.py (default: {DEFAULT_DATASET})
  --threads <N>        Worker threads, each with its own Runner (default: {DEFAULT_THREADS}, max: {MAX_THREADS})
  --repeats <R>        Repeats per thread over all cases (default: {DEFAULT_REPEATS})
  --atol <F>           Confidence absolute tolerance (default: {DEFAULT_ATOL})
  --margin-eps <F>     Near-tie threshold: class mismatches with ref margin < this are allowed (default: {DEFAULT_MARGIN_EPS})
  --max-report <N>     Max violation details printed per category; 0 prints none (default: {DEFAULT_MAX_REPORT})
  --help               Show this help and exit"
    )
}

fn parse_args<I>(args: I) -> Result<ParsedArgs, String>
where
    I: IntoIterator<Item = String>,
{
    let mut args = args.into_iter();
    let mut out = Args {
        plan: DEFAULT_PLAN.to_string(),
        dataset: PathBuf::from(DEFAULT_DATASET),
        threads: DEFAULT_THREADS,
        repeats: DEFAULT_REPEATS,
        atol: DEFAULT_ATOL,
        margin_eps: DEFAULT_MARGIN_EPS,
        max_report: DEFAULT_MAX_REPORT,
    };

    while let Some(arg) = args.next() {
        if arg == "--help" || arg == "-h" {
            return Ok(ParsedArgs::Help);
        }

        let (flag, inline_value) = match arg.split_once('=') {
            Some((flag, value)) => (flag.to_string(), Some(value.to_string())),
            None => (arg.clone(), None),
        };
        if !flag.starts_with("--") || flag.len() <= 2 {
            return Err(format!("unexpected argument '{arg}'"));
        }
        let value = match inline_value {
            Some(value) => value,
            None => {
                let value = args
                    .next()
                    .ok_or_else(|| format!("option '{flag}' requires a value"))?;
                if value.starts_with("--") {
                    return Err(format!("option '{flag}' requires a value (got '{value}')"));
                }
                value
            }
        };

        match flag.as_str() {
            "--help" => return Ok(ParsedArgs::Help),
            "--plan" => {
                if value.is_empty() {
                    return Err("--plan must not be empty".to_string());
                }
                out.plan = value;
            }
            "--dataset" => {
                if value.is_empty() {
                    return Err("--dataset must not be empty".to_string());
                }
                out.dataset = PathBuf::from(value);
            }
            "--threads" => {
                out.threads = parse_usize(&flag, &value)?;
                if out.threads == 0 {
                    return Err("--threads must be >= 1".to_string());
                }
                if out.threads > MAX_THREADS {
                    return Err(format!("--threads must be <= {MAX_THREADS}"));
                }
            }
            "--repeats" => {
                out.repeats = parse_usize(&flag, &value)?;
                if out.repeats == 0 {
                    return Err("--repeats must be >= 1".to_string());
                }
            }
            "--atol" => out.atol = parse_nonneg_f32(&flag, &value)?,
            "--margin-eps" => out.margin_eps = parse_nonneg_f32(&flag, &value)?,
            "--max-report" => out.max_report = parse_usize(&flag, &value)?,
            other => return Err(format!("unknown option '{other}'")),
        }
    }

    Ok(ParsedArgs::Run(out))
}

fn parse_usize(flag: &str, raw: &str) -> Result<usize, String> {
    raw.parse::<usize>()
        .map_err(|_| format!("{flag}: invalid non-negative integer '{raw}'"))
}

fn parse_nonneg_f32(flag: &str, raw: &str) -> Result<f32, String> {
    let value: f32 = raw
        .parse()
        .map_err(|_| format!("{flag}: invalid float '{raw}'"))?;
    if !value.is_finite() {
        return Err(format!("{flag}: must be finite (got '{raw}')"));
    }
    if value < 0.0 {
        return Err(format!("{flag}: must be non-negative (got '{raw}')"));
    }
    Ok(value)
}

#[derive(Debug)]
struct ThreadOutput {
    thread_id: usize,
    case_stats: Vec<CaseStats>,
    first_probs: Vec<Option<Vec<f32>>>,
    case_elapsed: Vec<Duration>,
    elapsed: Duration,
    errors: Vec<String>,
    panicked: Option<String>,
}

impl ThreadOutput {
    fn panicked(thread_id: usize, case_count: usize, message: String) -> Self {
        Self {
            thread_id,
            case_stats: vec![CaseStats::default(); case_count],
            first_probs: (0..case_count).map(|_| None).collect(),
            case_elapsed: vec![Duration::ZERO; case_count],
            elapsed: Duration::ZERO,
            errors: Vec::new(),
            panicked: Some(message),
        }
    }

    fn failed(thread_id: usize, case_count: usize, message: String) -> Self {
        Self {
            errors: vec![format!("thread {thread_id}: {message}")],
            ..Self::panicked(thread_id, case_count, String::new())
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum GateState {
    Waiting,
    Go,
    Aborted,
}

/// Cancellable start gate around the threads' `Barrier`. All workers wait here
/// until every thread has been spawned; if a spawn fails the gate is aborted so
/// already-started workers wake and exit instead of blocking forever.
struct StartGate {
    state: Mutex<GateState>,
    cv: Condvar,
}

impl StartGate {
    fn new() -> Self {
        Self {
            state: Mutex::new(GateState::Waiting),
            cv: Condvar::new(),
        }
    }

    fn wait(&self) -> Result<(), String> {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        while *state == GateState::Waiting {
            state = self.cv.wait(state).unwrap_or_else(|e| e.into_inner());
        }
        match *state {
            GateState::Go => Ok(()),
            GateState::Aborted => Err("start aborted because a worker failed to spawn".to_string()),
            GateState::Waiting => unreachable!(),
        }
    }

    fn open(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = GateState::Go;
        self.cv.notify_all();
    }

    fn abort(&self) {
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        *state = GateState::Aborted;
        self.cv.notify_all();
    }
}

#[derive(Debug, Default)]
struct CrossThreadThreadResult {
    thread_id: usize,
    max_abs_conf_diff: f32,
    positions: usize,
    class_mismatches: usize,
    near_tie_allowed: usize,
    high_margin_mismatches: usize,
    violations: usize,
    details: Vec<ViolationDetail>,
}

fn worker_loop(
    thread_id: usize,
    mut runner: Runner,
    dataset: &Dataset,
    cfg: CompareConfig,
    repeats: usize,
) -> ThreadOutput {
    let case_count = dataset.cases.len();
    let thread_start = Instant::now();
    let mut case_stats = vec![CaseStats::default(); case_count];
    let mut first_probs: Vec<Option<Vec<f32>>> = (0..case_count).map(|_| None).collect();
    let mut case_elapsed = vec![Duration::ZERO; case_count];
    let mut errors = Vec::new();

    'repeats: for repeat in 0..repeats {
        for (ci, case) in dataset.cases.iter().enumerate() {
            let case_start = Instant::now();
            match runner.infer_case(&case.feature, &case.lengths) {
                Ok(probs) => {
                    let stats = compare_case(case, &probs, &cfg);
                    case_stats[ci].merge(&stats);
                    if repeat == 0 {
                        first_probs[ci] = Some(probs);
                    }
                    case_elapsed[ci] += case_start.elapsed();
                }
                Err(err) => {
                    case_elapsed[ci] += case_start.elapsed();
                    errors.push(format!(
                        "thread {thread_id}: case {} (index {ci}) repeat {repeat}: {err}",
                        case.id
                    ));
                    break 'repeats;
                }
            }
        }
    }

    ThreadOutput {
        thread_id,
        case_stats,
        first_probs,
        case_elapsed,
        elapsed: thread_start.elapsed(),
        errors,
        panicked: None,
    }
}

fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(message) = payload.downcast_ref::<&str>() {
        (*message).to_string()
    } else if let Some(message) = payload.downcast_ref::<String>() {
        message.clone()
    } else {
        "unknown panic payload".to_string()
    }
}

fn run(args: &Args) -> Result<bool, String> {
    let dataset = load_dataset(&args.dataset)?;
    let n = args.threads;
    let repeats = args.repeats;
    let cfg = CompareConfig {
        atol: args.atol,
        margin_eps: args.margin_eps,
    };
    let case_count = dataset.cases.len();

    // Create every Runner serially before spawning any worker: a failure here
    // exits cleanly instead of stranding other threads at the barrier.
    let mut runners = Vec::with_capacity(n);
    for tid in 0..n {
        let runner = Runner::new(&args.plan).map_err(|e| {
            format!(
                "failed to create runner {tid} for plan '{}': {e}",
                args.plan
            )
        })?;
        runners.push(runner);
    }

    println!(
        "rstrt-verify: plan={} dataset={} B={} T={} F={} cases={} threads={} repeats={} atol={} margin_eps={} max_report={}",
        args.plan,
        args.dataset.display(),
        dataset.b,
        dataset.t,
        dataset.f,
        case_count,
        n,
        repeats,
        args.atol,
        args.margin_eps,
        args.max_report
    );
    println!();

    let barrier = Barrier::new(n);
    let start_gate = StartGate::new();
    let run_start = Instant::now();
    let scope_result: Result<Vec<ThreadOutput>, String> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n);
        let mut spawn_error = None;
        for (tid, runner) in runners.into_iter().enumerate() {
            let barrier = &barrier;
            let start_gate = &start_gate;
            let dataset = &dataset;
            let case_count = dataset.cases.len();
            let spawned = std::thread::Builder::new()
                .name(format!("rstrt-verify-{tid}"))
                .spawn_scoped(scope, move || {
                    let outcome = std::panic::catch_unwind(AssertUnwindSafe(move || {
                        start_gate.wait()?;
                        barrier.wait();
                        Ok::<ThreadOutput, String>(worker_loop(tid, runner, dataset, cfg, repeats))
                    }));
                    match outcome {
                        Ok(Ok(out)) => out,
                        Ok(Err(message)) => ThreadOutput::failed(tid, case_count, message),
                        Err(payload) => {
                            ThreadOutput::panicked(tid, case_count, panic_message(payload))
                        }
                    }
                });
            match spawned {
                Ok(handle) => handles.push((tid, handle)),
                Err(err) => {
                    spawn_error = Some(format!("failed to spawn worker thread {tid}: {err}"));
                    break;
                }
            }
        }
        if spawn_error.is_some() {
            start_gate.abort();
        } else {
            start_gate.open();
        }
        let mut outputs = Vec::with_capacity(handles.len());
        for (tid, handle) in handles {
            match handle.join() {
                Ok(out) => outputs.push(out),
                Err(payload) => {
                    outputs.push(ThreadOutput::panicked(
                        tid,
                        dataset.cases.len(),
                        panic_message(payload),
                    ));
                }
            }
        }
        match spawn_error {
            Some(err) => Err(err),
            None => Ok(outputs),
        }
    });
    let outputs = scope_result?;
    let total_elapsed = run_start.elapsed();

    let mut thread_totals = Vec::with_capacity(n);
    let mut global = CaseStats::default();
    for out in &outputs {
        let mut total = CaseStats::default();
        for stats in &out.case_stats {
            total.merge(stats);
        }
        global.merge(&total);
        thread_totals.push(total);
    }

    let mut worker_errors = Vec::new();
    for out in &outputs {
        worker_errors.extend(out.errors.iter().cloned());
        if let Some(message) = &out.panicked {
            worker_errors.push(format!("thread {}: panic: {message}", out.thread_id));
        }
    }

    let mut cross_threads: Vec<CrossThreadThreadResult> = Vec::new();
    let mut cross_max = 0.0f32;
    let mut cross_positions = 0usize;
    let mut cross_class = 0usize;
    let mut cross_near = 0usize;
    let mut cross_high = 0usize;
    let mut cross_viol = 0usize;
    let mut cross_errors: Vec<String> = Vec::new();
    if n > 1 {
        let base = &outputs[0];
        for out in outputs.iter().skip(1) {
            let mut res = CrossThreadThreadResult {
                thread_id: out.thread_id,
                ..Default::default()
            };
            for ci in 0..case_count {
                let case = &dataset.cases[ci];
                match (&base.first_probs[ci], &out.first_probs[ci]) {
                    (Some(base_probs), Some(other_probs)) => {
                        let stats = compare_cross_thread(case, base_probs, other_probs, &cfg);
                        res.max_abs_conf_diff = res.max_abs_conf_diff.max(stats.max_abs_conf_diff);
                        res.positions += stats.positions;
                        res.class_mismatches += stats.class_mismatches;
                        res.near_tie_allowed += stats.near_tie_allowed;
                        res.high_margin_mismatches += stats.high_margin_mismatches;
                        res.violations += stats.violations;
                        res.details.extend(stats.details);
                    }
                    (None, None) => cross_errors.push(format!(
                        "case {}: no first-repeat output from thread 0 or thread {}",
                        case.id, out.thread_id
                    )),
                    (None, _) => cross_errors.push(format!(
                        "case {}: thread 0 has no first-repeat output",
                        case.id
                    )),
                    (_, None) => cross_errors.push(format!(
                        "case {}: thread {} has no first-repeat output",
                        case.id, out.thread_id
                    )),
                }
            }
            cross_max = cross_max.max(res.max_abs_conf_diff);
            cross_positions += res.positions;
            cross_class += res.class_mismatches;
            cross_near += res.near_tie_allowed;
            cross_high += res.high_margin_mismatches;
            cross_viol += res.violations;
            cross_threads.push(res);
        }
    }

    let pass = global.violations == 0
        && cross_viol == 0
        && cross_max <= cfg.atol
        && cross_errors.is_empty()
        && worker_errors.is_empty();

    println!("Per-thread case stats:");
    for (out, total) in outputs.iter().zip(&thread_totals) {
        println!(
            "thread={} elapsed_ms={:.3}",
            out.thread_id,
            duration_ms(out.elapsed)
        );
        for (ci, case) in dataset.cases.iter().enumerate() {
            let stats = &out.case_stats[ci];
            println!(
                "  case_id={} thread={} elapsed_ms={:.3} max_abs_conf_diff={:.6} argmax_mismatch={} argmax_mismatch_ratio={} near_tie_allowed={} mismatch_margin_min={} mismatch_margin_max={} violations={}",
                case.id,
                out.thread_id,
                duration_ms(out.case_elapsed[ci]),
                stats.max_abs_conf_diff,
                stats.argmax_mismatches,
                fmt_rate(stats.argmax_mismatches, stats.positions),
                stats.near_tie_allowed,
                fmt_opt(stats.mismatch_margin_min),
                fmt_opt(stats.mismatch_margin_max),
                stats.violations
            );
        }
        println!(
            "  thread={} TOTAL max_abs_conf_diff={:.6} argmax_mismatch={} argmax_mismatch_ratio={} near_tie_allowed={} mismatch_margin_min={} mismatch_margin_max={} violations={} conf_violations={} invalid_values={}",
            out.thread_id,
            total.max_abs_conf_diff,
            total.argmax_mismatches,
            fmt_rate(total.argmax_mismatches, total.positions),
            total.near_tie_allowed,
            fmt_opt(total.mismatch_margin_min),
            fmt_opt(total.mismatch_margin_max),
            total.violations,
            total.conf_violations,
            total.invalid_values
        );
    }

    println!();
    println!("Cross-thread consistency (baseline thread 0):");
    if n == 1 {
        println!("  threads=1: no cross-thread pairs");
    } else {
        for res in &cross_threads {
            println!(
                "  thread={} max_abs_conf_diff={:.6} cross_thread_class_mismatches={} cross_thread_class_mismatch_ratio={} near_tie_allowed={} high_margin_mismatches={} violations={}",
                res.thread_id,
                res.max_abs_conf_diff,
                res.class_mismatches,
                fmt_rate(res.class_mismatches, res.positions),
                res.near_tie_allowed,
                res.high_margin_mismatches,
                res.violations
            );
        }
    }
    println!("  cross_thread_max_abs_diff={:.6}", cross_max);
    println!("  cross_thread_class_mismatches={}", cross_class);
    println!(
        "  cross_thread_class_mismatch_ratio={}",
        fmt_rate(cross_class, cross_positions)
    );
    println!("  cross_thread_near_tie_allowed={}", cross_near);
    println!("  cross_thread_high_margin_mismatches={}", cross_high);
    println!("  cross_thread_violations={}", cross_viol);

    println!();
    println!(
        "Violation details (at most {} per category):",
        args.max_report
    );
    if global.details.is_empty() {
        println!("  (none)");
    } else {
        print_violation_details(&global.details, args.max_report);
    }
    for res in &cross_threads {
        if !res.details.is_empty() {
            println!();
            println!(
                "Cross-thread violation details for thread={} (expected=thread 0, actual=thread {}) (at most {} per category):",
                res.thread_id, res.thread_id, args.max_report
            );
            print_violation_details(&res.details, args.max_report);
        }
    }

    if !worker_errors.is_empty() || !cross_errors.is_empty() {
        println!();
        println!("Errors:");
        for err in &worker_errors {
            println!("  worker: {err}");
            eprintln!("error: {err}");
        }
        for err in &cross_errors {
            println!("  cross-thread: {err}");
            eprintln!("error: {err}");
        }
    }

    println!();
    println!("SUMMARY");
    println!(
        "  cases={} threads={} repeats={} elapsed_ms={:.3}",
        case_count,
        n,
        repeats,
        duration_ms(total_elapsed)
    );
    println!("  max_abs_conf_diff={:.6}", global.max_abs_conf_diff);
    println!("  argmax_mismatch={}", global.argmax_mismatches);
    println!(
        "  argmax_mismatch_ratio={}",
        fmt_rate(global.argmax_mismatches, global.positions)
    );
    println!("  near_tie_allowed={}", global.near_tie_allowed);
    println!(
        "  mismatch_margin_min={}",
        fmt_opt(global.mismatch_margin_min)
    );
    println!(
        "  mismatch_margin_max={}",
        fmt_opt(global.mismatch_margin_max)
    );
    println!("  violations={}", global.violations);
    println!(
        "  conf_violations={} invalid_values={}",
        global.conf_violations, global.invalid_values
    );
    println!("  cross_thread_max_abs_diff={:.6}", cross_max);
    println!("  cross_thread_class_mismatches={}", cross_class);
    println!(
        "  cross_thread_class_mismatch_ratio={}",
        fmt_rate(cross_class, cross_positions)
    );
    println!("  cross_thread_violations={}", cross_viol);
    println!(
        "  worker_errors={} cross_thread_errors={}",
        worker_errors.len(),
        cross_errors.len()
    );
    println!("  result={}", if pass { "PASS" } else { "FAIL" });

    Ok(pass)
}

fn duration_ms(duration: Duration) -> f64 {
    duration.as_secs_f64() * 1_000.0
}

fn fmt_opt(value: Option<f32>) -> String {
    match value {
        Some(v) => format!("{v:.6}"),
        None => "n/a".to_string(),
    }
}

fn fmt_rate(count: usize, total: usize) -> String {
    if total == 0 {
        return "n/a".to_string();
    }
    let ratio = count as f64 / total as f64;
    format!("{ratio:.8} ({:.4}%)", ratio * 100.0)
}

fn print_violation_details(details: &[ViolationDetail], max_report: usize) {
    for kind in VIOLATION_KINDS {
        let matching: Vec<&ViolationDetail> = details
            .iter()
            .filter(|detail| detail.kind == kind)
            .collect();
        if matching.is_empty() {
            continue;
        }
        if max_report == 0 {
            println!(
                "  [{}] total={} (details suppressed by --max-report 0)",
                kind.label(),
                matching.len()
            );
            continue;
        }
        let shown = matching.len().min(max_report);
        println!(
            "  [{}] total={} showing={}",
            kind.label(),
            matching.len(),
            shown
        );
        for detail in &matching[..shown] {
            println!("    {}", format_detail(detail));
        }
        if matching.len() > shown {
            println!(
                "    ... {} more {} detail(s) omitted",
                matching.len() - shown,
                kind.label()
            );
        }
    }
}

fn format_detail(detail: &ViolationDetail) -> String {
    format!(
        "case_id={} b={} t={} channel={} expected={} actual={} margin={} kind={}",
        detail.case_id,
        detail.b,
        detail.t,
        detail.channel,
        fmt_value(detail.expected),
        fmt_value(detail.actual),
        detail.margin.map_or_else(|| "n/a".to_string(), fmt_value),
        detail.kind.label()
    )
}

fn fmt_value(value: f32) -> String {
    if value.is_finite() {
        format!("{value:.6}")
    } else {
        value.to_string()
    }
}

fn main() {
    let parsed = match parse_args(std::env::args().skip(1)) {
        Ok(parsed) => parsed,
        Err(err) => {
            eprintln!("error: {err}\n\n{}", usage());
            std::process::exit(1);
        }
    };
    let args = match parsed {
        ParsedArgs::Help => {
            println!("{}", usage());
            return;
        }
        ParsedArgs::Run(args) => args,
    };
    match run(&args) {
        Ok(true) => {}
        Ok(false) => std::process::exit(1),
        Err(err) => {
            eprintln!("error: {err}");
            std::process::exit(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(items: &[&str]) -> Result<ParsedArgs, String> {
        parse_args(items.iter().map(|s| s.to_string()))
    }

    #[test]
    fn default_args() {
        let parsed = parse(&[]).unwrap();
        assert_eq!(
            parsed,
            ParsedArgs::Run(Args {
                plan: DEFAULT_PLAN.to_string(),
                dataset: PathBuf::from(DEFAULT_DATASET),
                threads: DEFAULT_THREADS,
                repeats: DEFAULT_REPEATS,
                atol: DEFAULT_ATOL,
                margin_eps: DEFAULT_MARGIN_EPS,
                max_report: DEFAULT_MAX_REPORT,
            })
        );
    }

    #[test]
    fn default_paths_point_to_expected_locations() {
        assert!(DEFAULT_PLAN.ends_with("/../../2025Q1-stage2-selfattn-2o-onnx/model.fp16.plan"));
        assert_eq!(DEFAULT_DATASET, "/data1/ccs_data/rstrt-verify/dataset.bin");
    }

    #[test]
    fn overrides_all_args() {
        let parsed = parse(&[
            "--plan",
            "custom.plan",
            "--dataset",
            "custom/data.bin",
            "--threads",
            "4",
            "--repeats",
            "3",
            "--atol",
            "0.05",
            "--margin-eps",
            "0.1",
            "--max-report",
            "0",
        ])
        .unwrap();
        assert_eq!(
            parsed,
            ParsedArgs::Run(Args {
                plan: "custom.plan".to_string(),
                dataset: PathBuf::from("custom/data.bin"),
                threads: 4,
                repeats: 3,
                atol: 0.05,
                margin_eps: 0.1,
                max_report: 0,
            })
        );
    }

    #[test]
    fn accepts_equals_form() {
        let parsed = parse(&["--threads=8", "--max-report=5", "--atol=0.02"]).unwrap();
        let ParsedArgs::Run(args) = parsed else {
            panic!("expected run args");
        };
        assert_eq!(args.threads, 8);
        assert_eq!(args.max_report, 5);
        assert_eq!(args.atol, 0.02);
    }

    #[test]
    fn help_flag() {
        assert_eq!(parse(&["--help"]).unwrap(), ParsedArgs::Help);
        assert_eq!(parse(&["-h"]).unwrap(), ParsedArgs::Help);
        assert_eq!(
            parse(&["--threads", "2", "--help"]).unwrap(),
            ParsedArgs::Help
        );
    }

    #[test]
    fn rejects_invalid_args() {
        let cases: &[(&[&str], &str)] = &[
            (&["--unknown", "1"], "unknown option"),
            (&["positional"], "unexpected argument"),
            (&["--plan"], "requires a value"),
            (&["--threads"], "requires a value"),
            (&["--threads", "--repeats", "2"], "requires a value"),
            (&["--plan", ""], "must not be empty"),
            (&["--dataset", ""], "must not be empty"),
            (&["--threads", "0"], ">= 1"),
            (&["--threads", "9"], "<= 8"),
            (&["--repeats", "0"], ">= 1"),
            (&["--threads", "abc"], "invalid non-negative integer"),
            (&["--repeats", "-1"], "invalid non-negative integer"),
            (&["--max-report", "-1"], "invalid non-negative integer"),
            (&["--atol", "abc"], "invalid float"),
            (&["--atol", "nan"], "must be finite"),
            (&["--atol", "inf"], "must be finite"),
            (&["--atol", "-0.1"], "must be non-negative"),
            (&["--margin-eps", "NaN"], "must be finite"),
            (&["--margin-eps", "-1"], "must be non-negative"),
        ];
        for (items, needle) in cases {
            let err = parse(items).unwrap_err();
            assert!(
                err.contains(needle),
                "args={items:?} expected '{needle}' in '{err}'"
            );
        }
    }
}
