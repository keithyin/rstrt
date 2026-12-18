# ONNX Runtime vs rstrt/TensorRT consistency verification

`rstrt-verify` compares the `rstrt` TensorRT/fp16 engine output for
`2025Q1-stage2-selfattn-2o-onnx/model.fp16.plan` against ONNX Runtime (CPU EP,
fp32) groundtruth on `model.onnx`. Both single-thread and multi-thread
execution are checked, including cross-thread output consistency.

## Environment

- Python 3.12 with `onnxruntime` (verified with 1.32.0), `onnx` (1.21.0) and
  `numpy` (2.4.1):
  ```bash
  pip install onnxruntime onnx numpy
  ```
- Rust toolchain supporting edition 2024, CUDA driver, and TensorRT libraries
  matching the plan (already required by the workspace's `rstrt` crate).
- GPU: one TensorRT-capable GPU (GPU 0 is used by default). Do not run
  concurrent GPU workloads while verifying.

The ONNX session is pinned to `CPUExecutionProvider` so it does not compete
with TensorRT for GPU resources. The on-disk `model.onnx` is never modified;
the existing `softmax` tensor is appended as an extra graph output in memory to
extract the 5-class probabilities needed for the near-tie `margin`.

## 1. Generate groundtruth (`/data1/ccs_data/rstrt-verify/`)

```bash
python3 verify/groundtruth.py \
  --onnx 2025Q1-stage2-selfattn-2o-onnx/model.onnx \
  --out /data1/ccs_data/rstrt-verify/dataset.bin \
  --manifest /data1/ccs_data/rstrt-verify/manifest.json \
  --seed 20251218 \
  --cases 12800 \
  --jobs 16 \
  --ort-threads 16
```

Defaults match the seed/ONNX/output/case-count arguments (`--seed 20251218`,
`--cases 12800`, `--jobs 1`, `--ort-threads 0`); `--cases > 8` adds seeded
random cases. `--jobs > 1` with `--cases > 8` generates extra cases (ids `>= 8`,
each with an independent derived RNG seed) in `spawn` worker processes, writing
shards that are concatenated in case-id order; the output is bitwise identical
to the serial path (verified by sha256 on a 12-case run). Output goes to
`/data1/ccs_data/rstrt-verify/` (outside the repo; 12800 cases is ~83.9 GB,
8 cases ~51 MB). The full 12800-case run with `--jobs 16 --ort-threads 16`
took 1750 s on a 256-core host; single-process ORT with default threads is
~0.7-1.6 s/case and would take hours.

The 8 fixed cases are: uniform random features with length 200; random lengths
`[1,200]`; boundary lengths `{1,2,199,200}`; all-ones features; all-zeros
features; per-channel-group extremes; all lengths 1; and a second seeded
random set. Features are integers in their valid channel ranges
(`[0:20]` in 0..4, `[20:40]` in 0..2, `[40:60]` in 0..255, `[60:61]` in 0..4)
stored as float32; lengths are in `1..=200`.

`dataset.bin` (little-endian):

- 40-byte header: `RSTRTV01`, version `1`, `case_count`, `B=128`, `T=200`,
  `F=61`, `C=2`, reserved `u64=0`.
- Per case: `case_id: u32`, reserved `u32=0`, `lengths: i64[128]`,
  `feature: f32[128*200*61]`, `ref_probs: f32[128*200*2]` (ORT `probs`),
  `ref_margin: f32[128*200]` (`top1 - top2` of 5-class softmax).

Measured reproducibility under ORT 1.32.0: three runs with `--cases 8`
produced the same dataset sha256
`5074c2222fa8d5c153333c9edb7a9c6613cfd17f64f4f56343148ee42fdb6c3f`
(52,437,096 bytes). The full 12800-case dataset (`--seed 20251218 --cases 12800
--jobs 16 --ort-threads 16`) produced sha256
`f9bb698310d3ad2f8f5b58778febc8eceaa93a9f13b54c489cdb949724cbefc9`
(83,899,289,640 bytes) in 1750 s. The verification and calibration below use
this full 12800-case dataset (327,680,000 positions). Bitwise reproducibility
across different ORT versions is not guaranteed; the manifest records the
ORT/onnx/numpy versions, model hashes, per-case class counts, confidence ranges
and margin quantiles.

## 2. Build and test (no GPU needed for unit tests)

```bash
cargo build --release -p rstrt-verify
cargo test -p rstrt-verify
```

The unit tests cover dataset parsing/validation (bad magic, truncation, wrong
dimensions, invalid lengths, preserved non-finite/negative values), comparison
rules (confidence tolerance,
high-margin class mismatch, near-tie exemption, margin aggregation, NaN/Inf,
invalid class, boundary `margin == margin_eps`), cross-thread comparison, CLI
parsing, and the runner's shape validation / `Send` bound.

## 3. Run verification

```bash
timeout 600 cargo run --release -p rstrt-verify -- --threads 1 --repeats 1
```

CLI options (`--plan`, `--dataset`, `--threads`, `--repeats`, `--atol`,
`--margin-eps`, `--max-report`) are documented in `--help`. Defaults point at
the workspace plan and `/data1/ccs_data/rstrt-verify/dataset.bin`; `--threads` defaults to 1,
`--repeats` to 1, and `--threads` is capped at 8. Every thread creates its own
`Runner` (`TrtInfer`) and runs
**all** cases for every repeat. Runners are created serially on the main thread
before workers are spawned; workers wait on a start gate (so a failed spawn
wakes them instead of deadlocking) and then a `Barrier` before inference.
Thread 0's first-repeat output is the baseline for cross-thread comparison.

Verdict rules per position `(b,t)`:

- Non-finite values, classes outside `{0,1,2,3,4}` (integer), or wrong shapes
  are violations.
- `|act_conf - ref_conf| > atol` is a violation.
- A class mismatch is allowed only when `ref_margin < margin_eps` (counted in
  `near_tie_allowed`); otherwise it is a violation. All class mismatches
  (including allowed ones) update `mismatch_margin_min/max`.
- Cross-thread: confidence difference must be `<= atol`; class mismatches are
  allowed only where `ref_margin < margin_eps`.
- Exit code is 0 iff all violations and cross-thread checks pass and no worker
  error/panic occurred; otherwise 1.

## Tolerance calibration

Raw single-thread measurement with `--atol 1.0 --margin-eps 0.0` over all 12800
cases (327,680,000 positions):

| Metric | Measured |
| --- | --- |
| `max_abs_conf_diff` | `0.034073` |
| argmax mismatches | `43835` |
| mismatch `ref_margin` min / max | `0.000000` / `0.044016` |
| conf violations / invalid values | `0` / `0` |

(The earlier 8-case preliminary calibration measured `max_abs_conf_diff =
0.013798`, 116 mismatches, max mismatch margin `0.033183`; the full dataset
exposes larger tails, so thresholds are calibrated on the full dataset.)

The TensorRT plan is built with `--fp16`; its `probs` output is visibly
quantized to fp16 resolution (e.g. `0.7734375`), so fp32 ONNX vs fp16 TensorRT
deviations of ~`1e-2` are expected rather than a layout/indexing error.
Dataset contents were re-checked against a fresh ORT run (0 difference), and
the existing `rstrt` e2e baseline (`all ones` / deterministic) still matches.

Following the plan's calibration formula:

- `atol = clamp(2..5 * 0.034073, 1e-3, 5e-2) -> 0.05` (cap; ~1.47x max diff)
- `margin_eps = max(1.5..2 * 0.044016, 0.02) -> 0.08` (~1.82x max mismatch margin)

These are the defaults in `verify/rstrt-verify/src/main.rs`.

## Results (this environment, full 12800-case dataset)

All runs used the full dataset (327,680,000 positions), default plan, and
calibrated defaults (`--atol 0.05 --margin-eps 0.08`), exit code 0:

| Command | `max_abs_conf_diff` | argmax mismatches (all threads) | argmax mismatch ratio | near-tie allowed | cross-thread max diff | cross-thread class mismatches | inference elapsed | wall (incl. load) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `--threads 1 --repeats 1` | 0.034073 | 43,835 | 0.00013377 (0.0134%) | 43,835 | 0 | 0 | 173.9 s | 321 s |
| `--threads 2 --repeats 1` | 0.034073 | 87,670 | 0.00013377 (0.0134%) | 87,670 | 0 | 0 | 332.5 s | 471 s |
| `--threads 4 --repeats 1` | 0.034073 | 175,340 | 0.00013377 (0.0134%) | 175,340 | 0 | 0 | 623.1 s | 802 s |
| `--threads 8 --repeats 1` | 0.034073 | 350,680 | 0.00013377 (0.0134%) | 350,680 | 0 | 0 | 1197.6 s | 1387 s |

The ratio is `argmax_mismatches / compared_positions` (12800 × 25,600 =
327,680,000 positions per thread), printed as a fraction and percentage in
`argmax_mismatch_ratio` on every per-case, per-thread TOTAL and SUMMARY line;
`cross_thread_class_mismatch_ratio` is printed the same way.

`violations=0`, `conf_violations=0`, `invalid_values=0`,
`cross_thread_max_abs_diff=0.000000` in every run: multi-threaded outputs are
bitwise identical to thread 0. Per-thread mismatch counts are 43,835 each
(global counts scale with thread count because every thread runs all cases).
`mismatch_margin_min/max` are `0.000000` / `0.044016` in every run.

An 8-thread, 3-repeat stress run was attempted but exceeded a 1800 s timeout
before finishing: with full 12800 cases, per-thread inference wall time grows
roughly linearly with thread count (1/2/4/8 threads: 174/333/623/1198 s for one
repeat) due to multi-stream GPU contention. The 1-repeat 8-thread run above
completed all cases (`worker_errors=0`).

Negative controls on a 1-case dataset extracted from the full dataset's case 0
(under `/tmp`, default thresholds):

- Raised one reference confidence by 0.2 at `b=0,t=0` -> exit 1,
  `kind=confidence_diff`, `violations=1`.
- Changed one high-margin reference class (`b=89,t=93`, `margin=0.986`)
  -> exit 1, `kind=high_margin_mismatch`, `violations=1`.

## Known limitations

- fp16-vs-fp32 near-tie class flips are allowed only when the ONNX margin is
  below `margin_eps`; a genuine class error on a confident position still
  fails.
- Fixed engine shape only: `B=128, T=200, F=61`; dataset header mismatches are
  rejected.
- Dataset bitwise reproducibility requires the same ORT version/CPU EP.
- Full 12800-case `dataset.bin` is ~83.9 GB; the binary loads and parses the
  entire file into memory (~160+ GB peak during parsing), and multi-thread
  runs contend on the GPU (see Results).
- The plan targets the configured TensorRT/CUDA environment; the verifier
  binary does not skip GPU work when the plan or GPU is unavailable (it exits
  non-zero with an error).
