#!/usr/bin/env python3
"""Generate ONNX Runtime groundtruth dataset + manifest for rstrt verification.

Dataset format (little-endian):
  header (40 bytes): magic "RSTRTV01", version=1, case_count, B, T, F, C, reserved=0
  per case: case_id u32, reserved u32=0, lengths i64[B], feature f32[B*T*F],
            ref_probs f32[B*T*2], ref_margin f32[B*T]
"""

import argparse
import hashlib
import json
import multiprocessing as mp
import os
import shutil
import struct
import tempfile
import time
from pathlib import Path

import numpy as np

try:
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
except ImportError as exc:
    raise SystemExit(
        f"missing Python dependency: {exc}; install with `pip install onnx onnxruntime`"
    ) from exc

B, T, F, C = 128, 200, 61, 2
NUM_CLASSES = 5
MAGIC = b"RSTRTV01"
VERSION = 1
HEADER = struct.Struct("<8sIIIIIIQ")
CASE_HEADER = struct.Struct("<II")
CHANNEL_RANGES = (
    (0, 20, 0, 4),
    (20, 40, 0, 2),
    (40, 60, 0, 255),
    (60, 61, 0, 4),
)
MARGIN_QUANTILES = (
    ("min", 0.0),
    ("p10", 0.10),
    ("p25", 0.25),
    ("p50", 0.50),
    ("p75", 0.75),
    ("p90", 0.90),
    ("p99", 0.99),
    ("max", 1.0),
)
PROVIDERS = ["CPUExecutionProvider"]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def random_features(rng):
    feature = np.empty((B, T, F), dtype=np.float32)
    for start, end, lo, hi in CHANNEL_RANGES:
        feature[..., start:end] = rng.integers(
            lo, hi + 1, size=(B, T, end - start), dtype=np.int32
        )
    return feature


def random_lengths(rng):
    return rng.integers(1, T + 1, size=B, dtype=np.int64)


def full_lengths(value=T):
    return np.full(B, value, dtype=np.int64)


def alternating_extremes():
    feature = np.empty((B, T, F), dtype=np.float32)
    b = np.arange(B)[:, None, None]
    t = np.arange(T)[None, :, None]
    for start, end, lo, hi in CHANNEL_RANGES:
        c = np.arange(end - start)[None, None, :]
        feature[..., start:end] = np.where(((b + t + c) & 1) == 0, hi, lo)
    return feature


def iter_cases(seed, count):
    """Yield (name, description, rng_entropy, lengths, feature) for each case."""
    rng = np.random.default_rng(seed)

    if count >= 1:
        yield (
            "fixed_len200_uniform",
            "All lengths 200; uniform random integer features",
            seed,
            full_lengths(),
            random_features(rng),
        )
    if count >= 2:
        lengths = random_lengths(rng)
        yield (
            "random_lengths",
            "Lengths uniform in [1,200]; uniform random integer features",
            seed,
            lengths,
            random_features(rng),
        )
    if count >= 3:
        boundaries = np.array([1, 2, 199, 200], dtype=np.int64)
        yield (
            "boundary_lengths",
            "Cycle lengths in {1,2,199,200} across batch; uniform random integer features",
            seed,
            boundaries[np.arange(B) % len(boundaries)],
            random_features(rng),
        )
    if count >= 4:
        yield (
            "all_ones_len200",
            "All features = 1; all lengths 200",
            seed,
            full_lengths(),
            np.ones((B, T, F), dtype=np.float32),
        )
    if count >= 5:
        yield (
            "all_zeros_len200",
            "All features = 0; all lengths 200",
            seed,
            full_lengths(),
            np.zeros((B, T, F), dtype=np.float32),
        )
    if count >= 6:
        yield (
            "channel_extremes_len200",
            "Channel groups alternate 0/max (0/4, 0/2, 0/255, 0/4); all lengths 200",
            seed,
            full_lengths(),
            alternating_extremes(),
        )
    if count >= 7:
        yield (
            "len1_random",
            "All lengths 1; uniform random integer features",
            seed,
            full_lengths(1),
            random_features(rng),
        )
    if count >= 8:
        rng8 = np.random.default_rng(np.random.SeedSequence([seed, 8]))
        lengths = random_lengths(rng8)
        yield (
            "alt_seed_random",
            "Derived seed; random lengths uniform [1,200]; uniform random integer features",
            [seed, 8],
            lengths,
            random_features(rng8),
        )
    for case_id in range(8, count):
        yield make_extra_case(seed, case_id)


def make_extra_case(seed, case_id):
    rng_i = np.random.default_rng(np.random.SeedSequence([seed, 100 + case_id]))
    lengths = random_lengths(rng_i)
    return (
        f"random_extra_{case_id}",
        "Derived seed; random lengths uniform [1,200]; uniform random integer features",
        [seed, 100 + case_id],
        lengths,
        random_features(rng_i),
    )


def validate_case(name, lengths, feature):
    if lengths.shape != (B,) or lengths.dtype != np.int64:
        raise ValueError(f"{name}: lengths must be int64[{B}]")
    if int(lengths.min()) < 1 or int(lengths.max()) > T:
        raise ValueError(f"{name}: lengths out of range 1..{T}")
    if feature.shape != (B, T, F) or feature.dtype != np.float32:
        raise ValueError(f"{name}: feature must be float32[{B},{T},{F}]")
    if not np.isfinite(feature).all():
        raise ValueError(f"{name}: feature contains NaN/Inf")
    if not np.array_equal(feature, np.floor(feature)):
        raise ValueError(f"{name}: feature values must be integers")
    for start, end, lo, hi in CHANNEL_RANGES:
        chunk = feature[..., start:end]
        if int(chunk.min()) < lo or int(chunk.max()) > hi:
            raise ValueError(
                f"{name}: feature[{start}:{end}] out of range {lo}..{hi}"
            )


def load_model(onnx_path, ort_threads=0):
    if not onnx_path.is_file():
        raise SystemExit(f"ONNX model not found: {onnx_path}")

    meta = onnx.load(str(onnx_path), load_external_data=False)
    external_paths = []
    for init in meta.graph.initializer:
        if init.data_location == TensorProto.EXTERNAL:
            for item in init.external_data:
                if item.key == "location":
                    path = onnx_path.parent / item.value
                    if path not in external_paths:
                        external_paths.append(path)
    for path in external_paths:
        if not path.is_file():
            raise SystemExit(f"external model data not found: {path}")

    model = onnx.load(str(onnx_path), load_external_data=True)
    inputs = {i.name: i for i in model.graph.input}
    if "feature" not in inputs or "length" not in inputs:
        raise SystemExit("model must have inputs 'feature' and 'length'")
    feature_dims = [
        d.dim_value or d.dim_param
        for d in inputs["feature"].type.tensor_type.shape.dim
    ]
    if len(feature_dims) != 3 or feature_dims[1:] != [T, F]:
        raise SystemExit(
            f"unexpected feature shape {feature_dims}, expected [batch,{T},{F}]"
        )
    if "probs" not in [o.name for o in model.graph.output]:
        raise SystemExit("model must have output 'probs'")

    producers = [
        (idx, node)
        for idx, node in enumerate(model.graph.node)
        if "softmax" in node.output
    ]
    if len(producers) != 1 or producers[0][1].op_type != "Softmax":
        raise SystemExit(
            "expected exactly one Softmax node producing 'softmax', found "
            f"{[(idx, n.op_type) for idx, n in producers]}"
        )
    sm_index, sm_node = producers[0]
    batch_dim = feature_dims[0] or "s12"
    if "softmax" not in [o.name for o in model.graph.output]:
        model.graph.output.append(
            helper.make_tensor_value_info(
                "softmax", TensorProto.FLOAT, [batch_dim, T, NUM_CLASSES]
            )
        )

    sess_options = ort.SessionOptions()
    if ort_threads > 0:
        sess_options.intra_op_num_threads = ort_threads
        sess_options.inter_op_num_threads = 1
    session = ort.InferenceSession(
        model.SerializeToString(), sess_options=sess_options, providers=PROVIDERS
    )
    active = session.get_providers()
    if active != PROVIDERS:
        raise SystemExit(f"expected ORT providers {PROVIDERS}, got {active}")

    model_info = {
        "path": str(onnx_path),
        "sha256": sha256_file(onnx_path),
        "external_data": [
            {
                "path": str(path),
                "sha256": sha256_file(path),
                "size_bytes": path.stat().st_size,
            }
            for path in external_paths
        ],
        "nodes": len(model.graph.node),
        "softmax_node": {
            "index": sm_index,
            "op_type": sm_node.op_type,
            "input": list(sm_node.input),
            "output": "softmax",
        },
        "softmax_output_shape": [batch_dim, T, NUM_CLASSES],
        "providers": active,
    }
    return session, model_info


def run_case(session, feature, lengths):
    probs, softmax = session.run(
        ["probs", "softmax"], {"feature": feature, "length": lengths}
    )
    if probs.shape != (B, T, C) or probs.dtype != np.float32:
        raise RuntimeError(f"unexpected probs shape/dtype: {probs.shape} {probs.dtype}")
    if softmax.shape != (B, T, NUM_CLASSES) or softmax.dtype != np.float32:
        raise RuntimeError(
            f"unexpected softmax shape/dtype: {softmax.shape} {softmax.dtype}"
        )
    if not (np.isfinite(probs).all() and np.isfinite(softmax).all()):
        raise RuntimeError("ORT output contains NaN/Inf")
    classes = probs[..., 0]
    if (
        not np.array_equal(classes, np.trunc(classes))
        or int(classes.min()) < 0
        or int(classes.max()) >= NUM_CLASSES
    ):
        raise RuntimeError("probs[..., 0] must be integers in 0..4")
    if not np.array_equal(classes.astype(np.int64), np.argmax(softmax, axis=-1)):
        raise RuntimeError("probs[..., 0] disagrees with argmax(softmax)")

    top2 = np.sort(softmax, axis=-1)[..., -2:]
    margin = top2[..., 1] - top2[..., 0]
    if not np.isfinite(margin).all() or float(margin.min()) < 0.0:
        raise RuntimeError("invalid reference margin")
    return probs, margin


def summarize_case(lengths, probs, margin):
    confidence = probs[..., 1]
    classes = probs[..., 0].astype(np.int64)
    class_counts = np.bincount(classes.ravel(), minlength=NUM_CLASSES)
    if int(class_counts.sum()) != B * T:
        raise RuntimeError("class counts do not sum to B*T")
    quantiles = np.quantile(
        margin.ravel(), [q for _, q in MARGIN_QUANTILES]
    )
    return {
        "lengths": {
            "min": int(lengths.min()),
            "max": int(lengths.max()),
            "mean": float(lengths.mean()),
            "num_lt_200": int((lengths < T).sum()),
            "num_eq_1": int((lengths == 1).sum()),
            "num_eq_200": int((lengths == T).sum()),
        },
        "confidence": {
            "min": float(confidence.min()),
            "max": float(confidence.max()),
            "mean": float(confidence.mean()),
        },
        "class_counts": [int(c) for c in class_counts],
        "margin": {
            key: float(value) for (key, _), value in zip(MARGIN_QUANTILES, quantiles)
        },
    }


def le_bytes(array, dtype):
    return np.ascontiguousarray(array, dtype=dtype).tobytes(order="C")


def case_record_bytes(case_id, lengths, feature, probs, margin):
    return b"".join(
        [
            CASE_HEADER.pack(case_id, 0),
            le_bytes(lengths, "<i8"),
            le_bytes(feature, "<f4"),
            le_bytes(probs, "<f4"),
            le_bytes(margin, "<f4"),
        ]
    )


def manifest_entry(case_id, name, desc, rng_entropy, stats):
    return {
        "id": case_id,
        "name": name,
        "description": desc,
        "rng_entropy": rng_entropy,
        **stats,
    }


def log_case(case_id, name, stats):
    print(
        f"case {case_id} {name}: len {stats['lengths']['min']}..{stats['lengths']['max']}, "
        f"conf [{stats['confidence']['min']:.4f},{stats['confidence']['max']:.4f}], "
        f"margin min {stats['margin']['min']:.4g} p50 {stats['margin']['p50']:.4g} "
        f"max {stats['margin']['max']:.4g}, classes {stats['class_counts']}",
        flush=True,
    )


def _run_shard(task):
    onnx_path, seed, case_ids, shard_path, meta_path, ort_threads = task
    session, _ = load_model(Path(onnx_path), ort_threads)
    entries = []
    with open(shard_path, "wb") as f:
        for case_id in case_ids:
            name, desc, rng_entropy, lengths, feature = make_extra_case(seed, case_id)
            validate_case(name, lengths, feature)
            probs, margin = run_case(session, feature, lengths)
            f.write(case_record_bytes(case_id, lengths, feature, probs, margin))
            stats = summarize_case(lengths, probs, margin)
            entries.append(
                manifest_entry(case_id, name, desc, rng_entropy, stats)
            )
            log_case(case_id, name, stats)
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(entries, f)
    return len(entries)


def write_dataset(
    out_path,
    seed,
    count,
    session,
    onnx_path=None,
    jobs=1,
    ort_threads=0,
):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_cases = []

    if jobs > 1 and count > 8:
        if onnx_path is None:
            raise RuntimeError("parallel generation requires onnx_path")
        fixed_count = 8
        extra_ids = list(range(8, count))
        nchunks = min(jobs, len(extra_ids))
        chunk_size, remainder = divmod(len(extra_ids), nchunks)
        chunks = []
        start = 0
        for i in range(nchunks):
            size = chunk_size + (1 if i < remainder else 0)
            chunks.append(extra_ids[start : start + size])
            start += size

        tmp_dir = Path(
            tempfile.mkdtemp(prefix=f".{out_path.name}.tmp.", dir=out_path.parent)
        )
        try:
            tasks = [
                (
                    str(onnx_path),
                    seed,
                    ids,
                    str(tmp_dir / f"shard_{i}.bin"),
                    str(tmp_dir / f"meta_{i}.json"),
                    ort_threads,
                )
                for i, ids in enumerate(chunks)
            ]
            ctx = mp.get_context("spawn")
            with ctx.Pool(processes=len(tasks)) as pool:
                pool.map(_run_shard, tasks)

            with open(out_path, "wb") as f:
                f.write(HEADER.pack(MAGIC, VERSION, count, B, T, F, C, 0))
                for case_id, (name, desc, rng_entropy, lengths, feature) in enumerate(
                    iter_cases(seed, fixed_count)
                ):
                    validate_case(name, lengths, feature)
                    probs, margin = run_case(session, feature, lengths)
                    f.write(
                        case_record_bytes(case_id, lengths, feature, probs, margin)
                    )
                    stats = summarize_case(lengths, probs, margin)
                    manifest_cases.append(
                        manifest_entry(case_id, name, desc, rng_entropy, stats)
                    )
                    log_case(case_id, name, stats)
                for i in range(len(tasks)):
                    with open(tmp_dir / f"shard_{i}.bin", "rb") as sf:
                        shutil.copyfileobj(sf, f, length=1 << 22)
                    with open(
                        tmp_dir / f"meta_{i}.json", "r", encoding="utf-8"
                    ) as mf:
                        manifest_cases.extend(json.load(mf))
        finally:
            shutil.rmtree(tmp_dir, ignore_errors=True)
    else:
        case_ids = set(range(count))
        with open(out_path, "wb") as f:
            f.write(HEADER.pack(MAGIC, VERSION, count, B, T, F, C, 0))
            for case_id, (name, desc, rng_entropy, lengths, feature) in enumerate(
                iter_cases(seed, count)
            ):
                if case_id not in case_ids:
                    raise RuntimeError(f"unexpected case id {case_id}")
                case_ids.remove(case_id)
                validate_case(name, lengths, feature)
                probs, margin = run_case(session, feature, lengths)
                f.write(case_record_bytes(case_id, lengths, feature, probs, margin))

                stats = summarize_case(lengths, probs, margin)
                manifest_cases.append(
                    manifest_entry(case_id, name, desc, rng_entropy, stats)
                )
                log_case(case_id, name, stats)

        if case_ids:
            raise RuntimeError(f"missing case ids {sorted(case_ids)}")

    if len(manifest_cases) != count:
        raise RuntimeError(
            f"manifest has {len(manifest_cases)} cases, expected {count}"
        )
    if [entry["id"] for entry in manifest_cases] != list(range(count)):
        raise RuntimeError("manifest cases are not in id order")
    expected_size = HEADER.size + count * (
        CASE_HEADER.size + B * 8 + B * T * F * 4 + B * T * C * 4 + B * T * 4
    )
    actual_size = out_path.stat().st_size
    if actual_size != expected_size:
        raise RuntimeError(
            f"dataset size mismatch: got {actual_size}, expected {expected_size}"
        )
    return manifest_cases, expected_size


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Generate ONNX Runtime groundtruth dataset for rstrt-verify"
    )
    parser.add_argument(
        "--onnx",
        default="2025Q1-stage2-selfattn-2o-onnx/model.onnx",
        help="path to ONNX model",
    )
    parser.add_argument(
        "--out",
        default="/data1/ccs_data/rstrt-verify/dataset.bin",
        help="output dataset.bin path",
    )
    parser.add_argument(
        "--manifest",
        default="/data1/ccs_data/rstrt-verify/manifest.json",
        help="output manifest path",
    )
    parser.add_argument("--seed", type=int, default=20251218, help="RNG seed")
    parser.add_argument(
        "--cases",
        type=int,
        default=12800,
        help="number of cases (first 8 are fixed)",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="parallel worker processes for extra cases (default: 1)",
    )
    parser.add_argument(
        "--ort-threads",
        type=int,
        default=0,
        help="ORT intra-op threads per process; 0 = ORT default (auto when --jobs > 1)",
    )
    args = parser.parse_args(argv)
    if args.cases < 1:
        parser.error("--cases must be >= 1")
    if args.jobs < 1:
        parser.error("--jobs must be >= 1")
    if args.ort_threads < 0:
        parser.error("--ort-threads must be >= 0")
    return args


def main(argv=None):
    args = parse_args(argv)
    start = time.monotonic()
    onnx_path = Path(args.onnx)
    out_path = Path(args.out)
    manifest_path = Path(args.manifest)

    ort_threads = args.ort_threads
    if ort_threads == 0 and args.jobs > 1 and args.cases > 8:
        workers = min(args.jobs, args.cases - 8)
        ort_threads = max(1, min(32, (os.cpu_count() or 1) // workers))

    session, model_info = load_model(onnx_path, ort_threads)
    manifest_cases, expected_size = write_dataset(
        out_path,
        args.seed,
        args.cases,
        session,
        onnx_path=onnx_path,
        jobs=args.jobs,
        ort_threads=ort_threads,
    )
    dataset_sha = sha256_file(out_path)
    dataset_size = out_path.stat().st_size
    if dataset_size != expected_size:
        raise RuntimeError("dataset size changed after writing")

    manifest = {
        "format": {
            "magic": MAGIC.decode(),
            "version": VERSION,
            "header_bytes": HEADER.size,
            "case_header_bytes": CASE_HEADER.size,
        },
        "seed": args.seed,
        "seed_recipe": {
            "fixed_cases_0_to_6": "shared np.random.default_rng(seed), drawn in case order",
            "case_7": "np.random.default_rng(SeedSequence([seed, 8]))",
            "extra_cases_i>=8": "np.random.default_rng(SeedSequence([seed, 100 + i]))",
        },
        "case_count": len(manifest_cases),
        "shape": {"B": B, "T": T, "F": F, "C": C, "num_classes": NUM_CLASSES},
        "dataset": {
            "path": str(out_path),
            "sha256": dataset_sha,
            "size_bytes": dataset_size,
            "expected_size_bytes": expected_size,
        },
        "model": model_info,
        "runtime": {
            "onnxruntime_version": ort.__version__,
            "onnx_version": onnx.__version__,
            "numpy_version": np.__version__,
            "providers": session.get_providers(),
            "jobs": args.jobs,
            "ort_intra_op_threads": ort_threads,
        },
        "cases": manifest_cases,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    elapsed = time.monotonic() - start
    print(f"wrote {out_path} ({dataset_size} bytes) sha256={dataset_sha}")
    print(f"wrote {manifest_path}")
    print(f"elapsed {elapsed:.2f}s")


if __name__ == "__main__":
    main()
