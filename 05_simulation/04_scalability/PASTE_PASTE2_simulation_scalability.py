#!/usr/bin/env python3
"""Measure time and memory for consecutive PASTE or PASTE2 alignments."""
import argparse
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
import scanpy as sc
import torch

from resource_monitor import PeakSampler
from paste3.paste import pairwise_align


def run_paste_chain(
    models: List[sc.AnnData],
    spatial_key: str,
    device: str,
    norm: bool = False,
    overlap_fraction: Optional[float] = None,
    seed: int = 0,
):
    """Sequential PASTE chain (0,1),(1,2),...,(k-2,k-1). Timed; result unused.

    No maxIter/numItermax passed -> library defaults are used.
    """
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)

    proc = []
    for s in models:
        ss = s.copy()
        ss.var_names_make_unique()
        ss.obsm[spatial_key] = np.asarray(ss.obsm[spatial_key])
        proc.append(ss)

    for i in range(len(proc) - 1):
        kwargs = dict(norm=norm)
        if overlap_fraction is not None:
            kwargs["overlap_fraction"] = overlap_fraction
        _pi, _info = pairwise_align(proc[i], proc[i + 1], **kwargs)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def timed_safe(fn, *args, track_gpu: bool, **kwargs) -> Dict[str, Any]:
    """Run fn, capturing wall time + peak CPU/GPU memory, and NEVER raising.

    Returns a dict with status ('ok'|'failed'), error info, elapsed_s and the
    peak memory observed even if fn raised part-way (e.g. an OOM)."""
    if track_gpu and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
            torch.cuda.synchronize()
        except Exception:
            pass

    status, err_type, err_msg = "ok", "", ""
    with PeakSampler(track_gpu=track_gpu) as sampler:
        t0 = time.perf_counter()
        try:
            fn(*args, **kwargs)
            if track_gpu and torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
        except Exception as e:
            status, err_type, err_msg = "failed", type(e).__name__, str(e)[:800]
        t1 = time.perf_counter()

    stats = sampler.results()
    if track_gpu and torch.cuda.is_available():
        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    return {
        "status": status,
        "error_type": err_type,
        "error_msg": err_msg,
        "elapsed_s": t1 - t0,
        "cpu_peak_mb_observed": stats.cpu_peak_mb,
        "gpu_peak_mb_observed": stats.gpu_peak_mb if stats.gpu_peak_mb is not None else np.nan,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--adata_path", type=str, required=True)
    p.add_argument("--out_csv", type=str, required=True)
    p.add_argument("--append_existing", action="store_true",
                   help="Preserve existing CSV rows and append new slice counts; reject overlapping counts.")
    p.add_argument("--spatial_key", type=str, default="spatial")
    p.add_argument("--min_slices", type=int, default=2)
    p.add_argument("--max_slices", type=int, default=None,
                   help="Max number of slices to benchmark (default: all).")
    p.add_argument("--norm", type=int, default=0)
    p.add_argument("--overlap_fraction", type=float, default=None,
                   help="Set (e.g. 0.7) to run PASTE2 partial alignment; omit for PASTE.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default=None, choices=[None, "cpu", "cuda"])
    p.add_argument("--stop_after_consecutive_failures", type=int, default=2,
                   help="Stop early after this many consecutive failed k "
                        "(failures are monotonic in k). Set 0 to never stop early.")
    args = p.parse_args()

    existing = None
    if args.append_existing and Path(args.out_csv).exists():
        existing = pd.read_csv(args.out_csv)
        counts = pd.to_numeric(existing["num_slices"], errors="raise")
        if counts.duplicated().any():
            raise ValueError("Existing CSV contains duplicate slice counts")
        requested = counts >= args.min_slices
        if args.max_slices is not None:
            requested &= counts <= args.max_slices
        if requested.any():
            raise ValueError("Requested slice counts already exist; refusing to overwrite them")

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    track_gpu = (device == "cuda")
    method = "PASTE2" if args.overlap_fraction is not None else "PASTE"

    print(f"[{method}] device={device}  adata={args.adata_path}")
    print(f"[{method}] hyperparams: DEFAULTS (norm={bool(args.norm)}, "
          f"overlap_fraction={args.overlap_fraction})")
    adata = sc.read_h5ad(args.adata_path)
    if "slice_id" not in adata.obs:
        raise KeyError("adata.obs must contain 'slice_id'.")
    if args.spatial_key not in adata.obsm:
        raise KeyError(f"adata.obsm must contain '{args.spatial_key}'.")

    def _sk(x):
        try:
            return float(x)
        except Exception:
            return str(x)

    slice_ids = sorted(adata.obs["slice_id"].unique(), key=_sk)
    slices = [adata[adata.obs["slice_id"] == sid].copy() for sid in slice_ids]
    for s in slices:
        s.obsm[args.spatial_key] = np.asarray(s.obsm[args.spatial_key])
    n_total = len(slices)
    if n_total < args.min_slices:
        raise ValueError(f"Only {n_total} slices, min_slices={args.min_slices}")
    max_k = n_total if args.max_slices is None else min(int(args.max_slices), n_total)

    print(f"[{method}] total slices={n_total}, units/slice={[a.shape[0] for a in slices]}")
    print(f"[{method}] benchmarking k={args.min_slices}..{max_k}, writing {args.out_csv}")

    cols = ["num_slices", "slice_range", "align_time_min", "cpu_peak_mb", "gpu_peak_mb",
            "status", "error_type", "error_msg", "elapsed_s",
            "cpu_peak_mb_observed", "gpu_peak_mb_observed",
            "max_units", "device", "method"]
    rows: List[Dict[str, Any]] = []
    consec_fail = 0

    for k in range(args.min_slices, max_k + 1):
        slice_range = f"0-{k-1}"
        r = timed_safe(
            run_paste_chain, slices[:k], args.spatial_key, device,
            norm=bool(args.norm), overlap_fraction=args.overlap_fraction,
            seed=args.seed, track_gpu=track_gpu,
        )
        ok = r["status"] == "ok"
        rows.append({
            "num_slices": k,
            "slice_range": slice_range,
            "align_time_min": (r["elapsed_s"] / 60.0) if ok else np.nan,
            "cpu_peak_mb": r["cpu_peak_mb_observed"] if ok else np.nan,
            "gpu_peak_mb": r["gpu_peak_mb_observed"] if ok else np.nan,
            "status": r["status"],
            "error_type": r["error_type"],
            "error_msg": r["error_msg"],
            "elapsed_s": r["elapsed_s"],
            "cpu_peak_mb_observed": r["cpu_peak_mb_observed"],
            "gpu_peak_mb_observed": r["gpu_peak_mb_observed"],
            "max_units": slices[k - 1].shape[0],
            "device": device,
            "method": method,
        })
        output = pd.DataFrame(rows, columns=cols)
        if existing is not None:
            output = pd.concat([existing, output], ignore_index=True).sort_values("num_slices")
        output_path = Path(args.out_csv)
        temporary = output_path.with_name(output_path.name + ".tmp")
        output.to_csv(temporary, index=False)
        temporary.replace(output_path)

        if ok:
            consec_fail = 0
            print(f"[k={k:02d} {slice_range}] OK  time={rows[-1]['align_time_min']:.4f} min "
                  f"cpu_peak={r['cpu_peak_mb_observed']:.0f}MB "
                  f"gpu_peak={r['gpu_peak_mb_observed']}")
        else:
            consec_fail += 1
            print(f"[k={k:02d} {slice_range}] FAILED after {r['elapsed_s']:.1f}s "
                  f"({r['error_type']}: {r['error_msg'][:120]}) "
                  f"[consecutive_failures={consec_fail}]")
            if args.stop_after_consecutive_failures and \
               consec_fail >= args.stop_after_consecutive_failures:
                print(f"[{method}] stopping early: {consec_fail} consecutive failures "
                      f"(failures are monotonic in k).")
                break

    meta = {
        "method": method, "adata_path": args.adata_path, "out_csv": args.out_csv,
        "device": device, "min_slices": args.min_slices, "max_slices": max_k,
        "norm": bool(args.norm), "overlap_fraction": args.overlap_fraction,
        "hyperparams": "library defaults (no maxIter/numItermax override)",
        "n_ok": sum(1 for x in rows if x["status"] == "ok"),
        "n_failed": sum(1 for x in rows if x["status"] == "failed"),
    }
    meta_path = (str(Path(args.out_csv).with_suffix("")) +
                 f".k{args.min_slices}-{max_k}.meta.json" if args.append_existing
                 else args.out_csv.replace(".csv", ".meta.json"))
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"[{method}] done. ok={meta['n_ok']} failed={meta['n_failed']} -> {args.out_csv}")

if __name__ == "__main__":
    main()
