#!/usr/bin/env python3
"""Measure GPSA time and memory for two to ten spot sections using 45 genes."""

from __future__ import annotations

import argparse
import copy
import gc
import inspect
import json
import sys
import time
import traceback
from pathlib import Path

import pandas as pd

CODE = Path('/dcs04/hicks/data/multi-sample-alignment-benchmark/code')
ROOT = CODE.parent
ANW = CODE / "AnW"
FORMAL = ANW / "recon3d_spots_outputs"
DEFAULT_OUT = ROOT / "results" / "sim_analysis" / "scalability" / "GPSA" / "formal3d_45genes"
DEFAULT_SUMMARY = ROOT / "final_evaluation_result" / "sim_scalability"
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "02_3D_reconstruction"))

COLS = [
    # Same first nine columns, units, and success status as Spateo scalability.
    "num_slices", "slice_range", "align_time_min", "cpu_peak_mb",
    "gpu_peak_mb", "device", "status", "error", "returncode",
    "method", "dataset", "n_obs", "genes_used_n", "reference_slice_idx",
    "epochs_run", "measurement_scope", "gpu_model", "error_type",
    "input", "output", "config",
]


class AlignmentPhaseMonitor:
    """Measure GPSA model creation, fitting, and aligned-coordinate extraction."""

    def __init__(self, function, sampler):
        self.code = function.__code__
        self.sampler = sampler
        source, first_line = inspect.getsourcelines(function)
        starts = [first_line + i for i, line in enumerate(source)
                  if line.strip() == "model = VariationalGPSA("]
        stops = [first_line + i for i, line in enumerate(source)
                 if line.strip() == 'np.save(gdir / "G_all.npy", G_all)']
        if len(starts) != 1 or len(stops) != 1 or starts[0] >= stops[0]:
            raise RuntimeError("Formal GPSA alignment markers changed; update the benchmark monitor")
        self.start_line, self.stop_line = starts[0], stops[0]
        self.active = False
        self.finished = False
        self.elapsed_min = None
        self._start_time = None

    def _trace(self, frame, event, arg):
        if event == "line":
            if frame.f_lineno == self.start_line:
                self.sampler.__enter__()
                self._start_time = time.perf_counter()
                self.active = True
            elif frame.f_lineno == self.stop_line:
                self.sampler.__exit__(None, None, None)
                self.elapsed_min = (time.perf_counter() - self._start_time) / 60
                self.active = False
                self.finished = True
        return self._trace

    def _global_trace(self, frame, event, arg):
        return self._trace if event == "call" and frame.f_code is self.code else None

    def run(self, function, *args, **kwargs):
        previous = sys.gettrace()
        if previous is not None:
            raise RuntimeError("Another Python trace is active; cannot measure the training phase reliably")
        sys.settrace(self._global_trace)
        try:
            return function(*args, **kwargs)
        finally:
            sys.settrace(previous)
            if self.active:
                self.sampler.__exit__(*sys.exc_info())
                self.active = False


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    pd.DataFrame(rows, columns=COLS).to_csv(tmp, index=False)
    tmp.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--axis", required=True, choices=("X", "Y", "Z"))
    parser.add_argument("--min-slices", type=int, default=2)
    parser.add_argument("--max-slices", type=int, default=10)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--summary-root", type=Path, default=DEFAULT_SUMMARY)
    parser.add_argument("--plan", action="store_true", help="Print inputs and outputs without fitting GPSA")
    parser.add_argument("--overwrite", action="store_true", help="Refit existing benchmark outputs from epoch 0")
    args = parser.parse_args()

    if not 2 <= args.min_slices <= args.max_slices <= 10:
        parser.error("Require 2 <= --min-slices <= --max-slices <= 10")
    base_path = FORMAL / f"spots_{args.axis}_gpsa" / "config.json"
    base = json.loads(base_path.read_text())
    expected_input = FORMAL / "gpsa_genes45" / f"spots_{args.axis}_g45.h5ad"
    if Path(base["input"]).resolve() != expected_input.resolve() or not expected_input.is_file():
        raise RuntimeError(f"Formal config does not point to the expected 45-gene input: {base['input']}")
    if base["slice_order"] != [str(i) for i in range(10)] or len(base["n_cells_per_slice"]) != 10:
        raise RuntimeError("Unexpected formal Spot slice order or observation counts")
    if base.get("gpsa_max_cells_per_slice") is not None:
        raise RuntimeError("Formal Spot GPSA config uses observation subsampling")
    p = base["params"]["gpsa"]
    if p["n_genes_keep"] != 45 or p["n_epochs"] != 5000 or p["m_G"] != 100 or p["m_X_per_view"] != 100:
        raise RuntimeError("Formal Spot GPSA hyperparameters changed; inspect before benchmarking")

    axis_dir = args.output_root.resolve() / f"spots_{args.axis}"
    if axis_dir == (FORMAL / f"spots_{args.axis}_gpsa").resolve():
        raise RuntimeError("Benchmark output must not overwrite the formal 3D reconstruction")
    csv_path = args.summary_root.resolve() / f"scalability_gpsa_spots_{args.axis}_formal3d_45genes.csv"
    if args.plan:
        print(f"Formal config: {base_path}")
        print(f"Input: {expected_input} (45 genes; no observation subsampling)")
        print(f"GPSA: {p['n_epochs']} epochs, m_G={p['m_G']}, m_X_per_view={p['m_X_per_view']}, S={p['n_mc_samples']}")
        print(f"Results: {csv_path}")
        print(f"Reconstruction artifacts: {axis_dir}")
        for k in range(args.min_slices, args.max_slices + 1):
            print(f"  k={k}: slices 0–{k - 1}; n_obs={sum(base['n_cells_per_slice'][:k])}; output={axis_dir / f'k{k:02d}'}")
        return

    import torch
    from resource_monitor import PeakSampler
    import PASTE_PASTE2_GPSA_simulation_3D as formal

    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires a CUDA GPU; GPSA on these slices would be extremely slow on CPU")
    axis_dir.mkdir(parents=True, exist_ok=True)
    old_rows = []
    if csv_path.exists():
        old_rows = pd.read_csv(csv_path).to_dict("records")
    by_k = {int(row["num_slices"]): row for row in old_rows}

    print(f"GPSA Spot {args.axis}: formal 45-gene 3D workflow, k={args.min_slices}..{args.max_slices}", flush=True)
    for k in range(args.min_slices, args.max_slices + 1):
        out = axis_dir / f"k{k:02d}"
        result_path = out / "gpsa_3d.h5ad"
        if not args.overwrite and k in by_k and by_k[k]["status"] == "completed" and result_path.is_file():
            print(f"k={k}: already complete; skipping", flush=True)
            continue
        if not args.overwrite and result_path.exists():
            raise RuntimeError(f"{result_path} exists without a successful summary row; inspect it or use --overwrite")

        cfg = copy.deepcopy(base)
        cfg["slice_order"] = base["slice_order"][:k]
        cfg["n_cells_per_slice"] = base["n_cells_per_slice"][:k]
        cfg["out_dir"] = str(out)
        out.mkdir(parents=True, exist_ok=True)
        config_path = out / "config.json"
        config_path.write_text(json.dumps(cfg, indent=2) + "\n")

        row = dict.fromkeys(COLS, "")
        row.update(method="GPSA", dataset=f"spots_{args.axis}", num_slices=k,
                   slice_range=f"0-{k - 1}", n_obs=sum(cfg["n_cells_per_slice"]),
                   input=cfg["input"], output=str(result_path), config=str(config_path),
                   device="cuda", gpu_model=torch.cuda.get_device_name(0),
                   status="failed", returncode=1)
        torch.cuda.empty_cache()
        try:
            sampler = PeakSampler(track_gpu=True)
            monitor = AlignmentPhaseMonitor(formal._run_gpsa, sampler)
            monitor.run(formal.run_gpsa, cfg, overwrite=args.overwrite, resume=False)
            if not monitor.finished:
                raise RuntimeError("GPSA returned before the measured training phase completed")
            peak = sampler.results()
            meta_path = out / "gpsa_3d_reconstruction" / "meta.json"
            meta = json.loads(meta_path.read_text())
            row.update(status="completed", error="", returncode=0,
                       genes_used_n=meta["genes_used_n"],
                       reference_slice_idx=meta["reference_slice_idx"],
                       epochs_run=meta["epochs_run"],
                       align_time_min=monitor.elapsed_min,
                       measurement_scope="model_init_to_aligned_coords_before_write",
                       cpu_peak_mb=peak.cpu_peak_mb, gpu_peak_mb=peak.gpu_peak_mb)
            print(f"k={k}: completed, {row['genes_used_n']} genes, alignment={row['align_time_min']:.1f} min, "
                  f"CPU peak={row['cpu_peak_mb']:.0f} MB, GPU peak={row['gpu_peak_mb']:.0f} MB", flush=True)
        except Exception as exc:
            oom = isinstance(exc, (MemoryError, torch.cuda.OutOfMemoryError)) or "out of memory" in str(exc).lower()
            row.update(status="oom" if oom else "failed", error_type=type(exc).__name__,
                       error=f"{type(exc).__name__}: {exc}"[:1000])
            print(f"k={k}: FAILED: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            traceback.print_exc()
        by_k[k] = row
        write_csv(csv_path, [by_k[key] for key in sorted(by_k)])
        gc.collect()
        torch.cuda.empty_cache()

    print(f"Wrote {csv_path}", flush=True)
    failed = [k for k in range(args.min_slices, args.max_slices + 1)
              if by_k[k]["status"] != "completed"]
    if failed:
        raise SystemExit(f"GPSA Spot {args.axis} failed at k={failed}; see {csv_path}")

if __name__ == "__main__":
    main()
