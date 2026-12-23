#!/usr/bin/env python3
"""Reconstruct serial sections with PASTE, PASTE2 or GPSA. Use configure before run."""

from __future__ import annotations

import argparse
import contextlib
import datetime as _dt
import json
import math
import os
import random
import re
import shlex
import shutil
import sys
import time
import traceback
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

SCRIPT_VERSION = "1.1.0"
SCRIPT_PATH = Path(__file__).resolve()

METHODS = ("paste", "paste2", "gpsa")
PAIRWISE_METHODS = ("paste", "paste2")
METHOD_LABEL = {"paste": "PASTE", "paste2": "PASTE2", "gpsa": "GPSA"}

PASTE3_GIT = "git+https://github.com/raphael-group/paste3.git@b1f3f844275f7f3fe53e3d9d29880076d1796a04"

BENCHMARK_PARAMS: Dict[str, Dict[str, Any]] = {
    "paste": dict(alpha=0.1, exp_dissim_metric="kl", norm=False, numItermax=200, use_gpu=True,
                  emd_max_iter=None),
    "paste2": dict(alpha=0.1, exp_dissim_metric="kl", norm=False, overlap_fraction=0.7,
                   maxIter=100, use_gpu=True, emd_max_iter=None),
    "gpsa": dict(
        n_genes_keep=10,
        r2_threshold=0.0,
        n_neighbors=2,
        ref_slice_idx=None,
        use_existing_hvgs=False,
        exclude_constant_genes=True,
        m_G=100,
        m_X_per_view=100,
        n_epochs=5000,
        lr=1e-2,
        n_mc_samples=5,
        max_coord=10.0,
        standardize=True,
        use_float64=False,
        print_every=50,
        checkpoint_every=250,
    ),
}
_GPSA_NON_MODEL_KEYS = ("print_every", "checkpoint_every")

PI_DIR_NAME = {"paste": "pairwise_pis_PASTE_3D_Reconstruction",
               "paste2": "pairwise_pis_PASTE2_3D_Reconstruction"}
H5AD_NAME = {"paste": "paste_3d.h5ad", "paste2": "paste2_3d.h5ad", "gpsa": "gpsa_3d.h5ad"}
CSV_NAME = {m: f"{m}_aligned_coords.csv.gz" for m in METHODS}
ALIGNED_KEY = {"paste": "spatial", "paste2": "spatial", "gpsa": "gpsa_3d"}
GPSA_DIR_NAME = "gpsa_3d_reconstruction"
FIG_DIR_NAME = "figures_3d"
UNIFORM_TOL = 1e-3

DOMAIN_PALETTE = {"0": "#a4bcda", "1": "#f4ed27", "2": "#e76f5a", "3": "#40ecd4",
                  "4": "#aad466", "5": "#a62098", "6": "#f9973f"}
VIEW = dict(elev=18, azim=-65, roll=0, z_scale=6.0, point_size=1.4, alpha=0.85,
            box_aspect=(1.0, 1.0, 1.4), figsize=(6.5, 6.0), dpi=220)


def log(msg: str) -> None:
    print(f"[{_dt.datetime.now():%Y-%m-%d %H:%M:%S}] {msg}", flush=True)


class _Die(SystemExit):
    """SystemExit that keeps its message (so GPSA can record why it stopped)."""

    def __init__(self, msg: str, code: int = 2):
        super().__init__(code)
        self.msg = msg


def die(msg: str, code: int = 2) -> None:
    print(f"\nERROR: {msg}\n", file=sys.stderr, flush=True)
    raise _Die(msg, code)


def _slurm_user() -> str:
    if os.environ.get("USER"):
        return os.environ["USER"]
    try:
        import getpass
        return getpass.getuser()
    except Exception:  # noqa: BLE001
        return ""


def _live_job_ids() -> Optional[set]:
    """Parent job ids of this user still in squeue; None when squeue is missing or fails."""
    if not shutil.which("squeue"):
        return None
    import subprocess
    try:
        r = subprocess.run(["squeue", "-h", "-u", _slurm_user(), "-o", "%i"], capture_output=True,
                           text=True, timeout=60)
    except Exception:  # noqa: BLE001
        return None
    if r.returncode != 0:
        return None
    return {x.split("_")[0] for x in r.stdout.split()}

@contextlib.contextmanager


def _atomic_tmp(path: Path, suffix: str = ".tmp") -> Iterator[Path]:
    """Yield a temp path next to `path`; move it into place on success, delete it on failure."""
    tmp = _tmp_path(path, suffix)
    try:
        yield tmp
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _natural_key(s: Any) -> List[Any]:
    return [(0, int(t)) if t.isdigit() else (1, t.lower()) for t in re.split(r"(\d+)", str(s)) if t != ""]

_NUM_RE = re.compile(r"(?:(?<![A-Za-z0-9.])[-+])?\d+(?:\.\d+)?")


def _last_number(s: Any) -> Optional[float]:
    found = _NUM_RE.findall(str(s))
    if not found:
        return None
    try:
        return float(found[-1])
    except ValueError:
        return None


def _parse_index_list(text: str) -> List[int]:
    """'0,3,5-7' -> [0, 3, 5, 6, 7]"""
    out: List[int] = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _tmp_path(path: Path, suffix: str = ".tmp") -> Path:
    return path.with_name(f"{path.name}.{os.getpid()}{suffix}")


def _write_text_atomic(path: Path, text: str) -> None:
    with _atomic_tmp(path) as tmp:
        with open(tmp, "w", newline="\n", encoding="utf-8") as f:
            f.write(text)


def _json_default(o: Any) -> Any:
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    return str(o)


def _dumps(obj: Any) -> str:
    return json.dumps(obj, indent=2, default=_json_default)


def _jsonable(obj: Any) -> Any:
    """Round-trip through JSON so comparisons with stored metadata are exact."""
    return json.loads(json.dumps(obj, default=_json_default))


def _to_dense_float(X: Any) -> np.ndarray:
    """Dense float matrix (keeps float32 if it already is)."""
    try:
        import scipy.sparse as sp
        if sp.issparse(X):
            X = X.toarray()
    except ImportError:
        pass
    X = np.asarray(X)
    if not np.issubdtype(X.dtype, np.floating):
        X = X.astype(np.float32)
    return X


def _matrix_scan(X: Any, rows: Optional[np.ndarray] = None, chunk: int = 20000) -> Dict[str, Any]:
    """Stream a (possibly backed or sparse) matrix in row chunks.

    Returns min / max over finite values, the number of non-finite values,
    nnz (sparse) and itemsize. `rows` is a boolean mask of rows to include.
    """
    import scipy.sparse as sp
    n = X.shape[0]
    dt = getattr(X, "dtype", None)
    if dt is not None and not sp.issparse(X) and type(X).__name__ not in ("SparseDataset", "_CSRDataset",
                                                                          "_CSCDataset"):
        chunk = max(256, min(chunk, int(2.5e8 // max(1, X.shape[1] * np.dtype(dt).itemsize))))
    lo, hi, bad, nnz, implicit_zero, dense, itemsize = np.inf, -np.inf, 0, 0, False, True, 4
    n_rows = 0
    for start in range(0, n, chunk):
        stop = min(n, start + chunk)
        if rows is not None and not rows[start:stop].any():
            continue
        blk = X[start:stop]
        if rows is not None:
            sel = np.where(rows[start:stop])[0]
            blk = blk[sel]
        n_rows += blk.shape[0]
        if sp.issparse(blk):
            dense = False
            d = blk.data
            nnz += int(blk.nnz)
            if blk.nnz < blk.shape[0] * blk.shape[1]:
                implicit_zero = True
        else:
            d = np.asarray(blk)
        itemsize = int(np.dtype(d.dtype).itemsize) if d.dtype.kind in "fiub" else 8
        if d.size == 0:
            continue
        if d.dtype.kind in "iub":
            lo, hi = min(lo, float(d.min())), max(hi, float(d.max()))
            continue
        fin = np.isfinite(d)
        nfin = int(fin.sum())
        bad += int(d.size - nfin)
        if nfin == d.size:
            lo, hi = min(lo, float(d.min())), max(hi, float(d.max()))
        elif nfin:
            lo = min(lo, float(np.min(d, where=fin, initial=np.inf)))
            hi = max(hi, float(np.max(d, where=fin, initial=-np.inf)))
    if implicit_zero:
        lo, hi = min(lo, 0.0), max(hi, 0.0)
    if lo == np.inf:
        lo = hi = 0.0
    return {"min": lo, "max": hi, "nonfinite": bad, "dense": dense, "nnz": nnz, "itemsize": itemsize,
            "n_rows": n_rows, "n_cols": int(X.shape[1])}


def _torch_load(path: Path, map_location: str = "cpu") -> Any:
    import torch
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _patch_torch_cholesky(torch: Any) -> None:
    """gpsa 0.8 calls torch.cholesky, which newer torch versions may drop."""
    if not hasattr(torch, "cholesky"):
        def _chol(A, upper=False, out=None):  # noqa: ARG001
            return torch.linalg.cholesky(A, upper=upper)
        torch.cholesky = _chol


def _sanitize_for_write(adata: Any) -> None:
    """Object columns with mixed types break write_h5ad; store them as str."""
    for df in (adata.obs, adata.var):
        for c in df.columns:
            if df[c].dtype == object:
                df[c] = df[c].astype(str)


def _write_h5ad_atomic(adata: Any, path: Path) -> None:
    _sanitize_for_write(adata)
    tmp = path.with_name(f"{path.stem}.{os.getpid()}.tmp.h5ad")
    try:
        adata.write_h5ad(tmp, compression="gzip")
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink()
        raise


def _eager_bytes(path: str) -> int:
    """Bytes anndata loads in full even in backed mode (layers, obsm, obsp, varm, varp, uns)."""
    total = 0
    try:
        import h5py
        with h5py.File(path, "r") as f:
            for g in ("layers", "obsm", "obsp", "varm", "varp", "uns"):
                if g not in f or not isinstance(f[g], h5py.Group):
                    continue
                sizes: List[int] = []
                f[g].visititems(lambda _n, o: sizes.append(int(o.size) * int(o.dtype.itemsize))
                                if isinstance(o, h5py.Dataset) else None)
                total += sum(sizes)
    except Exception:  # noqa: BLE001
        return 0
    return total


def _group_nunique(values: Any, keys: np.ndarray) -> pd.Series:
    """nunique of `values` per key, ignoring the (possibly duplicated) obs index."""
    return pd.Series(np.asarray(values)).groupby(np.asarray(keys)).nunique(dropna=False)


def _is_indicator(s: pd.Series) -> bool:
    """0/1 (one-hot style) integer or bool column."""
    if not (pd.api.types.is_integer_dtype(s) or pd.api.types.is_bool_dtype(s)):
        return False
    return set(pd.unique(s.dropna())) <= {0, 1, True, False}


def _is_float_key(col: pd.Series) -> bool:
    if isinstance(col.dtype, pd.CategoricalDtype):
        return col.cat.categories.dtype.kind == "f"
    return pd.api.types.is_float_dtype(col)


def _gb(nbytes: float) -> float:
    return float(nbytes) / 1e9


def _parse_subset(items: Optional[Sequence[str]]) -> Optional[Dict[str, List[str]]]:
    if not items:
        return None
    out: Dict[str, List[str]] = {}
    for it in items:
        if "=" not in it:
            die(f"--subset expects KEY=VALUE[,VALUE2], got {it!r}")
        k, v = it.split("=", 1)
        out.setdefault(k.strip(), []).extend([x.strip() for x in v.split(",") if x.strip() != ""])
    return out


def _subset_mask(obs: pd.DataFrame, subset: Optional[Dict[str, List[str]]]) -> np.ndarray:
    mask = np.ones(obs.shape[0], dtype=bool)
    if not subset:
        return mask
    for k, vals in subset.items():
        if k not in obs.columns:
            die(f"--subset column {k!r} is not in .obs")
        col = obs[k].astype(str)
        m = col.isin([str(v) for v in vals]).to_numpy()
        if not m.any():
            die(f"--subset {k}={vals} selects no cells; values of {k!r}: "
                f"{sorted(pd.unique(col))[:30]}")
        mask &= m
    return mask

_X_COL = re.compile(r"(^|[_\s.])x($|[_\s.])", re.I)
_Y_COL = re.compile(r"(^|[_\s.])y($|[_\s.])", re.I)


def _xy_from_obsm_or_obs(obsm: Any, obs: pd.DataFrame, spatial_key: Optional[str],
                         spatial_cols: Optional[Sequence[str]]) -> Tuple[np.ndarray, str]:
    """Return (n, 2) coordinates and a description of where they came from."""
    key = spatial_key if spatial_key and str(spatial_key).lower() != "none" else None
    ob = obsm[key] if key and key in obsm.keys() else None
    if spatial_cols and all(c in obs.columns for c in spatial_cols) and not (
            isinstance(ob, pd.DataFrame) and all(c in ob.columns for c in spatial_cols)):
        xy = obs[list(spatial_cols)].to_numpy()
        src = f"obs[{list(spatial_cols)}]"
    elif ob is not None:
        if isinstance(ob, pd.DataFrame):
            cols_avail = [str(c) for c in ob.columns]
            if spatial_cols:
                cols = list(spatial_cols)
            elif {"X", "Y"} <= set(cols_avail):
                cols = ["X", "Y"]
            elif {"x", "y"} <= set(cols_avail):
                cols = ["x", "y"]
            else:
                xc = [c for c in cols_avail if _X_COL.search(c)]
                yc = [c for c in cols_avail if _Y_COL.search(c)]
                cols = [xc[0], yc[0]] if xc and yc else cols_avail[:2]
            missing = [c for c in cols if c not in cols_avail]
            if missing:
                die(f"obsm[{key!r}] has no columns {missing}; columns are {cols_avail}")
            xy = ob[cols].to_numpy()
            src = f"obsm[{key!r}][{cols}]"
        else:
            arr = np.asarray(ob)
            if arr.ndim != 2 or arr.shape[1] < 2:
                die(f"obsm[{key!r}] must be (n, >=2); got shape {arr.shape}")
            if spatial_cols:
                try:
                    idx = [int(c) for c in spatial_cols]
                except ValueError:
                    die(f"obsm[{key!r}] is an array and {list(spatial_cols)} are not obs columns. "
                        f"Give column numbers (e.g. --spatial-cols 0,1), or obs column names.")
                xy = arr[:, idx]
                src = f"obsm[{key!r}][:, {idx}]"
            else:
                xy = arr[:, :2]
                src = f"obsm[{key!r}][:, :2]" + (f" (of {arr.shape[1]} columns)" if arr.shape[1] > 2 else "")
    else:
        die(f"Could not find coordinates: obsm has {list(obsm.keys())}; "
            f"pass --spatial-key KEY, or --spatial-cols X_COL,Y_COL (two obs columns).")
    xy = np.asarray(xy)
    if xy.ndim != 2 or xy.shape[1] != 2:
        die(f"Coordinates from {src} must have 2 columns; got shape {xy.shape}")
    if not np.issubdtype(xy.dtype, np.floating):
        xy = xy.astype(np.float64)
    return xy, src


def _slice_ids_for_cells(cfg: Dict[str, Any], obs: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    """Return (mask of cells used, z index for those cells)."""
    mask = _subset_mask(obs, cfg.get("subset")) & obs[cfg["slice_key"]].notna().to_numpy()
    keys = obs[cfg["slice_key"]].astype(str).to_numpy()
    lookup = {sid: i for i, sid in enumerate(cfg["slice_order"])}
    z = np.array([lookup.get(k, -1) for k in keys], dtype=np.int64)
    mask &= z >= 0
    return mask, z[mask]


def _open_backed(path: str) -> Any:
    import anndata as ad
    return ad.read_h5ad(path, backed="r")


def _close(adata: Any) -> None:
    try:
        if getattr(adata, "isbacked", False):
            adata.file.close()
    except Exception:  # noqa: BLE001
        pass


def _expr_matrix(adata: Any, use_raw: bool, layer: Optional[str]) -> Any:
    if use_raw:
        if adata.raw is None:
            die("--use-raw was given but the file has no .raw")
        return adata.raw.X
    if layer:
        return adata.layers[layer]
    return adata.X


def load_slices(cfg: Dict[str, Any], which: Optional[Sequence[int]] = None) -> List[Any]:
    """Load the slices (in stack order) as separate in-memory AnnData objects."""
    path = cfg["input"]
    if not Path(path).exists():
        die(f"Input file not found: {path}")
    st = Path(path).stat()
    if cfg.get("input_size") and st.st_size != cfg["input_size"]:
        log(f"WARNING: {path} changed size since `configure` ({cfg['input_size']} -> {st.st_size} bytes).")
    adata = _open_backed(path)
    try:
        obs = adata.obs
        mask_sub = _subset_mask(obs, cfg.get("subset")) & obs[cfg["slice_key"]].notna().to_numpy()
        keys = obs[cfg["slice_key"]].astype(str).to_numpy()
        order = cfg["slice_order"]
        idxs = list(range(len(order))) if which is None else list(which)
        expected = cfg.get("n_cells_per_slice")
        slices = []
        for i in idxs:
            sid = order[i]
            rows = np.where(mask_sub & (keys == sid))[0]
            if len(rows) == 0:
                die(f"Slice {sid!r} (z={i}) has no cells in {path}")
            if expected and int(expected[i]) != len(rows):
                die(f"Slice {sid!r} now has {len(rows)} cells but had {expected[i]} at `configure` time. "
                    f"The input changed: rerun `configure` with a new --out-dir.")
            s = adata[rows].to_memory()
            if cfg.get("use_raw"):
                if s.raw is None:
                    die("--use-raw was given but the file has no .raw")
                s = s.raw.to_adata()
            elif cfg.get("layer"):
                s.X = s.layers[cfg["layer"]]
            for k in list(s.layers.keys()):
                del s.layers[k]
            for k in list(s.obsp.keys()):
                del s.obsp[k]
            if s.raw is not None:
                s.raw = None
            if not s.var_names.is_unique:
                s.var_names_make_unique()
            xy, _ = _xy_from_obsm_or_obs(s.obsm, s.obs, cfg.get("spatial_key"), cfg.get("spatial_cols"))
            s.obsm["spatial"] = xy
            s.obs["recon_z_index"] = np.int64(i)
            slices.append(s)
    finally:
        _close(adata)
    return slices


def _subsample_idx(n: int, max_cells: Optional[int], seed: int, z: int) -> Optional[np.ndarray]:
    """Deterministic per-slice subsample (same answer in every job and numpy version)."""
    if not max_cells or n <= int(max_cells):
        return None
    rng = np.random.default_rng([int(seed), int(z)])
    return np.sort(rng.choice(n, size=int(max_cells), replace=False))


def out_dir_of(cfg: Dict[str, Any]) -> Path:
    return Path(cfg["out_dir"])


def pi_dir_of(cfg: Dict[str, Any], method: str) -> Path:
    return out_dir_of(cfg) / PI_DIR_NAME[method]


def load_config(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        die(f"Config not found: {p}. Run `configure` first.")
    with open(p, encoding="utf-8") as f:
        cfg = json.load(f)
    cfg["_config_path"] = str(p.resolve())
    return cfg


def n_pairs_of(cfg: Dict[str, Any]) -> int:
    return len(cfg["slice_order"]) - 1


def _methods_arg(cfg: Dict[str, Any], text: Optional[str]) -> List[str]:
    """Methods to act on: --methods if given (must have been validated by configure), else config."""
    allowed = list(cfg.get("methods") or METHODS)
    if not text:
        return allowed
    methods = [m.strip() for m in text.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        die(f"unknown methods {bad}; choose from {list(METHODS)}")
    extra = [m for m in methods if m not in allowed]
    if extra:
        die(f"methods {extra} were not validated by `configure` (configured: {allowed}). "
            f"Configure a new --out-dir with --methods including them.")
    return methods


def _require_method(cfg: Dict[str, Any], method: str) -> None:
    if method not in (cfg.get("methods") or METHODS):
        die(f"{METHOD_LABEL[method]} was not in configure --methods {cfg.get('methods')}; "
            f"configure a new --out-dir that includes it.")


def _paste_eff_sizes(cfg: Dict[str, Any]) -> List[int]:
    cap = cfg.get("paste_max_cells_per_slice")
    return [min(int(n), int(cap)) if cap else int(n) for n in cfg["n_cells_per_slice"]]


def _data_fingerprint(cfg: Dict[str, Any]) -> Dict[str, Any]:
    return _jsonable({k: cfg.get(k) for k in ("input", "input_size", "subset", "slice_key", "layer", "use_raw",
                                               "spatial_source")})


def _pair_fingerprint(cfg: Dict[str, Any], method: str, i: int) -> Dict[str, Any]:
    eff = _paste_eff_sizes(cfg)
    cap = cfg.get("paste_max_cells_per_slice")
    return _jsonable({"data": _data_fingerprint(cfg), "slice_ids": cfg["slice_order"][i:i + 2],
                      "n_cells": [eff[i], eff[i + 1]], "params": cfg["params"][method],
                      "paste_max_cells_per_slice": cap, "seed": cfg["seed"] if cap else None})


def _gpsa_fingerprint(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = {k: v for k, v in cfg["params"]["gpsa"].items() if k not in _GPSA_NON_MODEL_KEYS}
    return _jsonable({"data": _data_fingerprint(cfg), "slice_order": cfg["slice_order"], "params": p,
                      "gpsa_max_cells_per_slice": cfg.get("gpsa_max_cells_per_slice"), "seed": cfg["seed"]})


def _output_fingerprint(cfg: Dict[str, Any], method: str) -> Dict[str, Any]:
    if method == "gpsa":
        return _gpsa_fingerprint(cfg)
    cap = cfg.get("paste_max_cells_per_slice")
    return _jsonable({"data": _data_fingerprint(cfg), "slice_order": cfg["slice_order"],
                      "params": cfg["params"][method], "paste_max_cells_per_slice": cap,
                      "seed": cfg["seed"] if cap else None})


def _output_current(cfg: Dict[str, Any], method: str) -> Optional[bool]:
    """None if OUT/<method>_3d.h5ad is missing; else whether it was made with this config."""
    path = out_dir_of(cfg) / H5AD_NAME[method]
    if not path.exists():
        return None
    try:
        a = _open_backed(str(path))
        try:
            info = json.loads(a.uns["recon3d"]) if "recon3d" in a.uns else {}
        finally:
            _close(a)
    except Exception:  # noqa: BLE001
        return False
    return info.get("fingerprint") == _output_fingerprint(cfg, method)

_SLICE_STRONG_HINT = re.compile(r"slice|section|serial|plane", re.I)
_SLICE_NAME_HINT = re.compile(r"library|puck|fov|chip|capture|tissue|image|batch|sample|slide|z$|^z_|bregma|"
                              r"position|orig\.ident", re.I)
_LABEL_HINTS = ["domain", "region", "layer", "annot", "cell_?type", "cluster", "label", "class", "leiden", "louvain"]
_LABEL_RE = re.compile("|".join(_LABEL_HINTS), re.I)
_SPECIMEN_HINT = re.compile(r"sample|donor|mouse|animal|specimen|subject|individual|replicate|patient|batch|"
                            r"library|monkey|human|(?<![a-z])(?:rat|brain)(?![a-z])", re.I)


def _is_categorical_like(s: pd.Series, nu: int) -> bool:
    return (isinstance(s.dtype, pd.CategoricalDtype) or pd.api.types.is_string_dtype(s)
            or pd.api.types.is_object_dtype(s) or pd.api.types.is_bool_dtype(s)
            or pd.api.types.is_integer_dtype(s) or (pd.api.types.is_float_dtype(s) and nu <= 500))


def _candidate_slice_keys(obs: pd.DataFrame) -> List[str]:
    n = obs.shape[0]
    cands = []
    for c in obs.columns:
        nu = obs[c].nunique(dropna=True)
        if nu < 2 or nu > 1000 or n / max(nu, 1) < 20:
            continue
        if not _is_categorical_like(obs[c], nu):
            continue
        name = str(c)
        if _SLICE_STRONG_HINT.search(name):
            tier = 0
        elif _LABEL_RE.search(name):
            tier = 3
        elif _SLICE_NAME_HINT.search(name):
            tier = 1
        else:
            tier = 2
        if tier == 1 and _is_indicator(obs[c]):
            tier = 4
        elif tier >= 2 and (nu < 3 or pd.api.types.is_float_dtype(obs[c]) or _is_indicator(obs[c])):
            continue
        cands.append(((tier, -nu), name))
    return [c for _, c in sorted(cands)]


def _guess_label_key(obs: pd.DataFrame, exclude: Optional[str] = None) -> Optional[str]:
    for hint in _LABEL_HINTS:
        for c in obs.columns:
            if str(c) == exclude:
                continue
            if re.search(hint, str(c), re.I) and 1 < obs[c].nunique() <= 60 and not _is_indicator(obs[c]):
                return str(c)
    return None


def _orders_for(obs: pd.DataFrame, slice_key: str) -> Dict[str, List[str]]:
    col = obs[slice_key]
    valid = col.notna().to_numpy()
    keys = col.astype(str).to_numpy()
    appearance = [str(x) for x in pd.unique(keys[valid])]
    v = pd.to_numeric(pd.Series(appearance), errors="coerce")
    if v.notna().all() and v.is_unique:
        natural = [appearance[i] for i in np.argsort(v.to_numpy(), kind="stable")]
    else:
        natural = sorted(appearance, key=_natural_key)
    orders = {"appearance": appearance, "natural": natural}
    if isinstance(col.dtype, pd.CategoricalDtype):
        codes = col.cat.codes.to_numpy()
        ok = codes >= 0
        first = pd.Series(keys[ok]).groupby(codes[ok]).first()
        orders["categories"] = [str(x) for x in first.to_numpy()]
    nums = {s: _last_number(s) for s in appearance}
    if all(x is not None for x in nums.values()) and len(set(nums.values())) == len(nums):
        orders["name-number"] = sorted(appearance, key=lambda s: nums[s])
    return orders


def _mixed_specimen_cols(obs: pd.DataFrame, slice_key: str, order: Sequence[str]) -> List[Tuple[str, List[str]]]:
    """Specimen-like columns that take several values inside one slice."""
    col = obs[slice_key]
    valid = col.notna().to_numpy()
    keys = col.astype(str).to_numpy()[valid]
    out = []
    for c in obs.columns:
        if str(c) == slice_key or not _SPECIMEN_HINT.search(str(c)) or _LABEL_RE.search(str(c)):
            continue
        nu = obs[c].nunique(dropna=True)
        if not 2 <= nu <= 500:
            continue
        per = _group_nunique(obs[c].to_numpy()[valid], keys)
        mixed = [s for s in order if per.get(s, 0) > 1]
        if mixed:
            out.append((str(c), mixed))
    return out


def cmd_inspect(args: argparse.Namespace) -> None:
    path = Path(args.input)
    if not path.exists():
        die(f"Input file not found: {path}")
    log(f"Reading {path} (backed mode) ...")
    adata = _open_backed(str(path))
    try:
        _inspect(adata, path, args)
    finally:
        _close(adata)


def _print_matrix_sample(name: str, X: Any, n_s: int) -> None:
    try:
        Xs = X[:n_s]
        Xd = _to_dense_float(Xs)
        frac_int = float(np.mean(np.isclose(Xd, np.round(Xd)))) if np.isfinite(Xd).all() else float("nan")
        nonfin = int((~np.isfinite(Xd)).sum())
        print(f"{name}: type={type(Xs).__name__} dtype={Xd.dtype} min={np.nanmin(Xd):.4g} max={np.nanmax(Xd):.4g} "
              f"zeros={np.mean(Xd == 0):.1%} integer-valued={frac_int:.1%} non-finite={nonfin} "
              f"cells with zero total={int((np.nansum(Xd, 1) == 0).sum())}/{Xd.shape[0]}")
        if nonfin:
            print("  !! NaN/inf values: PASTE/PASTE2 cannot use this matrix.")
        if np.nanmin(Xd) < 0:
            print("  !! negative values (looks scaled): PASTE/PASTE2 need counts or log-normalised data.")
        elif frac_int > 0.99:
            print("  looks like raw counts (fine for the PASTE/PASTE2 KL cost).")
        else:
            print("  looks normalised / log-transformed (fine for the PASTE/PASTE2 KL cost).")
    except Exception as e:  # noqa: BLE001
        print(f"{name}: could not read a sample ({e})")


def _inspect(adata: Any, path: Path, args: argparse.Namespace) -> None:
    obs = adata.obs
    print("\n=== FILE ===")
    print(f"path   : {path.resolve()}")
    print(f"size   : {path.stat().st_size / 1e9:.2f} GB")
    print(f"shape  : {adata.n_obs:,} cells x {adata.n_vars:,} genes")
    print(f"genes  : {list(adata.var_names[:12])}{' ...' if adata.n_vars > 12 else ''}")
    if not adata.var_names.is_unique:
        print(f"  !! {int(adata.var_names.duplicated().sum())} duplicated gene names (they will be made unique)")

    print("\n=== .obs COLUMNS ===")
    print(f"{'column':32s} {'dtype':10s} {'n_unique':>9s} {'n_NaN':>7s}  examples")
    indicators = []
    for c in obs.columns:
        if _is_indicator(obs[c]):
            indicators.append(str(c))
            continue
        nu = obs[c].nunique(dropna=True)
        ex = [str(x) for x in pd.unique(obs[c].astype(str))[:4]]
        print(f"{str(c)[:32]:32s} {str(obs[c].dtype)[:10]:10s} {nu:9d} {int(obs[c].isna().sum()):7d}  {ex}")
    if indicators:
        print(f"(+ {len(indicators)} 0/1 indicator columns not shown: {indicators[:8]}"
              f"{' ...' if len(indicators) > 8 else ''})")

    print("\n=== .obsm ===")
    for k in adata.obsm.keys():
        v = adata.obsm[k]
        if isinstance(v, pd.DataFrame):
            print(f"{k:24s} DataFrame {v.shape}  columns={list(v.columns)[:6]}")
        else:
            arr = np.asarray(v)
            print(f"{k:24s} {type(v).__name__} {arr.shape}  first row={arr[0][:4] if arr.ndim == 2 else arr[:4]}")
    print("\n=== layers / .raw ===")
    print("layers: " + (str(list(adata.layers.keys())) if len(adata.layers.keys()) else "(none)"))
    if adata.raw is not None:
        print(f".raw  : {adata.raw.shape[0]:,} x {adata.raw.shape[1]:,} genes (use with --use-raw)")
    else:
        print(".raw  : (none)")

    n_s = min(5000, adata.n_obs)
    print(f"\n=== EXPRESSION (first {n_s} cells) ===")
    _print_matrix_sample(".X", adata.X, n_s)
    for lk in list(adata.layers.keys())[:5]:
        _print_matrix_sample(f"layer {lk!r}", adata.layers[lk], n_s)
    if adata.raw is not None:
        _print_matrix_sample(".raw.X", adata.raw.X, n_s)

    if args.slice_key and args.slice_key not in obs.columns:
        die(f"--slice-key {args.slice_key!r} is not in .obs")
    keys = [args.slice_key] if args.slice_key else _candidate_slice_keys(obs)
    print("\n=== SLICE KEY CANDIDATES ===")
    if not keys:
        print("No obvious slice column. Look at the .obs table above.")
    first_orders: Dict[str, List[str]] = {}
    for n_k, sk in enumerate(keys[:3]):
        col = obs[sk]
        orders = _orders_for(obs, sk)
        if n_k == 0:
            first_orders = orders
        valid = col.notna().to_numpy()
        counts = pd.Series(col.astype(str).to_numpy()[valid]).value_counts()
        print(f"\n--- {sk!r}: {len(orders['appearance'])} slices; cells per slice "
              f"min={counts.min()} median={int(counts.median())} max={counts.max()}")
        n_na = int((~valid).sum())
        if n_na:
            print(f"  note: {n_na} cells have no {sk!r} value; they are left out.")
        if _is_float_key(col):
            print(f"  !! {sk!r} is float-valued; convert it to str or int first (its text form differs "
                  f"across pandas versions).")
        for name, order in orders.items():
            same = " (same as appearance)" if name != "appearance" and order == orders["appearance"] else ""
            shown = order if len(order) <= 40 else order[:20] + ["..."] + order[-5:]
            print(f"  order '{name}'{same}: {shown}")
        if len({tuple(v) for v in orders.values()}) > 1:
            print("  !! the candidate orders DISAGREE: confirm the physical order of the sections with "
                  "--slice-order by-key or list.")
        for c, mixed in _mixed_specimen_cols(obs, sk, orders["appearance"]):
            print(f"  !! {c!r} takes several values inside slices {mixed[:5]}: these slices may mix specimens. "
                  f"Reconstruct each specimen separately with --subset {c}=VALUE.")
        g_keys = col.astype(str).to_numpy()[valid]
        for c in obs.columns:
            if c == sk:
                continue
            try:
                per = _group_nunique(obs[c].to_numpy()[valid], g_keys)
            except Exception:  # noqa: BLE001
                continue
            if not (per <= 1).all():
                continue
            nu = obs[c].nunique(dropna=True)
            if nu < 2:
                continue
            if pd.api.types.is_numeric_dtype(obs[c]) and nu > 2 and not _is_indicator(obs[c]):
                vals = pd.Series(obs[c].to_numpy()[valid]).groupby(g_keys).first()
                print(f"  numeric slice-level column {c!r} (possible z / position -> --slice-order by-key "
                      f"--order-key {c}): {dict(list(sorted(vals.items(), key=lambda kv: kv[1]))[:8])}"
                      f"{' ...' if len(vals) > 8 else ''}")
            elif nu < len(orders["appearance"]) and not _is_indicator(obs[c]):
                firsts = pd.Series(obs[c].astype(str).to_numpy()[valid]).groupby(g_keys).first()
                vc = {str(k): int(v) for k, v in firsts.value_counts().items()}
                print(f"  grouping column {c!r} ({nu} values; slices per value {vc}): if these are "
                      f"different specimens, run each separately with --subset {c}=VALUE")
    sk = keys[0] if keys else "SLICE_KEY"
    lab = _guess_label_key(obs, exclude=sk)
    print("\n=== NEXT ===")
    agree = bool(first_orders) and len({tuple(v) for v in first_orders.values()}) == 1
    order_arg = "appearance" if agree else "<CHOOSE>"
    if agree:
        print("All candidate orders agree; 'appearance' (file order) is what the motor cortex run used.")
    else:
        print("Candidate orders disagree: choose the one that matches the physical order of the sections.")
    print(f"  python {SCRIPT_PATH.name} configure --input {shlex.quote(str(path.resolve()))} --out-dir OUT \\\n"
          f"      --slice-key {sk} --slice-order {order_arg}" + (f" --label-key {lab}" if lab else ""))


def _resolve_order(args: argparse.Namespace, obs: pd.DataFrame, slice_key: str) -> List[str]:
    mode = args.slice_order
    col = obs[slice_key]
    present = [str(x) for x in pd.unique(col.astype(str).to_numpy()[col.notna().to_numpy()])]
    descending_done = False
    if mode in ("appearance", "natural", "categories", "name-number"):
        orders = _orders_for(obs, slice_key)
        if mode not in orders:
            if mode == "categories":
                die(f"{slice_key!r} is not categorical; pick another --slice-order")
            die("could not read a distinct number from every slice name; pick another --slice-order")
        order = orders[mode]
    elif mode == "by-key":
        if not args.order_key or args.order_key not in obs.columns:
            die("--slice-order by-key needs --order-key COLUMN (a numeric obs column)")
        vals = pd.to_numeric(obs[args.order_key], errors="coerce").to_numpy()
        valid = col.notna().to_numpy()
        med = pd.Series(vals[valid]).groupby(col.astype(str).to_numpy()[valid]).median()
        if med.isna().any():
            die(f"--order-key {args.order_key!r} is not numeric for slices {list(med[med.isna()].index)[:5]}")
        if med.duplicated().any():
            die(f"--order-key {args.order_key!r} gives ties between slices; use --slice-order list")
        order = [str(x) for x in med.sort_values(ascending=not args.descending, kind="stable").index]
        descending_done = True
    elif mode == "list":
        if args.slice_order_file:
            text = Path(args.slice_order_file).read_text(encoding="utf-8-sig")
            items = [ln.strip() for ln in text.splitlines() if ln.strip()]
        elif args.slice_order_list:
            items = [x.strip() for x in args.slice_order_list.split(",") if x.strip()]
        else:
            die("--slice-order list needs --slice-order-list A,B,C or --slice-order-file FILE")
        unknown = [x for x in items if x not in present]
        if unknown:
            die(f"slices not found in {slice_key!r}: {unknown[:10]}; present: {present[:30]}")
        if len(set(items)) != len(items):
            die("--slice-order list has duplicates")
        left_out = [x for x in present if x not in items]
        if left_out:
            log(f"NOTE: {len(left_out)} slices are not in the list and are left out: {left_out[:10]}")
        order = items
    else:
        die(f"unknown --slice-order {mode}")
    if args.descending and not descending_done:
        order = order[::-1]
    if args.exclude_slices:
        ex = {x.strip() for x in args.exclude_slices.split(",") if x.strip()}
        unknown = ex - set(order)
        if unknown:
            die(f"--exclude-slices: not found {sorted(unknown)}; present: {order[:30]}")
        order = [s for s in order if s not in ex]
    if args.max_slices:
        order = order[: int(args.max_slices)]
    if len(order) < 2:
        die("need at least 2 slices")
    return order


def _comparable(cfg: Dict[str, Any]) -> Dict[str, Any]:
    skip = {"created", "script_version", "input_mtime", "_config_path", "estimates"}
    return {k: v for k, v in cfg.items() if k not in skip}


def _result_items(out: Path) -> List[Path]:
    names = list(PI_DIR_NAME.values()) + [GPSA_DIR_NAME, FIG_DIR_NAME, "slurm"] + \
        list(H5AD_NAME.values()) + list(CSV_NAME.values())
    return [out / n for n in names if (out / n).exists()]


def _estimates(cfg: Dict[str, Any], scan: Dict[str, Any], n_vars: int, eager: int = 0) -> Dict[str, float]:
    """Rough resource estimates (GB); empirical factors measured on an RTX 4090.

    `eager` = bytes anndata loads in full even in backed mode (layers, obsm, obsp, uns ...);
    every job that opens the input pays it.
    """
    n_cells = cfg["n_cells_per_slice"]
    S = len(n_cells)
    eff_p = _paste_eff_sizes(cfg)
    big = max(eff_p[i] * eff_p[i + 1] for i in range(S - 1))
    item = max(4, int(scan.get("itemsize", 4)))
    if scan.get("dense", True):
        data = sum(n_cells) * n_vars * item
    else:
        frac = scan["nnz"] / max(1, scan["n_rows"] * n_vars)
        data = sum(n_cells) * n_vars * frac * (item + 4) + sum(n_cells) * 8
    dense_slice = max(eff_p) * n_vars * item
    g = cfg["params"]["gpsa"]
    gmax = cfg.get("gpsa_max_cells_per_slice")
    n_gpsa = sum(min(n, gmax) if gmax else n for n in n_cells)
    return {
        "data_in_memory_gb": _gb(data),
        "loaded_in_full_gb": _gb(eager),
        "paste_pair_gpu_gb": _gb(16 * big * 8),
        "paste_pair_host_gb": _gb(10 * big * 8 + 2 * dense_slice + eager),
        "pi_disk_gb_per_method": _gb(sum(eff_p[i] * eff_p[i + 1] * 8 for i in range(S - 1))),
        "stack_ram_gb": _gb(big * 8 + 3 * data + eager),
        "gpsa_gpu_gb": _gb(1.1 * n_gpsa * 27 * g["n_mc_samples"] * g["n_genes_keep"] * g["m_G"]),
        "gpsa_host_gb": _gb(2.5 * data + eager),
        "largest_pair_cells": float(big),
    }


def cmd_configure(args: argparse.Namespace) -> None:
    inp = Path(args.input).resolve()
    if not inp.exists():
        die(f"Input file not found: {inp}")
    out = Path(args.out_dir).resolve()
    log(f"Reading {inp} (backed mode) ...")
    adata = _open_backed(str(inp))
    try:
        cfg, scan = _configure(args, adata, inp, out)
    finally:
        _close(adata)
    _print_plan(cfg, scan)


def _configure(args: argparse.Namespace, adata: Any, inp: Path, out: Path) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    obs = adata.obs
    sk = args.slice_key
    if sk not in obs.columns:
        die(f"--slice-key {sk!r} not in .obs. Columns: {list(obs.columns)}")
    if _is_float_key(obs[sk]):
        die(f"--slice-key {sk!r} is float-valued; its text form differs across pandas versions. "
            f"Write a copy with the column converted to str or int first.")
    if args.label_key and args.label_key not in obs.columns:
        die(f"--label-key {args.label_key!r} not in .obs")
    if args.use_raw and args.layer:
        die("use either --layer or --use-raw, not both")
    if args.layer and args.layer not in adata.layers.keys():
        die(f"--layer {args.layer!r} not in layers {list(adata.layers.keys())}")
    if args.use_raw and adata.raw is None:
        die("--use-raw: the file has no .raw")
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    bad = [m for m in methods if m not in METHODS]
    if bad:
        die(f"unknown --methods {bad}")
    subset = _parse_subset(args.subset)
    mask = _subset_mask(obs, subset)
    n_na = int((mask & obs[sk].isna().to_numpy()).sum())
    if n_na:
        log(f"NOTE: {n_na} cells have no {sk!r} value; they are left out.")
    mask &= obs[sk].notna().to_numpy()
    obs_s = obs[mask]
    spatial_cols = [c.strip() for c in args.spatial_cols.split(",")] if args.spatial_cols else None

    order = _resolve_order(args, obs_s, sk)
    keys_s = obs_s[sk].astype(str).to_numpy()
    n_cells = [int((keys_s == s).sum()) for s in order]

    mixed = _mixed_specimen_cols(obs_s, sk, order)
    if mixed:
        desc = "; ".join(f"{c!r} varies inside slices {sl[:4]}" for c, sl in mixed)
        if not args.allow_mixed_slices:
            die(f"slices may mix specimens: {desc}. Reconstruct each specimen separately with "
                f"--subset COLUMN=VALUE (one --out-dir each). If NONE of these columns is a specimen id, "
                f"pass --allow-mixed-slices.")
        log(f"WARNING: --allow-mixed-slices: {desc}. These cells are reconstructed together.")

    obsm_view = {k: adata.obsm[k] for k in adata.obsm.keys()}
    xy_all, xy_src = _xy_from_obsm_or_obs(obsm_view, obs, args.spatial_key, spatial_cols)
    sub_idx = np.where(mask)[0]
    xy = xy_all[sub_idx]
    in_order = np.isin(keys_s, order)
    bad_xy = ~np.isfinite(xy[in_order]).all(1)
    if bad_xy.any():
        die(f"{int(bad_xy.sum())} cells have non-finite coordinates in {xy_src}. Filter them out first.")
    sd = pd.DataFrame(np.asarray(xy[in_order], dtype=float)).groupby(keys_s[in_order]).std(ddof=0)
    if (sd.max(axis=0) < 1e-12).any():
        die(f"A coordinate column from {xy_src} is constant within every slice (a z column?). "
            f"Choose the x/y columns with --spatial-cols.")

    X = _expr_matrix(adata, args.use_raw, args.layer)
    rows = np.zeros(adata.n_obs, dtype=bool)
    rows[sub_idx[in_order]] = True
    log("Scanning the expression matrix ...")
    scan = _matrix_scan(X, rows)
    var_names = adata.raw.var_names if args.use_raw else adata.var_names
    n_dup = int(var_names.duplicated().sum())
    if n_dup:
        log(f"WARNING: {n_dup} duplicated gene names; they will be made unique (gene-1, ...).")
    src_name = ".raw.X" if args.use_raw else (f"layer {args.layer!r}" if args.layer else ".X")
    if any(m in methods for m in PAIRWISE_METHODS):
        if scan["nonfinite"]:
            die(f"{src_name} has {scan['nonfinite']} NaN/inf values; PASTE/PASTE2 cannot use it. "
                f"Clean the matrix or choose another (--layer NAME / --use-raw).")
        if scan["min"] < 0:
            die(f"{src_name} has negative values (min {scan['min']:.3g}); PASTE/PASTE2 use a KL cost that needs "
                f"non-negative data (counts or log-normalised). Use --layer NAME or --use-raw.")

    params = json.loads(json.dumps(BENCHMARK_PARAMS))
    if args.no_gpu:
        params["paste"]["use_gpu"] = params["paste2"]["use_gpu"] = False
    if args.paste_alpha is not None:
        params["paste"]["alpha"] = params["paste2"]["alpha"] = args.paste_alpha
    if args.paste2_overlap_fraction is not None:
        params["paste2"]["overlap_fraction"] = args.paste2_overlap_fraction
    if args.paste2_max_iter is not None:
        params["paste2"]["maxIter"] = args.paste2_max_iter
    if args.paste_emd_max_iter is not None:
        params["paste"]["emd_max_iter"] = params["paste2"]["emd_max_iter"] = int(args.paste_emd_max_iter)
    g = params["gpsa"]
    if args.gpsa_epochs is not None:
        g["n_epochs"] = args.gpsa_epochs
    if args.gpsa_m is not None:
        g["m_G"] = g["m_X_per_view"] = args.gpsa_m
    if args.gpsa_n_genes is not None:
        g["n_genes_keep"] = args.gpsa_n_genes
    if args.gpsa_r2_threshold is not None:
        g["r2_threshold"] = args.gpsa_r2_threshold
    if args.gpsa_ref_slice_idx is not None:
        if not 0 <= args.gpsa_ref_slice_idx < len(order):
            die(f"--gpsa-ref-slice-idx must be in 0..{len(order) - 1}")
        g["ref_slice_idx"] = args.gpsa_ref_slice_idx
    if args.gpsa_float64:
        g["use_float64"] = True
    if args.gpsa_use_hvgs:
        g["use_existing_hvgs"] = True
    if args.gpsa_checkpoint_every is not None:
        g["checkpoint_every"] = args.gpsa_checkpoint_every

    paste_max = args.paste_max_cells_per_slice or args.max_cells_per_slice
    gpsa_max = args.gpsa_max_cells_per_slice or args.max_cells_per_slice
    if "gpsa" in methods:
        eff_gpsa = [min(n, gpsa_max) if gpsa_max else n for n in n_cells]
        need = max(g["m_G"], g["m_X_per_view"])
        if min(eff_gpsa) < need:
            die(f"GPSA needs at least {need} cells per slice (m_G / m_X_per_view inducing points, "
                f"placed by k-means per slice); the smallest slice has {min(eff_gpsa)}. "
                f"Use --gpsa-m {max(10, min(eff_gpsa) // 2)} (changes the setup) or drop that slice.")
        var_df = adata.raw.var if args.use_raw else adata.var
        if g["use_existing_hvgs"] and "highly_variable" not in var_df.columns:
            die("--gpsa-use-hvgs needs var['highly_variable']")
    if any(m in methods for m in PAIRWISE_METHODS):
        tiny = [s for s, n in zip(order, n_cells) if n < 10]
        if tiny:
            die(f"slices with fewer than 10 cells: {tiny[:10]}; drop them with --exclude-slices")

    mode = args.slice_order + (f" by {args.order_key}" if args.slice_order == "by-key" else "")
    if args.descending:
        mode += " descending"
    cfg: Dict[str, Any] = {
        "script_version": SCRIPT_VERSION,
        "created": _dt.datetime.now().isoformat(timespec="seconds"),
        "input": str(inp),
        "input_size": inp.stat().st_size,
        "input_mtime": inp.stat().st_mtime,
        "out_dir": str(out),
        "slice_key": sk,
        "slice_order_mode": mode,
        "slice_order": order,
        "n_cells_per_slice": n_cells,
        "spatial_key": args.spatial_key,
        "spatial_cols": spatial_cols,
        "spatial_source": xy_src,
        "label_key": args.label_key,
        "layer": args.layer,
        "use_raw": bool(args.use_raw),
        "expression_source": src_name,
        "subset": subset,
        "methods": methods,
        "paste_max_cells_per_slice": paste_max,
        "gpsa_max_cells_per_slice": gpsa_max,
        "seed": args.seed,
        "params": params,
    }
    cfg["estimates"] = _estimates(cfg, scan, int(scan["n_cols"]), _eager_bytes(str(inp)))

    cfg_path = out / "config.json"
    if cfg_path.exists():
        old = load_config(str(cfg_path))
        if _comparable(old) != _comparable(cfg):
            diffs = sorted(k for k in set(_comparable(old)) | set(_comparable(cfg))
                           if _comparable(old).get(k) != _comparable(cfg).get(k))
            if not args.force:
                die(f"{cfg_path} already exists with different settings ({diffs}). Use a NEW --out-dir "
                    f"(recommended), or --force to move the old results to {out}/stale_<time>/.")
            old_ids = set(_submitted_ids(out / "slurm").values())
            live = _live_job_ids()
            if old_ids and live is not None and old_ids & live:
                die(f"jobs {sorted(old_ids & live)} from the old setup (see {out / 'slurm' / 'submitted_jobs.txt'}) "
                    f"are still queued or running and would read the new config. scancel them first, "
                    f"or use a new --out-dir.")
            items = _result_items(out)
            if items:
                stale = out / f"stale_{_dt.datetime.now():%Y%m%d_%H%M%S}"
                stale.mkdir()
                for it in items:
                    os.replace(it, stale / it.name)
                os.replace(cfg_path, stale / "config.json")
                if (stale / "slurm" / "submitted_jobs.txt").exists():
                    (out / "slurm").mkdir(exist_ok=True)
                    shutil.copy2(stale / "slurm" / "submitted_jobs.txt", out / "slurm" / "submitted_jobs.txt")
                log(f"--force: moved the old results ({[it.name for it in items]}) to {stale}")
    out.mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    _write_text_atomic(cfg_path, _dumps(cfg))
    cfg["_config_path"] = str(cfg_path)
    return cfg, scan


def _print_plan(cfg: Dict[str, Any], scan: Dict[str, Any]) -> None:
    order, n_cells, est = cfg["slice_order"], cfg["n_cells_per_slice"], cfg["estimates"]
    S = len(order)
    params = cfg["params"]
    methods = cfg["methods"]
    print("\n=== PLAN ===")
    print(f"input        : {cfg['input']}")
    print(f"subset       : {cfg['subset'] or 'all cells'}")
    print(f"methods      : {methods}")
    print(f"slices       : {S} (key {cfg['slice_key']!r}, order '{cfg['slice_order_mode']}')")
    shown = order if S <= 40 else order[:20] + ["..."] + order[-5:]
    print(f"stack order  : {shown}")
    print(f"cells/slice  : min={min(n_cells)} median={int(np.median(n_cells))} max={max(n_cells)} "
          f"total={sum(n_cells):,}")
    print(f"coordinates  : {cfg['spatial_source']}")
    print(f"expression   : {cfg['expression_source']} (min {scan['min']:.3g}, max {scan['max']:.3g}, "
          f"{'dense' if scan['dense'] else 'sparse'}; ~{est['data_in_memory_gb']:.1f} GB in memory)")
    print(f"labels       : {cfg['label_key'] or '(none; plots coloured by slice)'}")
    if est.get("loaded_in_full_gb", 0) > 0.5:
        print(f"loaded in full: ~{est['loaded_in_full_gb']:.1f} GB of layers/obsm/obsp/uns are read by configure and "
              f"by every job (anndata cannot stream them)"
              + ("; !! run inspect/configure through srun, not on the login node" if est["loaded_in_full_gb"] > 2 else ""))
    if any(m in methods for m in PAIRWISE_METHODS):
        print(f"pairs        : {S - 1} consecutive pairs per pairwise method")
        print(f"PASTE maps   : ~{est['pi_disk_gb_per_method']:.1f} GB on disk per method; per pair ~"
              f"{est['paste_pair_gpu_gb']:.1f} GB GPU, ~{est['paste_pair_host_gb']:.1f} GB RAM (largest pair); "
              f"stack ~{est['stack_ram_gb']:.1f} GB RAM")
        if est["paste_pair_gpu_gb"] > 20:
            print("  !! large pairs: GPUs under ~"
                  f"{est['paste_pair_gpu_gb'] * 1.2:.0f} GB may run out of memory; consider "
                  f"--paste-max-cells-per-slice.")
        if cfg.get("paste_max_cells_per_slice"):
            print(f"  PASTE/PASTE2 maps fit on <= {cfg['paste_max_cells_per_slice']} cells per slice; rigid "
                  f"transform applied to all cells.")
        if params["paste"].get("emd_max_iter") is None and est["largest_pair_cells"] > 1.2e7:
            print("  !! PASTE EMD budget = paste3 default (100,000 iterations). Pairs of about 4k+ cells per "
                  "slice may exceed the iteration budget and return a uniform transport plan.")
    if "gpsa" in methods:
        print(f"GPSA         : ~{est['gpsa_gpu_gb']:.0f} GB GPU memory (empirical), ~{est['gpsa_host_gb']:.1f} GB RAM")
        if est["gpsa_gpu_gb"] > 40:
            print("  !! larger than most GPUs: request a big GPU, or use --gpsa-max-cells-per-slice.")
        if cfg.get("gpsa_max_cells_per_slice"):
            print(f"  GPSA fit on <= {cfg['gpsa_max_cells_per_slice']} cells per slice; only those cells get "
                  f"GPSA coordinates.")
    changed = []
    for m in METHODS:
        if m not in methods:
            continue
        for k, v in params[m].items():
            if k in _GPSA_NON_MODEL_KEYS:
                continue
            if BENCHMARK_PARAMS[m].get(k) != v:
                changed.append(f"{m}.{k}={v} (benchmark {BENCHMARK_PARAMS[m].get(k)})")
    print("settings     : " + ("benchmark defaults" if not changed else "CHANGED -> " + "; ".join(changed)))
    print(f"\nWrote {cfg['_config_path']}")
    print("Next: run or make-slurm.")

@contextlib.contextmanager


def _emd_budget(cap: Optional[int]) -> Iterator[None]:
    """Raise the EMD iteration cap inside paste3 (it calls a module-level `emd`)."""
    if not cap:
        yield
        return
    import paste3.paste as pp
    orig = pp.emd

    def emd_with_budget(a, b, M, numItermax=100000, *args, **kwargs):
        return orig(a, b, M, max(int(numItermax), int(cap)), *args, **kwargs)

    pp.emd = emd_with_budget
    try:
        yield
    finally:
        pp.emd = orig


def _uniform_dev(pi: Any) -> float:
    """(max - min) * n * m / mass: ~0 for the uniform coupling a*b^T, large for a real plan."""
    n, m = int(pi.shape[0]), int(pi.shape[1])
    mass = float(pi.sum())
    if not mass > 0:
        return float("inf")
    return float(pi.max() - pi.min()) * n * m / mass


def _prepare_for_paste(s: Any, cfg: Dict[str, Any], z: int) -> Any:
    idx = _subsample_idx(s.n_obs, cfg.get("paste_max_cells_per_slice"), cfg["seed"], z)
    t = s if idx is None else s[idx].copy()
    t.X = _to_dense_float(t.X)
    return t


def _pair_state(cfg: Dict[str, Any], method: str, i: int) -> Tuple[str, str]:
    """('done' | 'missing' | 'stale', reason) for pair (i, i+1)."""
    pdir = pi_dir_of(cfg, method)
    if not (pdir / f"pi_{i}_{i + 1}.pt").exists():
        return "missing", ""
    jp = pdir / f"pi_{i}_{i + 1}.json"
    if not jp.exists():
        return "done", "no metadata"
    try:
        meta = json.loads(jp.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return "stale", "unreadable metadata"
    if meta.get("fingerprint") != _pair_fingerprint(cfg, method, i):
        return "stale", f"made for slices {meta.get('slice_ids')} with other settings"
    return "done", ""


def _check_not_stale(cfg: Dict[str, Any], method: str, idx: Sequence[int]) -> None:
    stale = [(i, r) for i in idx for st, r in [_pair_state(cfg, method, i)] if st == "stale"]
    if stale:
        die(f"{METHOD_LABEL[method]}: pair maps {[i for i, _ in stale]} in {pi_dir_of(cfg, method)} were made "
            f"with other settings ({stale[0][1]}). Use a new --out-dir, or delete those pi_*.pt/.json files.")


def compute_pair(cfg: Dict[str, Any], method: str, i: int, a: Any, b: Any, overwrite: bool = False) -> bool:
    """Run pairwise_align for slices (i, i+1) and save pi_i_(i+1).pt. Returns True if computed."""
    import torch
    from paste3.paste import pairwise_align

    pdir = pi_dir_of(cfg, method)
    pdir.mkdir(parents=True, exist_ok=True)
    pi_path = pdir / f"pi_{i}_{i + 1}.pt"
    err_path = pdir / f"error_{i}_{i + 1}.txt"
    state, reason = _pair_state(cfg, method, i)
    if state == "done" and not overwrite:
        log(f"{METHOD_LABEL[method]} pair ({i},{i + 1}) already done -> {pi_path.name}")
        return False
    if state == "stale" and not overwrite:
        die(f"{pi_path} is stale ({reason}); use a new --out-dir or delete it.")
    params = dict(cfg["params"][method])
    cap = params.pop("emd_max_iter", None)
    order = cfg["slice_order"]
    t0 = time.time()
    caught: List[Any] = []
    dev, gpu = "cpu", None
    json_path = pdir / f"pi_{i}_{i + 1}.json"
    json_written = False
    try:
        a = _prepare_for_paste(a, cfg, i)
        b = _prepare_for_paste(b, cfg, i + 1)
        for name, t in ((order[i], a), (order[i + 1], b)):
            if not np.isfinite(t.X).all():
                raise ValueError(f"slice {name!r} has NaN/inf expression values; PASTE/PASTE2 cannot use them")
            if float(t.X.min()) < 0:
                raise ValueError(f"slice {name!r} has negative expression values; PASTE/PASTE2 need counts or "
                                 f"log-normalised data (configure --layer NAME / --use-raw)")
        dev = "cuda" if (params.get("use_gpu") and torch.cuda.is_available()) else "cpu"
        gpu = torch.cuda.get_device_name(0) if dev == "cuda" else None
        log(f"{METHOD_LABEL[method]} pair ({i},{i + 1}) = {order[i]!r} -> {order[i + 1]!r}: "
            f"{a.n_obs} x {b.n_obs} cells, {a.n_vars} genes, device={dev}{' (' + gpu + ')' if gpu else ''}, "
            f"params={params}, emd_max_iter={cap or 'paste3 default'}")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with _emd_budget(cap):
                pi, _ = pairwise_align(a, b, **params)
        pi_cpu = pi.detach().to("cpu") if hasattr(pi, "detach") else torch.as_tensor(np.asarray(pi))
        if not bool(torch.isfinite(pi_cpu).all()):
            raise FloatingPointError("transport plan has NaN/inf values")
        mass = float(pi_cpu.sum())
        if not mass > 0:
            raise FloatingPointError(f"transport plan has total mass {mass}")
        if params.get("overlap_fraction") and abs(mass - float(params["overlap_fraction"])) > 1e-3:
            raise FloatingPointError(f"PASTE2 plan mass {mass:.4f} != overlap_fraction {params['overlap_fraction']}")
        secs = time.time() - t0
        msgs = [str(w.message) for w in caught]
        cap_hits = sum("numItermax reached" in m for m in msgs)
        udev = _uniform_dev(pi_cpu)
        uniform = udev < UNIFORM_TOL
        meta = {"i": i, "pair": [i, i + 1], "slice_ids": [order[i], order[i + 1]],
                "n_cells": [int(a.n_obs), int(b.n_obs)], "pi_file": pi_path.name,
                "pi_shape": list(pi_cpu.shape), "pi_mass": mass, "uniform_coupling": bool(uniform),
                "uniform_deviation": udev, "emd_cap_warnings": int(cap_hits), "emd_max_iter": cap,
                "seconds": round(secs, 1), "time": time.time(), "device": dev, "gpu": gpu,
                "params": cfg["params"][method], "host": os.uname().nodename if hasattr(os, "uname") else None,
                "slurm_job": os.environ.get("SLURM_JOB_ID"), "slurm_array_task": os.environ.get("SLURM_ARRAY_TASK_ID"),
                "script_version": SCRIPT_VERSION, "fingerprint": _pair_fingerprint(cfg, method, i)}
        _write_text_atomic(json_path, _dumps(meta))
        json_written = True
        with _atomic_tmp(pi_path) as tmp:
            torch.save(pi_cpu, tmp)
    except Exception as e:
        if json_written:
            with contextlib.suppress(OSError):
                json_path.unlink()
        msg = traceback.format_exc()
        if "dummy points" in str(e):
            msg += ("\nNOTE: this is paste3's fixed EMD iteration budget for PASTE2 (1,000,000) being hit, "
                    "not a dummy-point problem. Options: --paste-emd-max-iter (new --out-dir) or "
                    "--paste-max-cells-per-slice.\n")
        err_path.write_text(msg, encoding="utf-8")
        log(f"FAILED {METHOD_LABEL[method]} pair ({i},{i + 1}); traceback in {err_path}")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise
    if err_path.exists():
        err_path.unlink()
    other = sorted({str(w.message) for w in caught if "numItermax reached" not in str(w.message)
                    and not issubclass(w.category, (DeprecationWarning, FutureWarning))})
    if other:
        log(f"  warnings: {other[:3]}")
    log(f"  done in {secs:.1f} s; pi mass = {mass:.4f}; saved {pi_path.name}")
    if uniform:
        log(f"  WARNING: UNALIGNED - the plan is the uniform starting coupling (EMD hit its iteration budget "
            f"{cap_hits} time(s)). This pair keeps an arbitrary rotation. Expected with paste3's default "
            f"budget on large slices.")
    elif cap_hits:
        log(f"  note: EMD hit its iteration budget in {cap_hits} step(s), but the plan is not uniform.")
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return True


def _pair_indices_from_args(args: argparse.Namespace, n_pairs: int) -> List[int]:
    if args.all:
        return list(range(n_pairs))
    if args.pair_index is not None:
        idx = _parse_index_list(args.pair_index)
    elif os.environ.get("SLURM_ARRAY_TASK_ID") is not None:
        idx = [int(os.environ["SLURM_ARRAY_TASK_ID"])]
    else:
        die("give --pair-index I (or '0,3,5-7'), --all, or run inside a SLURM array")
    bad = [i for i in idx if i < 0 or i >= n_pairs]
    if bad:
        die(f"pair index out of range 0..{n_pairs - 1}: {bad}")
    return idx


def cmd_pairs(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    method = args.method
    _require_method(cfg, method)
    idx = _pair_indices_from_args(args, n_pairs_of(cfg))
    if not args.overwrite:
        _check_not_stale(cfg, method, idx)
    todo = [i for i in idx if args.overwrite or _pair_state(cfg, method, i)[0] != "done"]
    if not todo:
        log(f"{METHOD_LABEL[method]}: pairs {idx} already done.")
        return
    need = sorted({j for i in todo for j in (i, i + 1)})
    slices = dict(zip(need, load_slices(cfg, need)))
    failed = []
    for i in todo:
        try:
            compute_pair(cfg, method, i, slices[i], slices[i + 1], overwrite=args.overwrite)
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            failed.append(i)
    if failed:
        die(f"{METHOD_LABEL[method]}: pairs failed: {failed}", code=1)


def _fit_affine(src: np.ndarray, dst: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
    """Least-squares affine map src -> dst (exact for PASTE's rigid moves)."""
    mu = src.mean(0)
    A = np.c_[src - mu, np.ones(len(src))]
    T, *_ = np.linalg.lstsq(A, dst, rcond=None)
    resid = float(np.abs(A @ T - dst).max())
    return T, mu, resid


def _apply_affine(T: np.ndarray, mu: np.ndarray, pts: np.ndarray) -> np.ndarray:
    return np.c_[pts - mu, np.ones(len(pts))] @ T


class _LazyPis:
    """Sequence of pair maps loaded one at a time (stack_slices_pairwise reads them in order)."""

    def __init__(self, pdir: Path, shapes: List[Tuple[int, int]]):
        self.pdir, self.shapes = pdir, shapes
        self._i: Optional[int] = None
        self._pi: Any = None
        self.uniform: Dict[int, bool] = {}

    def __len__(self) -> int:
        return len(self.shapes)

    def __getitem__(self, i: int) -> Any:
        import torch
        if i < 0:
            i += len(self)
        if i != self._i:
            self._pi = None
            pi = _torch_load(self.pdir / f"pi_{i}_{i + 1}.pt", map_location="cpu")
            if not torch.is_tensor(pi):
                pi = torch.as_tensor(np.asarray(pi))
            if tuple(pi.shape) != tuple(self.shapes[i]):
                die(f"pi_{i}_{i + 1}.pt has shape {tuple(pi.shape)} but this config gives {tuple(self.shapes[i])} "
                    f"cells. The maps were made with other settings (slice order, subset or subsampling).")
            if i not in self.uniform:
                self.uniform[i] = _uniform_dev(pi) < UNIFORM_TOL
            self._i, self._pi = i, pi
        return self._pi


def _light_slice(s: Any) -> Any:
    """AnnData with only obs names and coordinates (what stack_slices_pairwise uses)."""
    import anndata as ad
    return ad.AnnData(obs=pd.DataFrame(index=pd.Index(s.obs_names.astype(str))),
                      obsm={"spatial": np.asarray(s.obsm["spatial"])})


def _concat_and_finish(cfg: Dict[str, Any], slices: List[Any], method: str,
                       extra: Optional[Dict[str, Any]] = None) -> Any:
    import anndata as ad
    combined = ad.concat(slices, join="outer", merge="same")
    combined.obs["input_obs_name"] = np.asarray(combined.obs_names.astype(str))
    combined.obs_names_make_unique()
    sk = cfg["slice_key"]
    combined.obs[sk] = pd.Categorical(combined.obs[sk].astype(str), categories=cfg["slice_order"])
    combined.obs["recon_z_index"] = combined.obs["recon_z_index"].astype(np.int64)
    info = {
        "method": METHOD_LABEL[method], "params": cfg["params"][method],
        "slice_key": sk, "slice_order": cfg["slice_order"], "input": cfg["input"],
        "subset": cfg.get("subset"), "expression_source": cfg.get("expression_source"),
        "script_version": SCRIPT_VERSION,
        "paste_max_cells_per_slice": cfg.get("paste_max_cells_per_slice"),
        "gpsa_max_cells_per_slice": cfg.get("gpsa_max_cells_per_slice"),
        "aligned_key": ALIGNED_KEY[method],
        "input_xy_key": "spatial_orig" if method in PAIRWISE_METHODS else "spatial",
        "fingerprint": _output_fingerprint(cfg, method),
    }
    info.update(extra or {})
    combined.uns["recon3d"] = _dumps(info)
    return combined


def _write_coords_csv(cfg: Dict[str, Any], combined: Any, method: str) -> Path:
    aligned = np.asarray(combined.obsm[ALIGNED_KEY[method]])
    orig = np.asarray(combined.obsm["spatial_orig" if method in PAIRWISE_METHODS else "spatial"])
    df = pd.DataFrame({
        "cell_id": combined.obs_names.astype(str),
        "input_obs_name": combined.obs["input_obs_name"].astype(str).to_numpy(),
        "slice": combined.obs[cfg["slice_key"]].astype(str).to_numpy(),
        "z_index": combined.obs["recon_z_index"].to_numpy(),
        "x_aligned": aligned[:, 0], "y_aligned": aligned[:, 1],
        "x_input": orig[:, 0], "y_input": orig[:, 1],
    })
    if cfg.get("label_key"):
        df["label"] = combined.obs[cfg["label_key"]].astype(str).to_numpy()
    path = out_dir_of(cfg) / CSV_NAME[method]
    with _atomic_tmp(path, ".tmp.csv.gz") as tmp:
        df.to_csv(tmp, index=False, compression="gzip")
    return path


def cmd_stack(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    _require_method(cfg, args.method)
    stack_method(cfg, args.method, pi_dir_override=args.pi_dir)


def stack_method(cfg: Dict[str, Any], method: str, pi_dir_override: Optional[str] = None) -> Path:
    from paste3.visualization import stack_slices_pairwise

    out_path = out_dir_of(cfg) / H5AD_NAME[method]
    pdir = Path(pi_dir_override) if pi_dir_override else pi_dir_of(cfg, method)
    S = len(cfg["slice_order"])
    missing = [i for i in range(S - 1) if not (pdir / f"pi_{i}_{i + 1}.pt").exists()]
    if missing:
        sb = out_dir_of(cfg) / "slurm" / f"{method}_pairs.sbatch"
        die(f"{METHOD_LABEL[method]}: missing maps for pairs {missing} in {pdir}. Resubmit them, e.g. "
            f"sbatch --array={','.join(map(str, missing))} {shlex.quote(str(sb))}.")
    if not pi_dir_override:
        _check_not_stale(cfg, method, range(S - 1))
    log(f"{METHOD_LABEL[method]}: loading {S} slices ...")
    slices = load_slices(cfg)
    sub = [_subsample_idx(s.n_obs, cfg.get("paste_max_cells_per_slice"), cfg["seed"], z)
           for z, s in enumerate(slices)]
    work = [_light_slice(s if idx is None else s[idx]) for s, idx in zip(slices, sub)]
    shapes = [(work[i].n_obs, work[i + 1].n_obs) for i in range(S - 1)]
    pis = _LazyPis(pdir, shapes)
    log(f"{METHOD_LABEL[method]}: stacking with stack_slices_pairwise(is_partial={method == 'paste2'}) ...")
    for s in slices:
        s.obsm["spatial_orig"] = np.asarray(s.obsm["spatial"]).copy()
    new_work, _, _ = stack_slices_pairwise(work, pis, is_partial=(method == "paste2"))
    for i in range(S - 1):
        if i not in pis.uniform:
            pis[i]
    unaligned = sorted(i for i, u in pis.uniform.items() if u)
    worst = 0.0
    for z, s in enumerate(slices):
        aligned = np.asarray(new_work[z].obsm["spatial"], dtype=np.float64)
        if sub[z] is not None:
            T, mu, resid = _fit_affine(np.asarray(work[z].obsm["spatial"], dtype=np.float64), aligned)
            scale = float(np.ptp(aligned, axis=0).max()) or 1.0
            worst = max(worst, resid / scale)
            aligned = _apply_affine(T, mu, np.asarray(s.obsm["spatial_orig"], dtype=np.float64))
        s.obsm["spatial"] = aligned.astype(np.float32)
    if any(x is not None for x in sub):
        log(f"  extended subsample transforms to all cells (worst relative residual {worst:.2e})")
        if worst > 1e-3:
            log("  WARNING: transforms are not rigid within tolerance; check the result.")
    combined = _concat_and_finish(cfg, slices, method, extra={
        "unaligned_pairs": unaligned, "n_pairs": S - 1,
        "pi_dir": str(pdir), "emd_max_iter": cfg["params"][method].get("emd_max_iter")})
    _write_h5ad_atomic(combined, out_path)
    csv = _write_coords_csv(cfg, combined, method)
    lines = []
    for i in range(S - 1):
        jp = pdir / f"pi_{i}_{i + 1}.json"
        if jp.exists():
            d = json.loads(jp.read_text(encoding="utf-8"))
            d.pop("fingerprint", None)
            lines.append(json.dumps(d))
    if lines and not pi_dir_override:
        _write_text_atomic(pdir / "meta.jsonl", "\n".join(lines) + "\n")
    log(f"{METHOD_LABEL[method]}: wrote {out_path} ({combined.n_obs:,} cells, "
        f"{out_path.stat().st_size / 1e6:.1f} MB) and {csv.name}")
    if unaligned:
        log(f"{METHOD_LABEL[method]}: WARNING: {len(unaligned)} of {S - 1} pairs are UNALIGNED (uniform plan; "
            f"EMD budget hit): {unaligned}. Their slices keep arbitrary rotations.")
    else:
        log(f"{METHOD_LABEL[method]}: all {S - 1} pair maps are real alignments (no uniform plans).")
    return out_path


def select_smooth_genes_knn_r2(adata_ref: Any, genes: np.ndarray, n_genes_keep: int = 10,
                               r2_threshold: float = 0.1, n_neighbors: int = 2,
                               exclude_constant_genes: bool = True) -> Tuple[np.ndarray, pd.DataFrame]:
    from sklearn.metrics import r2_score
    from sklearn.neighbors import NearestNeighbors

    ad_sub = adata_ref[:, genes]
    X_knn = np.asarray(ad_sub.obsm["spatial"])
    Y_knn = _to_dense_float(ad_sub.X)
    nbrs = NearestNeighbors(n_neighbors=n_neighbors).fit(X_knn)
    _, indices = nbrs.kneighbors(X_knn)
    preds = Y_knn[indices[:, 1]]
    r2_vals = r2_score(Y_knn, preds, multioutput="raw_values")
    keep = r2_vals > r2_threshold
    constant = np.ptp(Y_knn, axis=0) == 0
    if exclude_constant_genes:
        keep &= ~constant
    gene_idx_to_keep = np.where(keep)[0]
    if len(gene_idx_to_keep) == 0:
        raise ValueError("No genes passed the R^2 threshold; try a lower --gpsa-r2-threshold.")
    gene_names = ad_sub.var_names.to_numpy()
    gene_names_selected = gene_names[gene_idx_to_keep]
    r2_selected = r2_vals[gene_idx_to_keep]
    order = np.argsort(-r2_selected)
    gene_names_ordered = gene_names_selected[order]
    if n_genes_keep < len(gene_names_ordered):
        gene_names_ordered = gene_names_ordered[:n_genes_keep]
    table = pd.DataFrame({"gene": gene_names, "r2": r2_vals, "constant": constant,
                          "selected": np.isin(gene_names, gene_names_ordered)})
    return gene_names_ordered, table.sort_values("r2", ascending=False)


def build_multislice_tensors(slices: List[Any], gene_names: np.ndarray, max_coord: float = 10.0,
                             standardize: bool = True) -> Tuple[np.ndarray, np.ndarray, List[int]]:
    """Per slice: min-max scale XY to [0, max_coord] (per axis), z-score the selected genes."""
    Xs, Ys, n_samples_list = [], [], []
    for s in slices:
        s_sub = s[:, gene_names].copy()
        X = np.asarray(s_sub.obsm["spatial"])
        X = X - X.min(0)
        X = X / (X.max(0) + 1e-12)
        X = X * max_coord
        Y = _to_dense_float(s_sub.X)
        if standardize:
            Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-8)
        Xs.append(X)
        Ys.append(Y)
        n_samples_list.append(int(s_sub.n_obs))
    return np.vstack(Xs), np.vstack(Ys), n_samples_list


def cmd_gpsa(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    _require_method(cfg, "gpsa")
    run_gpsa(cfg, overwrite=args.overwrite, resume=not args.no_resume)


def run_gpsa(cfg: Dict[str, Any], overwrite: bool = False, resume: bool = True) -> Path:
    import torch
    out = out_dir_of(cfg)
    gdir = out / GPSA_DIR_NAME
    out_path = out / H5AD_NAME["gpsa"]
    if out_path.exists() and not overwrite:
        info: Dict[str, Any] = {}
        try:
            a = _open_backed(str(out_path))
            info = json.loads(a.uns["recon3d"]) if "recon3d" in a.uns else {}
            _close(a)
        except Exception:  # noqa: BLE001
            pass
        if info.get("fingerprint") != _gpsa_fingerprint(cfg):
            die(f"{out_path} was made with other settings; use a new --out-dir (or --overwrite to refit).")
        log(f"{out_path} exists for this config; use --overwrite to refit.")
        return out_path
    gdir.mkdir(parents=True, exist_ok=True)
    err_file = gdir / "error.txt"
    if err_file.exists():
        err_file.unlink()
    prev_dtype = torch.get_default_dtype()
    try:
        return _run_gpsa(cfg, gdir, out_path, overwrite, resume)
    except _Die as e:
        err_file.write_text(f"GPSA stopped: {e.msg}\n", encoding="utf-8")
        raise
    except Exception as e:
        err_file.write_text(traceback.format_exc(), encoding="utf-8")
        msg = str(e).lower()
        if "cholesky" in msg or "positive-definite" in msg or isinstance(e, FloatingPointError):
            log("GPSA: numerical failure. Try `configure ... --gpsa-float64 --methods gpsa` in a new --out-dir.")
        if "out of memory" in msg:
            log("GPSA: out of memory. Use a bigger GPU or `configure ... --gpsa-max-cells-per-slice N` "
                "(new --out-dir).")
        raise
    finally:
        torch.set_default_dtype(prev_dtype)


def _run_gpsa(cfg: Dict[str, Any], gdir: Path, out_path: Path, overwrite: bool, resume: bool) -> Path:
    import torch
    _patch_torch_cholesky(torch)
    from gpsa import VariationalGPSA, rbf_kernel
    torch.autograd.set_detect_anomaly(False)

    p = cfg["params"]["gpsa"]
    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"GPSA: device={device}{' (' + torch.cuda.get_device_name(0) + ')' if device == 'cuda' else ''}, "
        f"torch {torch.__version__}, params={p}")

    slices = load_slices(cfg)
    gmax = cfg.get("gpsa_max_cells_per_slice")
    if gmax:
        sub = [_subsample_idx(s.n_obs, gmax, seed, z) for z, s in enumerate(slices)]
        slices = [s if idx is None else s[idx].copy() for s, idx in zip(slices, sub)]
        log(f"GPSA: subsampled to <= {gmax} cells per slice")
    n_total = sum(s.n_obs for s in slices)
    if device == "cpu" and n_total > 20000:
        log(f"GPSA: WARNING: no GPU visible; {n_total:,} cells on CPU will be very slow.")
    for s in slices:
        s.var_names_make_unique()
    proc = slices
    if p["use_existing_hvgs"]:
        proc = [s[:, s.var["highly_variable"].to_numpy()] for s in slices]
    shared = proc[0].var_names
    for s in proc[1:]:
        shared = shared.intersection(s.var_names)
    if len(shared) == 0:
        die("GPSA: no genes shared by all slices")
    shared = shared.to_numpy()
    ref_idx = p["ref_slice_idx"] if p["ref_slice_idx"] is not None else len(proc) // 2
    genes_used, r2_table = select_smooth_genes_knn_r2(
        proc[ref_idx], shared, n_genes_keep=p["n_genes_keep"], r2_threshold=p["r2_threshold"],
        n_neighbors=p["n_neighbors"], exclude_constant_genes=p["exclude_constant_genes"])
    r2_table.to_csv(gdir / "gene_r2_reference_slice.csv", index=False)
    log(f"GPSA: reference slice z={ref_idx} ({cfg['slice_order'][ref_idx]!r}); "
        f"using {len(genes_used)} genes: {list(genes_used)}")

    X_all, Y_all, n_samples_list = build_multislice_tensors(
        proc, genes_used, max_coord=p["max_coord"], standardize=p["standardize"])
    log(f"GPSA: X_all {X_all.shape}, Y_all {Y_all.shape}, {len(n_samples_list)} slices")
    if p["use_float64"]:
        torch.set_default_dtype(torch.float64)
    dtype = torch.float64 if p["use_float64"] else torch.float32
    x = torch.from_numpy(np.ascontiguousarray(X_all)).to(dtype=dtype, device=device)
    y = torch.from_numpy(np.ascontiguousarray(Y_all)).to(dtype=dtype, device=device)
    data_dict = {"expression": {"spatial_coords": x, "outputs": y, "n_samples_list": n_samples_list}}

    model = VariationalGPSA(
        data_dict,
        n_spatial_dims=2,
        m_X_per_view=p["m_X_per_view"],
        m_G=p["m_G"],
        data_init=True,
        minmax_init=False,
        grid_init=False,
        n_latent_gps={"expression": None},
        mean_function="zero",
        kernel_func_warp=rbf_kernel,
        kernel_func_data=rbf_kernel,
        fixed_view_idx=None,
    ).to(device)
    if p["use_float64"]:
        model = model.double()
    view_idx, Ns, _, _ = model.create_view_idx_dict(data_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=p["lr"])

    ckpt = gdir / "checkpoint.pt"
    progress = gdir / "progress.json"
    fingerprint = dict(_gpsa_fingerprint(cfg), genes_used=[str(g) for g in genes_used],
                       n_samples_list=n_samples_list)
    start, losses = 0, []
    if ckpt.exists() and resume and not overwrite:
        ck = _torch_load(ckpt, map_location=device)
        if ck.get("fingerprint") != fingerprint:
            die(f"{ckpt} was made with different settings/genes/slices; delete it or use --no-resume")
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        start, losses = int(ck["epoch"]), list(ck["losses"])
        try:
            torch.set_rng_state(ck["torch_rng"].cpu())
            if ck.get("cuda_rng") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all([t.cpu() for t in ck["cuda_rng"]])
        except Exception as e:  # noqa: BLE001
            log(f"GPSA: could not restore the RNG state ({e}); the resumed run is not bit-reproducible")
        log(f"GPSA: resumed from checkpoint at epoch {start}")

    def train_step():
        model.train()
        G_means, G_samples, F_latent_samples, F_samples = model.forward(
            X_spatial={"expression": x}, view_idx=view_idx, Ns=Ns, S=p["n_mc_samples"])
        loss = model.loss_fn(data_dict, F_samples)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        return loss.item(), G_means

    def write_progress(epoch: int, loss: float) -> None:
        _write_text_atomic(progress, _dumps({"epoch": epoch, "n_epochs": n_epochs, "neg_elbo": loss,
                                             "time": time.time(), "job": os.environ.get("SLURM_JOB_ID"),
                                             "host": os.uname().nodename if hasattr(os, "uname") else None}))

    n_epochs = int(p["n_epochs"])
    last_G = None
    t0 = time.time()
    for t in range(start, n_epochs):
        loss, last_G = train_step()
        losses.append(float(loss))
        if not np.isfinite(loss):
            raise FloatingPointError(f"GPSA loss is {loss} at epoch {t + 1}")
        if (t + 1) % int(p["print_every"]) == 0 or t + 1 == n_epochs:
            el = time.time() - t0
            eta = el / (t + 1 - start) * (n_epochs - t - 1)
            log(f"[GPSA] iter {t + 1}/{n_epochs}, neg-ELBO={loss:.3e}  ({el / 60:.1f} min, ~{eta / 60:.1f} min left)")
            write_progress(t + 1, float(loss))
        ce = int(p.get("checkpoint_every") or 0)
        if ce and (t + 1) % ce == 0 and t + 1 < n_epochs:
            with _atomic_tmp(ckpt) as tmp:
                torch.save({"epoch": t + 1, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                            "losses": losses, "fingerprint": fingerprint, "torch_rng": torch.get_rng_state(),
                            "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None},
                           tmp)
    if last_G is None:
        with torch.no_grad():
            last_G, _, _, _ = model.forward(X_spatial={"expression": x}, view_idx=view_idx, Ns=Ns,
                                            S=p["n_mc_samples"])
    secs = time.time() - t0

    G_all = last_G["expression"].detach().cpu().numpy()
    np.save(gdir / "G_all.npy", G_all)
    _write_text_atomic(gdir / "genes_used.txt", "\n".join(str(g) for g in genes_used))
    torch.save({"state_dict": model.state_dict()}, gdir / "gpsa_model_state.pt")
    pd.DataFrame({"epoch": np.arange(1, len(losses) + 1), "neg_elbo": losses}).to_csv(gdir / "loss.csv", index=False)

    per_dir = gdir / "slices_3d_h5ad"
    per_dir.mkdir(exist_ok=True)
    start_row = 0
    for z, s in enumerate(slices):
        n = n_samples_list[z]
        s.obsm["gpsa_3d"] = G_all[start_row:start_row + n, :]
        start_row += n
        _write_h5ad_atomic(s, per_dir / f"slice_{z:03d}.h5ad")
    combined = _concat_and_finish(cfg, slices, "gpsa", extra={"genes_used": [str(g) for g in genes_used]})
    _write_h5ad_atomic(combined, out_path)
    csv = _write_coords_csv(cfg, combined, "gpsa")
    meta = {
        "data_path": cfg["input"], "subset": cfg.get("subset"), "n_slices": len(slices),
        "slice_ids": cfg["slice_order"], "n_cells_per_slice": n_samples_list,
        "genes_used": [str(g) for g in genes_used], "genes_used_n": int(len(genes_used)),
        "reference_slice_idx": int(ref_idx), "G_all_shape": list(G_all.shape),
        "device_used": device, "torch_version": torch.__version__, "params": p, "seed": seed,
        "epochs_run": len(losses), "final_neg_elbo": losses[-1] if losses else None,
        "seconds_this_job": round(secs, 1), "gpsa_max_cells_per_slice": gmax,
        "script_version": SCRIPT_VERSION,
    }
    _write_text_atomic(gdir / "meta.json", _dumps(meta))
    for f in (ckpt, progress):
        if f.exists():
            f.unlink()
    log(f"GPSA: wrote {out_path} ({combined.n_obs:,} cells) and {csv.name}; final neg-ELBO "
        f"{meta['final_neg_elbo']:.4e}")
    return out_path


def _stratified_subsample(labels: np.ndarray, max_points: int, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = len(labels)
    if n <= max_points:
        return np.arange(n)
    keep = []
    for d in np.unique(labels):
        idx = np.where(labels == d)[0]
        share = max(1, int(round(len(idx) / n * max_points)))
        keep.append(rng.choice(idx, size=min(share, len(idx)), replace=False))
    return np.concatenate(keep)


def _palette_for(labels: np.ndarray) -> Tuple[Dict[str, Any], List[str]]:
    import matplotlib.pyplot as plt
    order = sorted({str(x) for x in labels}, key=_natural_key)
    if set(order) <= set(DOMAIN_PALETTE):
        return dict(DOMAIN_PALETTE), order
    if len(order) <= 10:
        cols = list(plt.get_cmap("tab10").colors)
    elif len(order) <= 20:
        cols = list(plt.get_cmap("tab20").colors)
    else:
        cmap = plt.get_cmap("gist_ncar")
        cols = [cmap(x) for x in np.linspace(0.02, 0.95, len(order))]
    pal = {lab: cols[i % len(cols)] for i, lab in enumerate(order)}
    if "nan" in pal:
        pal["nan"] = "#bbbbbb"
    return pal, order


def plot_3d_panel(ax: Any, coords: np.ndarray, labels: np.ndarray, title: str, palette: Dict[str, Any],
                  continuous: bool = False, max_points: int = 120_000, seed: int = 42) -> None:
    cfgv = VIEW
    coords = np.asarray(coords, dtype=float).copy()
    coords[:, :2] -= coords[:, :2].mean(0)
    coords[:, 2] -= coords[:, 2].mean()
    labels = np.asarray(labels).astype(str)
    keep = _stratified_subsample(labels, max_points, seed=seed)
    coords, labels = coords[keep], labels[keep]
    if continuous:
        import matplotlib.pyplot as plt
        zs = coords[:, 2]
        colors = plt.get_cmap("viridis")((zs - zs.min()) / (np.ptp(zs) or 1.0))
    else:
        colors = [palette.get(d, "#bbbbbb") for d in labels]
    ax.scatter(coords[:, 0], coords[:, 1], coords[:, 2], c=colors, s=cfgv["point_size"],
               alpha=cfgv["alpha"], linewidths=0, edgecolors="none", rasterized=True)
    try:
        ax.view_init(elev=cfgv["elev"], azim=cfgv["azim"], roll=cfgv["roll"])
    except TypeError:
        ax.view_init(elev=cfgv["elev"], azim=cfgv["azim"])
    try:
        ax.set_box_aspect(cfgv["box_aspect"])
    except Exception:  # noqa: BLE001
        pass
    ax.set_xlabel("x", labelpad=-8)
    ax.set_ylabel("y", labelpad=-8)
    ax.set_zlabel("z (slice)", labelpad=-8)
    ax.tick_params(axis="both", which="both", length=0, pad=-2)
    ax.set_xticklabels([])
    ax.set_yticklabels([])
    ax.set_zticklabels([])
    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_facecolor("white")
        pane.set_edgecolor((0.85, 0.85, 0.85, 1.0))
    ax.grid(False)
    ax.set_title(title, fontweight="bold", pad=6)


def _legend_handles(palette: Dict[str, Any], order: List[str]) -> List[Any]:
    from matplotlib.lines import Line2D
    return [Line2D([0], [0], marker="o", color="none", markerfacecolor=palette[d], markeredgecolor="none",
                   markersize=6, label=str(d)) for d in order[:40]]


def _method_coords(cfg: Dict[str, Any], method: str) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    path = out_dir_of(cfg) / H5AD_NAME[method]
    current = _output_current(cfg, method)
    if current is None:
        return None
    if not current:
        log(f"plot: {path.name} was made with other settings (stale); skipping {METHOD_LABEL[method]}")
        return None
    a = _open_backed(str(path))
    try:
        xy = np.asarray(a.obsm[ALIGNED_KEY[method]], dtype=float)[:, :2]
        z = a.obs["recon_z_index"].to_numpy().astype(float) * VIEW["z_scale"]
        lab = a.obs[cfg["label_key"]].astype(str).to_numpy() if cfg.get("label_key") else \
            a.obs["recon_z_index"].astype(str).to_numpy()
    finally:
        _close(a)
    return np.c_[xy, z], lab


def _raw_coords(cfg: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    a = _open_backed(cfg["input"])
    try:
        mask, z = _slice_ids_for_cells(cfg, a.obs)
        obsm = {k: a.obsm[k] for k in a.obsm.keys()}
        xy, _ = _xy_from_obsm_or_obs(obsm, a.obs, cfg.get("spatial_key"), cfg.get("spatial_cols"))
        xy = np.asarray(xy, dtype=float)[mask]
        lab = a.obs[cfg["label_key"]].astype(str).to_numpy()[mask] if cfg.get("label_key") else z.astype(str)
    finally:
        _close(a)
    return np.c_[xy, z.astype(float) * VIEW["z_scale"]], lab


def cmd_plot(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    make_plots(cfg)


def make_plots(cfg: Dict[str, Any]) -> List[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = out_dir_of(cfg) / FIG_DIR_NAME
    fig_dir.mkdir(parents=True, exist_ok=True)
    panels = [("Raw (un-aligned)",) + _raw_coords(cfg)]
    for m in METHODS:
        r = _method_coords(cfg, m)
        if r is None:
            log(f"plot: {H5AD_NAME[m]} not found, skipping {METHOD_LABEL[m]}")
            continue
        panels.append((METHOD_LABEL[m],) + r)
    continuous = not cfg.get("label_key")
    palette, order = _palette_for(np.concatenate([p[2] for p in panels]))
    written = []
    for name, coords, lab in panels:
        fig = plt.figure(figsize=VIEW["figsize"], dpi=VIEW["dpi"])
        ax = fig.add_subplot(111, projection="3d")
        plot_3d_panel(ax, coords, lab, name, palette, continuous=continuous)
        if not continuous:
            ax.legend(handles=_legend_handles(palette, order), loc="center left", bbox_to_anchor=(1.02, 0.5),
                      handletextpad=0.4, borderaxespad=0.0, frameon=False, fontsize=7,
                      title=cfg["label_key"])
        path = fig_dir / f"{name.replace(' ', '_')}.png"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    n = len(panels)
    ncols = min(4, n)
    nrows = int(np.ceil(n / ncols))
    fig = plt.figure(figsize=(4.2 * ncols, 4.0 * nrows), dpi=200)
    for i, (name, coords, lab) in enumerate(panels):
        ax = fig.add_subplot(nrows, ncols, i + 1, projection="3d")
        plot_3d_panel(ax, coords, lab, name, palette, continuous=continuous)
    if not continuous:
        fig.legend(handles=_legend_handles(palette, order), loc="lower center",
                   ncol=min(len(order), 10), bbox_to_anchor=(0.5, -0.02), frameon=False)
    fig.tight_layout()
    path = fig_dir / "combined_methods.png"
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    written.append(path)
    log("plot: wrote " + ", ".join(p.name for p in written) + f" in {fig_dir}")
    return written


def _submitted_ids(sdir: Path) -> Dict[str, str]:
    f = sdir / "submitted_jobs.txt"
    ids: Dict[str, str] = {}
    if f.exists():
        for ln in f.read_text(encoding="utf-8").splitlines():
            parts = ln.split()
            if len(parts) == 2 and not ln.startswith("#"):
                ids[parts[0]] = parts[1]
    return ids


def _array_throttle(sbatch_file: Path) -> str:
    """'%N' from the '#SBATCH --array=...%N' line of a generated pairs file ('' if none)."""
    try:
        for ln in sbatch_file.read_text(encoding="utf-8").splitlines():
            if ln.startswith("#SBATCH --array="):
                mt = re.search(r"%(\d+)", ln)
                return f"%{mt.group(1)}" if mt else ""
    except OSError:
        pass
    return ""


def cmd_status(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    out = out_dir_of(cfg)
    S = len(cfg["slice_order"])
    methods = cfg.get("methods") or list(METHODS)
    sdir = out / "slurm"
    jobs = _submitted_ids(sdir)
    live = _live_job_ids() if jobs else None
    print(f"config : {cfg['_config_path']}")
    print(f"slices : {S}  (pairs: {S - 1}); methods: {methods}")
    notes: List[str] = []
    resubmit: List[Tuple[str, List[int]]] = []
    pending_ok: List[str] = []

    def is_live(key: str) -> bool:
        return live is not None and jobs.get(key) in live

    for m in PAIRWISE_METHODS:
        if m not in methods:
            continue
        pdir = pi_dir_of(cfg, m)
        done, missing, errors, stale, secs, unaligned, unknown = [], [], [], [], [], [], []
        for i in range(S - 1):
            st, _ = _pair_state(cfg, m, i)
            if st == "done":
                done.append(i)
                jp = pdir / f"pi_{i}_{i + 1}.json"
                d: Dict[str, Any] = {}
                if jp.exists():
                    try:
                        d = json.loads(jp.read_text(encoding="utf-8"))
                        secs.append(float(d.get("seconds", 0)))
                    except Exception:  # noqa: BLE001
                        d = {}
                if "uniform_coupling" in d:
                    if d["uniform_coupling"]:
                        unaligned.append(i)
                else:
                    try:
                        if _uniform_dev(_torch_load(pdir / f"pi_{i}_{i + 1}.pt")) < UNIFORM_TOL:
                            unaligned.append(i)
                    except Exception:  # noqa: BLE001
                        unknown.append(i)
            elif st == "stale":
                stale.append(i)
            else:
                missing.append(i)
            if (pdir / f"error_{i}_{i + 1}.txt").exists():
                errors.append(i)
        cur = _output_current(cfg, m)
        stacked = "no" if cur is None else ("yes" if cur else "STALE (made with other settings)")
        t = f", pair time median {np.median(secs) / 60:.1f} min, max {max(secs) / 60:.1f} min" if secs else ""
        print(f"{METHOD_LABEL[m]:7s}: {len(done)}/{S - 1} pairs done{t}; "
              f"missing {missing if missing else '-'}; errors {errors if errors else '-'}; "
              f"stale {stale if stale else '-'}; stacked: {stacked}")
        if done:
            print(f"         UNALIGNED (uniform plan, EMD budget hit): {len(unaligned)} of {len(done)} done pairs"
                  + (f" {unaligned}" if unaligned else "") + (f"; unreadable maps {unknown}" if unknown else ""))
        if not jobs or not (sdir / f"{m}_pairs.sbatch").exists() or stale:
            continue
        if is_live(f"{m}_pairs"):
            notes.append(f"{METHOD_LABEL[m]}: array {jobs.get(f'{m}_pairs')} is still queued/running; "
                         f"nothing to recover yet.")
            if is_live(f"{m}_stack"):
                pending_ok.append(jobs[f"{m}_stack"])
            continue
        if live is None and not errors and missing:
            notes.append(f"{METHOD_LABEL[m]}: squeue unavailable; make sure array {jobs.get(f'{m}_pairs')} has "
                         f"finished before recovering.")
        if missing:
            resubmit.append((m, missing))
        elif cur is not True and not is_live(f"{m}_stack"):
            resubmit.append((m, []))
        elif is_live(f"{m}_stack"):
            pending_ok.append(jobs[f"{m}_stack"])
    gpsa_resubmit = False
    if "gpsa" in methods:
        gdir = out / GPSA_DIR_NAME
        cur = _output_current(cfg, "gpsa")
        if cur is not None:
            meta = json.loads((gdir / "meta.json").read_text(encoding="utf-8")) if (gdir / "meta.json").exists() else {}
            print(f"GPSA   : {'done' if cur else 'STALE (made with other settings)'} "
                  f"({meta.get('epochs_run')} epochs, final neg-ELBO {meta.get('final_neg_elbo')})")
        elif (gdir / "error.txt").exists():
            last = (gdir / "error.txt").read_text(encoding="utf-8").strip().splitlines()[-1:]
            print(f"GPSA   : FAILED ({last[0] if last else ''}); see {gdir / 'error.txt'}")
        elif (gdir / "progress.json").exists():
            pr = json.loads((gdir / "progress.json").read_text(encoding="utf-8"))
            ago = (time.time() - float(pr.get("time", 0))) / 60
            state = "running" if is_live("gpsa") else ("stopped (not in squeue)" if live is not None
                                                       else "running or interrupted")
            print(f"GPSA   : {state} at epoch {pr.get('epoch')}/{pr.get('n_epochs')} "
                  f"(updated {ago:.0f} min ago, job {pr.get('job')}); checkpoint: "
                  f"{'yes' if (gdir / 'checkpoint.pt').exists() else 'not yet'}")
        elif gdir.exists():
            print("GPSA   : " + ("running (no progress logged yet)" if is_live("gpsa") else "started (no progress logged yet)"))
        else:
            print("GPSA   : " + ("queued" if is_live("gpsa") else "not started"))
        if is_live("gpsa"):
            pending_ok.append(jobs["gpsa"])
        elif jobs.get("gpsa") and live is not None and cur is None and not (gdir / "error.txt").exists() \
                and (sdir / "gpsa.sbatch").exists():
            gpsa_resubmit = True
    figs = sorted((out / FIG_DIR_NAME).glob("*.png")) if (out / FIG_DIR_NAME).exists() else []
    print(f"figures: {[f.name for f in figs] if figs else 'none'}")
    if jobs:
        print(f"jobs   : {jobs}  (from {sdir / 'submitted_jobs.txt'})"
              + ("" if live is not None else "  [squeue unavailable]"))
    for n_ in notes:
        print("note   : " + n_)
    if not (resubmit or gpsa_resubmit):
        return
    q = shlex.quote
    inner = [f"L={q(str(sdir / 'submitted_jobs.txt'))}", 'echo "# recovery $(date)" >> "$L"']
    deps = list(pending_ok)
    for k, (m, missing) in enumerate(resubmit):
        stack_dep = ""
        if missing:
            arr = ",".join(map(str, missing)) + _array_throttle(sdir / f"{m}_pairs.sbatch")
            inner += [f"A{k}=$(sbatch --parsable --array={arr} {q(str(sdir / f'{m}_pairs.sbatch'))}); A{k}=${{A{k}%%;*}}",
                      f'echo "{m}_pairs $A{k}" >> "$L"']
            stack_dep = f"--dependency=afterok:$A{k} "
        inner += [f"B{k}=$(sbatch --parsable {stack_dep}{q(str(sdir / f'{m}_stack.sbatch'))}); B{k}=${{B{k}%%;*}}",
                  f'echo "{m}_stack $B{k}" >> "$L"']
        deps.append(f"$B{k}")
    if gpsa_resubmit:
        inner += [f"G=$(sbatch --parsable {q(str(sdir / 'gpsa.sbatch'))}); G=${{G%%;*}}", 'echo "gpsa $G" >> "$L"']
        deps.append("$G")
    inner += [f"P=$(sbatch --parsable --dependency=afterany:{':'.join(deps)} {q(str(sdir / 'plot.sbatch'))}); "
              f"P=${{P%%;*}}", 'echo "plot $P" >> "$L"', 'echo "submitted; ids appended to $L"']
    cancel = [jobs[f"{m}_stack"] for m, _ in resubmit if f"{m}_stack" in jobs]
    if "plot" in jobs:
        cancel.append(jobs["plot"])
    if live is not None:
        cancel = [j for j in cancel if j in live]
    print("\nRecovery (read it, then run each block as ONE tool call):")
    what = [f"{METHOD_LABEL[m]} pairs {mi}" if mi else f"{METHOD_LABEL[m]} stack" for m, mi in resubmit]
    if gpsa_resubmit:
        what.append("GPSA (resumes from its checkpoint)")
    print(f"# resubmits: {what}; the new plot also waits for {pending_ok or 'nothing else'}")
    if cancel:
        print(f"scancel {' '.join(cancel)}   # these wait on failed jobs and can never start")
    print("bash -euo pipefail -c " + q("; ".join(inner)))


def cmd_check_env(args: argparse.Namespace) -> None:
    import importlib
    import inspect as _inspect
    import tempfile
    methods = [m.strip() for m in args.methods.split(",")]
    ok = True
    print(f"python {sys.version.split()[0]} at {sys.executable}")
    for mod in ("numpy", "pandas", "anndata", "scipy", "sklearn", "matplotlib", "torch"):
        try:
            m = importlib.import_module(mod)
            print(f"  {mod:11s} {getattr(m, '__version__', '?')}")
        except Exception as e:  # noqa: BLE001
            print(f"  {mod:11s} MISSING ({e})")
            if mod != "matplotlib":
                ok = False
    try:
        import torch
        cuda = torch.cuda.is_available()
        print(f"  CUDA available: {cuda}" + (f" ({torch.cuda.get_device_name(0)})" if cuda else ""))
        if args.require_gpu and not cuda:
            ok = False
            print("  !! --require-gpu: torch sees no CUDA GPU (CPU-only torch build, driver mismatch, or no "
                  "--gres on this node)")
    except Exception:  # noqa: BLE001
        pass
    if any(m in methods for m in PAIRWISE_METHODS):
        try:
            from paste3.paste import pairwise_align
            from paste3.visualization import stack_slices_pairwise
            import paste3.paste as pp
            sig = _inspect.signature(pairwise_align).parameters
            need = ["overlap_fraction", "maxIter", "norm", "numItermax", "alpha", "exp_dissim_metric", "use_gpu"]
            miss = [k for k in need if k not in sig]
            if "is_partial" not in _inspect.signature(stack_slices_pairwise).parameters:
                miss.append("stack_slices_pairwise(is_partial)")
            if not hasattr(pp, "emd"):
                miss.append("paste3.paste.emd (needed for --paste-emd-max-iter)")
            commit = "?"
            try:
                from importlib.metadata import distribution
                du = distribution("paste3").read_text("direct_url.json")
                if du:
                    info = json.loads(du)
                    commit = (info.get("vcs_info") or {}).get("commit_id") or info.get("url", "?")
            except Exception:  # noqa: BLE001
                pass
            import ot
            print(f"  paste3      source {commit}  (POT {ot.__version__})")
            if commit not in ("?", PASTE3_GIT.split("@")[-1]) and "b1f3f84" not in str(commit):
                print("  note: not the benchmark paste3 commit b1f3f84 (fine if it passes the smoke test)")
            if miss:
                ok = False
                print(f"  !! this paste3 lacks {miss}; install: pip install \"{PASTE3_GIT}\"")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  paste3      MISSING ({e}); install: pip install \"{PASTE3_GIT}\" (needs Python >= 3.12)")
    if "gpsa" in methods:
        try:
            import torch
            _patch_torch_cholesky(torch)
            from gpsa import VariationalGPSA, rbf_kernel  # noqa: F401
            torch.autograd.set_detect_anomaly(False)
            try:
                from importlib.metadata import version as _v
                gv = _v("gpsa")
            except Exception:  # noqa: BLE001
                gv = "?"
            print(f"  gpsa        {gv}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  gpsa        MISSING ({e}); install: pip install gpsa==0.8")
    if args.input:
        try:
            a = _open_backed(args.input)
            try:
                _ = a.obs.shape, list(a.obsm.keys())
                tiny = a[np.arange(min(10, a.n_obs))].to_memory()
            finally:
                _close(a)
            with tempfile.TemporaryDirectory() as td:
                f = Path(td) / "t.h5ad"
                _sanitize_for_write(tiny)
                tiny.write_h5ad(f)
                import anndata as ad
                ad.read_h5ad(f)
            print(f"  input       read + h5ad write/read round trip OK ({args.input})")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  !! input    cannot read {args.input} or write h5ad in this env: {e}")
    print("READY" if ok else "NOT READY")
    sys.exit(0 if ok else 1)


def cmd_run(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    methods = _methods_arg(cfg, args.methods)
    failures: List[str] = []
    pair_methods = [m for m in methods if m in PAIRWISE_METHODS]
    if pair_methods:
        n = n_pairs_of(cfg)
        for m in pair_methods:
            if not args.overwrite:
                _check_not_stale(cfg, m, range(n))
        todo = {m: [i for i in range(n) if args.overwrite or _pair_state(cfg, m, i)[0] != "done"]
                for m in pair_methods}
        slices = load_slices(cfg) if any(todo.values()) else []
        for m in pair_methods:
            failed = []
            for i in todo[m]:
                try:
                    compute_pair(cfg, m, i, slices[i], slices[i + 1], overwrite=args.overwrite)
                except Exception:  # noqa: BLE001
                    traceback.print_exc()
                    failed.append(i)
            if failed:
                failures.append(f"{METHOD_LABEL[m]} pairs {failed}")
                log(f"{METHOD_LABEL[m]}: pairs failed {failed}; not stacking")
                continue
            try:
                stack_method(cfg, m)
            except Exception:  # noqa: BLE001
                traceback.print_exc()
                failures.append(f"{METHOD_LABEL[m]} stack")
        del slices
    if "gpsa" in methods:
        try:
            run_gpsa(cfg, overwrite=args.overwrite)
        except _Die as e:
            failures.append(f"GPSA ({e.msg[:120]})")
        except Exception:  # noqa: BLE001
            traceback.print_exc()
            failures.append("GPSA")
    if not args.no_plot:
        try:
            make_plots(cfg)
        except Exception as e:  # noqa: BLE001
            log(f"plot skipped: {e}")
    if failures:
        die(f"failed: {failures}", code=1)


def _sbatch(name: str, log_dir: Path, partition: str, cpus: int, mem: str, time_: str, body: str,
            gres: Optional[str] = None, array: Optional[str] = None, account: Optional[str] = None,
            qos: Optional[str] = None, extra: Sequence[str] = (), env: str = "", mail: Optional[str] = None,
            python: str = "python", check_import: str = "anndata", tag: str = "r3d") -> str:
    stem = f"{name}_%A_%a" if array else f"{name}_%j"
    lines = ["#!/bin/bash",
             f"#SBATCH --job-name={tag}_{name}",
             f"#SBATCH --partition={partition}",
             f"#SBATCH --cpus-per-task={cpus}",
             f"#SBATCH --mem={mem}",
             f"#SBATCH --time={time_}",
             f"#SBATCH --output={log_dir}/{stem}.out",
             f"#SBATCH --error={log_dir}/{stem}.err"]
    if gres:
        lines.append(f"#SBATCH --gres={gres}")
    if array:
        lines.append(f"#SBATCH --array={array}")
    if account:
        lines.append(f"#SBATCH --account={account}")
    if qos:
        lines.append(f"#SBATCH --qos={qos}")
    if mail:
        lines += [f"#SBATCH --mail-user={mail}", "#SBATCH --mail-type=FAIL,END"]
    for e in extra:
        e = e.strip()
        lines.append(f"#SBATCH {e if e.startswith('--') else '--' + e}")
    env_lines = [ln.strip() for ln in re.split(r"[;\n]", env) if ln.strip()]
    lines += ["",
              "# generated by PASTE_PASTE2_GPSA_mouse_motor_cortex_3D.py make-slurm",
              'echo "[$(date)] host=$(hostname) job=${SLURM_JOB_ID:-} task=${SLURM_ARRAY_TASK_ID:-}"',
              "set +eu   # conda activation scripts are not 'set -u' safe",
              *env_lines,
              "set -eo pipefail",
              f'echo "python: $(command -v {python})"',
              f'{python} -c "import {check_import}" || {{ echo "ERROR: env activation failed '
              f'(cannot import {check_import}); fix the --env / --paste-env / --gpsa-env lines" >&2; exit 1; }}']
    if gres:
        lines.append(f'{python} -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 3)" || '
                     f'{{ echo "ERROR: torch sees no CUDA GPU on $(hostname) (CPU-only torch build, driver '
                     f'mismatch, or no GPU in this allocation)" >&2; exit 1; }}')
    lines += ["command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L || true",
              "export PYTHONUNBUFFERED=1",
              body,
              'echo "[$(date)] finished"',
              ""]
    return "\n".join(lines)


def cmd_make_slurm(args: argparse.Namespace) -> None:
    cfg = load_config(args.config)
    out = out_dir_of(cfg)
    sdir = out / "slurm"
    log_dir = out / "logs"
    if re.search(r"[\s#%\"']" if os.name == "nt" else r"[\s#%\"'\\]", str(log_dir)):
        msg = (f"OUT path {out} contains spaces or one of # % \" ' \\ ; SLURM's #SBATCH --output cannot use "
               f"it. Configure an --out-dir without them.")
        if os.name == "nt":
            log("WARNING: " + msg)
        else:
            die(msg)
    methods = _methods_arg(cfg, args.methods)
    sdir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    py = args.python
    script = shlex.quote(str(SCRIPT_PATH))
    conf = shlex.quote(cfg["_config_path"])
    n = n_pairs_of(cfg)
    est = cfg.get("estimates") or {}
    tag = "r3d_" + re.sub(r"[^A-Za-z0-9]+", "", out.name)[:12]
    paste_env = args.paste_env or args.env
    gpsa_env = args.gpsa_env or args.env

    def mem(given: Optional[str], floor: int, need_gb: float) -> str:
        if given:
            return given
        return f"{max(floor, int(math.ceil(need_gb * 1.5 + 4)))}G"

    mem_pairs = mem(args.mem_pairs, 32, est.get("paste_pair_host_gb", 0.0))
    mem_stack = mem(args.mem_stack, 64, est.get("stack_ram_gb", 0.0))
    mem_gpsa = mem(args.mem_gpsa, 64, est.get("gpsa_host_gb", 0.0))
    raised = any(cfg["params"][m].get("emd_max_iter") for m in PAIRWISE_METHODS)
    time_paste = args.time_paste or ("2-00:00:00" if raised else "04:00:00")
    gpu_extra = list(args.extra_sbatch or []) + list(args.extra_sbatch_gpu or [])
    cpu_extra = list(args.extra_sbatch or []) + list(args.extra_sbatch_cpu or [])
    common = dict(account=args.account, qos=args.qos, mail=args.mail_user, python=py, tag=tag)
    files: Dict[str, str] = {}
    dev = {"paste": args.paste_device, "paste2": args.paste2_device}
    tlim = {"paste": time_paste, "paste2": args.time_paste2}
    for m in PAIRWISE_METHODS:
        if m not in methods:
            continue
        gpu = dev[m] == "gpu"
        arr = f"0-{n - 1}" + (f"%{args.max_concurrent}" if args.max_concurrent else "")
        files[f"{m}_pairs.sbatch"] = _sbatch(
            f"{m}_pairs", log_dir, args.gpu_partition if gpu else args.partition, args.cpus, mem_pairs,
            tlim[m], f"{py} {script} pairs --config {conf} --method {m} --pair-index \"$SLURM_ARRAY_TASK_ID\"",
            gres=args.gres if gpu else None, array=arr, env=paste_env, check_import="paste3",
            extra=gpu_extra if gpu else cpu_extra, **common)
        files[f"{m}_stack.sbatch"] = _sbatch(
            f"{m}_stack", log_dir, args.partition, args.cpus, mem_stack, args.time_stack,
            f"{py} {script} stack --config {conf} --method {m}", env=paste_env, check_import="paste3",
            extra=cpu_extra, **common)
    if "gpsa" in methods:
        files["gpsa.sbatch"] = _sbatch(
            "gpsa", log_dir, args.gpu_partition, args.cpus, mem_gpsa, args.time_gpsa,
            f"{py} {script} gpsa --config {conf}", gres=args.gres, env=gpsa_env, check_import="gpsa",
            extra=gpu_extra, **common)
    files["plot.sbatch"] = _sbatch(
        "plot", log_dir, args.partition, 2, args.mem_plot, args.time_plot,
        f"{py} {script} plot --config {conf}", env=paste_env, check_import="matplotlib", extra=cpu_extra, **common)

    sub = ["#!/bin/bash",
           "# Submit the 3D reconstruction jobs (generated by PASTE_PASTE2_GPSA_mouse_motor_cortex_3D.py make-slurm).",
           "# Refuses to run while jobs of an earlier submission are queued (FORCE=1 overrides).",
           "# Checks every sbatch file with 'sbatch --test-only' first (SKIP_PREFLIGHT=1 skips).",
           "set -euo pipefail",
           f"D={shlex.quote(str(sdir))}",
           'LOG="$D/submitted_jobs.txt"',
           'ME="${USER:-$(id -un)}"',
           'if [ -s "$LOG" ] && [ "${FORCE:-0}" != "1" ]; then',
           '  queued=$(squeue -h -u "$ME" -o %i) || { echo "squeue failed: cannot check for an earlier submission. '
           'Retry, or rerun with FORCE=1." >&2; exit 1; }',
           '  queued=$(printf "%s\\n" $queued | sed "s/_.*//" | sort -u)',
           '  for id in $(grep -v "^#" "$LOG" | awk "{print \\$2}"); do',
           '    if printf "%s\\n" $queued | grep -qx "$id"; then',
           '      echo "Jobs from an earlier submission are still queued or running (e.g. $id; see $LOG)." >&2',
           '      echo "Check squeue -u $ME; cancel them first, or rerun with FORCE=1." >&2',
           '      exit 1',
           '    fi',
           '  done',
           'fi',
           'if [ "${SKIP_PREFLIGHT:-0}" != "1" ]; then',
           '  for f in "$D"/*.sbatch; do',
           '    if ! msg=$(sbatch --test-only "$f" 2>&1); then',
           '      echo "Preflight failed for $f (nothing was submitted):" >&2; echo "$msg" >&2; exit 1',
           '    fi',
           '  done',
           '  echo "preflight OK (sbatch --test-only)"',
           'fi',
           'sub() {',
           '  local o',
           '  o=$(sbatch --parsable "$@") || { echo "ERROR: sbatch $* failed; later jobs were NOT submitted" >&2; return 1; }',
           '  o=${o%%;*}',
           '  [[ "$o" =~ ^[0-9]+$ ]] || { echo "ERROR: unexpected sbatch output: $o" >&2; return 1; }',
           '  echo "$o"',
           '}',
           'echo "# submitted $(date)" >> "$LOG"',
           'PLOT_DEPS=""']
    for m in PAIRWISE_METHODS:
        if m not in methods:
            continue
        M = m.upper()
        sub += [f'{M}_PAIRS=$(sub "$D/{m}_pairs.sbatch"); echo "{m}_pairs ${M}_PAIRS" >> "$LOG"',
                f'{M}_STACK=$(sub --dependency=afterok:${M}_PAIRS "$D/{m}_stack.sbatch"); '
                f'echo "{m}_stack ${M}_STACK" >> "$LOG"',
                f'echo "{METHOD_LABEL[m]}: pairs array ${M}_PAIRS, stack ${M}_STACK"',
                f'PLOT_DEPS="$PLOT_DEPS:${M}_STACK"']
    if "gpsa" in methods:
        sub += ['GPSA=$(sub "$D/gpsa.sbatch"); echo "gpsa $GPSA" >> "$LOG"',
                'echo "GPSA: $GPSA"',
                'PLOT_DEPS="$PLOT_DEPS:$GPSA"']
    sub += ['if [ -n "$PLOT_DEPS" ]; then PLOT=$(sub --dependency=afterany$PLOT_DEPS "$D/plot.sbatch");',
            'else PLOT=$(sub "$D/plot.sbatch"); fi',
            'echo "plot $PLOT" >> "$LOG"',
            'echo "plot: $PLOT"',
            f'echo "Monitor: squeue -u $ME ; python {script} status --config {conf}"']
    files["submit_all.sh"] = "\n".join(sub) + "\n"

    for name, text in files.items():
        path = sdir / name
        with open(path, "w", newline="\n", encoding="utf-8") as f:
            f.write(text)
        os.chmod(path, 0o755)
    print("Wrote:")
    for name in files:
        print(f"  {sdir / name}")
    print(f"\nPairs per pairwise method: {n} (array 0-{n - 1}). Memory: pairs {mem_pairs}, stack {mem_stack}, "
          f"GPSA {mem_gpsa}. Time: PASTE {time_paste}, PASTE2 {args.time_paste2}, GPSA {args.time_gpsa}.")
    if "gpsa" in methods and est.get("gpsa_gpu_gb", 0) > 20:
        print(f"GPSA needs ~{est['gpsa_gpu_gb']:.0f} GB of GPU memory: make sure --gres / "
              f"--extra-sbatch-gpu selects a GPU that large.")
    print("Read the .sbatch files, then submit with:\n  bash " + shlex.quote(str(sdir / "submit_all.sh")))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog=SCRIPT_PATH.name,
        description="3D reconstruction with PASTE, PASTE2 and GPSA (motor cortex benchmark settings). "
                    "Use configure to set the slice order.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--version", action="version", version=SCRIPT_VERSION)
    sp = p.add_subparsers(dest="cmd")
    sp.required = True

    s = sp.add_parser("inspect", help="describe an .h5ad and suggest keys / slice orders")
    s.add_argument("--input", required=True)
    s.add_argument("--slice-key", default=None)
    s.set_defaults(func=cmd_inspect)

    s = sp.add_parser("check-env", help="check that this Python env can run the given methods")
    s.add_argument("--methods", default="paste,paste2,gpsa")
    s.add_argument("--require-gpu", action="store_true", help="fail unless torch sees a CUDA GPU")
    s.add_argument("--input", default=None, help="also test reading this .h5ad and writing h5ad files")
    s.set_defaults(func=cmd_check_env)

    s = sp.add_parser("configure", help="validate the dataset and write OUT/config.json")
    s.add_argument("--input", required=True)
    s.add_argument("--out-dir", required=True)
    s.add_argument("--slice-key", required=True)
    s.add_argument("--slice-order", required=True,
                   choices=["appearance", "natural", "categories", "name-number", "by-key", "list"],
                   help="Z order of the stack. appearance = first appearance in the file (what the motor "
                        "cortex run used); natural = natural sort of the names (numeric ids by value); "
                        "categories = categorical order; name-number = the last number in each name; "
                        "by-key = per-slice median of --order-key; list = --slice-order-list/-file")
    s.add_argument("--order-key", default=None, help="numeric obs column for --slice-order by-key")
    s.add_argument("--descending", action="store_true", help="reverse the slice order")
    s.add_argument("--slice-order-list", default=None, help="comma-separated slice ids (with --slice-order list)")
    s.add_argument("--slice-order-file", default=None, help="file with one slice id per line")
    s.add_argument("--exclude-slices", default=None, help="comma-separated slice ids to leave out")
    s.add_argument("--max-slices", type=int, default=None, help="keep only the first N slices (smoke tests)")
    s.add_argument("--spatial-key", default="spatial", help="obsm key with x/y ('none' = do not use obsm)")
    s.add_argument("--spatial-cols", default=None,
                   help="x,y: two obs columns (take priority), columns of an obsm DataFrame, or numbers (obsm array)")
    s.add_argument("--label-key", default=None, help="obs column used to colour plots (optional)")
    s.add_argument("--layer", default=None, help="use this layer instead of .X")
    s.add_argument("--use-raw", action="store_true", help="use .raw instead of .X")
    s.add_argument("--subset", action="append", default=None, metavar="KEY=VALUE[,VALUE]",
                   help="keep only these cells (repeatable)")
    s.add_argument("--allow-mixed-slices", action="store_true",
                   help="do not stop when a specimen-like column varies within slices")
    s.add_argument("--methods", default="paste,paste2,gpsa", help="methods to validate and run")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--max-cells-per-slice", type=int, default=None, help="sets both caps below (smoke tests)")
    s.add_argument("--paste-max-cells-per-slice", type=int, default=None,
                   help="fit PASTE/PASTE2 maps on at most N cells per slice (rigid transform applied to all)")
    s.add_argument("--gpsa-max-cells-per-slice", type=int, default=None,
                   help="fit GPSA on at most N cells per slice (only those get coordinates)")
    s.add_argument("--no-gpu", action="store_true", help="PASTE/PASTE2 on CPU even if a GPU is visible")
    s.add_argument("--paste-alpha", type=float, default=None, help="benchmark: 0.1")
    s.add_argument("--paste2-overlap-fraction", type=float, default=None, help="benchmark: 0.7")
    s.add_argument("--paste2-max-iter", type=int, default=None, help="benchmark: 100")
    s.add_argument("--paste-emd-max-iter", type=int, default=None,
                   help="EMD iteration budget for PASTE and PASTE2 (benchmark: paste3 default, 100000 / "
                        "1000000).")
    s.add_argument("--gpsa-epochs", type=int, default=None, help="benchmark: 5000")
    s.add_argument("--gpsa-m", type=int, default=None, help="m_G and m_X_per_view; benchmark: 100")
    s.add_argument("--gpsa-n-genes", type=int, default=None, help="benchmark: 10")
    s.add_argument("--gpsa-r2-threshold", type=float, default=None, help="benchmark: 0.0")
    s.add_argument("--gpsa-ref-slice-idx", type=int, default=None, help="benchmark: middle slice")
    s.add_argument("--gpsa-float64", action="store_true", help="GPSA in float64 (Cholesky failures)")
    s.add_argument("--gpsa-use-hvgs", action="store_true", help="restrict GPSA genes to var['highly_variable']")
    s.add_argument("--gpsa-checkpoint-every", type=int, default=None, help="default 250 epochs; 0 = off")
    s.add_argument("--force", action="store_true",
                   help="replace an existing config.json with other settings (old results move to OUT/stale_*)")
    s.set_defaults(func=cmd_configure)

    s = sp.add_parser("pairs", help="PASTE/PASTE2 maps for consecutive pairs (one SLURM array task each)")
    s.add_argument("--config", required=True)
    s.add_argument("--method", required=True, choices=list(PAIRWISE_METHODS))
    s.add_argument("--pair-index", default=None, help="pair i aligns slice i to i+1; '3' or '0,3,5-7'. "
                                                      "Default: $SLURM_ARRAY_TASK_ID")
    s.add_argument("--all", action="store_true", help="all pairs, one after another")
    s.add_argument("--overwrite", action="store_true", help="recompute pairs that already have a pi file")
    s.set_defaults(func=cmd_pairs)

    s = sp.add_parser("stack", help="combine all pair maps into OUT/paste_3d.h5ad or paste2_3d.h5ad")
    s.add_argument("--config", required=True)
    s.add_argument("--method", required=True, choices=list(PAIRWISE_METHODS))
    s.add_argument("--pi-dir", default=None, help="read pi files from this folder instead")
    s.set_defaults(func=cmd_stack)

    s = sp.add_parser("gpsa", help="joint GPSA fit of all slices -> OUT/gpsa_3d.h5ad")
    s.add_argument("--config", required=True)
    s.add_argument("--overwrite", action="store_true", help="refit even if gpsa_3d.h5ad exists")
    s.add_argument("--no-resume", action="store_true", help="ignore an existing checkpoint")
    s.set_defaults(func=cmd_gpsa)

    s = sp.add_parser("plot", help="3D figures of every finished method")
    s.add_argument("--config", required=True)
    s.set_defaults(func=cmd_plot)

    s = sp.add_parser("status", help="progress, unaligned pairs, GPSA state, recovery commands")
    s.add_argument("--config", required=True)
    s.set_defaults(func=cmd_status)

    s = sp.add_parser("run", help="run methods in this process (no SLURM)")
    s.add_argument("--config", required=True)
    s.add_argument("--methods", default=None, help="default: the methods given to configure")
    s.add_argument("--overwrite", action="store_true")
    s.add_argument("--no-plot", action="store_true")
    s.set_defaults(func=cmd_run)

    s = sp.add_parser("make-slurm", help="write sbatch files and submit_all.sh into OUT/slurm/")
    s.add_argument("--config", required=True)
    s.add_argument("--methods", default=None, help="default: the methods given to configure")
    s.add_argument("--partition", default="shared", help="CPU partition (stack, plot, CPU pairs)")
    s.add_argument("--gpu-partition", default="gpu")
    s.add_argument("--gres", default="gpu:1")
    s.add_argument("--account", default=None)
    s.add_argument("--qos", default=None)
    s.add_argument("--mail-user", default=None)
    s.add_argument("--extra-sbatch", action="append", default=None,
                   help="extra #SBATCH option for every job, e.g. --extra-sbatch=--nice=10 (repeatable)")
    s.add_argument("--extra-sbatch-gpu", action="append", default=None,
                   help="extra #SBATCH option for GPU jobs only, e.g. --extra-sbatch-gpu=--constraint=a100")
    s.add_argument("--extra-sbatch-cpu", action="append", default=None,
                   help="extra #SBATCH option for CPU jobs only")
    s.add_argument("--env", default="source ~/.bashrc; conda activate paste3",
                   help="shell lines (';'-separated) that activate the env for all jobs")
    s.add_argument("--paste-env", default=None, help="override --env for PASTE/PASTE2/stack/plot jobs")
    s.add_argument("--gpsa-env", default=None, help="override --env for the GPSA job")
    s.add_argument("--python", default="python")
    s.add_argument("--paste-device", choices=["gpu", "cpu"], default="gpu")
    s.add_argument("--paste2-device", choices=["gpu", "cpu"], default="gpu")
    s.add_argument("--cpus", type=int, default=4)
    s.add_argument("--max-concurrent", type=int, default=0, help="limit running array tasks (0 = no limit)")
    s.add_argument("--time-paste", default=None, help="default 04:00:00 (2-00:00:00 with a raised EMD budget)")
    s.add_argument("--time-paste2", default="3-00:00:00")
    s.add_argument("--time-gpsa", default="2-00:00:00")
    s.add_argument("--time-stack", default="04:00:00")
    s.add_argument("--time-plot", default="01:00:00")
    s.add_argument("--mem-pairs", default=None, help="default: from configure's estimate, at least 32G")
    s.add_argument("--mem-stack", default=None, help="default: from configure's estimate, at least 64G")
    s.add_argument("--mem-gpsa", default=None, help="default: from configure's estimate, at least 64G")
    s.add_argument("--mem-plot", default="16G")
    s.set_defaults(func=cmd_make_slurm)
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)

if __name__ == "__main__":
    main()
