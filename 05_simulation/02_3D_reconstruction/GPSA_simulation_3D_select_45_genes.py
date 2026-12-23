#!/usr/bin/env python3
"""Build the 45-gene inputs used for GPSA (gpsa_genes45/spots_{X,Y,Z}_g45.h5ad)."""
import argparse
import sys

import anndata as ad
import numpy as np

SIM = "/dcs04/hicks/data/multi-sample-alignment-benchmark/processed-data/simulation"
OUT = "/dcs04/hicks/data/multi-sample-alignment-benchmark/code/AnW/recon3d_spots_outputs/gpsa_genes45"
N_TOP = 45


def top_variable_genes(a, n_top):
    X = a.X.toarray() if hasattr(a.X, "toarray") else np.asarray(a.X)
    lib = X.sum(1, keepdims=True)
    lib[lib == 0] = 1
    Xn = np.log1p(X / lib * np.median(X.sum(1)))
    top = np.argsort(-Xn.var(0))[:n_top]
    keep = np.zeros(a.n_vars, bool)
    keep[top] = True
    return keep


def main():
    p = argparse.ArgumentParser()
    g = p.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--write", action="store_true")
    args = p.parse_args()
    ok = True
    for ax in ["X", "Y", "Z"]:
        a = ad.read_h5ad(f"{SIM}/spots_{ax}.h5ad")
        keep = top_variable_genes(a, N_TOP)
        genes = a.var_names[keep].to_numpy()
        out = f"{OUT}/spots_{ax}_g{N_TOP}.h5ad"
        if args.write:
            a[:, genes].copy().write_h5ad(out)
            print(f"spots_{ax}: wrote {out} ({a.n_obs} spots x {len(genes)} genes)")
        else:
            saved = ad.read_h5ad(out, backed="r")
            same = list(saved.var_names) == list(genes) and saved.n_obs == a.n_obs
            ok &= same
            print(f"spots_{ax}: saved file {'MATCHES' if same else 'DIFFERS FROM'} the criterion "
                  f"({saved.n_obs} spots x {saved.n_vars} genes)")
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()
