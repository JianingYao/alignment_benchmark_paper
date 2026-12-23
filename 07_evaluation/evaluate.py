"""Command line evaluation for paired sections, stacks, mixed resolutions and CCF.

Run python evaluate.py COMMAND --help for input fields. H5AD inputs contain
one section each. Geometry tables contain matched truth and prediction rows.
Example: python evaluate.py mpari --reference a.h5ad --query b.h5ad
    --coordinate-key xy --label-key domain --output scores.csv
"""
import argparse
from pathlib import Path

import pandas as pd
from utils.inputs import read_section


def parser():
    root = argparse.ArgumentParser(description=__doc__)
    commands = root.add_subparsers(dest="task", required=True)
    for name in ("mnn", "mpari", "gene", "tissue", "ccf", "pairwise",
                 "reconstruction", "cross-resolution", "tau"):
        p = commands.add_parser(name)
        add = p.add_argument
        add("--output", type=Path, required=True)
        if name in ("mnn", "mpari", "gene", "tissue"):
            add("--reference", required=True)
            add("--query", required=True)
            add("--coordinate-key", required=True, help="obsm key")
            add("--query-coordinate-key")
            add("--columns", type=int, nargs="+", help="zero-based coordinate columns")
            if name != "gene":
                add("--label-key", required=True, help="obs key")
                add("--query-label-key")
            if name == "mnn":
                add("--backend", choices=["exact", "hnsw"], default="hnsw")
                add("--threads", type=int)
                add("--coverage-threshold", type=float, default=.8)
                add("--k", type=int, default=1)
                add("--step-k", type=int, default=5)
                add("--kmax", type=int, default=200)
            elif name == "mpari":
                add("--k", type=int, default=5)
            elif name == "tissue":
                add("--grid-size", type=float, default=300)
                add("--kind", choices=["domain", "cell_type"], default="domain")
            else:
                add("--grid-size", type=float, required=True)
                add("--genes", type=Path, help="one gene per line")
                add("--mode", choices=["as_is", "log1p", "total_log1p"], default="as_is")
                add("--layer")
                add("--min-grids-nz", type=int, default=0)
                add("--min-fraction", type=float, default=.5)
            continue
        add("--input", required=True, help="CSV file")
        if name == "tau":
            add("--pairs", help="CSV with orientation, slice1, slice2")
            add("--lower-is-better", nargs="+", default=[])
            add("--min-methods", type=int, default=3)
            continue
        for field in ("truth", "prediction"):
            add("--"+field+"-columns", nargs=3 if name == "ccf" else 2, required=True,
                help="AP DV ML in mm" if name == "ccf" else "in-plane coordinates in micrometers")
        add("--id-key", help="check unique IDs within each group")
        if name != "ccf":
            add("--group-key", required=True)
            if name == "cross-resolution":
                add("--anchor", required=True)
            else:
                add("--order", nargs=2 if name == "pairwise" else "+", required=True,
                    help="reference then moving, or sections in stack order")
    return root


def two_sections(a):
    label = getattr(a, "label_key", None)
    x, u = read_section(a.reference, a.coordinate_key, label_key=label, columns=a.columns)
    y, v = read_section(a.query, a.query_coordinate_key or a.coordinate_key,
                        label_key=getattr(a, "query_label_key", None) or label, columns=a.columns)
    if a.task == "mnn":
        from spatial_label_correspondence.MNN_accuracy import compute_mnn_accuracy
        return compute_mnn_accuracy(x, y, u, v, backend=a.backend, threads=a.threads,
                                    coverage_threshold=a.coverage_threshold, k=a.k,
                                    step_k=a.step_k, kmax=a.kmax)
    if a.task == "mpari":
        from spatial_label_correspondence.MPARI import compute_mpari
        return compute_mpari(x, y, u, v, k=a.k)
    if a.task == "tissue":
        from tissue_correspondence.tissue_correspondence import tissue_correspondence
        return tissue_correspondence(x, y, u, v, kind=a.kind, grid_size=a.grid_size)

    from gene_expression_similarity.gene_expression_similarity import (
        compute_grid_similarity, prepare_expression)
    u, v = [prepare_expression(obj, mode=a.mode, layer=a.layer) for obj in (u, v)]
    u.obsm[a.coordinate_key], v.obsm[a.coordinate_key] = x, y
    genes = a.genes.read_text().splitlines() if a.genes else None
    scores = compute_grid_similarity(u, v, coord_key=a.coordinate_key, grid_size=a.grid_size,
                                     min_grids_nz=a.min_grids_nz, gene_list=genes,
                                     min_fraction=a.min_fraction)
    return scores.rename_axis("gene").reset_index()


def geometry(a):
    from geometric_accuracy.RMSE import (compute_ccf_rmse, compute_pairwise_rmse,
                                          reconstruction_scores, cross_resolution_rmse)
    group = getattr(a, "group_key", None)
    data = pd.read_csv(a.input, dtype={k: str for k in (group, a.id_key) if k},
                       float_precision="round_trip")

    def extract(frame):
        if a.id_key and (frame[a.id_key].isna().any() or frame[a.id_key].duplicated().any()):
            raise ValueError("Missing or duplicate observation ID within a group.")
        return frame[a.truth_columns].to_numpy(), frame[a.prediction_columns].to_numpy()

    if a.task == "ccf":
        return {"": compute_ccf_rmse(*extract(data))}
    if data[group].isna().any():
        raise ValueError("Missing group ID.")
    groups = {k: extract(g) for k, g in data.groupby(group, sort=False)}
    if a.task == "cross-resolution":
        scores, summary = cross_resolution_rmse(groups, a.anchor)
    else:
        if set(groups) != set(a.order) or len(groups) != len(a.order):
            raise ValueError("List every group exactly once in --order.")
        views = [groups[k] for k in a.order]
        if a.task == "pairwise":
            return {"": compute_pairwise_rmse(*views[0], *views[1])}
        scores, summary = reconstruction_scores(views)
        for col in ("reference_slice", "moving_slice"):
            scores[col] = scores[col].map(dict(enumerate(a.order)))
    return {"": scores, ".summary": summary}


def main(argv=None):
    a = parser().parse_args(argv)
    if a.task == "tau":
        from metric_agreement.kendall_tau import kendall_agreement
        tables = kendall_agreement(pd.read_csv(a.input, float_precision="round_trip"),
                                   lower_is_better=a.lower_is_better, min_methods=a.min_methods,
                                   pairs=pd.read_csv(a.pairs) if a.pairs else None)
        out = dict(zip(("", ".by_condition", ".overall"), tables))
    elif hasattr(a, "reference"):
        out = {"": two_sections(a)}
    else:
        out = geometry(a)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    for suffix, table in out.items():
        if isinstance(table, dict):
            table = pd.DataFrame([table])
        path = a.output.with_name(a.output.stem + suffix + a.output.suffix)
        table.to_csv(path, index=False)


if __name__ == "__main__":
    main()
