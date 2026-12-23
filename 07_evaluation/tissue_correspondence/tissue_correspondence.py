"""Pair screening for simulated tissue, using true in-plane coordinates only.

Tasks: simulated pairwise metric agreement and tissue correspondence analysis.
Use the retained observations, one label vector per section and 300 um tiles.
The shared domain screen intersects passing pairs across resolutions per axis.
Example: tissue_correspondence(x1, x2, labels1, labels2, kind="domain")
"""
import numpy as np
import pandas as pd
from utils.inputs import labeled


def tissue_correspondence(coords_ref, coords_query, labels_ref, labels_query, *,
                          grid_size=300., kind="domain", shared_min=0.8,
                          mass_min=0.5, effective_min=1.3, local_min=0.5,
                          domain_lift=0.2, cell_lift=0.05):
    x, a = labeled(coords_ref, labels_ref)
    y, b = labeled(coords_query, labels_query)
    if x.shape[1] != 2 or y.shape[1] != 2:
        raise ValueError("Project each section onto its two in-plane axes.")
    if kind not in ("domain", "cell_type") or grid_size <= 0:
        raise ValueError("Choose domain or cell_type and a positive grid size.")
    tiles = np.floor(np.concatenate([x, y]) / grid_size)
    keys, tile = np.unique(tiles, axis=0, return_inverse=True)
    classes, label = np.unique(np.concatenate([a, b]), return_inverse=True)
    tile, label = tile.ravel(), label.ravel()
    counts = np.zeros((2, len(keys), len(classes)))
    np.add.at(counts, ((np.arange(len(label)) >= len(x)).astype(int), tile, label), 1)
    a, b = counts
    na, nb = a.sum(axis=1), b.sum(axis=1)
    shared = (na > 0) & (nb > 0)
    n_a, n_b, n_shared = int((na > 0).sum()), int((nb > 0).sum()), int(shared.sum())
    if n_shared == 0:
        raise ValueError("No shared projected grids")
    global_a, global_b = a.sum(axis=0), b.sum(axis=0)
    pa, pb = global_a/global_a.sum(), global_b/global_b.sum()
    local_a = a[shared] / na[shared, None]
    local_b = b[shared] / nb[shared, None]
    same_by_tile = np.sum(local_a * local_b, axis=1)
    # The smaller per-tile count caps evidence from the denser slice.
    weights = np.minimum(na[shared], nb[shared])
    local_match = float(np.average(same_by_tile, weights=weights))
    chance_match = float(np.dot(pa, pb))
    prefix = kind
    result = {
        f"{prefix}_n_shared_labels": int(((global_a > 0) & (global_b > 0)).sum()),
        f"{prefix}_global_label_mass_overlap": float(np.minimum(pa, pb).sum()),
        f"{prefix}_effective_classes_min": float(min(1/np.sum(pa*pa), 1/np.sum(pb*pb))),
        f"{prefix}_same_label_in_shared_tiles": local_match,
        f"{prefix}_chance_same_label": chance_match,
        f"{prefix}_spatial_lift": local_match - chance_match,
        "n_shared_tiles": n_shared,
        "n_tiles_slice1": n_a,
        "n_tiles_slice2": n_b,
        "shared_fraction_of_smaller_slice": n_shared / min(n_a, n_b),
        "shared_fraction_of_union": n_shared / (n_a + n_b - n_shared),
    }
    eligible = (result["shared_fraction_of_smaller_slice"] >= shared_min
                and result[f"{kind}_global_label_mass_overlap"] >= mass_min)
    if kind == "domain":
        eligible = (eligible and result["domain_effective_classes_min"] >= effective_min
                    and local_match >= local_min and local_match - chance_match >= domain_lift)
    else:
        eligible = eligible and local_match - chance_match >= cell_lift
    result[f"{kind}_informative"] = bool(eligible)
    return result


def common_pairs(screen, resolutions, flag="domain_informative"):
    """Return orientation and pair keys passing at every requested resolution."""
    keys = ["orientation", "slice1", "slice2"]
    table = screen.pivot(index=keys, columns="resolution", values=flag)
    return table.index[table[list(resolutions)].eq(True).all(axis=1)].to_frame(index=False)
