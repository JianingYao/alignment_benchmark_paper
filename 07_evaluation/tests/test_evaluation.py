"""Regression checks for pairwise, stack, cross-resolution and CCF evaluation."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd

from evaluate import main
from geometric_accuracy.RMSE import (compute_ccf_rmse, compute_pairwise_rmse,
                                      reconstruction_scores, cross_resolution_rmse)
from metric_agreement.kendall_tau import kendall_agreement
from utils.inputs import matched_coordinates


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.x = np.array([[0., 0.], [2., 0.], [0., 1.], [2., 1.]])
        self.y = 2*self.x @ np.array([[0., 1.], [-1., 0.]]) + 8

    def test_reference(self):
        error = compute_pairwise_rmse(self.x, self.y, self.x, self.y+[0, 6])
        self.assertAlmostEqual(error["rmse_um"], 3.)
        groups = {"a": (self.x, self.y), "b": (self.x, self.y+[0, 6])}
        _, stats = cross_resolution_rmse(groups, "a")
        self.assertAlmostEqual(stats["rmse_um"], 3/np.sqrt(2))

    def test_relative_flip(self):
        view = self.x, self.y
        mirror = self.x, self.y*[-1, 1]
        table, summary = reconstruction_scores([mirror, mirror, view])
        local = table[table.scenario == "local_forward"]
        self.assertEqual(list(local.is_reflected), [False, True])
        self.assertTrue(np.isnan(local.rotation_error_deg.iloc[-1]))
        self.assertEqual(len(summary), 6)

    def test_coordinates(self):
        a = pd.DataFrame({"id": ["a", "b"], "x": [1, 2]})
        x, y = matched_coordinates(a, a.iloc[::-1], "id", ["x"], ["x"])
        np.testing.assert_equal(x, y)
        with self.assertRaises(ValueError):
            matched_coordinates(a, a.iloc[:1], "id", ["x"], ["x"])
        result = compute_ccf_rmse([[0,0,0]], [[3,4,0]])
        self.assertEqual(result["rmse_3D_mm"], 5)

    def test_rank_direction(self):
        df = pd.DataFrame(dict(dataset="d", slice1=0, slice2=1, method=list("abcabc"),
                               metric=["error"]*3+["score"]*3, value=[1,2,3,3,2,1]))
        self.assertEqual(kendall_agreement(df, lower_is_better=["error"])[2].median_tau_b.iloc[0], 1)

    def test_h5ad(self):
        with TemporaryDirectory() as folder:
            files = [str(Path(folder)/name) for name in ("r.h5ad", "q.h5ad", "out.csv")]
            for key, path in zip(["a","b"], files):
                obj = ad.AnnData(np.arange(25.).reshape(-1,1))
                obj.obsm[key] = np.indices((5,5)).reshape(2,-1).T.astype(float)
                obj.obs[key] = ["x"]*10 + ["y"]*15
                obj.write_h5ad(path)
            args = ["--reference",files[0],"--query",files[1],"--output",files[2],
                    "--coordinate-key","a","--query-coordinate-key","b"]
            labels = ["--label-key","a","--query-label-key","b"]
            for task, extra, col in [
                ("mnn", labels+["--backend","exact"], "accuracy"),
                ("mnn", labels+["--threads","1"], "accuracy"),
                ("mpari", labels+["--k","1"], "mpari"),
                ("gene", ["--grid-size","1"], "pcc_all"),
                ("tissue", labels+["--grid-size","1"], "shared_fraction_of_union")]:
                with self.subTest(task=task):
                    main([task]+args+extra)
                    self.assertAlmostEqual(pd.read_csv(files[2])[col].iloc[0], 1.)

    def test_stack_cli(self):
        with TemporaryDirectory() as folder:
            src, dst = [Path(folder)/name for name in ("input.csv", "scores.csv")]
            df = pd.DataFrame(np.column_stack([self.x, self.y]), columns=list("xyuv"))
            pd.concat([df.assign(section=i) for i in ("late", "early")]).to_csv(src, index=False)
            args = ["--input", str(src), "--output", str(dst), "--truth-columns", "x", "y",
                    "--prediction-columns", "u", "v", "--group-key", "section"]
            main(["reconstruction"] + args + ["--order", "early", "late"])
            self.assertEqual(pd.read_csv(dst).reference_slice.iloc[0], "early")
            self.assertAlmostEqual(pd.read_csv(dst.with_suffix(".summary.csv")).local_forward[0], 0.)
            main(["pairwise"] + args + ["--order", "early", "late"])
            self.assertAlmostEqual(pd.read_csv(dst).rmse_um[0], 0.)
            main(["cross-resolution"] + args + ["--anchor", "late"])
            self.assertAlmostEqual(pd.read_csv(dst).rmse_um.max(), 0.)
