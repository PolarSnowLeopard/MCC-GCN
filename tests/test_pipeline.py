"""Unit tests for core MCC-GCN data, splitting, and model invariants."""

import os
import tempfile
import unittest

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.loader import DataLoader

from mcc_gcn.data.dataset import GraphDataLoader
from mcc_gcn.data.splitting import (
    canonical_pair_key,
    grouped_stratified_split,
    undersample_pair_groups,
)
from mcc_gcn.models.gcn import GCNNet, evaluate
from scripts.prepare_data import parse_strict_int_label


class TestSplittingAndLabels(unittest.TestCase):
    def test_canonical_pair_key_is_order_invariant(self):
        k1 = canonical_pair_key("CCO", "OC(=O)CC(=O)O")
        k2 = canonical_pair_key("O=C(O)CC(=O)O", "[CH3:1]CO")
        self.assertIsNotNone(k1)
        self.assertEqual(k1, k2)

    def test_grouped_split_keeps_bidirectional_pairs_together(self):
        pair_keys = [f"pair_{i}" for i in range(16) for _ in range(2)]
        labels = [i % 4 for i in range(16) for _ in range(2)]
        split = grouped_stratified_split(labels, pair_keys, validation_fraction=0.25, seed=42)
        train_keys = {pair_keys[i] for i in split.train_indices}
        val_keys = {pair_keys[i] for i in split.validation_indices}
        self.assertTrue(train_keys.isdisjoint(val_keys))
        self.assertEqual(len(split.train_indices) + len(split.validation_indices), len(labels))

    def test_grouped_split_rejects_missing_class_in_validation(self):
        # Class 0 has only 2 groups; 10% validation on 62 groups leaves class 0 uncovered
        pair_keys = [f"c0_{i}" for i in range(2)]
        labels = [0] * 2
        for cls in (1, 2, 3):
            pair_keys.extend(f"c{cls}_{i}" for i in range(20))
            labels.extend([cls] * 20)
        with self.assertRaises(ValueError):
            grouped_stratified_split(labels, pair_keys, validation_fraction=0.1, seed=42)

    def test_undersample_pair_groups_balances_classes(self):
        pair_keys = []
        labels = []
        counts = {0: 4, 1: 8, 2: 6, 3: 10}
        for cls, n in counts.items():
            for i in range(n):
                pair_keys.extend([f"c{cls}_{i}", f"c{cls}_{i}"])
                labels.extend([cls, cls])
        kept = undersample_pair_groups(range(len(labels)), labels, pair_keys, seed=42)
        kept_labels = [labels[i] for i in kept]
        self.assertEqual(np.bincount(kept_labels).tolist(), [8, 8, 8, 8])

    def test_parse_strict_int_label(self):
        self.assertEqual(parse_strict_int_label(2, 4), 2)
        self.assertEqual(parse_strict_int_label("3", 4), 3)
        self.assertEqual(parse_strict_int_label(1.0, 4), 1)
        self.assertIsNone(parse_strict_int_label(1.9, 4))
        self.assertIsNone(parse_strict_int_label(-0.1, 4))
        self.assertIsNone(parse_strict_int_label(4, 4))
        self.assertIsNone(parse_strict_int_label(True, 4))


class TestDatasetAndModelInvariants(unittest.TestCase):
    def _write_dummy_npz(self, path, include_pair_keys=True):
        V = np.zeros((2, 6, 34), dtype=np.float32)
        V[0, :3, 0] = 1.0
        V[1, :5, 1] = 1.0
        A = np.zeros((2, 6, 4, 6), dtype=np.float32)
        A[0, 0, 0, 1] = A[0, 1, 0, 0] = 1.0
        A[1, 0, 0, 1] = A[1, 1, 0, 0] = 1.0
        graph_size = np.array([3, 5], dtype=np.int32)
        masks = np.zeros((2, 6, 1), dtype=np.float32)
        masks[0, :3, 0] = 1.0
        masks[1, :5, 0] = 1.0
        kwargs = dict(
            V=V,
            A=A,
            labels=np.array([0, 2], dtype=np.int32),
            masks=masks,
            graph_size=graph_size,
            tags=np.asarray(["t0", "t1"], dtype=str),
        )
        if include_pair_keys:
            kwargs["pair_keys"] = np.asarray(["A||B", "C||D"], dtype=str)
        np.savez(path, **kwargs)

    def test_loader_trims_padded_nodes_and_enforces_pair_keys(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p_ok = os.path.join(tmpdir, "ok.npz")
            self._write_dummy_npz(p_ok, include_pair_keys=True)
            loader = GraphDataLoader(p_ok, require_pair_keys=True)
            self.assertEqual([g.x.shape[0] for g in loader.pyg_data], [3, 5])
            self.assertEqual(loader.pair_keys, ["A||B", "C||D"])

            p_no_keys = os.path.join(tmpdir, "nokeys.npz")
            self._write_dummy_npz(p_no_keys, include_pair_keys=False)
            with self.assertRaises(ValueError):
                GraphDataLoader(p_no_keys, require_pair_keys=True)

    def test_frozen_backbone_batchnorm_stays_in_eval_mode(self):
        model = GCNNet(num_classes=4)
        model.ft_setting(train_dense_layer=3)
        model.train()
        self.assertFalse(model.bn1.training)
        self.assertFalse(model.bn2.training)
        self.assertFalse(model.bn3.training)
        self.assertTrue(model.bn4.training)
        self.assertTrue(model.bn5.training)

    def test_loader_rejects_float_and_out_of_range_labels(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p_float = os.path.join(tmpdir, "float.npz")
            self._write_dummy_npz(p_float, include_pair_keys=True)
            with np.load(p_float, allow_pickle=False) as d:
                payload = {k: d[k] for k in d.files}
            payload["labels"] = np.array([0.8, 1.0], dtype=np.float32)
            np.savez(p_float, **payload)
            with self.assertRaises(ValueError):
                GraphDataLoader(p_float, require_pair_keys=True, num_classes=4)

            p_range = os.path.join(tmpdir, "range.npz")
            self._write_dummy_npz(p_range, include_pair_keys=True)
            with self.assertRaises(ValueError):
                GraphDataLoader(p_range, require_pair_keys=True, num_classes=2)

    def test_weighted_evaluate_loss_is_batch_size_invariant(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            p = os.path.join(tmpdir, "eval.npz")
            self._write_dummy_npz(p, include_pair_keys=True)
            items = GraphDataLoader(p, require_pair_keys=True, num_classes=4).pyg_data
            model = GCNNet(num_classes=4)
            criterion = nn.CrossEntropyLoss(weight=torch.tensor([1.0, 2.0, 5.0, 1.0]))
            device = torch.device("cpu")
            _, _, loss_bs1 = evaluate(model, DataLoader(items, batch_size=1), criterion, device)
            _, _, loss_bs2 = evaluate(model, DataLoader(items, batch_size=2), criterion, device)
            self.assertAlmostEqual(loss_bs1, loss_bs2, places=6)


if __name__ == "__main__":
    unittest.main()
