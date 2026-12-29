"""Leakage-resistant molecular-pair grouping, splitting, and undersampling."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from rdkit import Chem
from sklearn.model_selection import train_test_split


@dataclass(frozen=True)
class GroupedSplit:
    """Indices and group-level manifest produced by a pair-grouped split."""

    train_indices: tuple[int, ...]
    validation_indices: tuple[int, ...]
    manifest: pd.DataFrame


def canonicalize_smiles(smiles: str) -> str | None:
    """Return RDKit canonical SMILES (with atom-map numbers cleared), or None if invalid."""
    if not isinstance(smiles, str) or not smiles.strip():
        return None
    mol = Chem.MolFromSmiles(smiles.strip())
    if mol is None:
        return None
    for atom in mol.GetAtoms():
        if atom.GetAtomMapNum():
            atom.SetAtomMapNum(0)
    return Chem.MolToSmiles(mol, canonical=True)


def canonical_pair_key(smiles_a: str, smiles_b: str) -> str | None:
    """Return an order-invariant key for an unordered molecular pair (A, B)."""
    ca = canonicalize_smiles(smiles_a)
    cb = canonicalize_smiles(smiles_b)
    if ca is None or cb is None:
        return None
    first, second = sorted((ca, cb))
    return f"{first}||{second}"


def grouped_stratified_split(
    labels,
    pair_keys,
    *,
    validation_fraction: float = 0.1,
    seed: int = 42,
) -> GroupedSplit:
    """Split unordered physical pair groups before selecting augmented rows.

    Guarantees that all directional permutations (A-B and B-A) of the same
    physical molecular pair stay in the same split, and verifies that both
    train and validation splits cover every class present in the input.
    """
    labels = np.asarray(labels, dtype=np.int64)
    pair_keys = np.asarray(pair_keys, dtype=str)
    if len(labels) != len(pair_keys):
        raise ValueError("labels and pair_keys must have the same length")
    if not 0.0 < validation_fraction < 1.0:
        raise ValueError("validation_fraction must be in (0, 1)")
    if np.any(np.char.strip(pair_keys) == ""):
        raise ValueError("pair_keys must be non-empty strings")

    rows = pd.DataFrame(
        {
            "row_index": np.arange(len(labels), dtype=np.int64),
            "pair_key": pair_keys,
            "label_int": labels,
        }
    )
    label_counts = rows.groupby("pair_key")["label_int"].nunique()
    conflicting = label_counts[label_counts.gt(1)]
    if not conflicting.empty:
        raise ValueError(
            f"{len(conflicting)} pair groups contain conflicting labels"
        )

    groups = (
        rows.groupby("pair_key", sort=True)
        .agg(
            label_int=("label_int", "first"),
            augmented_row_count=("row_index", "size"),
        )
        .reset_index()
    )
    class_group_counts = groups["label_int"].value_counts()
    if class_group_counts.min() < 2:
        raise ValueError(
            "Every class needs at least 2 distinct pair groups for stratified splitting"
        )

    expected_classes = set(groups["label_int"].unique().tolist())
    num_classes = len(expected_classes)
    val_group_count = int(np.ceil(len(groups) * validation_fraction))
    if val_group_count < num_classes:
        raise ValueError("Validation split is too small to cover every class")
    if len(groups) - val_group_count < num_classes:
        raise ValueError("Training split is too small to cover every class")

    train_keys, val_keys = train_test_split(
        groups["pair_key"].to_numpy(),
        test_size=validation_fraction,
        random_state=seed,
        stratify=groups["label_int"].to_numpy(),
    )
    train_key_set = set(train_keys)
    val_key_set = set(val_keys)
    if train_key_set.intersection(val_key_set):
        raise AssertionError("Pair-group overlap detected after split")

    train_classes = set(
        groups.loc[groups["pair_key"].isin(train_key_set), "label_int"].unique().tolist()
    )
    val_classes = set(
        groups.loc[groups["pair_key"].isin(val_key_set), "label_int"].unique().tolist()
    )
    if train_classes != expected_classes or val_classes != expected_classes:
        raise ValueError(
            "Stratified split failed to cover every class in both train and validation; "
            "increase --val-fraction or provide more pair groups per class."
        )

    split_by_key = {
        **{k: "train" for k in train_key_set},
        **{k: "validation" for k in val_key_set},
    }
    groups["split"] = groups["pair_key"].map(split_by_key)
    groups["seed"] = seed
    groups["validation_fraction"] = validation_fraction
    groups = groups[
        [
            "pair_key",
            "label_int",
            "split",
            "augmented_row_count",
            "seed",
            "validation_fraction",
        ]
    ].sort_values(["split", "label_int", "pair_key"])

    row_splits = rows["pair_key"].map(split_by_key)
    train_indices = tuple(
        rows.loc[row_splits.eq("train"), "row_index"].astype(int)
    )
    validation_indices = tuple(
        rows.loc[row_splits.eq("validation"), "row_index"].astype(int)
    )
    return GroupedSplit(
        train_indices=train_indices,
        validation_indices=validation_indices,
        manifest=groups.reset_index(drop=True),
    )


def undersample_pair_groups(
    indices,
    labels,
    pair_keys,
    *,
    max_per_class: int | None = None,
    seed: int = 42,
) -> tuple[int, ...]:
    """Randomly undersample physical pair groups per class to balance training.

    If max_per_class is None, downsamples each class to the minority class's
    pair-group count. All augmented rows belonging to selected pair groups are
    retained.
    """
    indices = np.asarray(indices, dtype=np.int64)
    sub_labels = np.asarray(labels, dtype=np.int64)[indices]
    sub_keys = np.asarray(pair_keys, dtype=str)[indices]

    rows = pd.DataFrame(
        {
            "row_index": indices,
            "pair_key": sub_keys,
            "label_int": sub_labels,
        }
    )
    groups = (
        rows.groupby("pair_key", sort=True)
        .agg(label_int=("label_int", "first"))
        .reset_index()
    )
    counts = groups["label_int"].value_counts()
    target = int(counts.min()) if max_per_class is None else int(max_per_class)

    rng = np.random.default_rng(seed)
    selected_keys = []
    for cls in sorted(counts.index):
        cls_keys = groups.loc[groups["label_int"] == cls, "pair_key"].to_numpy()
        n_keep = min(len(cls_keys), target)
        chosen = rng.choice(cls_keys, size=n_keep, replace=False)
        selected_keys.extend(chosen.tolist())

    selected_set = set(selected_keys)
    kept = rows.loc[rows["pair_key"].isin(selected_set), "row_index"].astype(int)
    return tuple(kept.tolist())
