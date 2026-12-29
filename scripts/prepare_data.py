"""Curate molecular-pair CSV data, split by physical pair, and build NPZ graph features.

This script performs leakage-resistant data preparation using pure RDKit
(no CCDC license required):
  1. Validates and canonicalizes SMILES for both components.
  2. Filters invalid entries, identical-molecule pairs, non-integer/out-of-range labels,
     and label-conflicting pairs.
  3. Deduplicates unordered physical pairs (A-B and B-A share one pair_key).
  4. Validates RDKit graph featurization before splitting so manifests and NPZs
     remain strictly synchronized.
  5. Splits at the physical-pair level before optional bidirectional augmentation.

Usage:
    # Build leakage-free train/val splits with bidirectional augmentation:
    python scripts/prepare_data.py \
        --input my_pairs.csv \
        --output-dir data/prepared \
        --prefix pretrain \
        --val-fraction 0.1 \
        --augment

    # Build directional A-B and B-A test files for scripts/evaluate.py:
    python scripts/prepare_data.py \
        --input my_test.csv \
        --output-dir data/prepared \
        --prefix test \
        --mode eval
"""

import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mcc_gcn.data.splitting import (
    canonical_pair_key,
    canonicalize_smiles,
    grouped_stratified_split,
)
from mcc_gcn.featurize.cocrystal import Cocrystal
from mcc_gcn.featurize.rdkit_coformer import RDKitCoformer


def parse_args():
    p = argparse.ArgumentParser(
        description="Curate molecular-pair CSV data and build MCC-GCN NPZ features."
    )
    p.add_argument('--input', type=str, required=True, help='Input CSV file path')
    p.add_argument('--output-dir', type=str, required=True, help='Directory for output files')
    p.add_argument('--prefix', type=str, default='dataset', help='Output filename prefix')
    p.add_argument('--smiles1-col', type=str, default='smiles1', help='Column name for molecule 1 SMILES')
    p.add_argument('--smiles2-col', type=str, default='smiles2', help='Column name for molecule 2 SMILES')
    p.add_argument('--label-col', type=str, default='label', help='Column name for integer class label')
    p.add_argument('--tag-col', type=str, default=None, help='Optional identifier column name')
    p.add_argument('--num-classes', type=int, default=4, help='Number of valid classes (0..num_classes-1)')
    p.add_argument(
        '--mode',
        choices=['train', 'eval'],
        default='train',
        help='train: optional pair-level train/val split + augmentation; eval: export A-B and B-A NPZs.',
    )
    p.add_argument(
        '--val-fraction',
        type=float,
        default=0.0,
        help='Fraction of physical pairs held out for validation in train mode (0 disables splitting).',
    )
    p.add_argument(
        '--augment',
        action='store_true',
        help='Include both A-B and B-A molecular orders for each pair in train mode.',
    )
    p.add_argument('--seed', type=int, default=42, help='Random seed for stratified pair splitting')
    return p.parse_args()


def parse_strict_int_label(raw_value, num_classes):
    """Parse an exact integer label in [0, num_classes - 1], rejecting fractional floats."""
    if raw_value is None or isinstance(raw_value, bool):
        return None
    if isinstance(raw_value, (int, np.integer)):
        val = int(raw_value)
    elif isinstance(raw_value, (float, np.floating)):
        if math.isnan(raw_value) or math.isinf(raw_value) or not float(raw_value).is_integer():
            return None
        val = int(raw_value)
    elif isinstance(raw_value, str):
        text = raw_value.strip()
        if not text:
            return None
        try:
            fval = float(text)
        except ValueError:
            return None
        if math.isnan(fval) or math.isinf(fval) or not fval.is_integer():
            return None
        val = int(fval)
    else:
        return None
    return val if 0 <= val < num_classes else None


def featurize_pair(smiles1, smiles2):
    """Build (V, A, subgraph_size) for an ordered molecular pair via RDKit."""
    c1 = RDKitCoformer(smiles1, input_type='smiles')
    c2 = RDKitCoformer(smiles2, input_type='smiles')
    cc = Cocrystal(c1, c2)
    V = cc.VertexMatrix.feature_matrix().astype(np.float32)
    A = cc.CCGraphTensor(
        t_type='OnlyCovalentBond', hbond=False, pipi_stack=False, contact=False,
    ).astype(np.float32)
    return V, A, [c1.atom_number, c2.atom_number]


def curate_table(df, smiles1_col, smiles2_col, label_col, tag_col, num_classes):
    """Filter invalid SMILES, self-pairs, invalid labels, and conflicting duplicates."""
    required = [smiles1_col, smiles2_col, label_col]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing required column(s): {missing}")

    records = []
    stats = {
        'raw_rows': len(df),
        'invalid_smiles': 0,
        'self_pairs': 0,
        'invalid_label': 0,
        'conflicting_pairs_dropped': 0,
        'duplicate_rows_collapsed': 0,
        'featurize_failed': 0,
    }

    for idx, row in df.iterrows():
        raw_s1 = row[smiles1_col]
        raw_s2 = row[smiles2_col]
        s1 = canonicalize_smiles(raw_s1) if isinstance(raw_s1, str) else None
        s2 = canonicalize_smiles(raw_s2) if isinstance(raw_s2, str) else None
        if s1 is None or s2 is None:
            stats['invalid_smiles'] += 1
            continue
        if s1 == s2:
            stats['self_pairs'] += 1
            continue

        label = parse_strict_int_label(row[label_col], num_classes)
        if label is None:
            stats['invalid_label'] += 1
            continue

        pair_key = canonical_pair_key(s1, s2)
        tag = str(row[tag_col]) if tag_col and tag_col in df.columns else f"pair_{idx}"
        records.append({
            'smiles1': s1,
            'smiles2': s2,
            'label': label,
            'tag': tag,
            'pair_key': pair_key,
        })

    if not records:
        raise ValueError("No valid molecular pairs remained after filtering.")

    clean_df = pd.DataFrame(records)

    # Drop physical pairs with conflicting labels
    label_nunique = clean_df.groupby('pair_key')['label'].nunique()
    conflicting_keys = set(label_nunique[label_nunique > 1].index)
    if conflicting_keys:
        stats['conflicting_pairs_dropped'] = len(conflicting_keys)
        clean_df = clean_df[~clean_df['pair_key'].isin(conflicting_keys)].copy()

    # Collapse exact physical-pair duplicates (same unordered pair and same label)
    before_dedup = len(clean_df)
    clean_df = clean_df.drop_duplicates(subset=['pair_key'], keep='first').reset_index(drop=True)
    stats['duplicate_rows_collapsed'] = before_dedup - len(clean_df)

    # Pre-featurize both directions before splitting so manifests match NPZs 1:1
    valid_rows = []
    feature_cache = {}
    for _, row in tqdm(clean_df.iterrows(), total=len(clean_df), desc="Featurizing curated pairs"):
        try:
            ab = featurize_pair(row['smiles1'], row['smiles2'])
            ba = featurize_pair(row['smiles2'], row['smiles1'])
        except Exception as exc:
            stats['featurize_failed'] += 1
            print(f"Dropping pair {row['tag']} due to featurization error: {exc}")
            continue
        feature_cache[row['pair_key']] = (ab, ba)
        valid_rows.append(row.to_dict())

    if not valid_rows:
        raise ValueError("No molecular pairs remained after featurization.")

    curated_df = pd.DataFrame(valid_rows).reset_index(drop=True)
    stats['curated_pairs'] = len(curated_df)
    return curated_df, feature_cache, stats


def save_npz_from_cache(rows_df, feature_cache, save_path, direction_col='direction'):
    """Write pre-computed graph features into a pickle-free NPZ archive."""
    V_list, A_list, labels, tags, pair_keys, subgraph_sizes = [], [], [], [], [], []

    for _, row in rows_df.iterrows():
        ab, ba = feature_cache[row['pair_key']]
        V, A, sub = ab if row[direction_col] == 'ab' else ba
        V_list.append(V)
        A_list.append(A)
        labels.append(int(row['label']))
        tags.append(str(row['tag']))
        pair_keys.append(str(row['pair_key']))
        subgraph_sizes.append(sub)

    graph_sizes = np.array([v.shape[0] for v in V_list], dtype=np.int32)
    max_size = int(graph_sizes.max())

    V_pad = np.stack([
        np.pad(v, ((0, max_size - v.shape[0]), (0, 0)), mode='constant')
        for v in V_list
    ])
    A_pad = np.stack([
        np.pad(a, ((0, max_size - a.shape[0]), (0, 0), (0, max_size - a.shape[0])), mode='constant')
        for a in A_list
    ])
    masks = np.array([
        np.pad(np.ones((s, 1), dtype=np.float32), ((0, max_size - s), (0, 0)), mode='constant')
        for s in graph_sizes
    ], dtype=np.float32)

    np.savez(
        save_path,
        V=V_pad,
        A=A_pad,
        labels=np.array(labels, dtype=np.int32),
        masks=masks,
        graph_size=graph_sizes,
        tags=np.asarray(tags, dtype=str),
        pair_keys=np.asarray(pair_keys, dtype=str),
        directions=np.asarray(rows_df[direction_col], dtype=str),
        subgraph_size=np.array(subgraph_sizes, dtype=np.int32),
    )
    print(f"Saved {len(V_list)} graphs to {save_path}")


def expand_bidirectional(df):
    """Expand each physical pair (A, B) into both (A, B) and (B, A) rows."""
    fwd = df.copy()
    fwd['direction'] = 'ab'
    rev = df.copy()
    rev['smiles1'], rev['smiles2'] = df['smiles2'].values, df['smiles1'].values
    rev['tag'] = df['tag'].astype(str) + '_rev'
    rev['direction'] = 'ba'
    return pd.concat([fwd, rev], ignore_index=True)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    raw_df = pd.read_csv(args.input)
    curated_df, feature_cache, stats = curate_table(
        raw_df,
        args.smiles1_col,
        args.smiles2_col,
        args.label_col,
        args.tag_col,
        args.num_classes,
    )

    print("Curation summary:")
    for k, v in stats.items():
        print(f"  {k}: {v}")

    curated_csv = os.path.join(args.output_dir, f"{args.prefix}_curated.csv")
    curated_df.to_csv(curated_csv, index=False)
    print(f"Curated pair table saved to {curated_csv}")

    if args.mode == 'eval':
        ab_df = curated_df.copy()
        ab_df['direction'] = 'ab'
        ba_df = curated_df.copy()
        ba_df['smiles1'], ba_df['smiles2'] = curated_df['smiles2'].values, curated_df['smiles1'].values
        ba_df['tag'] = curated_df['tag'].astype(str) + '_rev'
        ba_df['direction'] = 'ba'

        save_npz_from_cache(ab_df, feature_cache, os.path.join(args.output_dir, f"{args.prefix}_ab.npz"))
        save_npz_from_cache(ba_df, feature_cache, os.path.join(args.output_dir, f"{args.prefix}_ba.npz"))
        return

    if args.val_fraction > 0:
        split = grouped_stratified_split(
            curated_df['label'].to_numpy(),
            curated_df['pair_key'].to_numpy(),
            validation_fraction=args.val_fraction,
            seed=args.seed,
        )
        train_df = curated_df.iloc[list(split.train_indices)].reset_index(drop=True)
        val_df = curated_df.iloc[list(split.validation_indices)].reset_index(drop=True)

        manifest = split.manifest.copy()
        if args.augment:
            train_df = expand_bidirectional(train_df)
            val_df = expand_bidirectional(val_df)
            manifest['augmented_row_count'] = manifest['augmented_row_count'] * 2
        else:
            train_df['direction'] = 'ab'
            val_df['direction'] = 'ab'

        manifest_path = os.path.join(args.output_dir, f"{args.prefix}_split_manifest.csv")
        manifest.to_csv(manifest_path, index=False)
        print(f"Split manifest saved to {manifest_path}")

        save_npz_from_cache(train_df, feature_cache, os.path.join(args.output_dir, f"{args.prefix}_train.npz"))
        save_npz_from_cache(val_df, feature_cache, os.path.join(args.output_dir, f"{args.prefix}_val.npz"))
    else:
        if args.augment:
            out_df = expand_bidirectional(curated_df)
        else:
            out_df = curated_df.copy()
            out_df['direction'] = 'ab'
        save_npz_from_cache(out_df, feature_cache, os.path.join(args.output_dir, f"{args.prefix}.npz"))


if __name__ == '__main__':
    main()
