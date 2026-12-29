"""Pre-training script for MCC-GCN.

Supports either an explicit disjoint validation NPZ (--val-data) or an internal
physical-pair grouped stratified split so directional augmentations (A-B / B-A)
never leak across train and validation sets.

Usage:
    python scripts/train.py --data data/pretrain --epochs 400 --undersample
"""
import argparse
import os
import sys
import numpy as np
import torch
import torch.nn as nn

from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mcc_gcn.utils import seed_everything, resolve_npz
from mcc_gcn.models.gcn import GCNNet, train_epoch, evaluate
from mcc_gcn.models.metrics import calculate_metrics
from mcc_gcn.data.dataset import GraphDataLoader
from mcc_gcn.data.splitting import grouped_stratified_split, undersample_pair_groups


def parse_args():
    p = argparse.ArgumentParser(description="MCC-GCN Pre-training")
    p.add_argument('--data', type=str, required=True, help='Training dataset path (.npz or stem)')
    p.add_argument('--val-data', type=str, default=None, help='Optional disjoint validation dataset (.npz or stem)')
    p.add_argument(
        '--holdout-data',
        action='append',
        default=[],
        help='Optional held-out test NPZ path(s) checked strictly for zero pair overlap before training.',
    )
    p.add_argument('--val-fraction', type=float, default=0.1, help='Validation fraction when --val-data is omitted')
    p.add_argument('--undersample', action='store_true', help='Balance training classes by undersampling pair groups')
    p.add_argument('--max-per-class', type=int, default=None, help='Max physical pair groups per class when --undersample is set')
    p.add_argument('--epochs', type=int, default=400)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--num-classes', type=int, default=4)
    p.add_argument('--save-dir', type=str, default='outputs/pretrain')
    return p.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2 for BatchNorm layers.")

    npz_path = resolve_npz(args.data)
    train_source = GraphDataLoader(
        npz_file=npz_path, require_pair_keys=True, num_classes=args.num_classes,
    )

    if args.val_data is not None:
        val_npz = resolve_npz(args.val_data)
        val_source = GraphDataLoader(
            npz_file=val_npz, require_pair_keys=True, num_classes=args.num_classes,
        )
        overlap = set(train_source.pair_keys).intersection(val_source.pair_keys)
        if overlap:
            raise ValueError(
                f"Detected {len(overlap)} overlapping physical pairs between --data and --val-data."
            )
        train_idx = tuple(range(len(train_source.pyg_data)))
        train_dataset = train_source.pyg_data
        val_dataset = val_source.pyg_data
        train_all_labels = [d.y.item() for d in train_dataset]
        train_all_keys = train_source.pair_keys
        active_keys = set(train_source.pair_keys) | set(val_source.pair_keys)
    else:
        all_labels = [d.y.item() for d in train_source.pyg_data]
        split = grouped_stratified_split(
            all_labels,
            train_source.pair_keys,
            validation_fraction=args.val_fraction,
            seed=args.seed,
        )
        train_idx = split.train_indices
        train_dataset = train_source.pyg_data
        val_dataset = [train_source.pyg_data[i] for i in split.validation_indices]
        train_all_labels = all_labels
        train_all_keys = train_source.pair_keys
        active_keys = set(train_source.pair_keys)

    for holdout in args.holdout_data:
        holdout_npz = resolve_npz(holdout)
        holdout_source = GraphDataLoader(
            npz_file=holdout_npz, require_pair_keys=True, num_classes=args.num_classes,
        )
        leak = active_keys.intersection(holdout_source.pair_keys)
        if leak:
            raise ValueError(
                f"Detected {len(leak)} overlapping physical pairs with holdout set {holdout_npz}."
            )

    if args.undersample:
        train_idx = undersample_pair_groups(
            train_idx,
            train_all_labels,
            train_all_keys,
            max_per_class=args.max_per_class,
            seed=args.seed,
        )

    train_items = [train_dataset[i] for i in train_idx]
    val_items = val_dataset

    if len(train_items) < 2:
        raise ValueError("Training set must contain at least 2 samples for BatchNorm.")

    drop_last = (len(train_items) % args.batch_size == 1) and (len(train_items) > args.batch_size)
    train_loader = DataLoader(
        train_items, batch_size=args.batch_size, shuffle=True, drop_last=drop_last,
    )
    val_loader = DataLoader(
        val_items, batch_size=args.batch_size, shuffle=False,
    )

    print(f"Train: {len(train_items)}, Val: {len(val_items)}")
    train_labels_init = [d.y.item() for d in train_items]
    val_labels_init = [d.y.item() for d in val_items]
    print(f"Train distribution: {np.bincount(train_labels_init, minlength=args.num_classes)}")
    print(f"Val distribution:   {np.bincount(val_labels_init, minlength=args.num_classes)}")

    # --- Model ---
    model = GCNNet(num_classes=args.num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-7,
    )

    # --- Training loop ---
    best_val_bacc = 0.0
    best_path = os.path.join(args.save_dir, 'best_model.pth')
    for epoch in range(1, args.epochs + 1):
        train_labels, train_preds, train_loss = train_epoch(
            model, train_loader, optimizer, criterion, device,
        )
        val_labels, val_preds, val_loss = evaluate(
            model, val_loader, criterion, device,
        )
        scheduler.step(val_loss)

        _, train_bacc, _ = calculate_metrics(train_labels, train_preds, args.num_classes)
        _, val_bacc, _ = calculate_metrics(val_labels, val_preds, args.num_classes)

        msg = (
            f"Epoch {epoch:03d}: "
            f"Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}, "
            f"Train BACC: {train_bacc:.4f}, Val BACC: {val_bacc:.4f}"
        )

        if val_bacc >= best_val_bacc:
            best_val_bacc = val_bacc
            torch.save(model.state_dict(), best_path)
            msg += "  * Best"

        print(msg)

    print(f"\nBest Val BACC: {best_val_bacc:.4f}")
    print(f"Model saved to {best_path}")


if __name__ == '__main__':
    main()
