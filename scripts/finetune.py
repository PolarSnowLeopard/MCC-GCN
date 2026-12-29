"""Fine-tuning script for MCC-GCN.

Uses either an independent validation NPZ (--val-data) or an internal
physical-pair grouped split of --data (default) for learning-rate scheduling
and model selection. Never uses the held-out test set during training.

Usage:
    python scripts/finetune.py \
        --data data/finetune \
        --pretrained checkpoints/best_model.pth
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
from mcc_gcn.data.splitting import grouped_stratified_split


def parse_args():
    p = argparse.ArgumentParser(description="MCC-GCN Fine-tuning")
    p.add_argument('--data', type=str, required=True, help='Fine-tuning dataset (.npz or stem)')
    p.add_argument(
        '--val-data',
        type=str,
        default=None,
        help='Optional independent validation dataset (.npz or stem). If omitted, splits --data by pair group.',
    )
    p.add_argument(
        '--holdout-data',
        action='append',
        default=[],
        help='Optional held-out test NPZ path(s) checked strictly for zero pair overlap before training.',
    )
    p.add_argument('--pretrained', type=str, required=True, help='Path to pre-trained model weights')
    p.add_argument('--val-fraction', type=float, default=0.2, help='Validation fraction when --val-data is omitted')
    p.add_argument('--epochs', type=int, default=50)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--weight-decay', type=float, default=0.3)
    p.add_argument(
        '--class-weights',
        type=str,
        default=None,
        help='Optional comma-separated class weights (default: uniform 1,1,1,1).',
    )
    p.add_argument('--seed', type=int, default=12)
    p.add_argument('--num-classes', type=int, default=4)
    p.add_argument(
        '--train-layers',
        type=int,
        choices=[0, 1, 2, 3],
        default=3,
        help='Number of dense layers to unfreeze (1-3, or 0 for all)',
    )
    p.add_argument('--save-dir', type=str, default='outputs/finetune')
    return p.parse_args()


def parse_class_weights(spec, num_classes):
    if spec is None:
        return [1.0] * num_classes
    values = [float(x.strip()) for x in spec.split(',') if x.strip()]
    if len(values) != num_classes:
        raise ValueError(f"--class-weights expects {num_classes} values, got {len(values)}")
    if any(not np.isfinite(v) or v <= 0 for v in values):
        raise ValueError("--class-weights values must be finite positive numbers.")
    return values


def main():
    args = parse_args()
    if args.batch_size < 2:
        raise ValueError("--batch-size must be >= 2 for BatchNorm layers.")
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(args.save_dir, exist_ok=True)

    train_npz = resolve_npz(args.data)
    train_source = GraphDataLoader(
        npz_file=train_npz, require_pair_keys=True, num_classes=args.num_classes,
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
        train_dataset = train_source.pyg_data
        val_dataset = val_source.pyg_data
        active_keys = set(train_source.pair_keys) | set(val_source.pair_keys)
    else:
        all_labels = [d.y.item() for d in train_source.pyg_data]
        split = grouped_stratified_split(
            all_labels,
            train_source.pair_keys,
            validation_fraction=args.val_fraction,
            seed=args.seed,
        )
        train_dataset = [train_source.pyg_data[i] for i in split.train_indices]
        val_dataset = [train_source.pyg_data[i] for i in split.validation_indices]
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

    if len(train_dataset) < 2:
        raise ValueError("Fine-tuning training split must contain at least 2 samples for BatchNorm.")

    drop_last = (len(train_dataset) % args.batch_size == 1) and (len(train_dataset) > args.batch_size)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, drop_last=drop_last)
    val_loader = DataLoader(val_dataset, batch_size=256, shuffle=False)

    print(f"Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    # --- Load pre-trained model and freeze layers ---
    model = GCNNet(num_classes=args.num_classes).to(device)
    model.load_state_dict(torch.load(args.pretrained, map_location=device, weights_only=True))
    model.ft_setting(train_dense_layer=args.train_layers)
    print(f"Loaded pre-trained weights from {args.pretrained}")
    print(f"Unfreezing {args.train_layers} dense layer(s) for fine-tuning")

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print(f"Trainable params: {trainable}/{total}")

    weights = parse_class_weights(args.class_weights, args.num_classes)
    class_weights = torch.tensor(weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr, weight_decay=args.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='min', factor=0.5, patience=3, min_lr=1e-5,
    )

    best_val_bacc = -1.0
    best_path = os.path.join(args.save_dir, 'best_FT_model.pth')
    last_path = os.path.join(args.save_dir, 'last_FT_model.pth')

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

        if val_bacc > best_val_bacc:
            best_val_bacc = val_bacc
            torch.save(model.state_dict(), best_path)
            print(
                f"Epoch {epoch:03d}: Train Loss {train_loss:.4f}, Val Loss {val_loss:.4f}, "
                f"Train BACC {train_bacc:.4f}, Best Val BACC {best_val_bacc:.4f}"
            )

    torch.save(model.state_dict(), last_path)
    print(f"\nBest FT Val BACC: {best_val_bacc:.4f}")
    print(f"Best model saved to {best_path}")
    print(f"Last model saved to {last_path}")


if __name__ == '__main__':
    main()
