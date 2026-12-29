"""Evaluate a trained MCC-GCN model on a test set with bidirectional averaging.

Usage:
    python scripts/evaluate.py --model outputs/finetune/best_FT_model.pth \
        --test-data-1 data/prepared/test_ab.npz \
        --test-data-2 data/prepared/test_ba.npz
"""
import argparse
import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch_geometric.loader import DataLoader
from sklearn.metrics import confusion_matrix

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from mcc_gcn.utils import seed_everything, resolve_npz
from mcc_gcn.models.gcn import GCNNet
from mcc_gcn.models.metrics import calculate_metrics, calculate_detailed_metrics
from mcc_gcn.data.dataset import GraphDataLoader


def parse_args():
    p = argparse.ArgumentParser(description="MCC-GCN Evaluation")
    p.add_argument('--model', type=str, required=True, help='Path to trained model weights')
    p.add_argument('--test-data-1', type=str, required=True, help='Test dataset in A-B order (.npz or stem)')
    p.add_argument('--test-data-2', type=str, required=True, help='Test dataset in B-A order (.npz or stem)')
    p.add_argument('--num-classes', type=int, default=4)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--output', type=str, default='outputs/prediction_results.csv')
    return p.parse_args()


def class_names_for(num_classes):
    if num_classes == 4:
        return ['negative', 'salt', 'cocrystal', 'solvate']
    if num_classes == 2:
        return ['negative', 'positive']
    return [f'class_{i}' for i in range(num_classes)]


def load_test_source(name, num_classes):
    npz_path = resolve_npz(name)
    return GraphDataLoader(npz_file=npz_path, require_pair_keys=True, num_classes=num_classes)


def main():
    args = parse_args()
    seed_everything(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    src1 = load_test_source(args.test_data_1, args.num_classes)
    src2 = load_test_source(args.test_data_2, args.num_classes)

    if len(src1.pyg_data) == 0:
        raise ValueError("Test datasets must not be empty.")
    if len(src1.pyg_data) != len(src2.pyg_data):
        raise ValueError(
            f"Directional test sets have different lengths: "
            f"{len(src1.pyg_data)} vs {len(src2.pyg_data)}."
        )
    if len(set(src1.pair_keys)) != len(src1.pair_keys):
        raise ValueError("Test dataset contains duplicate pair_keys.")

    for i, (g1, g2) in enumerate(zip(src1.pyg_data, src2.pyg_data)):
        if src1.pair_keys[i] != src2.pair_keys[i]:
            raise ValueError(
                f"Pair mismatch at index {i}: {src1.pair_keys[i]} != {src2.pair_keys[i]}."
            )
        if int(g1.y.item()) != int(g2.y.item()):
            raise ValueError(
                f"Label mismatch at index {i} ({src1.pair_keys[i]}): "
                f"{int(g1.y.item())} != {int(g2.y.item())}."
            )
        if src1.directions and src2.directions:
            if {src1.directions[i], src2.directions[i]} != {'ab', 'ba'}:
                raise ValueError(
                    f"Directional mismatch at index {i} ({src1.pair_keys[i]}): "
                    f"expected opposite directions ('ab' and 'ba'), got "
                    f"{src1.directions[i]!r} and {src2.directions[i]!r}."
                )

    test_loader_1 = DataLoader(src1.pyg_data, batch_size=1, shuffle=False)
    test_loader_2 = DataLoader(src2.pyg_data, batch_size=1, shuffle=False)

    model = GCNNet(num_classes=args.num_classes).to(device)
    model.load_state_dict(torch.load(args.model, map_location=device, weights_only=True))
    model.eval()

    all_preds, all_labels, all_probs = [], [], []

    with torch.no_grad():
        for b1, b2 in zip(test_loader_1, test_loader_2):
            b1, b2 = b1.to(device), b2.to(device)
            out1 = F.softmax(model(b1.x, b1.edge_index, b1.batch), dim=1)
            out2 = F.softmax(model(b2.x, b2.edge_index, b2.batch), dim=1)
            probs = np.average([out1.cpu().numpy(), out2.cpu().numpy()], axis=0)
            preds = np.argmax(probs, axis=1)
            labels = b1.y.cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(labels)
            all_probs.extend(probs)

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    per_class_acc, macro_acc, overall_acc = calculate_metrics(
        all_labels, all_preds, args.num_classes,
    )
    detailed = calculate_detailed_metrics(all_labels, all_preds, args.num_classes)
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(args.num_classes)))

    print(f"\nOverall Accuracy:  {overall_acc:.4f}")
    print(f"Balanced Accuracy: {macro_acc:.4f}")
    print(f"Macro F1:          {detailed['macro_f1']:.4f}")
    print(f"\nConfusion Matrix:\n{cm}")
    for i in range(args.num_classes):
        if np.sum(all_labels == i) > 0:
            print(f"Class {i} Accuracy: {per_class_acc[i]:.4f}")

    class_names = class_names_for(args.num_classes)
    results = pd.DataFrame({
        'Tag': src1.tags,
        'Pair Key': src1.pair_keys,
        'True Label': all_labels,
        'Predicted Label': all_preds,
        'Correct': all_preds == all_labels,
        **{f'P({class_names[i]})': all_probs[:, i] for i in range(args.num_classes)},
    })
    out_dir = os.path.dirname(args.output)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    results.to_csv(args.output, index=False)
    print(f"\nResults saved to {args.output}")


if __name__ == '__main__':
    main()
