import torch

from core.base_model import BaseModel
from core.dataloader import load_fruit360

def collect_labels(dataloader):
    labels = []
    for _, y in dataloader:
        labels.extend(y.numpy())
    return np.array(labels)


def condensed_report(train_y, val_y, test_y, class_names):
    all_y = np.concatenate([train_y, val_y, test_y])
    total_counts = Counter(all_y)
    train_counts = Counter(train_y)
    val_counts = Counter(val_y)
    test_counts = Counter(test_y)

    print("\n=== Stratification Summary ===\n")

    for cls_idx in sorted(total_counts.keys()):
        cls_name = class_names[cls_idx]
        total = total_counts[cls_idx]

        tr = train_counts[cls_idx]
        va = val_counts[cls_idx]
        te = test_counts[cls_idx]

        print(
            f"{cls_name:35s} | "
            f"Total: {total:4d} | "
            f"Train: {tr:4d} ({tr / total:.3f}) | "
            f"Val: {va:4d} ({va / total:.3f}) | "
            f"Test: {te:4d} ({te / total:.3f})"
        )

import csv
import numpy as np
from collections import Counter

def export_stratification_csv(train_y, val_y, test_y, class_names, filename="outputs/stratification_report.csv"):
    all_y = np.concatenate([train_y, val_y, test_y])
    total_counts = Counter(all_y)
    train_counts = Counter(train_y)
    val_counts = Counter(val_y)
    test_counts = Counter(test_y)

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)

        # Header row
        writer.writerow([
            "Class Name",
            "Total Samples",
            "Train Count", "Train Ratio",
            "Val Count", "Val Ratio",
            "Test Count", "Test Ratio"
        ])

        # One row per class
        for cls_idx in sorted(total_counts.keys()):
            cls_name = class_names[cls_idx]
            total = total_counts[cls_idx]

            tr = train_counts[cls_idx]
            va = val_counts[cls_idx]
            te = test_counts[cls_idx]

            writer.writerow([
                cls_name,
                total,
                tr, f"{tr/total:.3f}",
                va, f"{va/total:.3f}",
                te, f"{te/total:.3f}"
            ])

    print(f"CSV exported successfully: {filename}")

def main():
    print("CUDA available:", torch.cuda.is_available())
    print("Device:", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "None")

    x = torch.randn(2, 3, 100, 100)  # fake RGB batch
    bm = BaseModel()
    y = bm.preprocess_input(x)
    print(y.shape)

    DATASET_PATH = "C:/Users/y-pol/PyCharmMiscProject/plant_care_assistant/data/dataset/color"

    train_loader, val_loader, test_loader, class_names = load_fruit360(DATASET_PATH)

    train_y = collect_labels(train_loader)
    val_y = collect_labels(val_loader)
    test_y = collect_labels(test_loader)

    print("Dataset sizes:")
    print(f"Train: {len(train_y)}")
    print(f"Val:   {len(val_y)}")
    print(f"Test:  {len(test_y)}")

    condensed_report(train_y, val_y, test_y, class_names)
    export_stratification_csv(train_y, val_y, test_y, class_names)


if __name__ == "__main__":
    main()
