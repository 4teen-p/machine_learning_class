import argparse
import csv
import os
import random

import numpy as np
import torch

from core.model_factory import build_model
from core.dataloader import load_fruit360
from core.reporter import Reporter
from core.trainer import Trainer


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def main():
    set_seed(42)
    parser = argparse.ArgumentParser(description="Run a single model experiment (no ensembling).")

    parser.add_argument("--model", type=str, required=True,
                        help="Model name, e.g. VGG16Model, CNN4, ResNet50Model")
    parser.add_argument("--dataset-path", type=str, required=True,
                        help="Path to dataset root directory (Training folder)")
    parser.add_argument("--output-dir", type=str, default="../outputs",
                        help="Directory to save results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    set_seed(args.seed)
    os.makedirs(args.output_dir, exist_ok=True)

    train_loader, val_loader, test_loader, class_names = load_fruit360(args.dataset_path)
    num_classes = len(class_names)

    summary_rows = []

    print(f"\n{'=' * 60}")
    print(f"Training {args.model}")
    print(f"{'=' * 60}")

    model, training_args, features = build_model(args.model, override_num_classes=num_classes)
    model.to_device()

    trainer = Trainer(
        model=model,
        model_name=args.model,
        **training_args,
    )

    trainer.train(train_loader, val_loader)

    test_loss, test_metrics = trainer.evaluate(test_loader)

    Reporter.print_metrics(
        title=f"{args.model} Test Results",
        metrics=test_metrics,
        loss=test_loss
    )

    summary_rows.append(
        Reporter.summary_csv_row(
            model_name=args.model,
            loss=test_loss,
            metrics=test_metrics
        )
    )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    summary_csv_path = os.path.join(args.output_dir, "model_comparison_summary.csv")

    with open(summary_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(Reporter.summary_csv_header())
        writer.writerows(summary_rows)

    print(f"\nSaved final comparison to {summary_csv_path}")


if __name__ == "__main__":
    main()
