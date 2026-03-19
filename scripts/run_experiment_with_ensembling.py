import argparse
import os
import random

import numpy as np
import torch

from core.model_factory import build_model
from core.dataloader import load_fruit360
from core.deep_feature_rf_trainer import DeepFeatureRFTrainer
from core.reporter import Reporter
from core.trainer import Trainer

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def inspect_feature_shapes(model, train_loader, feature_modes):
    feature_shape_rows = []

    model.eval()
    with torch.no_grad():
        x_batch, y_batch = next(iter(train_loader))
        x_batch = x_batch.to(next(model.parameters()).device)

        print("Input batch shape:", tuple(x_batch.shape))
        print("Label batch shape:", tuple(y_batch.shape))

        for feature_mode in feature_modes:
            features = model.extract_features(x_batch, mode=feature_mode)

            print(f"{feature_mode} feature shape: {tuple(features.shape)}")

            feature_shape_rows.append(
                Reporter.feature_shape_csv_row(
                    feature_mode=feature_mode,
                    input_shape=x_batch.shape,
                    feature_shape=features.shape,
                    label_shape=y_batch.shape
                )
            )

    return feature_shape_rows


def run_experiment(
        model_name,
        dataset_paths,
        output_dir="../outputs",
        batch_size=32,
        img_size=(100, 100),
        num_workers=4,
        epochs=10,
        rf_estimators=250,
        seed=42
):
    set_seed(seed)
    Reporter.ensure_dir(output_dir)

    print("Loading dataset...")
    train_loader, val_loader, test_loader, class_names = load_fruit360(
        root_dirs=dataset_paths,
        batch_size=batch_size,
        img_size=img_size,
        num_workers=num_workers
    )

    num_classes = len(class_names)
    print(f"Number of classes: {num_classes}")

    print(f"\nBuilding {model_name} model...")
    model, train_kwargs, feature_modes = build_model(model_name, num_classes)
    model.to_device()

    print("Device:", next(model.parameters()).device)

    print(f"\nTraining {model_name} once...")
    trainer = Trainer(model=model, model_name=model_name, **train_kwargs)
    trainer.train(train_loader, val_loader)

    summary_rows = []

    print(f"\nEvaluating {model_name} on test set...")
    test_loss, test_metrics = trainer.evaluate(test_loader)

    Reporter.print_metrics(title=f"{model_name.upper()} Test Results", metrics=test_metrics, loss=test_loss)

    summary_rows.append(
        Reporter.summary_csv_row(model_name=model_name, feature_mode="end_to_end", loss=test_loss, metrics=test_metrics)
    )

    print("\nTesting feature shapes on one batch...")
    feature_shape_rows = inspect_feature_shapes(model, train_loader, feature_modes)

    for feature_mode in feature_modes:
        print(f"\nTraining Random Forest on {model_name} {feature_mode} features...")

        rf_trainer = DeepFeatureRFTrainer(
            model=model,
            model_name=f"{model_name}_rf_{feature_mode}",
            n_estimators=rf_estimators,
            random_state=seed,
            feature_mode=feature_mode
        )
        rf_trainer.fit(train_loader)

        print(f"\nEvaluating Random Forest on test set ({feature_mode})...")
        rf_metrics = rf_trainer.evaluate(test_loader)

        Reporter.print_metrics(
            title=f"{model_name.upper()} + Random Forest Test Results ({feature_mode} features)", metrics=rf_metrics
        )

        summary_rows.append(
            Reporter.summary_csv_row(model_name=f"{model_name}_rf", feature_mode=feature_mode, loss="",
                                     metrics=rf_metrics)
        )

    summary_csv_path = os.path.join(output_dir, f"{model_name}_rf_feature_mode_comparison.csv")

    Reporter.write_csv(summary_csv_path, Reporter.summary_csv_header(), summary_rows)

    feature_shapes_csv_path = os.path.join(output_dir, f"{model_name}_feature_shapes.csv")

    Reporter.write_csv(feature_shapes_csv_path, Reporter.feature_shape_csv_header(), feature_shape_rows)

    print(f"\nSaved summary results to: {summary_csv_path}")
    print(f"Saved feature shapes to: {feature_shapes_csv_path}")

def main():
    parser = argparse.ArgumentParser(
        description="Run deep feature + RF experiments on Fruit360."
    )

    parser.add_argument("--model", type=str, required=True,
                        help="Model name (e.g., CNN4, vgg16, ResNet50Model)")
    parser.add_argument("--dataset-paths", nargs="+", required=True,
                        help="List of dataset root directories (Training + Test)")
    parser.add_argument("--output-dir", type=str, default="../outputs",
                        help="Directory to store results")
    parser.add_argument("--batch-size", type=int, default=32,
                        help="Batch size for training")
    parser.add_argument("--img-size", type=int, nargs=2, default=[100, 100],
                        help="Image size, e.g. --img-size 100 100")
    parser.add_argument("--num-workers", type=int, default=4,
                        help="Number of dataloader workers")
    parser.add_argument("--epochs", type=int, default=10,
                        help="Number of training epochs")
    parser.add_argument("--rf-estimators", type=int, default=250,
                        help="Number of trees for Random Forest")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")

    args = parser.parse_args()

    run_experiment(
        model_name=args.model,
        dataset_paths=args.dataset_paths,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        img_size=tuple(args.img_size),
        num_workers=args.num_workers,
        epochs=args.epochs,
        rf_estimators=args.rf_estimators,
        seed=args.seed
    )


if __name__ == "__main__":
    main()