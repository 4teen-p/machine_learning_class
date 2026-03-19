import csv
import os
from collections import Counter

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)


class Reporter:
    @staticmethod
    def compute_classification_metrics(y_true, y_pred):
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)

        acc = accuracy_score(y_true, y_pred)
        precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
        recall = recall_score(y_true, y_pred, average="macro", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)

        cm = confusion_matrix(y_true, y_pred)


        tn_list = []
        fp_list = []

        for i in range(len(cm)):
            tn_i = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
            fp_i = cm[:, i].sum() - cm[i, i]
            tn_list.append(tn_i)
            fp_list.append(fp_i)

        tn = np.array(tn_list, dtype=np.float64)
        fp = np.array(fp_list, dtype=np.float64)
        specificity = np.mean(tn / (tn + fp + 1e-8))

        return {
            "accuracy": acc,
            "precision_macro": precision,
            "recall_macro": recall,
            "specificity_macro": specificity,
            "f1_macro": f1,
            "confusion_matrix": cm
        }

    @staticmethod
    def print_metrics(title, metrics, loss=None, epoch=None, total_epochs=None, lr=None,
                      train_loss=None, train_acc=None):
        print("\n" + "=" * 60)
        print(title)
        print("=" * 60)

        if epoch is not None and total_epochs is not None:
            print(f"Epoch:       {epoch}/{total_epochs}")

        if train_loss is not None:
            print(f"Train Loss:  {train_loss:.4f}")

        if train_acc is not None:
            print(f"Train Acc:   {train_acc:.4f}")

        if loss is not None and loss != "":
            print(f"Loss:        {float(loss):.4f}")

        print(f"Accuracy:    {metrics['accuracy']:.4f}")
        print(f"Precision:   {metrics['precision_macro']:.4f}")
        print(f"Recall:      {metrics['recall_macro']:.4f}")
        print(f"Specificity: {metrics['specificity_macro']:.4f}")
        print(f"F1:          {metrics['f1_macro']:.4f}")

        if lr is not None:
            print(f"LR:          {lr:.6f}")

        print("Confusion Matrix:")
        print(metrics["confusion_matrix"])

    @staticmethod
    def ensure_dir(path):
        os.makedirs(path, exist_ok=True)

    @staticmethod
    def write_csv_header(csv_path, header):
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)

    @staticmethod
    def append_csv_row(csv_path, row):
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(row)

    @staticmethod
    def write_csv(csv_path, header, rows):
        parent = os.path.dirname(csv_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)

    @staticmethod
    def epoch_csv_header():
        return [
            "epoch",
            "train_loss",
            "train_acc",
            "val_loss",
            "val_acc",
            "precision_macro",
            "recall_macro",
            "specificity_macro",
            "f1_macro",
            "lr"
        ]

    @staticmethod
    def epoch_csv_row(epoch, train_loss, train_acc, val_loss, metrics, lr):
        return [
            epoch,
            train_loss,
            train_acc,
            val_loss,
            metrics["accuracy"],
            metrics["precision_macro"],
            metrics["recall_macro"],
            metrics["specificity_macro"],
            metrics["f1_macro"],
            lr
        ]

    @staticmethod
    def summary_csv_header():
        return [
            "model",
            "feature_mode",
            "loss",
            "accuracy",
            "precision_macro",
            "recall_macro",
            "specificity_macro",
            "f1_macro"
        ]

    @staticmethod
    def summary_csv_row(model_name, feature_mode, loss, metrics):
        return [
            model_name,
            feature_mode,
            loss,
            metrics["accuracy"],
            metrics["precision_macro"],
            metrics["recall_macro"],
            metrics["specificity_macro"],
            metrics["f1_macro"]
        ]

    @staticmethod
    def feature_shape_csv_header():
        return [
            "feature_mode",
            "input_batch_shape",
            "feature_batch_shape",
            "label_batch_shape"
        ]

    @staticmethod
    def feature_shape_csv_row(feature_mode, input_shape, feature_shape, label_shape):
        return [
            feature_mode,
            str(tuple(input_shape)),
            str(tuple(feature_shape)),
            str(tuple(label_shape))
        ]

    @staticmethod
    def class_support_csv_header():
        return [
            "class_idx",
            "class_name",
            "total_support",
            "train_support",
            "val_support",
            "test_support"
        ]

    @staticmethod
    def build_class_support_rows(classes, labels, train_idx=None, val_idx=None, test_idx=None):
        total_counter = Counter(labels)

        train_counter = Counter(labels[i] for i in train_idx) if train_idx is not None else Counter()
        val_counter = Counter(labels[i] for i in val_idx) if val_idx is not None else Counter()
        test_counter = Counter(labels[i] for i in test_idx) if test_idx is not None else Counter()

        rows = []
        for class_idx, class_name in enumerate(classes):
            rows.append([
                class_idx,
                class_name,
                total_counter.get(class_idx, 0),
                train_counter.get(class_idx, 0),
                val_counter.get(class_idx, 0),
                test_counter.get(class_idx, 0),
            ])
        return rows

    @staticmethod
    def write_class_support_csv(csv_path, classes, labels, train_idx=None, val_idx=None, test_idx=None):
        rows = Reporter.build_class_support_rows(
            classes=classes,
            labels=labels,
            train_idx=train_idx,
            val_idx=val_idx,
            test_idx=test_idx
        )
        Reporter.write_csv(csv_path, Reporter.class_support_csv_header(), rows)

    @staticmethod
    def sample_preview_csv_header():
        return [
            "row_id",
            "image_path",
            "label_idx",
            "class_name"
        ]

    @staticmethod
    def build_sample_preview_rows(samples, classes, max_rows=200):
        rows = []
        for i, (img_path, label_idx) in enumerate(samples[:max_rows]):
            rows.append([
                i,
                img_path,
                label_idx,
                classes[label_idx]
            ])
        return rows

    @staticmethod
    def write_sample_preview_csv(csv_path, samples, classes, max_rows=200):
        rows = Reporter.build_sample_preview_rows(
            samples=samples,
            classes=classes,
            max_rows=max_rows
        )
        Reporter.write_csv(csv_path, Reporter.sample_preview_csv_header(), rows)
