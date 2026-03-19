import copy

import torch
from torch import nn

from core.reporter import Reporter


class Trainer:
    def __init__(self, model, model_name="model", lr=0.1, patience=5, scheduler_patience=2, epochs=10):
        self.model = model
        self.model_name = model_name
        self.device = next(model.parameters()).device

        self.criterion = nn.CrossEntropyLoss()

        self.optimizer = torch.optim.Adadelta(
            filter(lambda p: p.requires_grad, self.model.parameters()),
            lr=lr
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            mode="min",
            factor=0.5,
            patience=scheduler_patience
        )

        self.patience = patience
        self.best_model_path = f"{self.model_name}_best.pth"
        self.csv_file = f"{self.model_name}_metrics.csv"
        self.epochs = epochs

        Reporter.write_csv_header(self.csv_file, Reporter.epoch_csv_header())

    def train_one_epoch(self, loader):
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            out = self.model(x)
            loss = self.criterion(out, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            pred = out.argmax(dim=1)
            correct += pred.eq(y).sum().item()
            total += y.size(0)

        return total_loss / total, correct / total

    def evaluate(self, loader):
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_labels = []
        total = 0

        with torch.no_grad():
            for x, y in loader:
                x, y = x.to(self.device), y.to(self.device)

                out = self.model(x)
                loss = self.criterion(out, y)

                total_loss += loss.item() * x.size(0)
                pred = out.argmax(dim=1)

                all_preds.extend(pred.cpu().numpy())
                all_labels.extend(y.cpu().numpy())
                total += y.size(0)

        metrics = Reporter.compute_classification_metrics(all_labels, all_preds)
        return total_loss / total, metrics

    def train(self, train_loader, val_loader):
        best_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(1, self.epochs + 1):
            train_loss, train_acc = self.train_one_epoch(train_loader)
            val_loss, val_metrics = self.evaluate(val_loader)

            current_lr = self.optimizer.param_groups[0]["lr"]

            Reporter.print_metrics(
                title=f"{self.model_name} Validation Metrics",
                metrics=val_metrics,
                loss=val_loss,
                epoch=epoch,
                total_epochs=self.epochs,
                lr=current_lr,
                train_loss=train_loss,
                train_acc=train_acc
            )

            Reporter.append_csv_row(
                self.csv_file,
                Reporter.epoch_csv_row(
                    epoch=epoch,
                    train_loss=train_loss,
                    train_acc=train_acc,
                    val_loss=val_loss,
                    metrics=val_metrics,
                    lr=current_lr
                )
            )

            self.scheduler.step(val_loss)

            if val_loss < best_loss:
                best_loss = val_loss
                best_state = copy.deepcopy(self.model.state_dict())
                torch.save(best_state, self.best_model_path)
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= self.patience:
                    print("Early stopping triggered.")
                    break

        if best_state is not None:
            self.model.load_state_dict(best_state)