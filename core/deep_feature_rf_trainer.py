import numpy as np
import torch
from sklearn.ensemble import RandomForestClassifier

from core.reporter import Reporter


class DeepFeatureRFTrainer:
    def __init__(self, model, model_name="model_rf", n_estimators=250, random_state=42, feature_mode="conv"):
        self.model = model
        self.model_name = model_name
        self.device = next(model.parameters()).device
        self.feature_mode = feature_mode

        self.rf = RandomForestClassifier(
            n_estimators=n_estimators,
            criterion="gini",
            max_features="sqrt",
            random_state=random_state,
            n_jobs=-1
        )

    def extract_features_from_loader(self, loader):
        self.model.eval()

        all_features = []
        all_labels = []

        with torch.no_grad():
            for x, y in loader:
                x = x.to(self.device)

                features = self.model.extract_features(x, self.feature_mode)
                all_features.append(features.cpu().numpy())
                all_labels.append(y.numpy())

        X = np.concatenate(all_features, axis=0)
        y = np.concatenate(all_labels, axis=0)
        return X, y

    def fit(self, train_loader):
        X_train, y_train = self.extract_features_from_loader(train_loader)
        self.rf.fit(X_train, y_train)

    def evaluate(self, loader):
        X, y_true = self.extract_features_from_loader(loader)
        y_pred = self.rf.predict(X)
        return Reporter.compute_classification_metrics(y_true, y_pred)
