import torch
from torch import nn

from core.base_model import BaseModel


class CNN4(BaseModel):
    def __init__(self, num_classes, in_channels=4):
        super().__init__(in_channels=in_channels)

        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),

            nn.Conv2d(128, 256, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        # Assumes input size 100x100:
        # 100 -> 50 -> 25 -> 12 -> 6
        self.fc1 = nn.Linear(256 * 6 * 6, 512)
        self.relu_fc = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.relu_fc(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x

    def extract_features(self, x, mode="fc"):
        """
        Extract deep features for downstream ML models.

        Modes:
            "conv"     -> flattened output of final conv block
            "fc1"      -> output after first dense layer + ReLU
            "fc"       -> alias for fc1
            "combined" -> concat of conv_flat + fc1
            "logits"   -> output logits (optional, mostly for analysis)
        """
        x = self.features(x)
        conv_flat = torch.flatten(x, 1)

        if mode == "conv":
            return conv_flat

        fc1 = self.fc1(conv_flat)
        fc1 = self.relu_fc(fc1)

        if mode in ["fc1", "fc"]:
            return fc1

        if mode == "combined":
            return torch.cat([conv_flat, fc1], dim=1)

        if mode == "logits":
            logits = self.fc2(self.dropout(fc1))
            return logits

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'fc1', 'fc', 'combined', 'logits'."
        )

    def get_feature_dim(self, mode="fc"):
        conv_dim = 256 * 6 * 6  # 9216
        fc1_dim = 512
        logits_dim = self.num_classes

        if mode == "conv":
            return conv_dim
        elif mode in ["fc1", "fc"]:
            return fc1_dim
        elif mode == "combined":
            return conv_dim + fc1_dim
        elif mode == "logits":
            return logits_dim

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'fc1', 'fc', 'combined', 'logits'."
        )
