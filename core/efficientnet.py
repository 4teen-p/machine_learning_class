import torch
from torch import nn
from torchvision import models

from core.base_model import BaseModel


class EfficientNetB0Model(BaseModel):
    def __init__(self, num_classes, in_channels=4, pretrained=True, feature_extract=False):
        super().__init__(in_channels=in_channels)

        self.num_classes = num_classes

        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.efficientnet_b0(weights=weights)

        if in_channels != 3:
            self.model.features[0][0] = self.adapt_input_conv(
                self.model.features[0][0],
                in_channels
            )

        if feature_extract:
            for p in self.model.features.parameters():
                p.requires_grad = False

        in_features = self.model.classifier[1].in_features
        self.model.classifier[1] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

    def _forward_backbone(self, x):
        """
        Forward pass through EfficientNet backbone up to pooled features.

        Returns:
            conv_map: feature map after self.model.features
            pooled: flattened pooled feature vector
        """
        conv_map = self.model.features(x)
        pooled = self.model.avgpool(conv_map)
        pooled = torch.flatten(pooled, 1)

        return conv_map, pooled

    def extract_features(self, x, mode="fc"):
        """
        Extract deep features for downstream ML models.

        Modes:
            "conv"     -> pooled backbone features
            "fc1"      -> alias for pooled pre-classifier features
            "fc"       -> pooled pre-classifier features
            "combined" -> concat of pooled features + logits
            "logits"   -> final classifier output
        """
        conv_map, pooled = self._forward_backbone(x)

        if mode == "conv":
            return pooled

        if mode in ["fc1", "fc"]:
            return pooled

        if mode == "logits":
            logits = self.model.classifier(pooled)
            return logits

        if mode == "combined":
            logits = self.model.classifier(pooled)
            return torch.cat([pooled, logits], dim=1)

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'fc1', 'fc', 'combined', 'logits'."
        )

    def get_feature_dim(self, mode="fc"):
        backbone_dim = self.model.classifier[1].in_features  # usually 1280
        logits_dim = self.num_classes

        if mode == "conv":
            return backbone_dim
        elif mode in ["fc1", "fc"]:
            return backbone_dim
        elif mode == "combined":
            return backbone_dim + logits_dim
        elif mode == "logits":
            return logits_dim

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'fc1', 'fc', 'combined', 'logits'."
        )
