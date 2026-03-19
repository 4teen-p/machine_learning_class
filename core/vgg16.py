import torch
from torch import nn
from torchvision import models

from core.base_model import BaseModel


class VGG16Model(BaseModel):
    def __init__(self, num_classes, in_channels=4, pretrained=True, feature_extract=False):
        super().__init__(in_channels=in_channels)

        weights = models.VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.vgg16(weights=weights)

        # Adapt first conv layer if input is not RGB
        if in_channels != 3:
            self.model.features[0] = self.adapt_input_conv(
                self.model.features[0],
                in_channels
            )

        # Freeze convolutional backbone if requested
        if feature_extract:
            for p in self.model.features.parameters():
                p.requires_grad = False

        # Replace final classifier layer for your dataset
        in_features = self.model.classifier[6].in_features
        self.model.classifier[6] = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)

    def extract_features(self, x, mode="fc"):
        """
        Extract deep features for downstream ML models.

        Args:
            x: input tensor of shape (B, C, H, W)
            mode:
                "conv"     -> flattened last conv block output after avgpool
                "fc1"      -> output after first FC block
                "fc2"      -> output after second FC block
                "fc"       -> alias for fc2
                "combined" -> concat of conv_flat + fc1 + fc2

        Returns:
            Tensor of extracted features
        """

        # ----- convolution backbone -----
        x = self.model.features(x)
        x = self.model.avgpool(x)  # IMPORTANT: keeps VGG classifier input valid
        conv_flat = torch.flatten(x, 1)

        if mode == "conv":
            return conv_flat

        # ----- first FC block -----
        fc1 = self.model.classifier[0](conv_flat)  # Linear(25088 -> 4096)
        fc1 = self.model.classifier[1](fc1)  # ReLU
        fc1 = self.model.classifier[2](fc1)  # Dropout

        if mode == "fc1":
            return fc1

        # ----- second FC block -----
        fc2 = self.model.classifier[3](fc1)  # Linear(4096 -> 4096)
        fc2 = self.model.classifier[4](fc2)  # ReLU
        fc2 = self.model.classifier[5](fc2)  # Dropout

        if mode in ["fc2", "fc"]:
            return fc2

        if mode == "combined":
            return torch.cat([conv_flat, fc1, fc2], dim=1)

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'fc1', 'fc2', 'combined'."
        )
