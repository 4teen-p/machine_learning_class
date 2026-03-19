import torch
from torch import nn
from torchvision import models

from core.base_model import BaseModel


class ResNet50Model(BaseModel):
    def __init__(self, num_classes, in_channels=4, pretrained=True, feature_extract=False):
        super().__init__(in_channels=in_channels)

        self.num_classes = num_classes

        weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
        self.model = models.resnet50(weights=weights)

        if in_channels != 3:
            self.model.conv1 = self.adapt_input_conv(self.model.conv1, in_channels)

        if feature_extract:
            for name, p in self.model.named_parameters():
                if not name.startswith("fc1") and not name.startswith("classifier"):
                    p.requires_grad = False

        in_features = self.model.fc.in_features  # usually 2048

        # Remove original fc
        self.model.fc = nn.Identity()

        # Paper-style head:
        # avgpool -> dense(512) -> ReLU -> classifier(num_classes)
        self.fc1 = nn.Linear(in_features, 512)
        self.relu_fc1 = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(512, num_classes)

    def _forward_backbone(self, x):
        """
        Forward pass through ResNet backbone.
        Returns:
            conv_map: output of last convolutional block (layer4)
            pooled: output after average pooling, flattened
        """
        x = self.model.conv1(x)
        x = self.model.bn1(x)
        x = self.model.relu(x)
        x = self.model.maxpool(x)

        x = self.model.layer1(x)
        x = self.model.layer2(x)
        x = self.model.layer3(x)
        conv_map = self.model.layer4(x)

        pooled = self.model.avgpool(conv_map)
        pooled = torch.flatten(pooled, 1)

        return conv_map, pooled

    def forward(self, x):
        conv_map, pooled = self._forward_backbone(x)
        fc1 = self.relu_fc1(self.fc1(pooled))
        logits = self.classifier(fc1)
        return logits

    def extract_features(self, x, mode="fc1"):
        """
        Modes:
            conv      -> flattened last conv layer features
            avgpool   -> pooled backbone features (2048)
            fc1       -> dense hidden features (512)
            combined  -> concat of conv + avgpool + fc1
            logits    -> final classifier output
        """
        conv_map, pooled = self._forward_backbone(x)
        fc1 = self.relu_fc1(self.fc1(pooled))
        logits = self.classifier(fc1)

        if mode == "conv":
            return torch.flatten(conv_map, 1)

        if mode == "avgpool":
            return pooled

        if mode == "fc1":
            return fc1

        if mode == "logits":
            return logits

        if mode == "combined":
            conv_flat = torch.flatten(conv_map, 1)
            return torch.cat([conv_flat, pooled, fc1], dim=1)

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'avgpool', 'fc1', 'combined', 'logits'."
        )

    def get_feature_dim(self, mode="fc1", input_size=(100, 100)):
        backbone_dim = 2048
        fc1_dim = 512
        logits_dim = self.num_classes

        if mode == "avgpool":
            return backbone_dim
        elif mode == "fc1":
            return fc1_dim
        elif mode == "logits":
            return logits_dim
        elif mode == "conv":
            # For 100x100 input, ResNet50 layer4 output is typically 4x4 spatially
            # so dim = 2048 * 4 * 4 = 32768
            h, w = input_size
            conv_h = h // 32
            conv_w = w // 32
            return 2048 * conv_h * conv_w
        elif mode == "combined":
            h, w = input_size
            conv_h = h // 32
            conv_w = w // 32
            conv_dim = 2048 * conv_h * conv_w
            return conv_dim + backbone_dim + fc1_dim

        raise ValueError(
            f"Unsupported mode '{mode}'. "
            f"Choose from: 'conv', 'avgpool', 'fc1', 'combined', 'logits'."
        )