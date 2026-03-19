import torch
import torch.nn as nn


class BaseModel(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.in_channels = in_channels
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def to_device(self):
        return self.to(self.device)

    def extract_features(self, x):
        raise NotImplementedError

    @staticmethod
    def adapt_input_conv(conv_layer, in_channels=4):
        """
        Adapt a pretrained Conv2d layer from 3 input channels to `in_channels`.
        Copies RGB pretrained weights into the first 3 channels and initializes
        extra channels using the mean of the RGB filters.
        """
        new_conv = nn.Conv2d(
            in_channels=in_channels,
            out_channels=conv_layer.out_channels,
            kernel_size=conv_layer.kernel_size,
            stride=conv_layer.stride,
            padding=conv_layer.padding,
            bias=(conv_layer.bias is not None)
        )

        with torch.no_grad():
            # Copy existing RGB weights
            if conv_layer.weight.shape[1] >= 3 and in_channels >= 3:
                new_conv.weight[:, :3, :, :] = conv_layer.weight[:, :3, :, :]

            # Initialize extra channels from mean RGB filter
            if in_channels > 3:
                mean_weight = conv_layer.weight[:, :3, :, :].mean(dim=1, keepdim=True)
                extra_channels = in_channels - 3
                new_conv.weight[:, 3:, :, :] = mean_weight.repeat(1, extra_channels, 1, 1)

            # Handle grayscale / fewer-channel case if ever needed
            elif in_channels == 1:
                mean_weight = conv_layer.weight[:, :3, :, :].mean(dim=1, keepdim=True)
                new_conv.weight[:, :1, :, :] = mean_weight

            if conv_layer.bias is not None:
                new_conv.bias.copy_(conv_layer.bias)

        return new_conv
