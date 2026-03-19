import torch
import torch.nn as nn


class RGBHSVGrayTransform(nn.Module):
    def __init__(self, eps: float = 1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Input:  (3, H, W) or (B, 3, H, W) in [0,1]
        Output: (4, H, W) or (B, 4, H, W) as [H, S, V, Gray]
        """
        single_image = False
        if x.ndim == 3:
            x = x.unsqueeze(0)
            single_image = True

        if x.ndim != 4 or x.size(1) != 3:
            raise ValueError(f"Expected input shape (B, 3, H, W), got {tuple(x.shape)}")

        r = x[:, 0]
        g = x[:, 1]
        b = x[:, 2]

        maxc, max_idx = x.max(dim=1)
        minc, _ = x.min(dim=1)
        delta = maxc - minc

        v = maxc
        s = delta / (maxc + self.eps)

        h = torch.zeros_like(maxc)
        nonzero_delta = delta > self.eps

        r_mask = (max_idx == 0) & nonzero_delta
        g_mask = (max_idx == 1) & nonzero_delta
        b_mask = (max_idx == 2) & nonzero_delta

        h[r_mask] = ((g[r_mask] - b[r_mask]) / (delta[r_mask] + self.eps)) % 6.0
        h[g_mask] = ((b[g_mask] - r[g_mask]) / (delta[g_mask] + self.eps)) + 2.0
        h[b_mask] = ((r[b_mask] - g[b_mask]) / (delta[b_mask] + self.eps)) + 4.0
        h = h / 6.0

        gray = (0.299 * r + 0.587 * g + 0.114 * b).unsqueeze(1)

        out = torch.cat([h.unsqueeze(1), s.unsqueeze(1), v.unsqueeze(1), gray], dim=1)

        if single_image:
            out = out.squeeze(0)

        return out