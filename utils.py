import numpy as np
import torch
from torch import nn


class SineLayer(nn.Module):
    def __init__(self, in_features, out_features, bias=True, is_first=False, omega_0=30):
        super().__init__()
        self.omega_0 = omega_0
        self.is_first = is_first
        self.in_features = in_features
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self._init_weights()

    def _init_weights(self):
        with torch.no_grad():
            if self.is_first:
                self.linear.weight.uniform_(-1 / self.in_features, 1 / self.in_features)
            else:
                self.linear.weight.uniform_(
                    -np.sqrt(6 / self.in_features) / self.omega_0,
                    np.sqrt(6 / self.in_features) / self.omega_0,
                )

    def forward(self, x):
        return torch.sin(self.omega_0 * self.linear(x))


class SoftThreshold(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x, lam):
        x_abs = x.abs() - lam
        zeros = x_abs - x_abs
        n_sub = torch.max(x_abs, zeros)
        return torch.mul(torch.sign(x), n_sub)


def make_coord_input(size, device):
    return (
        torch.from_numpy(np.arange(1, size + 1))
        .reshape(size, 1)
        .float()
        .to(device)
    )

def chamfer_distance(pred_pc: torch.Tensor, gt_pc: torch.Tensor, squared: bool = True):

    dist_matrix = torch.cdist(pred_pc, gt_pc, p=2.0)
    dist_pred2gt, _ = torch.min(dist_matrix, dim=1)  # [N]
    dist_gt2pred, _ = torch.min(dist_matrix, dim=0)  # [M]

    if squared:
        dist_pred2gt = dist_pred2gt ** 2
        dist_gt2pred = dist_gt2pred ** 2

    cd = torch.mean(dist_pred2gt) + torch.mean(dist_gt2pred)
    return cd, dist_pred2gt, dist_gt2pred


def f_score(dist_pred2gt: torch.Tensor, dist_gt2pred: torch.Tensor, threshold: float):

    eps = 1e-8
    precision = torch.mean((dist_pred2gt < threshold).float())
    recall = torch.mean((dist_gt2pred < threshold).float())
    f1 = 2 * precision * recall / (precision + recall + eps)
    return f1, precision, recall
