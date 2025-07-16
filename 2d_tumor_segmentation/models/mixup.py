import torch
import torch.nn as nn
from torch.distributions import Beta


class Mixup(nn.Module):
    def __init__(self, alpha=0.4):
        super().__init__()
        self.dist = Beta(alpha, alpha)
        
    def forward(self, X: torch.Tensor, Y: torch.Tensor):
        
        batch_size = X.size(0)
        
        lambdas = self.dist.sample((batch_size,)).to(X.device)
        indices = torch.randperm(batch_size).to(X.device)
        
        # reshape lambdas to [Batch_size, 1, 1, 1, ..] to have same shape as input
        shape_X = [batch_size] + [1] * (X.ndim - 1)
        lam_X = lambdas.view(*shape_X)
        X_mixed = lam_X * X + (1 - lam_X) * X[indices]
        
        shape_Y = [batch_size] + [1] * (Y.ndim - 1)
        lam_Y = lambdas.view(*shape_Y)
        Y_mixed = lam_Y * Y + (1 - lam_Y) * Y[indices]
        
        return X_mixed, Y_mixed