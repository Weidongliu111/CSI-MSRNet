from __future__ import annotations
import torch
import torch.nn.functional as F


def nt_xent_loss(z1: torch.Tensor, z2: torch.Tensor, temperature: float = 0.2):
    """SimCLR NT-Xent over a mini-batch of positive pairs."""
    if z1.shape != z2.shape:
        raise ValueError("z1/z2 shape mismatch")
    n = z1.size(0)
    z = F.normalize(torch.cat([z1, z2], dim=0), dim=1)
    logits = z @ z.t() / temperature
    logits.fill_diagonal_(-1e9)
    positives = torch.cat([
        torch.arange(n, 2 * n, device=z.device),
        torch.arange(0, n, device=z.device)
    ])
    return F.cross_entropy(logits, positives)


def representation_consistency_loss(h1: torch.Tensor, h2: torch.Tensor):
    """L_cons = mean_i [1 - cosine(h_i^(1), h_i^(2))]."""
    return (1.0 - F.cosine_similarity(h1, h2, dim=1)).mean()


def pretraining_loss(h1, z1, h2, z2, temperature=0.2, consistency_lambda=0.1):
    l_con = nt_xent_loss(z1, z2, temperature)
    l_cons = representation_consistency_loss(h1, h2)
    return l_con + consistency_lambda * l_cons, {
        "contrastive": float(l_con.detach()),
        "consistency": float(l_cons.detach())
    }
