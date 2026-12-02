"""Full-batch multinomial logistic regression on GPU, same objective as the paper's probe.

sklearn LogisticRegression(C, penalty="l2", solver="lbfgs") minimises
    C * sum_i CE(W x_i + b, y_i) + 0.5 * ||W||_F^2        (bias not penalised)
on StandardScaler-transformed features. We minimise the same objective divided by C*n
(mean CE + ||W||^2 / (2 C n)), which has the same minimiser, with torch L-BFGS (strong Wolfe).
"""

import numpy as np
import torch


def standardise(xtr: torch.Tensor, xte: torch.Tensor):
    mu = xtr.mean(0, keepdim=True)
    sd = xtr.std(0, unbiased=False, keepdim=True)
    sd = torch.where(sd > 0, sd, torch.ones_like(sd))
    return (xtr - mu) / sd, (xte - mu) / sd


def fit_predict(xtr, ytr, xte, n_classes: int, C: float = 1.0, max_iter: int = 1000, tol: float = 1e-4,
                device: str = "cuda"):
    """xtr/xte: numpy or torch arrays (any float dtype). Returns (test predictions, n_iter)."""
    xtr = torch.as_tensor(np.asarray(xtr)).to(device).float()
    xte = torch.as_tensor(np.asarray(xte)).to(device).float()
    ytr = torch.as_tensor(np.asarray(ytr)).to(device).long()
    xtr, xte = standardise(xtr, xte)
    n, d = xtr.shape
    W = torch.zeros(d, n_classes, device=device, requires_grad=True)
    b = torch.zeros(n_classes, device=device, requires_grad=True)
    lam = 1.0 / (C * n)
    opt = torch.optim.LBFGS([W, b], lr=1, max_iter=max_iter, tolerance_grad=tol, tolerance_change=1e-12,
                            history_size=10, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(xtr @ W + b, ytr) + 0.5 * lam * (W * W).sum()
        loss.backward()
        return loss

    opt.step(closure)
    n_iter = opt.state[opt._params[0]]["n_iter"]
    with torch.no_grad():
        pred = (xte @ W + b).argmax(1).cpu().numpy()
    return pred, int(n_iter)
