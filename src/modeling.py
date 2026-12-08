"""Loss, inference and per-class threshold calibration."""
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


class WeightedSmoothLoss(torch.nn.Module):
    """Cross-entropy with label smoothing and optional per-class weights."""

    def __init__(self, num_classes, smoothing=0.05, weights=None):
        super().__init__()
        self.k = num_classes
        self.smoothing = smoothing
        self.register_buffer("weights", weights if weights is not None else torch.ones(num_classes))

    def forward(self, logits, targets):
        log_p = F.log_softmax(logits, dim=-1)
        soft = torch.full_like(log_p, self.smoothing / (self.k - 1))
        soft.scatter_(1, targets.unsqueeze(1), 1.0 - self.smoothing)
        loss = -(soft * log_p).sum(-1)
        return (loss * self.weights[targets]).mean()


@torch.no_grad()
def predict_proba(model, loader, device):
    model.eval()
    probs = []
    for batch in loader:
        batch.pop("labels", None)
        batch = {k: v.to(device) for k, v in batch.items()}
        probs.append(torch.softmax(model(**batch).logits, dim=-1).cpu().numpy())
    return np.vstack(probs)


def apply_scales(probs, scales):
    return np.argmax(probs * scales, axis=1)


def calibrate_scales(probs, y_true, grid=np.arange(0.5, 2.51, 0.05), rounds=2):
    """Coordinate-ascent search for one multiplier per class that maximises
    macro F1. Fit this on the VALIDATION split, never on the evaluation set."""
    k = probs.shape[1]
    scales = np.ones(k)
    best = f1_score(y_true, apply_scales(probs, scales), average="macro", zero_division=0)
    for _ in range(rounds):
        for c in range(k):
            for t in grid:
                cand = scales.copy()
                cand[c] = t
                f1 = f1_score(y_true, apply_scales(probs, cand), average="macro", zero_division=0)
                if f1 > best + 1e-9:
                    best, scales = f1, cand
    return scales, best
