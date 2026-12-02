from typing import Sequence, Tuple
import numpy as np
from sklearn.metrics import roc_auc_score


def compute_auroc_and_tpr_at_fpr(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    target_fpr: float = 0.01,
) -> Tuple[float, float, float]:
    """
    Compute (AUROC, TPR@target_fpr, empirical_threshold).
    """
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    y_true = np.concatenate([np.ones_like(pos), np.zeros_like(neg)])
    y_score = np.concatenate([pos, neg])
    auroc = float(roc_auc_score(y_true, y_score))

    thresh = float(np.quantile(neg, 1.0 - target_fpr))
    tpr = float(np.mean(pos > thresh))
    return auroc, tpr, thresh
