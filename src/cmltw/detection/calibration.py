from typing import Literal
from scipy.stats import norm


CorrectionMethod = Literal["sidak", "bonferroni", "none"]


def calibrated_threshold(
    target_fpr: float = 0.01,
    num_tests: int = 3,
    method: CorrectionMethod = "sidak",
) -> float:
    """
    Compute critical z-threshold for S_final = max(Z_text, Z_vis, Z_joint)
    with multiple-testing correction to control global FPR.
    """
    if not (0.0 < target_fpr < 1.0):
        raise ValueError(f"target_fpr must be in (0, 1), got {target_fpr}")
    if num_tests < 1:
        raise ValueError(f"num_tests must be >= 1, got {num_tests}")

    if method == "sidak":
        alpha_ind = 1.0 - (1.0 - target_fpr) ** (1.0 / num_tests)
    elif method == "bonferroni":
        alpha_ind = target_fpr / float(num_tests)
    elif method == "none":
        alpha_ind = target_fpr
    else:
        raise ValueError(f"Unknown correction method: {method}")

    return float(norm.ppf(1.0 - alpha_ind))
