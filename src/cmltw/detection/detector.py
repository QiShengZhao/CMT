import math
from typing import Optional, Tuple

from cmltw.detection.calibration import CorrectionMethod, calibrated_threshold
from cmltw.types import DetectionResult


def compute_binding_ratio(
    z_vis: float,
    z_bind: float,
    c_base: int = 10,
    c_bind: int = 6,
) -> float:
    """Channel-normalized compression-invariant binding ratio rho_bind."""
    num = float(z_bind) / math.sqrt(max(1, int(c_bind)))
    den = max(float(z_vis) / math.sqrt(max(1, int(c_base))), 1e-3)
    return float(num / den)


class CalibratedMaxStoufferDetector:
    """
    Calibrated Max-Stouffer joint detector:
      Z_joint = (w_t * Z_text + w_v * Z_vis + lambda * Z_bind) / sqrt(w_t^2 + w_v^2 + lambda^2)
      S_final = max(Z_text, Z_vis, Z_joint)
    Supports both legacy z_bind-threshold splicing and unified three-state rho_bind integrity triage.
    """

    def __init__(
        self,
        target_fpr: float = 0.01,
        correction: CorrectionMethod = "sidak",
        stouffer_weights: Tuple[float, float, float] = (1.0, 1.0, 0.5),
        bind_threshold: float = 1.645,
        rho_spliced_thresh: Optional[float] = None,
        rho_intact_thresh: Optional[float] = None,
        c_base: int = 10,
        c_bind: int = 6,
    ) -> None:
        self.target_fpr = target_fpr
        self.correction = correction
        self.w_t, self.w_v, self.lam = stouffer_weights
        self.bind_threshold = bind_threshold
        self.rho_spliced_thresh = rho_spliced_thresh
        self.rho_intact_thresh = rho_intact_thresh
        self.c_base = int(c_base)
        self.c_bind = int(c_bind)
        self.threshold = calibrated_threshold(
            target_fpr=target_fpr,
            num_tests=3,
            method=correction,
        )

    def score(self, z_text: float, z_vis: float, z_bind: float) -> DetectionResult:
        denom = math.sqrt(self.w_t ** 2 + self.w_v ** 2 + self.lam ** 2 + 1e-12)
        z_joint = (self.w_t * z_text + self.w_v * z_vis + self.lam * z_bind) / denom

        candidates = {"text": z_text, "vis": z_vis, "joint": z_joint}
        best_branch = max(candidates, key=candidates.__getitem__)
        s_final = candidates[best_branch]
        is_watermarked = s_final > self.threshold
        rho_bind = compute_binding_ratio(z_vis=z_vis, z_bind=z_bind, c_base=self.c_base, c_bind=self.c_bind)

        if not is_watermarked:
            integrity_state = "unattributed"
            is_spliced = False
        elif self.rho_spliced_thresh is not None and self.rho_intact_thresh is not None:
            if z_vis > self.threshold:
                if rho_bind < self.rho_spliced_thresh:
                    integrity_state = "spliced"
                    is_spliced = True
                elif rho_bind > self.rho_intact_thresh:
                    integrity_state = "intact"
                    is_spliced = False
                else:
                    integrity_state = "uncertain"
                    is_spliced = False
            elif z_text > self.threshold and z_vis < self.bind_threshold:
                # Watermarked text paired with unwatermarked / human image
                integrity_state = "spliced"
                is_spliced = True
            else:
                integrity_state = "uncertain"
                is_spliced = False
        else:
            is_spliced = bool(
                (z_bind < self.bind_threshold)
                and (
                    (z_vis > self.threshold)
                    or (z_text > self.threshold and z_vis < self.bind_threshold)
                )
            )
            integrity_state = "spliced" if is_spliced else "intact"

        return DetectionResult(
            z_text=float(z_text),
            z_vis=float(z_vis),
            z_bind=float(z_bind),
            z_joint=float(z_joint),
            s_final=float(s_final),
            threshold=float(self.threshold),
            is_watermarked=bool(is_watermarked),
            is_spliced=is_spliced,
            triggered_branch=best_branch if is_watermarked else "none",
            integrity_state=integrity_state,
            rho_bind=float(rho_bind),
        )
