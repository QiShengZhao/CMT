import math
from typing import Tuple

from cmltw.detection.calibration import CorrectionMethod, calibrated_threshold
from cmltw.types import DetectionResult


class CalibratedMaxStoufferDetector:
    """
    Calibrated Max-Stouffer joint detector:
      Z_joint = (w_t * Z_text + w_v * Z_vis + lambda * Z_bind) / sqrt(w_t^2 + w_v^2 + lambda^2)
      S_final = max(Z_text, Z_vis, Z_joint)
    """

    def __init__(
        self,
        target_fpr: float = 0.01,
        correction: CorrectionMethod = "sidak",
        stouffer_weights: Tuple[float, float, float] = (1.0, 1.0, 0.5),
        bind_threshold: float = 1.645,
    ) -> None:
        self.target_fpr = target_fpr
        self.correction = correction
        self.w_t, self.w_v, self.lam = stouffer_weights
        self.bind_threshold = bind_threshold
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

        # Splicing flagged when attribution succeeds yet cross-modal binding fails
        # (covers both dual-watermarked swapped pairs and single-modality mismatches).
        is_spliced = bool(
            is_watermarked
            and (z_bind < self.bind_threshold)
            and (
                (z_vis > self.threshold)
                or (z_text > self.threshold and z_vis < self.bind_threshold)
            )
        )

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
        )
