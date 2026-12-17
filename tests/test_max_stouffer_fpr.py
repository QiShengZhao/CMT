import numpy as np

from cmltw.detection import (
    CalibratedMaxStoufferDetector,
    early_exit_dense_sync_score,
    sidak_early_exit_threshold,
)


def test_max_stouffer_empirical_fpr_under_h0() -> None:
    rng = np.random.default_rng(42)
    detector = CalibratedMaxStoufferDetector(
        target_fpr=0.01,
        correction="sidak",
        stouffer_weights=(1.0, 1.0, 0.5),
    )

    n_trials = 50_000
    z_t = rng.standard_normal(n_trials)
    z_v = rng.standard_normal(n_trials)
    z_b = rng.standard_normal(n_trials)

    false_positives = 0
    for i in range(n_trials):
        res = detector.score(float(z_t[i]), float(z_v[i]), float(z_b[i]))
        if res.is_watermarked:
            false_positives += 1

    emp_fpr = false_positives / n_trials
    # Since Z_joint is positively correlated with Z_text and Z_vis, Sidak is slightly conservative (<= 0.01)
    assert emp_fpr <= 0.0115, f"Empirical FPR too high: {emp_fpr:.4f}"
    assert emp_fpr >= 0.0040, f"Empirical FPR unexpectedly low: {emp_fpr:.4f}"


def test_asymmetric_fallback_and_splice_detection() -> None:
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    # Case 1: Text heavily laundered (Z_text ~ 0), image intact (Z_vis = 4.5), binding intact (Z_bind = 3.0)
    res_half = detector.score(z_text=0.1, z_vis=4.5, z_bind=3.0)
    assert res_half.is_watermarked
    assert res_half.triggered_branch in ("vis", "joint")
    assert not res_half.is_spliced

    # Case 2: AI image spliced into human text (Z_vis = 4.5, Z_text = -0.2, Z_bind = 0.1)
    res_splice = detector.score(z_text=-0.2, z_vis=4.5, z_bind=0.1)
    assert res_splice.is_watermarked
    assert res_splice.triggered_branch == "vis"
    assert res_splice.is_spliced


def test_dual_watermarked_splice_detection() -> None:
    detector = CalibratedMaxStoufferDetector(target_fpr=0.01, correction="sidak")

    # Swapped dual-watermarked pair: both text and image watermarked, yet binding breaks
    res_swapped = detector.score(z_text=8.0, z_vis=12.0, z_bind=0.1)
    assert res_swapped.is_watermarked
    assert res_swapped.is_spliced

    # Intact dual-watermarked pair: both modalities and binding match
    res_intact = detector.score(z_text=8.0, z_vis=12.0, z_bind=9.0)
    assert res_intact.is_watermarked
    assert not res_intact.is_spliced


def test_sidak_early_exit_eliminates_counterexample() -> None:
    z_exit = sidak_early_exit_threshold(target_z=2.7119, num_hypotheses=3019, margin=0.08)
    assert z_exit > 4.73
    # Codex Crop75 #144 counterexample: z1=3.5531 must NOT early-exit and must recover full_sweep=11.7278
    equiv_z, exited = early_exit_dense_sync_score(
        corr_scale1_z=3.5531, full_sweep_max_z=12.6, target_z=2.7119, num_hypotheses=3019
    )
    assert not exited
    assert equiv_z > 10.0

    # Genuine clean latent with raw z1=6.0 safely exits early and still clears target_z
    equiv_clean, exited_clean = early_exit_dense_sync_score(
        corr_scale1_z=6.0, full_sweep_max_z=6.0, target_z=2.7119, num_hypotheses=3019
    )
    assert exited_clean
    assert equiv_clean > 2.7119


def test_unified_three_state_rho_bind_detector() -> None:
    det = CalibratedMaxStoufferDetector(
        target_fpr=0.01,
        correction="sidak",
        rho_spliced_thresh=0.35,
        rho_intact_thresh=0.65,
    )
    r_intact = det.score(z_text=10.0, z_vis=20.0, z_bind=14.0)  # rho ~ 0.903
    assert r_intact.integrity_state == "intact"
    assert not r_intact.is_spliced

    r_uncertain = det.score(z_text=4.0, z_vis=20.0, z_bind=8.0)  # rho ~ 0.516
    assert r_uncertain.integrity_state == "uncertain"
    assert not r_uncertain.is_spliced

    r_spliced = det.score(z_text=10.0, z_vis=20.0, z_bind=1.5)  # rho ~ 0.097
    assert r_spliced.integrity_state == "spliced"
    assert r_spliced.is_spliced

    r_human_img = det.score(z_text=8.0, z_vis=0.2, z_bind=0.1)
    assert r_human_img.integrity_state == "spliced"
    assert r_human_img.is_spliced
