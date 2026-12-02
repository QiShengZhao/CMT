import torch

from cmltw.training.mgda import GradientNormalizedMGDA


def test_mgda_scale_invariance_and_simplex_weights() -> None:
    w = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5]))
    params = [w]

    # Construct 3 losses with 10^4x scale imbalance
    l1 = 1e-2 * (w[0] ** 2)
    l2 = 1e2 * (w[1] ** 2)
    l3 = 1.0 * ((w[2] - 1.0) ** 2)

    mgda = GradientNormalizedMGDA(grad_norm_mode="cosine", fw_steps=20, min_weight=0.05)
    alpha, combined_grad = mgda.step_weights_and_grads([l1, l2, l3], params)

    assert alpha.shape == (3,)
    assert torch.isclose(alpha.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.all(alpha >= 0.05 - 1e-6)
    assert torch.isfinite(combined_grad).all()
    assert torch.norm(combined_grad) > 0.0
