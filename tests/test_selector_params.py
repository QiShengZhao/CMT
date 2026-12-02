import torch

from cmltw.selector import CrossModalSelector
from cmltw.types import TextStepSignals


def test_selector_parameter_budget_and_grad_flow() -> None:
    selector = CrossModalSelector()
    total_params = selector.count_parameters()
    assert total_params < 1_000_000, f"Selector too large: {total_params}"

    b = 4
    signals = TextStepSignals(
        entropy=torch.rand(b, 1),
        v2t_attention=torch.rand(b, 1),
        r_text=torch.full((b, 1), 0.5),
        r_vis=torch.full((b, 1), 0.5),
        step_ratio=torch.linspace(0.0, 1.0, b).unsqueeze(-1),
    )
    p_t = selector.forward_text(signals)
    assert p_t.shape == (b, 1)
    assert torch.all((p_t > 0.0) & (p_t < 1.0))

    p_v, m_hat = selector.forward_visual(
        tolerance_prior=torch.rand(b, 1, 24, 24),
        prompt_to_grid_attn=torch.rand(b, 1, 24, 24),
        r_text=torch.full((b, 1), 0.5),
        r_vis=torch.full((b, 1), 0.5),
    )
    assert p_v.shape == (b, 1, 24, 24)
    assert m_hat.shape == (b, 1, 24, 24)
    assert torch.all((p_v > 0.0) & (p_v < 1.0))

    loss = p_t.mean() + p_v.mean()
    loss.backward()
    for name, param in selector.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Missing grad for {name}"
            assert torch.isfinite(param.grad).all(), f"Non-finite grad for {name}"
