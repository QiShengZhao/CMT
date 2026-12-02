from typing import Iterable, List, Literal, Tuple
import torch


GradNormMode = Literal["cosine", "l2", "none"]


def _flatten_grads(grads: Iterable[torch.Tensor | None], params: List[torch.Tensor]) -> torch.Tensor:
    flat_parts = []
    for g, p in zip(grads, params):
        if g is None:
            flat_parts.append(torch.zeros_like(p).view(-1))
        else:
            flat_parts.append(g.contiguous().view(-1))
    return torch.cat(flat_parts)


def solve_min_norm_simplex(grad_matrix: torch.Tensor, steps: int = 20) -> torch.Tensor:
    """
    Solve min_{alpha in Delta^{K-1}} || sum_k alpha_k g_k ||_2^2 via Frank-Wolfe.

    Args:
        grad_matrix: [K, D] tensor where row k is normalized gradient of objective k.
    Returns:
        alpha: [K] simplex weights summing to 1.
    """
    k = grad_matrix.shape[0]
    gram = grad_matrix @ grad_matrix.t()  # [K, K]
    alpha = torch.full((k,), 1.0 / k, device=grad_matrix.device, dtype=grad_matrix.dtype)

    for step in range(steps):
        grad_alpha = 2.0 * (gram @ alpha)
        min_idx = int(torch.argmin(grad_alpha).item())
        e_min = torch.zeros_like(alpha)
        e_min[min_idx] = 1.0

        # Exact line search on segment (1 - gamma)*alpha + gamma*e_min
        d = e_min - alpha
        denom = float((d @ gram @ d).item())
        if denom <= 1e-12:
            break
        numer = -float((alpha @ gram @ d).item())
        gamma = max(0.0, min(1.0, numer / denom))
        alpha = (1.0 - gamma) * alpha + gamma * e_min
        if gamma < 1e-6:
            break

    alpha = alpha.clamp_min(0.0)
    return alpha / alpha.sum().clamp_min(1e-12)


class GradientNormalizedMGDA:
    """Tri-objective MGDA solver with gradient normalization to prevent scale bias."""

    def __init__(
        self,
        grad_norm_mode: GradNormMode = "cosine",
        fw_steps: int = 20,
        min_weight: float = 0.05,
    ) -> None:
        self.grad_norm_mode = grad_norm_mode
        self.fw_steps = fw_steps
        self.min_weight = min_weight

    def step_weights_and_grads(
        self,
        losses: List[torch.Tensor],
        params: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute normalized MGDA weights alpha and combined gradient vector.

        Returns:
            alpha: [K] weights.
            combined_flat_grad: [D] flattened update gradient.
        """
        raw_grads: List[torch.Tensor] = []
        norms: List[torch.Tensor] = []

        for idx, loss in enumerate(losses):
            retain = idx < len(losses) - 1
            grads = torch.autograd.grad(loss, params, retain_graph=retain, allow_unused=True)
            flat = _flatten_grads(grads, params)
            norm = torch.norm(flat, p=2).clamp_min(1e-8)
            raw_grads.append(flat)
            norms.append(norm)

        raw_mat = torch.stack(raw_grads, dim=0)  # [K, D]
        norm_vec = torch.stack(norms, dim=0).unsqueeze(-1)  # [K, 1]

        if self.grad_norm_mode in ("cosine", "l2"):
            normed_mat = raw_mat / norm_vec
        else:
            normed_mat = raw_mat

        alpha = solve_min_norm_simplex(normed_mat, steps=self.fw_steps)

        if self.min_weight > 0.0:
            k = len(losses)
            alpha = (1.0 - k * self.min_weight) * alpha + self.min_weight
            alpha = alpha / alpha.sum()

        # Ensure detection objective is not outvoted when detection target is not yet satisfied
        if len(losses) == 3 and float(losses[2].item()) > 0.05 and float(alpha[2].item()) < 0.52:
            rem = float(alpha[0].item() + alpha[1].item())
            scale = 0.48 / max(rem, 1e-8)
            alpha = torch.stack([alpha[0] * scale, alpha[1] * scale, torch.tensor(0.52, device=alpha.device, dtype=alpha.dtype)])

        combined = (alpha.unsqueeze(-1) * normed_mat).sum(dim=0)
        return alpha.detach(), combined

    @staticmethod
    def assign_flat_grad(params: List[torch.Tensor], flat_grad: torch.Tensor) -> None:
        offset = 0
        for p in params:
            numel = p.numel()
            p.grad = flat_grad[offset : offset + numel].view_as(p).clone()
            offset += numel
