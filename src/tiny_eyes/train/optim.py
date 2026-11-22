"""Optimizers for the policy: AdamW (default) or Muon with an auxiliary AdamW.

Muon (Keller Jordan, 2024) orthogonalizes the momentum update of 2D hidden weight matrices
with a Newton-Schulz iteration. By design it only applies to hidden matrices: embeddings,
the LM head, norms, biases and non-2D weights (e.g. conv kernels in linear-attention layers)
stay on AdamW. It keeps one momentum buffer instead of Adam's two, so the optimizer state of
the Muon part is about half.

Update scale follows Moonlight (0.2 * sqrt(max(rows, cols))) so the update RMS matches AdamW's
and the same lr / weight decay can be used for both: clean A/B comparisons.
"""
import torch
from torch import nn

AUX_NAME_HINTS = ("embed", "lm_head", "wte", "wpe")


def newton_schulz(g: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate the orthogonal factor U V^T of g (quintic iteration, bf16)."""
    a, b, c = 3.4445, -4.7750, 2.0315
    x = g.bfloat16()
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        s = x @ x.mT
        x = a * x + (b * s + c * s @ s) @ x
    return (x.mT if transposed else x).to(g.dtype)


def split_params(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """(muon_params, adamw_params): 2D hidden matrices vs everything else."""
    muon, aux = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        hidden_matrix = p.ndim == 2 and not any(h in name.lower() for h in AUX_NAME_HINTS)
        (muon if hidden_matrix else aux).append(p)
    return muon, aux


class MuonWithAuxAdam(torch.optim.Optimizer):
    """Single optimizer object: Muon groups (use_muon=True) + AdamW groups."""

    def __init__(self, muon_params, aux_params, lr=1e-6, weight_decay=0.0, momentum=0.95,
                 ns_steps=5, betas=(0.9, 0.999), eps=1e-8):
        groups = []
        if muon_params:
            groups.append(dict(params=list(muon_params), use_muon=True, lr=lr,
                               weight_decay=weight_decay, momentum=momentum, ns_steps=ns_steps))
        if aux_params:
            groups.append(dict(params=list(aux_params), use_muon=False, lr=lr,
                               weight_decay=weight_decay, betas=betas, eps=eps))
        super().__init__(groups, {})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, wd = group["lr"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if wd:
                    p.mul_(1 - lr * wd)  # decoupled weight decay, both branches
                if group["use_muon"]:
                    if not state:
                        state["momentum"] = torch.zeros_like(p)
                    buf = state["momentum"]
                    buf.lerp_(p.grad, 1 - group["momentum"])
                    g = p.grad.lerp(buf, group["momentum"])  # Nesterov
                    update = newton_schulz(g, group["ns_steps"])
                    update *= 0.2 * max(p.size(0), p.size(1)) ** 0.5  # match AdamW RMS
                    p.add_(update, alpha=-lr)
                else:
                    if not state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)
                    state["step"] += 1
                    b1, b2 = group["betas"]
                    state["exp_avg"].lerp_(p.grad, 1 - b1)
                    state["exp_avg_sq"].lerp_(p.grad.square(), 1 - b2)
                    m_hat = state["exp_avg"] / (1 - b1 ** state["step"])
                    v_hat = state["exp_avg_sq"] / (1 - b2 ** state["step"])
                    p.addcdiv_(m_hat, v_hat.sqrt().add_(group["eps"]), value=-lr)
        return loss


def build_optimizer(model: nn.Module, name: str = "adamw", lr: float = 1e-6,
                    weight_decay: float = 0.0) -> torch.optim.Optimizer:
    """`name`: "adamw" (default, standard for GRPO) or "muon" (Muon + aux AdamW)."""
    if name == "adamw":
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
    if name == "muon":
        muon, aux = split_params(model)
        return MuonWithAuxAdam(muon, aux, lr=lr, weight_decay=weight_decay)
    raise ValueError(f"unknown optimizer {name!r}")
