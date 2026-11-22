import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

from tiny_eyes.train.optim import MuonWithAuxAdam, build_optimizer, newton_schulz, split_params  # noqa: E402


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_tokens = nn.Embedding(50, 16)
        self.proj = nn.Linear(16, 32)
        self.mlp = nn.Linear(32, 16)
        self.norm = nn.LayerNorm(16)
        self.lm_head = nn.Linear(16, 50, bias=False)

    def forward(self, ids):
        return self.lm_head(self.norm(self.mlp(torch.relu(self.proj(self.embed_tokens(ids))))))


def test_newton_schulz_is_near_orthogonal():
    torch.manual_seed(0)
    s = torch.linalg.svdvals(newton_schulz(torch.randn(64, 32)).float())
    assert s.min() > 0.5 and s.max() < 1.5  # quintic NS: singular values pushed near 1


def test_split_routes_hidden_matrices_to_muon():
    m = Tiny()
    muon, aux = split_params(m)
    assert {id(p) for p in muon} == {id(m.proj.weight), id(m.mlp.weight)}
    assert id(m.embed_tokens.weight) in {id(p) for p in aux}
    assert id(m.lm_head.weight) in {id(p) for p in aux}


@pytest.mark.parametrize("name", ["adamw", "muon"])
def test_optimizers_reduce_loss(name):
    torch.manual_seed(0)
    m = Tiny()
    ids, target = torch.randint(0, 50, (8, 4)), torch.randint(0, 50, (8, 4))
    opt = build_optimizer(m, name, lr=1e-2)
    loss_fn = lambda: nn.functional.cross_entropy(m(ids).flatten(0, 1), target.flatten())  # noqa: E731
    first = loss_fn().item()
    for _ in range(30):
        opt.zero_grad()
        loss_fn().backward()
        opt.step()
    assert loss_fn().item() < first * 0.7


def test_muon_keeps_one_buffer_per_matrix():
    m = Tiny()
    opt = build_optimizer(m, "muon", lr=1e-3)
    assert isinstance(opt, MuonWithAuxAdam)
    m(torch.randint(0, 50, (2, 3))).sum().backward()
    opt.step()
    assert set(opt.state[m.proj.weight]) == {"momentum"}
    assert set(opt.state[m.lm_head.weight]) == {"step", "exp_avg", "exp_avg_sq"}
