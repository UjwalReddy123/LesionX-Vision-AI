import torch
from src.models.gated_fusion import GatedFusion
from src.models.set_transformer import SetTransformer


def test_gated_fusion():
    model = GatedFusion(12, 5, 16)
    output, gate = model(torch.randn(3, 12), torch.randn(3, 5), return_gate=True)
    assert output.shape == (3, 16) and gate.shape == (3, 16)


def test_missing_metadata_uses_visual_projection():
    model = GatedFusion(4, 3, 8).eval()
    visual = torch.randn(2, 4)
    missing = torch.randn(2, 3)
    with torch.no_grad():
        output = model(visual, missing, torch.zeros(2))
        expected = model.norm(model.visual(visual))
    assert torch.allclose(output, expected)


def test_set_transformer_permutation_invariance_and_masking():
    torch.manual_seed(4)
    model = SetTransformer(input_dim=16, num_heads=4, num_layers=2, ff_dim=32, dropout=0).eval()
    x = torch.randn(2, 5, 16)
    permutation = torch.tensor([3, 0, 4, 1, 2])
    with torch.no_grad():
        a = model(x)
        b = model(x[:, permutation])
        masked = model(torch.cat([x, torch.randn(2, 2, 16)], dim=1),
                       torch.tensor([[False] * 5 + [True, True], [False] * 5 + [True, True]]))
    assert torch.allclose(a, b, atol=1e-5, rtol=1e-5)
    assert torch.allclose(a, masked, atol=1e-5, rtol=1e-5)
