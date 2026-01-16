import torch
from model import PolynomialODE
@torch.no_grad()
def feature_space_linearity_test(model, trials=200, tol=1e-6):
    model.eval()
    device = next(model.parameters()).device

    poly_dim = model.poly.exponents.shape[0]

    max_rel_err = 0.0
    worst = None

    for _ in range(trials):
        z1 = torch.randn(poly_dim, device=device)
        z2 = torch.randn(poly_dim, device=device)
        a  = torch.randn((), device=device)
        b  = torch.randn((), device=device)

        lhs = model.net(a*z1 + b*z2)
        rhs = a*model.net(z1) + b*model.net(z2) - model.net(z1)

        diff = (lhs - rhs).norm()
        scale = max(lhs.norm().item(), rhs.norm().item(), 1.0)
        rel_err = diff.item() / scale

        if rel_err > max_rel_err:
            max_rel_err = rel_err
            worst = (a.item(), b.item(), rel_err)

    return max_rel_err, worst

model = PolynomialODE(
    input_dim=2,
    hidden_dims=[64, 64],
    degree=3
)

err, worst = feature_space_linearity_test(model)

print("Max relative linearity error:", err)
print("Worst case (a, b, err):", worst)
