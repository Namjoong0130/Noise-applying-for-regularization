"""Checks the training code.   python tests/check.py

1. Autograd gradients of every loss against finite differences.
2. Zero noise gives exactly the same weights as plain training.
3. The input-noise expansion against a simulation.
4. The smoothed targets against PyTorch's label_smoothing.
5. The notebook contains the current train.py.
"""
import json
import math
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import train as T  # noqa: E402

failures = 0


def check(name, ok, detail=""):
    global failures
    failures += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")


# ------------------------------------------------------------------ gradients
def gradient_error(loss_of, params, per_tensor=40, h=1e-5):
    """|autograd - numeric| / (|autograd| + |numeric|) over a sample of entries."""
    params = [p.detach().clone().requires_grad_() for p in params]
    # The slope does not depend on the output bias, so that gradient is missing: use 0.
    grads = torch.autograd.grad(loss_of(params), params, materialize_grads=True)
    exact, numeric = [], []
    for p, g in zip(params, grads):
        flat = p.detach().view(-1)
        for i in torch.linspace(0, len(flat) - 1, min(per_tensor, len(flat))).long().unique():
            keep = flat[i].item()
            flat[i] = keep + h
            up = loss_of(params).item()
            flat[i] = keep - h
            down = loss_of(params).item()
            flat[i] = keep
            exact.append(g.reshape(-1)[i].item())
            numeric.append((up - down) / (2 * h))
    a, b = torch.tensor(exact), torch.tensor(numeric)
    return ((a - b).norm() / (a.norm() + b.norm())).item()


X, Y = T.regression_data(T.REG["n"])
net = T.init_params(T.REG["sizes"], 1)
gen = T.stream("noise")
noisy_x = X + 0.05 * torch.randn(X.shape, generator=gen)
eps = [0.05 * torch.randn(p.shape, generator=gen) for p in net]


def mse(params, x):
    return ((T.predict(params, x) - Y) ** 2).mean((1, 2)).sum()


def slope_penalty(params):
    x = X.clone().requires_grad_()
    slope, = torch.autograd.grad(T.predict(params, x).sum(), x, create_graph=True)
    return (slope ** 2).mean((1, 2)).sum()


Xc, _, given, _ = T.blobs(T.CLS["n"], T.CLS["flipped"], "data")
net_c = T.init_params(T.CLS["sizes"], 1)
losses = {
    "MSE": (lambda p: mse(p, X), net),
    "MSE, noisy inputs": (lambda p: mse(p, noisy_x), net),
    "MSE, noisy weights": (lambda p: mse([a + e for a, e in zip(p, eps)], X), net),
    "slope penalty": (slope_penalty, net),
    "cross-entropy, rho = 0": (lambda p: T.cross_entropy(T.forward(p, Xc), T.smooth(given, 0.0)).sum(), net_c),
    "cross-entropy, rho = 0.2": (lambda p: T.cross_entropy(T.forward(p, Xc), T.smooth(given, 0.2)).sum(), net_c),
}
for name, (loss_of, params) in losses.items():
    error = gradient_error(loss_of, params)
    check(f"gradient of {name}", error < 1e-6, f"relative error {error:.1e}")

# ----------------------------------------------------------------- zero noise
# Both runs train the same number of networks at once. With different numbers,
# floating-point rounding differs and grows over thousands of steps.
steps = T.REG_STEPS[-1:]
plain = T.train_regression("none", [0.0, 0.0], steps)[0]
for kind in ("input", "weight", "penalty"):
    zero = T.train_regression(kind, [0.0, 0.05], steps)[0]
    d = max((p[:T.SEEDS] - q[:T.SEEDS]).abs().max().item() for p, q in zip(zero, plain))
    check(f"{kind}: level 0 equals plain training", d == 0, f"largest weight difference {d:.1e}")
check("rho = 0 gives one-hot targets", torch.equal(T.smooth(given, 0.0), F.one_hot(given, T.K).double()))

# ------------------------------------------------------------------ expansion
# E[L_noisy] - L should approach sigma^2 * mean(f'^2 + (f - y) f'') as sigma -> 0.
x = X.clone().requires_grad_()
f = T.predict(net, x)
f1, = torch.autograd.grad(f.sum(), x, create_graph=True)
f2, = torch.autograd.grad(f1.sum(), x)
predicted = (f1 ** 2 + (f - Y) * f2).mean((1, 2)).detach()
clean = ((f - Y) ** 2).mean((1, 2)).detach()
z = torch.randn(20000, 1, T.REG["n"], 1, generator=T.stream("eval"))
z = torch.cat([z, -z])          # +/- pairs cancel the terms with odd powers of eps
with torch.no_grad():
    for sigma, limit in [(0.01, 0.03), (0.03, 0.05)]:
        moved = (X[None] + sigma * z).transpose(0, 1).reshape(T.SEEDS, -1, 1)
        out = T.predict(net, moved).reshape(T.SEEDS, -1, T.REG["n"], 1)
        measured = ((out - Y[:, None]) ** 2).mean((1, 2, 3)) - clean
        error = ((measured - sigma ** 2 * predicted).norm() / measured.norm()).item()
        check(f"expansion at sigma_x = {sigma}", error < limit, f"relative error {error:.3f}")

# ------------------------------------------------------------- label smoothing
logits = T.forward(net_c, Xc).detach()
rho = 0.2
ours = T.cross_entropy(logits, T.smooth(given, rho)).mean()
pytorch = F.cross_entropy(logits.flatten(0, 1), given.flatten(), label_smoothing=rho * T.K / (T.K - 1))
check("our rho matches PyTorch with rho K/(K-1)", abs(ours - pytorch) < 1e-12, f"{ours:.6f}")
# With logit gap log((1 - rho)(K - 1) / rho), softmax returns the smoothed target.
gap = math.log((1 - rho) * (T.K - 1) / rho)
p = torch.softmax(torch.tensor([gap, 0.0, 0.0]), 0)
check("optimal logit gap reproduces the target", abs(p[0].item() - (1 - rho)) < 1e-12, f"gap {gap:.3f}")

# ------------------------------------------------------------------- notebook
notebook = json.loads((ROOT / "notebooks/train_colab.ipynb").read_text())
cells = ["".join(c["source"]) for c in notebook["cells"]]
code = (ROOT / "train.py").read_text().strip()
check("notebook contains the current train.py", any(c == "%%writefile train.py\n" + code for c in cells))

print(f"\n{failures} check(s) FAILED" if failures else "\nAll checks passed")
sys.exit(bool(failures))
