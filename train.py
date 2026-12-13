"""Trains every model shown in the blog post and saves the results.

    python train.py            all experiments (writes data/ and results.json)
    python train.py --quick    a fast, low-quality run to test the pipeline

Noise is added to the inputs, the weights or the labels of small tanh networks.
Each noise level is trained with 10 seeds. The web page only draws the saved
results; it does not train anything.
"""
import argparse
import base64
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)

# ------------------------------------------------------------------ settings

SEEDS = 10
SHOWN_SEEDS = 5   # the first 5 seeds can be picked on the page; averages use all 10

# The regression and classification settings were tuned only so that the model
# WITHOUT noise overfits. They were fixed before any noisy model was trained.
REG = dict(sizes=[1, 50, 50, 1], lr=0.003, n=15, target_std=0.3)
REG_STEPS = [0, 25, 50, 100, 150, 250, 400, 600, 900, 1300, 1800, 2500, 3200, 4000, 5000]
CLS = dict(sizes=[2, 32, 32, 3], lr=0.01, n=90, flipped=6, spread=0.5)
CLS_STEPS = [
    0, 10, 20, 30, 40, 50, 65, 80, 100, 125, 150, 180, 220, 260, 300,
    350, 400, 460, 520, 600, 680, 760, 850, 950, 1050, 1150, 1250, 1350, 1425, 1500,
]
K = 3             # number of classes

SIGMA_X = [round(0.005 * i, 4) for i in range(41)]   # input noise: 0 to 0.2
SIGMA_W = [round(0.01 * i, 4) for i in range(41)]    # weight noise: 0 to 0.4
RHO = [round(0.01 * i, 4) for i in range(41)]        # label smoothing: 0 to 0.4

# Perturbation test: strengths s, and random draws per strength
STRENGTHS = [0.005, 0.01, 0.02, 0.03, 0.05, 0.07, 0.1, 0.14, 0.2]
DRAWS = 200

# How the result depends on the amount of training data
REG_SIZES_N = [15, 50, 200]
CLS_SIZES_N = [90, 300, 900]                         # 1 label in 15 is wrong in each

GRID = torch.linspace(0, 1, 101)                     # where curves are evaluated
TRUTH = torch.sin(2 * math.pi * GRID)
MAP_SIDE, MAP_RANGE = 121, 2.5                       # confidence maps: pixels, axis limit


# -------------------------------------------------------------- random numbers

STREAMS = {"data": 1, "init": 2, "noise": 3, "eval": 4}


def stream(name, seed=0):
    """Independent generators, so more training noise never changes the data or init."""
    return torch.Generator().manual_seed(1000 * seed + STREAMS[name])


def shared_normal(shape, n_levels, generator):
    """One standard normal draw per seed, reused by every noise level."""
    draw = torch.randn(SEEDS, *shape, generator=generator)
    return draw.repeat(n_levels, *[1] * len(shape))


# -------------------------------------------------------------------- networks
# Many networks are trained at once. Model number c * SEEDS + s uses noise level
# c and seed s. The total loss is a sum of separate losses and Adam treats every
# parameter on its own, so the networks do not influence each other.


def init_params(sizes, n_levels):
    """Weights ~ N(0, 1 / fan-in), biases 0. Every level starts from the same weights."""
    generators = [stream("init", s) for s in range(SEEDS)]
    params = []
    for n_in, n_out in zip(sizes[:-1], sizes[1:]):
        W = torch.stack([torch.randn(n_out, n_in, generator=g) / math.sqrt(n_in) for g in generators])
        params += [W.repeat(n_levels, 1, 1), torch.zeros(n_levels * SEEDS, 1, n_out)]
    return [p.requires_grad_() for p in params]


def forward(params, X):
    """X: (models, points, inputs). tanh hidden layers, linear output layer."""
    a = X
    for l in range(0, len(params), 2):
        a = a @ params[l].transpose(1, 2) + params[l + 1]
        if l < len(params) - 2:
            a = torch.tanh(a)
    return a


def predict(params, x):
    """Regression network. Inputs in [0, 1] are rescaled to [-1, 1]."""
    return forward(params, 2 * (x - 0.5))


def per_model(levels):
    """One value per level -> one value per model, shaped to broadcast."""
    return torch.tensor(levels).repeat_interleave(SEEDS)[:, None, None]


def by_level(t):
    """(models, ...) -> (levels, seeds, ...)"""
    return t.detach().reshape(-1, SEEDS, *t.shape[1:])


# ------------------------------------------------------------------ regression


def regression_data(n):
    """y = sin(2 pi x) + noise, with x uniform on [0, 1]."""
    X, Y = [], []
    for s in range(SEEDS):
        g = stream("data", s)
        x = torch.rand(n, 1, generator=g).sort(0).values
        X.append(x)
        Y.append(torch.sin(2 * math.pi * x) + REG["target_std"] * torch.randn(n, 1, generator=g))
    return torch.stack(X), torch.stack(Y)


def train_regression(kind, levels, steps, n=REG["n"]):
    """Trains SEEDS networks per level and evaluates them at the given steps.

    kind = "input":   x -> x + eps,  eps ~ N(0, level^2), fresh at every step
    kind = "weight":  w -> w + eps,  eps ~ N(0, level^2), fresh at every step
    kind = "penalty": no noise, but level^2 * mean(f'(x)^2) is added to the loss
    kind = "none":    plain training; the levels are ignored

    Returns the final parameters, the curves, and train and test MSE. The last
    three have shape (levels, seeds, evaluation steps, ...).
    """
    X1, Y1 = regression_data(n)
    X, Y = X1.repeat(len(levels), 1, 1), Y1.repeat(len(levels), 1, 1)
    params = init_params(REG["sizes"], len(levels))
    optimizer = torch.optim.Adam(params, lr=REG["lr"])
    noise = stream("noise")
    level = per_model(levels)
    curves, train_mse, test_mse = [], [], []
    for step in range(steps[-1] + 1):
        if step in steps:   # always evaluated with clean inputs and clean weights
            with torch.no_grad():
                curve = predict(params, GRID[None, :, None].expand(len(X), -1, -1))[..., 0]
                curves.append(by_level(curve))
                train_mse.append(by_level(((predict(params, X) - Y) ** 2).mean((1, 2))))
                test_mse.append(by_level(((curve - TRUTH) ** 2).mean(1)))
        if step == steps[-1]:
            break

        inputs, used = X, params
        if kind == "input":
            inputs = X + level * shared_normal((n, 1), len(levels), noise)
        elif kind == "weight":
            used = [p + level * shared_normal(p.shape[1:], len(levels), noise) for p in params]
        elif kind == "penalty":
            inputs = X.clone().requires_grad_()
        out = predict(used, inputs)
        loss = ((out - Y) ** 2).mean((1, 2))
        if kind == "penalty":
            slope, = torch.autograd.grad(out.sum(), inputs, create_graph=True)
            loss = loss + level[:, 0, 0] ** 2 * (slope ** 2).mean((1, 2))
        optimizer.zero_grad()
        # For weight noise, the gradient is computed at w + eps. Since
        # d(w + eps)/dw = 1, it reaches w unchanged and the step updates clean w.
        loss.sum().backward()
        optimizer.step()
    params = [p.detach() for p in params]
    return params, torch.stack(curves, 2), torch.stack(train_mse, 2), torch.stack(test_mse, 2)


def exact_minimizer(sigma, X, Y):
    """The function that minimizes the EXPECTED input-noise loss (Nadaraya-Watson).

    For fixed training points and fresh Gaussian noise, the best prediction at x is
    the average of the targets y_i, weighted by the N(x_i, sigma^2) density at x.
    """
    log_weight = -((GRID[None, :, None] - X.transpose(1, 2)) ** 2) / (2 * sigma ** 2)
    return (torch.softmax(log_weight, -1) @ Y)[..., 0]


def perturbation_test(params, n_levels, relative):
    """Mean increase in train MSE after adding noise of strength s to trained weights.

    absolute: every parameter gets noise with standard deviation s.
    relative: the standard deviation is s * (RMS of that layer's weights).
    Returns shape (levels, seeds, strengths).
    """
    X1, Y1 = regression_data(REG["n"])
    X, Y = X1.repeat(n_levels, 1, 1), Y1.repeat(n_levels, 1, 1)

    def train_mse(p):
        return ((predict(p, X) - Y) ** 2).mean((1, 2))

    # params alternates W, b, W, b, ...; a layer's b uses the RMS of its W.
    rms = [params[i - i % 2].pow(2).mean((1, 2), keepdim=True).sqrt() for i in range(len(params))]
    g = stream("eval")
    clean = train_mse(params)
    increase = torch.zeros(len(X), len(STRENGTHS))
    for _ in range(DRAWS):
        eps = [shared_normal(p.shape[1:], n_levels, g) for p in params]
        for k, s in enumerate(STRENGTHS):
            moved = [p + s * e * (r if relative else 1) for p, e, r in zip(params, eps, rms)]
            increase[:, k] += (train_mse(moved) - clean) / DRAWS
    return by_level(increase)


# -------------------------------------------------------------- classification


def blobs(n, flipped, name):
    """Three Gaussian classes. `flipped` points get a wrong label on purpose."""
    angle = 2 * math.pi * torch.arange(K) / K + math.pi / 2
    centers = torch.stack([angle.cos(), angle.sin()], 1)
    X, true, given = [], [], []
    for s in range(SEEDS):
        g = stream(name, s)
        y = torch.arange(n) % K
        X.append(centers[y] + CLS["spread"] * torch.randn(n, 2, generator=g))
        label = y.clone()
        wrong = torch.randperm(n, generator=g)[:flipped]
        label[wrong] = (y[wrong] + torch.randint(1, K, (flipped,), generator=g)) % K
        true.append(y)
        given.append(label)
    return torch.stack(X), torch.stack(true), torch.stack(given), centers


def smooth(labels, rho):
    """True class 1 - rho, each other class rho / (K - 1).

    PyTorch's label_smoothing = r uses (1 - r) * onehot + r / K instead. The two
    give the same targets when r = rho * K / (K - 1).
    """
    onehot = F.one_hot(labels, K).double()
    return (1 - rho) * onehot + rho / (K - 1) * (1 - onehot)


def cross_entropy(logits, targets):
    """One value per model."""
    return -(targets * torch.log_softmax(logits, -1)).sum(-1).mean(-1)


def logit_gap(logits, labels):
    """Logit of the given label minus the mean of the other logits, averaged over points."""
    own = logits.gather(-1, labels[..., None])[..., 0]
    return (own - (logits.sum(-1) - own) / (K - 1)).mean(-1)


def train_classifier(rhos, steps, n=CLS["n"], flipped=CLS["flipped"], maps=False):
    """Returns the final parameters, a dict of metrics with shape (levels, seeds,
    evaluation steps) and, if maps is set, class probabilities over the plane."""
    X1, _, label1, _ = blobs(n, flipped, "data")
    X_test1, y_test1, _, _ = blobs(3000, 0, "eval")      # test labels are never wrong
    R = len(rhos)
    X, labels = X1.repeat(R, 1, 1), label1.repeat(R, 1)
    X_test, y_test = X_test1.repeat(R, 1, 1), y_test1.repeat(R, 1)
    targets = torch.cat([smooth(label1, rho) for rho in rhos])
    side = torch.linspace(-MAP_RANGE, MAP_RANGE, MAP_SIDE)
    gy, gx = torch.meshgrid(side.flip(0), side, indexing="ij")   # first row is the top
    plane = torch.stack([gx.flatten(), gy.flatten()], 1)

    params = init_params(CLS["sizes"], R)
    optimizer = torch.optim.Adam(params, lr=CLS["lr"])
    metrics = {name: [] for name in ("accuracy", "crossEntropy", "confidence", "gap")}
    probabilities = []
    for step in range(steps[-1] + 1):
        if step in steps:
            with torch.no_grad():
                logits = forward(params, X_test)
                p = torch.softmax(logits, -1)
                metrics["accuracy"].append((p.argmax(-1) == y_test).double().mean(-1))
                metrics["crossEntropy"].append(cross_entropy(logits, F.one_hot(y_test, K).double()))
                metrics["confidence"].append(p.max(-1).values.mean(-1))
                metrics["gap"].append(logit_gap(forward(params, X), labels))
                if maps:
                    z = forward(params, plane[None].expand(len(X), -1, -1))
                    z = by_level(torch.softmax(z, -1))[:, :SHOWN_SEEDS]
                    probabilities.append(z.reshape(R, -1, MAP_SIDE, MAP_SIDE, K).numpy())
        if step == steps[-1]:
            break
        loss = cross_entropy(forward(params, X), targets)
        optimizer.zero_grad()
        loss.sum().backward()
        optimizer.step()
    metrics = {name: by_level(torch.stack(v, 1)) for name, v in metrics.items()}
    return [p.detach() for p in params], metrics, probabilities


# ---------------------------------------------------------------------- saving


def rounded(t, digits=4):
    return np.round(np.asarray(t, dtype=float), digits).tolist()


def summary(t, digits=4):
    """t: (levels, seeds, ...). Mean and standard deviation over all 10 seeds,
    plus the separate values of the seeds that can be picked on the page."""
    return {"mean": rounded(t.mean(1), digits), "std": rounded(t.std(1), digits),
            "seeds": rounded(t[:, :SHOWN_SEEDS], digits)}


def packed(curves):
    """Curves as 16-bit integers (value * 4096, so within 0.00013), base64-encoded.
    Order: level, seed, evaluation step, grid point."""
    values = np.round(curves[:, :SHOWN_SEEDS].numpy() * 4096)
    assert np.abs(values).max() < 32768, "curve value outside the 16-bit range"
    return base64.b64encode(values.astype("<i2").tobytes()).decode()


def save(name, content):
    """A script file rather than JSON, so the page also works when opened from disk."""
    with open(f"data/{name}.js", "w") as file:
        file.write(f"// Written by train.py. Do not edit.\nwindow.DATA = window.DATA || {{}};\n"
                   f"window.DATA.{name} = {json.dumps(content, separators=(',', ':'))};\n")


def save_maps(probabilities):
    """One image per seed and evaluation step, holding one tile per value of rho.
    Color shows the largest class probability; white lines are class boundaries."""
    import matplotlib
    from PIL import Image
    colors = (matplotlib.colormaps["cividis"](np.linspace(0, 1, 256))[:, :3] * 255).round().astype(np.uint8)
    columns = 7
    os.makedirs("data/maps", exist_ok=True)
    for t, p in enumerate(probabilities):
        confidence, winner = p.max(-1), p.argmax(-1)
        index = np.clip(np.round((confidence - 1 / K) / (1 - 1 / K) * 255), 0, 255).astype(np.uint8)
        pixels = colors[index]
        edge = np.zeros(winner.shape, bool)
        edge[..., :, 1:] |= winner[..., :, 1:] != winner[..., :, :-1]
        edge[..., 1:, :] |= winner[..., 1:, :] != winner[..., :-1, :]
        pixels[edge] = 255
        for s in range(pixels.shape[1]):
            rows = math.ceil(len(pixels) / columns)
            sheet = np.zeros((rows * MAP_SIDE, columns * MAP_SIDE, 3), np.uint8)
            for i in range(len(pixels)):
                r, c = divmod(i, columns)
                sheet[r * MAP_SIDE:(r + 1) * MAP_SIDE, c * MAP_SIDE:(c + 1) * MAP_SIDE] = pixels[i, s]
            Image.fromarray(sheet).quantize(128).save(f"data/maps/seed{s}_t{t}.png", optimize=True)


# ----------------------------------------------------------------- experiments


def best_level(levels, metric, lower_is_better=True):
    """metric: (levels, seeds). The level with the best mean, compared with level 0."""
    mean = metric.mean(1)
    i = int(mean.argmin() if lower_is_better else mean.argmax())
    better = metric[i] < metric[0] if lower_is_better else metric[i] > metric[0]
    return {"no noise": [round(mean[0].item(), 4), round(metric[0].std().item(), 4)],
            "best level": levels[i],
            "at best level": [round(mean[i].item(), 4), round(metric[i].std().item(), 4)],
            "at largest level": [round(mean[-1].item(), 4), round(metric[-1].std().item(), 4)],
            "seeds better than no noise": f"{int(better.sum())}/{SEEDS}"}


def run_input(results):
    X, Y = regression_data(REG["n"])
    _, curve, train, test = train_regression("input", SIGMA_X, REG_STEPS)
    _, curve_p, train_p, test_p = train_regression("penalty", SIGMA_X, REG_STEPS)
    exact = torch.stack([exact_minimizer(s, X, Y) for s in SIGMA_X[1:]])
    test_exact = ((exact - TRUTH) ** 2).mean(-1)
    final = curve[1:, :, -1]
    save("input", {
        "levels": SIGMA_X, "steps": REG_STEPS, "points": len(GRID), "shownSeeds": SHOWN_SEEDS,
        "x": rounded(X[:SHOWN_SEEDS, :, 0]), "y": rounded(Y[:SHOWN_SEEDS, :, 0]),
        "noise": {"curves": packed(curve), "train": summary(train), "test": summary(test)},
        "penalty": {"curves": packed(curve_p), "train": summary(train_p), "test": summary(test_p)},
        "exactTest": summary(test_exact),
        # mean squared distance between the final curves
        "distancePenalty": summary(((final - curve_p[1:, :, -1]) ** 2).mean(-1)),
        "distanceExact": summary(((final - exact) ** 2).mean(-1))})
    results["input noise, test MSE"] = best_level(SIGMA_X, test[..., -1])
    results["slope penalty, test MSE"] = best_level(SIGMA_X, test_p[..., -1])


def run_weight(results):
    X, Y = regression_data(REG["n"])
    params, curve, train, test = train_regression("weight", SIGMA_W, REG_STEPS)
    weights = torch.cat([W.flatten(1) for W in params[::2]], 1)
    save("weight", {
        "levels": SIGMA_W, "steps": REG_STEPS, "points": len(GRID), "shownSeeds": SHOWN_SEEDS,
        "x": rounded(X[:SHOWN_SEEDS, :, 0]), "y": rounded(Y[:SHOWN_SEEDS, :, 0]),
        "noise": {"curves": packed(curve), "train": summary(train), "test": summary(test)},
        "weightRms": summary(by_level(weights.pow(2).mean(1).sqrt())),
        "strengths": STRENGTHS, "draws": DRAWS,
        "absolute": summary(perturbation_test(params, len(SIGMA_W), relative=False), 6),
        "relative": summary(perturbation_test(params, len(SIGMA_W), relative=True), 6)})
    results["weight noise, test MSE"] = best_level(SIGMA_W, test[..., -1])


def run_label(results):
    X, true, given, centers = blobs(CLS["n"], CLS["flipped"], "data")
    _, metrics, probabilities = train_classifier(RHO, CLS_STEPS, maps=True)
    save_maps(probabilities)
    X_test, y_test, _, _ = blobs(3000, 0, "eval")
    nearest = torch.cdist(X_test, centers.expand(SEEDS, K, 2)).argmin(-1)
    best_possible = (nearest == y_test).double().mean().item()
    save("label", {
        "levels": RHO, "steps": CLS_STEPS, "shownSeeds": SHOWN_SEEDS, "classes": K,
        "mapSide": MAP_SIDE, "mapRange": MAP_RANGE, "mapColumns": 7,
        "points": rounded(X[:SHOWN_SEEDS], 3), "given": given[:SHOWN_SEEDS].tolist(),
        "true": true[:SHOWN_SEEDS].tolist(), "bestPossibleAccuracy": round(best_possible, 4),
        **{name: summary(v) for name, v in metrics.items()}})
    results["label smoothing, test cross-entropy"] = best_level(RHO, metrics["crossEntropy"][..., -1])
    results["label smoothing, test accuracy"] = best_level(RHO, metrics["accuracy"][..., -1], False)


def run_size(results):
    """Final test error against noise level, for three amounts of training data."""
    content = {"input": {"levels": SIGMA_X[::4], "n": REG_SIZES_N, "test": []},
               "weight": {"levels": SIGMA_W[::4], "n": REG_SIZES_N, "test": []},
               "label": {"levels": RHO[::4], "n": CLS_SIZES_N, "crossEntropy": [], "accuracy": []}}
    for kind in ("input", "weight"):
        levels = content[kind]["levels"]
        for n in REG_SIZES_N:
            test = train_regression(kind, levels, REG_STEPS[-1:], n)[3][..., 0]
            content[kind]["test"].append(summary(test))
            results[f"{kind} noise, test MSE, n = {n}"] = best_level(levels, test)
    levels = content["label"]["levels"]
    for n in CLS_SIZES_N:
        metrics = train_classifier(levels, CLS_STEPS[-1:], n, n // 15)[1]
        content["label"]["crossEntropy"].append(summary(metrics["crossEntropy"][..., 0]))
        content["label"]["accuracy"].append(summary(metrics["accuracy"][..., 0]))
        results[f"label smoothing, test accuracy, n = {n}"] = best_level(
            levels, metrics["accuracy"][..., 0], False)
    save("size", content)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--quick", action="store_true", help="few steps, to test the pipeline")
    if parser.parse_args().quick:
        global REG_STEPS, CLS_STEPS, DRAWS
        REG_STEPS, CLS_STEPS, DRAWS = [0, 10, 20], [0, 10, 20], 2
    os.makedirs("data", exist_ok=True)
    results = {}
    for name, run in [("input noise", run_input), ("weight noise", run_weight),
                      ("label smoothing", run_label), ("amount of data", run_size)]:
        start = time.time()
        run(results)
        print(f"{name}: {time.time() - start:.0f} s", flush=True)
    with open("results.json", "w") as file:
        json.dump(results, file, indent=2)
    print("\nMean and standard deviation over 10 seeds:")
    for name, r in results.items():
        print(f"\n{name}")
        for key, value in r.items():
            print(f"  {key:<28}{value}")


if __name__ == "__main__":
    main()
