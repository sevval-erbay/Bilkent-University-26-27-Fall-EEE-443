"""EEE 443/543 Assignment 2 - Şevval Erbay, 22202658
MLP + on-line BP with NumPy. Part 1: Gabor function, Part 2: CCPP.
Run: python P2-22202658-ERBAY.py
"""
import argparse
import csv
import math


import os
import re

import time
import zipfile
from xml.etree import ElementTree
import numpy as np
# ---- settings ----
MASTER_SEED = 443          # all randomness comes from this
GOAL = 1e-4                # target training E_ave
DECAY = 0.9                # eta <- 0.9 eta
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(SCRIPT_DIR, "output_erbay")
def seed_stream(*keys):
    """RNG for one experiment tag."""
    return np.random.default_rng(np.random.SeedSequence([MASTER_SEED, *keys]))
class Logger:
    """print + keep lines for summary.txt"""
    def __init__(self):
        self.lines = []
    def __call__(self, *parts):
        text = " ".join(str(p) for p in parts)
        print(text, flush=True)
        self.lines.append(text)
    def dump(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            fh.write("\n".join(self.lines) + "\n")
log = Logger()
# ---- activations (derivative written with a = phi(v)) ----
def _sigmoid(v):
    out = np.empty_like(v)
    pos = v >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-v[pos]))
    ev = np.exp(v[~pos])
    out[~pos] = ev / (1.0 + ev)
    return out
PHI = {
    "tanh":    (np.tanh,            lambda a: 1.0 - a ** 2),
    "sigmoid": (_sigmoid,           lambda a: a * (1.0 - a)),
    "identity": (lambda v: v * 1.0, lambda a: np.ones_like(a)),
}
# ---- network: v = a W - theta, theta = weight of the -1 input ----
class Perceptron:
    def __init__(self, layout, hidden_phi, rng, init="uniform", scale=0.5, X_ref=None):
        self.layout = list(layout)
        self.phi = [PHI[hidden_phi]] * (len(layout) - 2) + [PHI["identity"]]
        self.W, self.theta = [], []
        for fan_in, fan_out in zip(layout[:-1], layout[1:]):
            self.W.append(rng.uniform(-scale, scale, size=(fan_in, fan_out)))
            self.theta.append(rng.uniform(-scale, scale, size=fan_out))
        if init == "anchored":
            self._anchor_first_layer(rng, X_ref)
    def _anchor_first_layer(self, rng, X_ref):
        """Hidden units: random direction, steepness 1.4 sqrt(n), v = 0 through a random input."""
        n_in, n_hid = self.layout[0], self.layout[1]
        u = rng.uniform(-1.0, 1.0, size=(n_in, n_hid))
        u /= np.linalg.norm(u, axis=0, keepdims=True)
        steep = 1.4 * math.sqrt(n_hid)
        self.W[0] = u * steep
        anchors = X_ref[rng.integers(0, len(X_ref), size=n_hid)]
        self.theta[0] = np.einsum("ij,ji->i", anchors, self.W[0])     # x*.w_j
        self.W[1] = rng.uniform(-1.0, 1.0, size=self.W[1].shape) / math.sqrt(n_hid)
        self.theta[1] = rng.uniform(-1.0, 1.0, size=self.theta[1].shape) / math.sqrt(n_hid + 1)
    # forward pass
    def outputs(self, X):
        a = np.atleast_2d(X)
        for W, th, (f, _) in zip(self.W, self.theta, self.phi):
            a = f(a @ W - th)
        return a
    # one on-line BP step
    def learn_pattern(self, x, d, eta):
        acts = [x]
        for W, th, (f, _) in zip(self.W, self.theta, self.phi):
            acts.append(f(acts[-1] @ W - th))
        # local gradients (old weights)
        L = len(self.W)
        grads = [None] * L
        grads[-1] = (d - acts[-1]) * self.phi[-1][1](acts[-1])
        for l in range(L - 2, -1, -1):
            grads[l] = self.phi[l][1](acts[l + 1]) * (self.W[l + 1] @ grads[l + 1])
        # delta rule
        for l in range(L):
            self.W[l] += eta * np.outer(acts[l], grads[l])
            self.theta[l] -= eta * grads[l]  # input is -1
    def snapshot(self):
        return [w.copy() for w in self.W], [t.copy() for t in self.theta]
    def restore(self, snap):
        self.W = [w.copy() for w in snap[0]]
        self.theta = [t.copy() for t in snap[1]]
def average_error(net, X, D):
    """E_ave = mean of 1/2 ||d - o||^2"""
    e = D - net.outputs(X)
    return 0.5 * float(np.mean(np.sum(e * e, axis=1)))
# ---- training: on-line BP, eta decay, divergence guard ----
def backprop_training(net, train_set, test_set, eta0, rng, *, epochs, decay_period, stall_limit=None):
    Xtr, Dtr = train_set
    Xte, Dte = test_set
    hist_train, hist_test, hist_eta = [], [], []
    record = average_error(net, Xtr, Dtr)
    best_epoch, best_weights = 0, net.snapshot()
    eta, resets, converged_at = eta0, 0, None
    reason = f"epoch limit ({epochs})"
    clock = time.perf_counter()
    epoch = 0
    while epoch < epochs:
        epoch += 1
        order = rng.permutation(len(Xtr))
        with np.errstate(all="ignore"):
            for i in order:
                net.learn_pattern(Xtr[i], Dtr[i], eta)
            err = average_error(net, Xtr, Dtr)
        # diverged: back to best weights, halve eta
        if not math.isfinite(err) or err > 5.0 * record + 1e-12:
            net.restore(best_weights)
            eta *= 0.5
            resets += 1
            err = average_error(net, Xtr, Dtr)
        hist_train.append(err)
        hist_test.append(average_error(net, Xte, Dte))
        hist_eta.append(eta)
        if err < record:
            record, best_epoch, best_weights = err, epoch, net.snapshot()
        if err <= GOAL:
            converged_at, reason = epoch, "E_ave <= 1e-4 reached"
            break
        if stall_limit is not None and epoch - best_epoch >= stall_limit:
            reason = f"no new minimum in {stall_limit} epochs"
            break
        if epoch % decay_period == 0:
            eta *= DECAY
    net.restore(best_weights)  # keep best weights
    final_test = Dte - net.outputs(Xte)
    return {
        "train_curve": np.asarray(hist_train),
        "test_curve": np.asarray(hist_test),
        "eta_curve": np.asarray(hist_eta),
        "E_train": average_error(net, Xtr, Dtr),
        "E_test": average_error(net, Xte, Dte),
        "mse_test": float(np.mean(final_test ** 2)),
        "converged_at": converged_at,
        "best_epoch": best_epoch,
        "epochs_run": epoch,
        "resets": resets,
        "reason": reason,
        "seconds": time.perf_counter() - clock,
    }
# ---- helpers ----
def holdout_indices(n_samples, rng, train_fraction=0.8):
    idx = rng.permutation(n_samples)
    cut = int(round(train_fraction * n_samples))
    return np.sort(idx[:cut]), np.sort(idx[cut:])
def mean_std(values):
    v = np.asarray(values, dtype=float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else 0.0
def write_curves_csv(path, named_curves):
    """per-epoch errors, one column per run"""
    names = list(named_curves)
    longest = max(len(c) for c in named_curves.values())
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["epoch"] + names)
        for k in range(longest):
            row = [k + 1]
            for nm in names:
                c = named_curves[nm]
                row.append(f"{c[k]:.6e}" if k < len(c) else "")
            w.writerow(row)
def get_pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        return plt
    except Exception:
        log("(matplotlib not available - figures are skipped)")
        return None
# ---- PART 1: Gabor function ----
def gabor(x1, x2):
    return (2.0 / math.pi) * np.exp(-2.0 * (x1 ** 2 + x2 ** 2)) * np.cos(2.0 * math.pi * (x1 + x2))
def gabor_dataset():
    axis = np.linspace(-0.5, 0.5, 40)
    G1, G2 = np.meshgrid(axis, axis, indexing="ij")
    X = np.column_stack([G1.ravel(), G2.ravel()])  # 1600 points
    D = gabor(X[:, 0], X[:, 1]).reshape(-1, 1)
    return X, D
def run_part1(fast):
    log("\n" + "#" * 78 + "\n# PART 1 : Gabor function approximation (2 - n - 1, tanh)\n" + "#" * 78)
    X, D = gabor_dataset()
    trials = 2 if fast else 5
    max_epochs = 25 if fast else 1000
    hidden_sizes, etas = (10, 20, 30), (0.1, 0.3)
    table, kept_nets = {}, {}
    for n in hidden_sizes:
        for eta in etas:
            table[(n, eta)] = []
            for t in range(trials):
                # new split + new weights per trial
                tr, te = holdout_indices(len(X), seed_stream(1, t))
                rng = seed_stream(1, n, int(eta * 10), t)
                net = Perceptron([2, n, 1], "tanh", rng, init="anchored", X_ref=X[tr])
                out = backprop_training(net, (X[tr], D[tr]), (X[te], D[te]), eta, rng,
                                        epochs=max_epochs, decay_period=50)
                table[(n, eta)].append(out)
                if t == 0:
                    kept_nets[(n, eta)] = net
                conv = out["converged_at"] if out["converged_at"] else "-"
                log(f"  n={n:<2d} eta0={eta:.1f} trial {t + 1}/{trials} | "
                    f"E_train={out['E_train']:.4e}  E_test={out['E_test']:.4e} | "
                    f"conv. epoch={conv}  epochs={out['epochs_run']}  resets={out['resets']} | "
                    f"{out['reason']}  ({out['seconds']:.1f}s)")
    # baseline: plain uniform init
    log("\n  Baseline - plain uniform(-0.5, 0.5) initial weights (first split only):")
    tr, te = holdout_indices(len(X), seed_stream(1, 0))
    baseline = {}
    for n in hidden_sizes:
        for eta in etas:
            rng = seed_stream(11, n, int(eta * 10))
            net = Perceptron([2, n, 1], "tanh", rng, init="uniform", scale=0.5)
            out = backprop_training(net, (X[tr], D[tr]), (X[te], D[te]), eta, rng,
                                    epochs=max_epochs, decay_period=50)
            baseline[(n, eta)] = out
            log(f"    n={n:<2d} eta0={eta:.1f}: E_train={out['E_train']:.4e}  "
                f"E_test={out['E_test']:.4e}  epochs={out['epochs_run']}")
    log(f"  (reference: E_ave of the zero predictor = {0.5 * np.mean(D[tr] ** 2):.4e})")
    # summary
    log(f"\n  Summary over {trials} trials (mean +/- std)")
    head = f"  {'n':>3} {'eta0':>5} | {'E_train':^23} | {'E_test':^23} | {'conv':^5} | {'epochs to conv':^14}"
    log(head)
    log("  " + "-" * (len(head) - 2))
    for (n, eta), runs in table.items():
        a, b = mean_std([r["E_train"] for r in runs])
        c, d = mean_std([r["E_test"] for r in runs])
        hits = [r["converged_at"] for r in runs if r["converged_at"]]
        ep = f"{np.mean(hits):.1f}" if hits else "n/a"
        log(f"  {n:>3} {eta:>5.1f} | {a:.3e} +/- {b:.2e} | {c:.3e} +/- {d:.2e} | "
            f"{len(hits)}/{trials:<3} | {ep:^14}")
    winner = min(table, key=lambda k: np.mean([r["E_test"] for r in table[k]]))
    log(f"\n  Lowest average test error: n={winner[0]}, eta0={winner[1]}")
    curves = {}
    for (n, eta), runs in table.items():
        for t, r in enumerate(runs):
            curves[f"n{n}_eta{eta}_trial{t + 1}_train"] = r["train_curve"]
            curves[f"n{n}_eta{eta}_trial{t + 1}_test"] = r["test_curve"]
    write_curves_csv(os.path.join(OUT_DIR, "part1_error_per_epoch.csv"), curves)
    plt = get_pyplot()
    if plt is None:
        return
    # learning curves
    fig, axes = plt.subplots(len(etas), len(hidden_sizes), figsize=(15, 8), sharex=True, sharey=True)
    for i, eta in enumerate(etas):
        for j, n in enumerate(hidden_sizes):
            ax = axes[i, j]
            for t, r in enumerate(table[(n, eta)]):
                ep = np.arange(1, len(r["train_curve"]) + 1)
                ax.semilogy(ep, r["train_curve"], color="tab:blue", lw=1.0, alpha=0.8,
                            label="train" if t == 0 else None)
                ax.semilogy(ep, r["test_curve"], color="tab:orange", lw=1.0, alpha=0.6,
                            label="test" if t == 0 else None)
            ax.axhline(GOAL, color="red", ls="--", lw=0.8, label="1e-4")
            ax.set_title(f"n = {n},  eta0 = {eta}")
            ax.grid(True, which="both", alpha=0.25)
            if i == len(etas) - 1:
                ax.set_xlabel("epoch")
            if j == 0:
                ax.set_ylabel("E_ave")
    axes[0, 0].legend(loc="upper right", fontsize=8)
    fig.suptitle(f"Part 1 - learning curves of all {trials} trials")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "part1_learning_curves.png"), dpi=150)
    plt.close(fig)
    # target / output / error maps
    axis = np.linspace(-0.5, 0.5, 121)
    G1, G2 = np.meshgrid(axis, axis, indexing="ij")
    H = gabor(G1, G2)
    O = kept_nets[winner].outputs(np.column_stack([G1.ravel(), G2.ravel()])).reshape(G1.shape)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, Z, title, cmap in ((axes[0], H, "desired h(x1, x2)", "viridis"),
                               (axes[1], O, f"MLP output (n={winner[0]}, eta0={winner[1]})", "viridis"),
                               (axes[2], O - H, "error  o - h", "coolwarm")):
        im = ax.contourf(G1, G2, Z, levels=30, cmap=cmap)
        fig.colorbar(im, ax=ax)
        ax.set(title=title, xlabel="x1", ylabel="x2", aspect="equal")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "part1_maps_best.png"), dpi=150)
    plt.close(fig)
# ---- PART 2: CCPP ----
SHEET_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
def _column_number(ref):
    """'AB12' -> 27 (0-based column index)."""
    letters = re.match(r"[A-Z]+", ref).group(0)
    num = 0
    for ch in letters:
        num = num * 26 + (ord(ch) - 64)
    return num - 1
def xlsx_sheets(path):
    """minimal .xlsx reader (stdlib only)"""
    tables = []
    with zipfile.ZipFile(path) as zf:
        names = zf.namelist()
        shared = []
        if "xl/sharedStrings.xml" in names:
            root = ElementTree.fromstring(zf.read("xl/sharedStrings.xml"))
            for si in root.iter(SHEET_NS + "si"):
                shared.append("".join(node.text or "" for node in si.iter(SHEET_NS + "t")))
        sheet_files = sorted((n for n in names if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", n)),
                             key=lambda s: int(re.search(r"(\d+)\.xml$", s).group(1)))
        for name in sheet_files:
            rows = []
            for row in ElementTree.fromstring(zf.read(name)).iter(SHEET_NS + "row"):
                cells = {}
                for c in row.iter(SHEET_NS + "c"):
                    v = c.find(SHEET_NS + "v")
                    if v is None or v.text is None:
                        continue
                    col = _column_number(c.get("r"))
                    cells[col] = shared[int(v.text)] if c.get("t") == "s" else float(v.text)
                if cells:
                    rows.append([cells.get(k) for k in range(max(cells) + 1)])
            tables.append(rows)
    return tables
def csv_sheet(path):
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    return [[rows[0]] + [[float(x) for x in r] for r in rows[1:] if r]]
def find_dataset(user_path):
    options = [user_path] if user_path else []
    for base in (SCRIPT_DIR, os.getcwd()):
        for rel in ("Folds5x2_pp.xlsx", os.path.join("CCPP", "Folds5x2_pp.xlsx"), "Folds5x2_pp.csv"):
            options.append(os.path.join(base, rel))
    for p in options:
        if p and os.path.isfile(p):
            return p
    return None
def load_power_plant(user_path):
    path = find_dataset(user_path)
    if path is None:
        log("  Folds5x2_pp.xlsx could not be found -> Part 2 is skipped. Use --data PATH.")
        return None
    raw = csv_sheet(path) if path.lower().endswith(".csv") else xlsx_sheets(path)
    shuffles = []
    for rows in raw:
        header = [str(h).strip() for h in rows[0]]
        pick = [header.index(k) for k in ("AT", "V", "AP", "RH", "PE")]
        body = np.array([[r[k] for k in pick] for r in rows[1:]
                         if len(r) >= len(header) and all(r[k] is not None for k in pick)], dtype=float)
        shuffles.append(body)
    log(f"  data file: {path}  ({len(shuffles)} shuffled copies, {len(shuffles[0])} samples each)")
    return shuffles
class RangeScaler:
    """min-max scaling to [lo, hi] (training stats)"""
    def __init__(self, data, lo=-1.0, hi=1.0):
        self.mn, self.mx, self.lo, self.hi = data.min(axis=0), data.max(axis=0), lo, hi
    def forward(self, z):
        return self.lo + (z - self.mn) * (self.hi - self.lo) / (self.mx - self.mn)
    def backward(self, s):
        return self.mn + (s - self.lo) * (self.mx - self.mn) / (self.hi - self.lo)
def regression_scores(d, o):
    res = d - o
    rmse = float(np.sqrt(np.mean(res ** 2)))
    mae = float(np.mean(np.abs(res)))
    r2 = float(1.0 - np.sum(res ** 2) / np.sum((d - d.mean()) ** 2))
    return rmse, mae, r2
def run_part2(fast, data_path):
    log("\n" + "#" * 78 + "\n# PART 2 : Combined Cycle Power Plant (4 - n1 - n2 - 1, sigmoid)\n" + "#" * 78)
    shuffles = load_power_plant(data_path)
    if shuffles is None:
        return
    trials = 1 if fast else 3
    trials = min(trials, len(shuffles))
    max_epochs = 4 if fast else 200
    cases = {"Case 1": (10, 5), "Case 2": (15, 10)}
    etas = (0.1, 0.3)
    # unscaled data check
    M = shuffles[0]
    tr, te = holdout_indices(len(M), seed_stream(2, 0))
    rng = seed_stream(22)
    raw_net = Perceptron([4, 10, 5, 1], "sigmoid", rng)
    backprop_training(raw_net, (M[tr, :4], M[tr, 4:]), (M[te, :4], M[te, 4:]), 0.1, rng,
                      epochs=2 if fast else 5, decay_period=50)
    raw_rmse = regression_scores(M[te, 4:], raw_net.outputs(M[te, :4]))[0]
    log(f"  without scaling (5 epochs, eta=0.1): test RMSE = {raw_rmse:.2f} MW, "
        f"std(PE) = {M[:, 4].std():.2f} MW  -> the network only learns the mean")
    # linear least-squares baseline
    lin = []
    for t in range(trials):
        M = shuffles[t]
        tr, te = holdout_indices(len(M), seed_stream(2, t))
        A = np.column_stack([M[:, :4], -np.ones(len(M))])
        coef = np.linalg.lstsq(A[tr], M[tr, 4], rcond=None)[0]
        lin.append(regression_scores(M[te, 4], A[te] @ coef)[0])
    log(f"  linear least-squares reference: test RMSE = {np.mean(lin):.3f} MW")
    table, examples = {}, {}
    for case, (n1, n2) in cases.items():
        for eta in etas:
            table[(case, eta)] = []
            for t in range(trials):
                M = shuffles[t]  # trial t -> sheet t
                tr, te = holdout_indices(len(M), seed_stream(2, t))
                sx = RangeScaler(M[tr, :4])  # inputs -> [-1, 1]
                sy = RangeScaler(M[tr, 4:], 0.0, 1.0)  # output -> [0, 1]
                Xs, Ds = sx.forward(M[:, :4]), sy.forward(M[:, 4:])
                rng = seed_stream(2, n1, n2, int(eta * 10), t)
                net = Perceptron([4, n1, n2, 1], "sigmoid", rng, init="uniform",
                                 scale=1.0 / math.sqrt(5))
                out = backprop_training(net, (Xs[tr], Ds[tr]), (Xs[te], Ds[te]), eta, rng,
                                        epochs=max_epochs, decay_period=20, stall_limit=25)
                pred = sy.backward(net.outputs(Xs[te]))
                out["rmse"], out["mae"], out["r2"] = regression_scores(M[te, 4:], pred)
                table[(case, eta)].append(out)
                if t == 0:
                    examples[(case, eta)] = (M[te, 4], pred.ravel())
                log(f"  {case} ({n1},{n2}) eta0={eta:.1f} trial {t + 1}/{trials} | "
                    f"E_train={out['E_train']:.4e}  E_test={out['E_test']:.4e} | "
                    f"RMSE={out['rmse']:.3f} MW  R2={out['r2']:.4f} | epochs={out['epochs_run']} "
                    f"best={out['best_epoch']} | {out['reason']}  ({out['seconds']:.1f}s)")
    span = shuffles[0][:, 4].max() - shuffles[0][:, 4].min()
    log(f"\n  note: E_ave = 1e-4 on the [0,1] output corresponds to RMSE = "
        f"{math.sqrt(2 * GOAL) * span:.3f} MW")
    log(f"\n  Summary over {trials} trials (mean +/- std)")
    head = (f"  {'case':<7} {'eta0':>4} | {'E_train':^23} | {'E_test':^23} | "
            f"{'RMSE [MW]':^15} | {'MAE [MW]':^8} | {'R2':^6}")
    log(head)
    log("  " + "-" * (len(head) - 2))
    for (case, eta), runs in table.items():
        a, b = mean_std([r["E_train"] for r in runs])
        c, d = mean_std([r["E_test"] for r in runs])
        e, f = mean_std([r["rmse"] for r in runs])
        log(f"  {case:<7} {eta:>4.1f} | {a:.3e} +/- {b:.2e} | {c:.3e} +/- {d:.2e} | "
            f"{e:6.3f} +/- {f:5.3f} | {np.mean([r['mae'] for r in runs]):8.3f} | "
            f"{np.mean([r['r2'] for r in runs]):.4f}")
    winner = min(table, key=lambda k: np.mean([r["rmse"] for r in table[k]]))
    log(f"\n  Lowest average test RMSE: {winner[0]}, eta0={winner[1]}")
    curves = {}
    for (case, eta), runs in table.items():
        for t, r in enumerate(runs):
            tag = case.replace(" ", "").lower()
            curves[f"{tag}_eta{eta}_trial{t + 1}_train"] = r["train_curve"]
            curves[f"{tag}_eta{eta}_trial{t + 1}_test"] = r["test_curve"]
    write_curves_csv(os.path.join(OUT_DIR, "part2_error_per_epoch.csv"), curves)
    plt = get_pyplot()
    if plt is None:
        return
    fig, axes = plt.subplots(1, len(cases), figsize=(13, 4.6), sharey=True)
    colors = {0.1: "tab:green", 0.3: "tab:purple"}
    for ax, case in zip(axes, cases):
        for eta in etas:
            for t, r in enumerate(table[(case, eta)]):
                ep = np.arange(1, len(r["train_curve"]) + 1)
                ax.semilogy(ep, r["train_curve"], color=colors[eta], lw=1.1,
                            label=f"train, eta0={eta}" if t == 0 else None)
                ax.semilogy(ep, r["test_curve"], color=colors[eta], lw=0.9, ls=":",
                            label=f"test, eta0={eta}" if t == 0 else None)
        ax.axhline(GOAL, color="red", ls="--", lw=0.8)
        ax.set(title=f"{case} {cases[case]}", xlabel="epoch", ylabel="E_ave (scaled output)")
        ax.grid(True, which="both", alpha=0.25)
        ax.legend(fontsize=8)
    fig.suptitle("Part 2 - learning curves")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "part2_learning_curves.png"), dpi=150)
    plt.close(fig)
    d, o = examples[winner]
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.scatter(d, o, s=4, alpha=0.4)
    lims = [min(d.min(), o.min()), max(d.max(), o.max())]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set(title=f"Test set, {winner[0]}, eta0={winner[1]}", xlabel="measured PE [MW]",
           ylabel="predicted PE [MW]")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "part2_prediction_scatter.png"), dpi=150)
    plt.close(fig)
def main():
    parser = argparse.ArgumentParser(description="EEE 443 Assignment 2 - Şevval Erbay")
    parser.add_argument("--fast", action="store_true", help="short smoke test")
    parser.add_argument("--data", default=None, help="path of Folds5x2_pp.xlsx / .csv")
    parser.add_argument("--part", type=int, choices=(1, 2), default=None, help="run one part only")
    args, _ = parser.parse_known_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    log(f"EEE 443 Assignment 2 | Şevval Erbay | master seed = {MASTER_SEED}")
    start = time.perf_counter()
    jobs = {1: lambda: run_part1(args.fast), 2: lambda: run_part2(args.fast, args.data)}
    for k, job in jobs.items():
        if args.part in (None, k):
            try:
                job()
            except Exception as err:
                log(f"Part {k} stopped with an error: {err!r}")
    log(f"\nTotal time: {time.perf_counter() - start:.1f} s   (results in {OUT_DIR})")
    log.dump(os.path.join(OUT_DIR, "summary.txt"))
if __name__ == "__main__":
    main()