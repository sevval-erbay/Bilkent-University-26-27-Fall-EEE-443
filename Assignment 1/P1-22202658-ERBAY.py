"""
EEE 443/543 - Assignment 1
Perceptron Training Algorithm (2 classes, signum activation)
Part 1: Random points in the unit square separated by x2 = a*x1
Part 2: Banknote authentication dataset
Execution:
    python P1-22202658-ERBAY.py
Requirements:
    pip install numpy matplotlib
Place BankNote_Authentication.csv in the same folder as this script.
All results are printed in the terminal.
All figures are saved in the outputs folder.
"""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
# ============================================================
# CONFIGURATION
# ============================================================
SEED = 443
SHOW = False
# Automatically locate the folder containing this Python file.
BASE_DIR = Path(__file__).resolve().parent
# CSV dataset is in the same folder as the Python script.
DATA_PATH = BASE_DIR / "BankNote_Authentication.csv"
# Automatically create a folder for generated figures.
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
def save_figure(fig, filename):
    """Save a figure in the outputs directory."""
    fig.savefig(OUTPUT_DIR / filename, dpi=200, bbox_inches="tight")
# ============================================================
# PERCEPTRON FUNCTIONS (USED IN BOTH PARTS)
# ============================================================
def signum(v):
    """
    Signum activation function.
    sign(v) = +1 if v >= 0
              -1 if v < 0
    """
    return np.where(v >= 0, 1, -1)
def predict(X, w, theta):
    """
    Calculate perceptron predictions.
    o = sign(w.x - theta)
    """
    return signum(X @ w - theta)
def count_misclassified(X, d, w, theta):
    """Count incorrectly classified patterns."""
    return int(np.sum(predict(X, w, theta) != d))
def train_perceptron(X, d, c, w0, theta0, max_epochs=1000, stop_at_zero=True, rng=None):
    """
    Train a perceptron using the perceptron learning algorithm.
    Weight update:
        w <- w + c * (d - o) * x
    Threshold update:
        theta <- theta - c * (d - o)
    Parameters:
        X          : Input patterns
        d          : Desired outputs
        c          : Learning rate
        w0         : Initial weights
        theta0     : Initial threshold
        max_epochs : Maximum number of epochs
        rng        : Optional random generator for shuffling
    Returns:
        w       : Final weight vector
        theta   : Final threshold
        history : Misclassifications at epoch 0 and after each epoch
        best    : Best weights, threshold, error, and epoch
    """
    w = w0.copy()
    theta = float(theta0)
    N = X.shape[0]
    err = count_misclassified(X, d, w, theta)
    history = [err]
    best = (w.copy(), theta, err, 0)
    for epoch in range(1, max_epochs + 1):
        if stop_at_zero and err == 0:
            break
        # Random order when a random generator is supplied.
        if rng is not None:
            order = rng.permutation(N)
        else:
            order = range(N)
        for i in order:
            o = 1 if (X[i] @ w - theta) >= 0 else -1
            if o != d[i]:
                w = w + c * (d[i] - o) * X[i]
                theta = theta - c * (d[i] - o)
        err = count_misclassified(X, d, w, theta)
        history.append(err)
        if err < best[2]:
            best = (w.copy(), theta, err, epoch)
    return w, theta, history, best
def line_points(w, theta, xmin=0.0, xmax=1.0):
    """
    Return two points on the perceptron decision boundary.
    w1*x1 + w2*x2 - theta = 0
    """
    if abs(w[1]) > 1e-12:
        xs = np.array([xmin, xmax])
        ys = (theta - w[0] * xs) / w[1]
        return xs, ys
    elif abs(w[0]) > 1e-12:
        x = theta / w[0]
        return np.array([x, x]), np.array([0.0, 1.0])
    return np.array([]), np.array([])
# ============================================================
# PART 1
# ============================================================
def plot_points(ax, S, d, title):
    """Plot class 1 in red and class 2 in blue."""
    ax.scatter(S[d == 1, 0], S[d == 1, 1], c="red", s=25, label="Class 1")
    ax.scatter(S[d == -1, 0], S[d == -1, 1], c="blue", s=25, label="Class 2")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.set_title(title)
    ax.grid(alpha=0.3)
def part1():
    rng = np.random.default_rng(SEED)
    print("=" * 60)
    print("PART 1")
    print("=" * 60)
    # --------------------------------------------------------
    # STEP 1: Generate 100 random points
    # --------------------------------------------------------
    n = 100
    S = rng.random((n, 2))
    # --------------------------------------------------------
    # STEP 2: Generate separating line and assign classes
    # --------------------------------------------------------
    a = 1.0 - rng.random()
    d = np.where(S[:, 1] >= a * S[:, 0], 1, -1)
    print(f"a = {a:.4f}")
    print(f"Class 1 points: {int(np.sum(d == 1))}, "f"Class 2 points: {int(np.sum(d == -1))}")
    # --------------------------------------------------------
    # STEP 3: Plot points and original separating line
    # --------------------------------------------------------
    xs = np.array([0.0, 1.0])
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    plot_points(ax, S, d, "Step 3: Data points and the separating line")
    ax.plot(xs, a * xs, "k-", lw=2, label=f"Original line $x_2 = {a:.3f}x_1$")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=8)
    fig.tight_layout()
    save_figure(fig, "part1_step3_points.png")
    # --------------------------------------------------------
    # STEPS 4-5: Train with different learning rates
    # --------------------------------------------------------
    w0 = rng.uniform(-1, 1, size=2)
    theta0 = rng.uniform(-1, 1)
    print(f"Initial weights: " f"w1 = {w0[0]:.4f}, " f"w2 = {w0[1]:.4f}, " f"theta = {theta0:.4f}")
    print("Misclassified points with initial weights: " f"{count_misclassified(S, d, w0, theta0)}")
    results = {}
    for c in [0.1, 1, 10]:
        w, theta, hist, _ = train_perceptron(S, d, c,w0,theta0,max_epochs=10000)
        results[c] = (w, theta, hist)
        print("-" * 60)
        print(f"c = {c}")
        print(f"  Epochs to converge : {len(hist) - 1}")
        print(f"  Final weights      : "f"w1 = {w[0]:.4f}, "f"w2 = {w[1]:.4f}, "f"theta = {theta:.4f}")
        print(f"  Final misclassified: {hist[-1]}")
        print("  Misclassified per epoch "f"(epoch 0 = initial weights): {hist}")
        # ----------------------------------------------------
        # STEP 6: Plot perceptron decision boundary
        # ----------------------------------------------------
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        plot_points(ax,S,d,f"Step 6: Result for c = {c}")
        ax.plot(xs,a * xs,"k-",lw=2,label="Original line")
        lx, ly = line_points(w, theta)
        ax.plot(lx,ly,"g--",lw=2,label="Perceptron line")
        ax.set_ylim(0, 1)
        ax.legend(loc="upper center",bbox_to_anchor=(0.5, -0.12),ncol=2,fontsize=8)
        fig.tight_layout()
        save_figure(fig, f"part1_step6_c{c}.png")
        # ----------------------------------------------------
        # STEP 7: Misclassifications versus epochs
        # ----------------------------------------------------
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.plot(range(len(hist)),hist,"o-")
        ax.set_xlabel("Epoch")
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_ylabel("Number of misclassified points")
        ax.set_title(f"Step 7: Misclassifications vs epoch (c = {c})")
        ax.grid(alpha=0.3)
        fig.tight_layout()
        save_figure(fig, f"part1_step7_c{c}.png")
    # --------------------------------------------------------
    # STEP 8: Compare learning rates
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for c, (_, _, hist) in results.items():
        ax.plot(range(len(hist)),hist,"o-", label=f"c = {c}")
    ax.set_xlabel("Epoch")
    ax.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Number of misclassified points")
    ax.set_title("Step 8: Comparison of different c values")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, "part1_step8_comparison.png")
    # Additional experiment with repeated trials.
    part1_repeated_trials()
    if SHOW:
        plt.show()
    plt.close("all")
def part1_repeated_trials(n_trials=100, n=100):
    """
    Repeat the experiment with new random points,
    separating lines, and initial weights.
    Compare epochs needed for different learning rates.
    """
    rng = np.random.default_rng(SEED + 1)
    c_values = [0.1, 1, 10]
    epochs = {c: [] for c in c_values}
    for _ in range(n_trials):
        S = rng.random((n, 2))
        a = 1.0 - rng.random()
        d = np.where(S[:, 1] >= a * S[:, 0], 1,-1)
        w0 = rng.uniform(-1, 1, size=2)
        theta0 = rng.uniform(-1, 1)
        for c in c_values:
            _, _, hist, _ = train_perceptron(S,d,c,w0,theta0,max_epochs=10000)
            epochs[c].append(len(hist) - 1)
    print("=" * 60)
    print(f"Step 8 extra: {n_trials} repeated trials ""(epochs to converge)")
    print("=" * 60)
    for c in c_values:
        e = np.array(epochs[c])
        print(f"c = {c:<4}: "f"mean = {e.mean():6.2f}, " f"median = {np.median(e):5.1f}, "f"std = {e.std():6.2f}, "f"min = {e.min()}, "f"max = {e.max()}, "f"hit the 10000-epoch limit: "f"{int(np.sum(e >= 10000))}, "f"already separated at start: "f"{int(np.sum(e == 0))}")
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot([epochs[c] for c in c_values])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"c = {c}" for c in c_values])
    ax.set_yscale("symlog", linthresh=1)
    ax.set_ylim(bottom=0)
    ax.set_ylabel("Epochs to converge")
    ax.set_title(f"Step 8: Epochs to converge over {n_trials} random trials")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "part1_step8_trials.png")
# ============================================================
# PART 2: BANKNOTE AUTHENTICATION DATASET
# ============================================================
def parse_banknote(text):
    """
    Parse the banknote dataset.
    Expected format:
        feature1, feature2, feature3, feature4, class
    Class labels are 0 and 1.
    """
    rows = []
    for line in text.splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 5:
            try:
                rows.append([float(p) for p in parts[:5]])
            except ValueError:
                # Skip header lines.
                continue
    if not rows:
        return None
    return np.array(rows)
def load_banknote():
    """
    Automatically load BankNote_Authentication.csv from the same folder as this Python script.
    No manual file selection or internet connection is required.
    """
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Banknote dataset not found: {DATA_PATH}")
    text = DATA_PATH.read_text(encoding="utf-8-sig")
    data = parse_banknote(text)
    print(f"Successfully loaded dataset: {DATA_PATH.name}")
    print(f"Dataset shape: {data.shape}")
    return data
def part2():
    print("=" * 60)
    print("PART 2")
    print("=" * 60)
    # --------------------------------------------------------
    # STEP 1: Load and extract the dataset
    # --------------------------------------------------------
    data = load_banknote()
    X = data[:, :4]
    labels = data[:, 4].astype(int)
    N = X.shape[0]
    print(f"Total patterns: {N} | "f"C0 (genuine): {int(np.sum(labels == 0))} | " f"C1 (counterfeit): {int(np.sum(labels == 1))}")
    # --------------------------------------------------------
    # STEP 3: Assign desired perceptron outputs
    # --------------------------------------------------------
    # C0 -> +1
    # C1 -> -1
    d = np.where(labels == 0, 1, -1)
    # --------------------------------------------------------
    # STEP 4: Train the perceptron
    # --------------------------------------------------------
    n_runs = 10
    max_epochs = 300
    rng = np.random.default_rng(SEED + 2)
    c_values = [0.1, 1, 10]
    best_runs = {}
    all_rates = {}
    for c in c_values:
        runs = []
        for r in range(n_runs):
            w0 = rng.uniform(-1, 1, size=4)
            theta0 = rng.uniform(-1, 1)
            # Shuffle patterns during each epoch.
            _, _, hist, best = train_perceptron(X,d,c,w0,theta0,max_epochs=max_epochs,rng=rng)
            bw, btheta, berr, bepoch = best
            runs.append({"hist": hist,"w": bw,"theta": btheta,"err": berr,"epoch": bepoch,"w0": w0,"theta0": theta0})
        rates = np.array([100.0 * (1 - r["err"] / N)for r in runs])
        all_rates[c] = rates
        best_run = min(runs,key=lambda r: (r["err"], r["epoch"]))
        best_runs[c] = best_run
        print("-" * 60)
        print(f"c = {c}")
        print("  Success rate (%) of each run: "+ ", ".join(f"{x:.2f}" for x in rates))
        print(f"  Mean success rate over {n_runs} runs: "f"{rates.mean():.2f}% "f"(std {rates.std():.2f})")
        print(f"  BEST run: success rate = "f"{100.0 * (1 - best_run['err'] / N):.2f}% "f"({best_run['err']} misclassified out of {N})")
        print("  Epoch where the best weights were found: "f"{best_run['epoch']} "f"(out of {max_epochs} epochs run)")
        bw = best_run["w"]
        print(f"  Best weights: "f"w1 = {bw[0]:.4f}, "f"w2 = {bw[1]:.4f}, "f"w3 = {bw[2]:.4f}, "f"w4 = {bw[3]:.4f}, "f"theta = {best_run['theta']:.4f}")
        out = predict(X,bw,best_run["theta"])
        ok0 = int(np.sum((out == 1) & (labels == 0)))
        ok1 = int(np.sum((out == -1) & (labels == 1)))
        print(f"  Correct in C0: "f"{ok0}/{int(np.sum(labels == 0))}, "f"correct in C1: " f"{ok1}/{int(np.sum(labels == 1))}")
    # --------------------------------------------------------
    # Plot misclassifications versus epoch
    # --------------------------------------------------------
    fig, axes = plt.subplots(1,3,figsize=(14, 4), sharey=True)
    for ax, c in zip(axes, c_values):
        h = best_runs[c]["hist"]
        ax.plot(range(len(h)),h,lw=1)
        ax.axvline(best_runs[c]["epoch"],color="r",ls="--",lw=1,label="best epoch")
        ax.set_title(f"c = {c}")
        ax.set_xlabel("Epoch")
        ax.grid(alpha=0.3)
        ax.legend()
    axes[0].set_ylabel("Number of misclassified patterns")
    fig.suptitle("Part 2: Misclassifications vs epoch " "(best run for each c)")
    fig.tight_layout()
    save_figure(fig, "part2_epochs.png")
    # --------------------------------------------------------
    # STEP 5: Compare success rates for learning rates
    # --------------------------------------------------------
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.boxplot([all_rates[c] for c in c_values])
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels([f"c = {c}" for c in c_values])
    ax.set_ylabel("Best success rate of a run (%)")
    ax.set_title(f"Part 2: Success rate over {n_runs} runs for each c")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    save_figure(fig, "part2_success_rates.png")
    if SHOW:
        plt.show()
    plt.close("all")
# ============================================================
# MAIN PROGRAM
# ============================================================
def main():
    print("=" * 60)
    print("EEE 443/543 - ASSIGNMENT 1")
    print("Perceptron Training Algorithm")
    print("=" * 60)
    print(f"Working directory: {BASE_DIR}")
    print(f"Output directory: {OUTPUT_DIR}")
    # Validate the dataset before starting the experiments.
    if not DATA_PATH.is_file():
        raise FileNotFoundError(f"Required CSV file not found:\n{DATA_PATH}")
    # Execute both parts sequentially.
    part1()
    part2()
    print("\n" + "=" * 60)
    print("ASSIGNMENT COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"All figures have been saved to:\n{OUTPUT_DIR}")
if __name__ == "__main__":
    main()