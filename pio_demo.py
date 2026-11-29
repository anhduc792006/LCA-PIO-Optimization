"""Mô phỏng PIO và PSO trên 5 hàm chuẩn.
Tham khảo: Duan & Qiao (2014), Pigeon-inspired optimization: a new swarm
intelligence optimizer for air robot path planning.
DOI: 10.1108/IJICC-02-2014-0005.
Lựa chọn minh họa: tâm trọng số chuẩn hóa, làm tròn lên khi giảm đàn,
chặn biên, lưu best-so-far. 379 vòng la bàn + 4 vòng mốc (10,5,3,2 cá thể)
cho cùng 7620 lượt đánh giá với PSO, không phải tham số bài báo gốc.
Cấu hình này có thể hội tụ sớm; không phải cấu hình đã tối ưu hóa.
Chạy: python pio_demo.py (numpy, matplotlib).
Đây là demo minh họa, không phải bản tái lập đã xác nhận của bài báo gốc.
"""

import json
from pathlib import Path
import numpy as np


def sphere(X):
    return np.sum(X**2, axis=1)


def rosenbrock(X):
    return np.sum(100*(X[:, 1:]-X[:, :-1]**2)**2 + (1-X[:, :-1])**2, axis=1)


def rastrigin(X):
    return 10*X.shape[1] + np.sum(X**2 - 10*np.cos(2*np.pi*X), axis=1)


def ackley(X):
    return (-20*np.exp(-0.2*np.sqrt(np.mean(X**2, axis=1)))
            - np.exp(np.mean(np.cos(2*np.pi*X), axis=1)) + 20 + np.e)


def schwefel(X):
    return 418.9828872724338*X.shape[1] - np.sum(X*np.sin(np.sqrt(np.abs(X))), axis=1)


FUNCS = {
    "Sphere": (sphere, -5.12, 5.12),
    "Rosenbrock": (rosenbrock, -5.0, 10.0),
    "Rastrigin": (rastrigin, -5.12, 5.12),
    "Ackley": (ackley, -32.768, 32.768),
    "Schwefel": (schwefel, -500.0, 500.0),
}

DIM = 10
POP = 20
RUNS = 10
BUDGET = 7620


def pso(f, lo, hi, n=10, L=20, T=380, w=0.729, c1=1.49445,
        c2=1.49445, seed=0):
    rng = np.random.default_rng(seed)
    X = lo + rng.random((L, n))*(hi-lo)
    vmax = 0.2*(hi-lo)
    V = (rng.random((L, n))-0.5)*2*vmax*0.1
    fX = f(X)
    P, fP = X.copy(), fX.copy()
    g = P[fP.argmin()].copy()
    fg = fP.min()
    evals = L
    hist, counts = [fg], [evals]
    for _ in range(T):
        V = w*V + c1*rng.random((L, n))*(P-X) + c2*rng.random((L, n))*(g-X)
        V = np.clip(V, -vmax, vmax)
        X = np.clip(X+V, lo, hi)
        fX = f(X)
        evals += L
        imp = fX < fP
        P[imp], fP[imp] = X[imp], fX[imp]
        if fP.min() < fg:
            fg = fP.min()
            g = P[fP.argmin()].copy()
        hist.append(fg)
        counts.append(evals)
    return float(fg), np.array(hist), np.array(counts)


def stats(values):
    v = np.asarray(values)
    return dict(Best=float(v.min()), Median=float(np.median(v)),
                Mean=float(v.mean()), SD=float(v.std(ddof=1)), Worst=float(v.max()))


def pio(f, lo, hi, n=10, L=20, T_map=379, T_landmark=4, R=0.2,
        seed=0, check=False):
    """PIO minh họa với hai giai đoạn; tối thiểu hóa hàm mục tiêu."""
    if L < 2 or T_map < 0 or T_landmark < 0 or not 0 <= R <= 1:
        raise ValueError("Tham số PIO không hợp lệ")
    rng = np.random.default_rng(seed)
    X = lo + rng.random((L, n))*(hi-lo)
    vmax = 0.2*(hi-lo)
    V = (rng.random((L, n))-0.5)*2*vmax*0.1
    fX = f(X)
    g = X[fX.argmin()].copy()
    fg = fX.min()
    evals = L
    hist, counts = [fg], [evals]

    # Giai đoạn 1: Map and Compass Operator (bản đồ và la bàn).
    for t in range(1, T_map+1):
        V = V*np.exp(-R*t) + rng.random((len(X), n))*(g-X)
        X = np.clip(X+V, lo, hi)
        fX = f(X)
        evals += len(X)
        if fX.min() < fg:
            fg = fX.min()
            g = X[fX.argmin()].copy()
        hist.append(fg)
        counts.append(evals)

    # Giai đoạn 2: Landmark Operator (mốc định vị).
    # Làm tròn lên khi chia đôi; dùng tâm trọng số chuẩn hóa cho bài toán min.
    for _ in range(T_landmark):
        keep = max(1, (len(X)+1)//2)
        idx = np.argsort(fX)[:keep]
        X, fX = X[idx], fX[idx]
        # Dịch giá trị mục tiêu để trọng số luôn dương và ổn định số học.
        weights = 1.0/(fX-min(0.0, float(fX.min()))+1e-12)
        center = np.average(X, axis=0, weights=weights)
        X = np.clip(X + rng.random((len(X), n))*(center-X), lo, hi)
        fX = f(X)
        evals += len(X)
        if fX.min() < fg:
            fg = fX.min()
            g = X[fX.argmin()].copy()
        hist.append(fg)
        counts.append(evals)
    if check:
        assert np.all(np.diff(hist) <= 0)
        assert np.all(np.diff(counts) > 0)
        assert np.all((X >= lo) & (X <= hi))
    return float(fg), np.array(hist), np.array(counts)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algorithm = "PIO"
    output = Path(__file__).resolve().parent
    res, hists, summary = {}, {}, {}
    for name, (f, lo, hi) in FUNCS.items():
        values = {algorithm: [], "PSO": []}
        histories = {algorithm: [], "PSO": []}
        counts = {}
        for seed in range(RUNS):
            for label, method in ((algorithm, pio), ("PSO", pso)):
                kwargs = dict(n=DIM, L=POP, seed=seed)
                if label == algorithm:
                    kwargs["check"] = True
                b, h, e = method(f, lo, hi, **kwargs)
                assert e[-1] == BUDGET
                assert np.all(np.isfinite(h)) and np.all(np.diff(h) <= 0)
                assert b == h[-1]
                values[label].append(b)
                histories[label].append(h)
                if label in counts:
                    assert np.array_equal(counts[label], e)
                counts[label] = e
        res[name] = values
        summary[name] = {label: stats(v) for label, v in values.items()}
        hists[name] = {label: dict(evaluations=counts[label].tolist(),
                                  median=np.median(h, axis=0).tolist())
                       for label, h in histories.items()}
        for label, s in summary[name].items():
            print(name, label, {k: float(f"{x:.6g}") for k, x in s.items()})

    data = dict(algorithm=algorithm, dimension=DIM, population=POP, runs=RUNS,
                evaluation_budget=BUDGET, parameters=dict(map_iterations=379, landmark_iterations=4, R=0.2),
                res=res, summary=summary, hists=hists)
    with (output / "pio_results.json").open("w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2, allow_nan=False)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (name, curves) in zip(axes.flat, hists.items()):
        for label, curve in curves.items():
            ax.step(curve["evaluations"], np.maximum(curve["median"], 1e-15),
                    where="post", label=label)
        ax.set_title(name)
        ax.set_yscale("log")
        ax.set_xlabel("Function evaluations")
        ax.set_ylabel("Best objective (median)")
        ax.grid(alpha=0.3)
        ax.legend()
    axes.flat[-1].axis("off")
    fig.suptitle(algorithm + " vs PSO - convergence over 10 runs")
    fig.tight_layout()
    fig.savefig(output / "pio_convergence.png", dpi=180)
    plt.close(fig)
    print("Saved:", output / "pio_results.json")
    print("Saved:", output / "pio_convergence.png")


if __name__ == "__main__":
    main()
