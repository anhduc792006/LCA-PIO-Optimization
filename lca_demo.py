"""Mô phỏng LCA và PSO trên 5 hàm chuẩn.
Dựa trên mã demo người dùng cung cấp; sửa thụt lề và lịch qua mùa.
Tham khảo: Kashan (2009), League Championship Algorithm: A new algorithm
for numerical function optimization.
Chạy: python lca_demo.py (numpy, matplotlib).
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


def round_robin(L, rng):
    """Tạo lịch vòng tròn: mỗi đội gặp mỗi đối thủ đúng một lần trong mùa."""
    if L < 2 or L % 2:
        raise ValueError("L phải là số chẵn và >= 2")
    teams = list(rng.permutation(L))
    opp = np.empty((L-1, L), dtype=int)
    for w in range(L-1):
        for a in range(L//2):
            p, q = teams[a], teams[L-1-a]
            opp[w, p], opp[w, q] = q, p
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    return opp


def lca(f, lo, hi, n=10, L=20, S=20, p=0.3, psi1=1.0, psi2=1.0,
        seed=0, check=False):
    rng = np.random.default_rng(seed)
    T = S*(L-1)
    X = lo + rng.random((L, n))*(hi-lo)
    fX = f(X)
    B, fB = X.copy(), fX.copy()
    evals = L
    sched = round_robin(L, rng)
    w = 0
    hist, counts = [fB.min()], [evals]
    for _ in range(T):
        j = sched[w]
        fhat = fB.min()
        a, b = fX-fhat, fX[j]-fhat
        den = a+b
        P = np.full(L, 0.5)
        np.divide(b, den, out=P, where=den > 0)
        if check:
            assert np.all((P >= 0) & (P <= 1))
        win = rng.random(L) < P
        for i in range(L):
            if i < j[i]:
                win[j[i]] = not win[i]
        if check:
            assert np.all(win != win[j])

        # Dùng chung một lịch mới cho dự báo và tuần thực tế tiếp theo.
        if w == L-2:
            new_sched = round_robin(L, rng)
            nxt = new_sched[0]
        else:
            nxt = sched[w+1]
        l = nxt
        k = j[l]
        r1, r2 = rng.random((L, n)), rng.random((L, n))
        Q = np.minimum(rng.geometric(p, size=L), n)
        mask = np.zeros((L, n), dtype=bool)
        for i in range(L):
            mask[i, rng.choice(n, Q[i], replace=False)] = True
        Xi, Xj, Xk = X, X[j], X[k]
        wi, wl = win, win[l]
        ST = (wi & wl)[:, None]
        SO = (wi & ~wl)[:, None]
        WT = (~wi & wl)[:, None]
        # Bốn chiến lược cập nhật từ bản demo đã cung cấp.
        d = np.where(ST, psi1*r1*(Xi-Xk) + psi1*r2*(Xi-Xj),
            np.where(SO, psi2*r1*(Xk-Xi) + psi1*r2*(Xi-Xj),
            np.where(WT, psi1*r1*(Xi-Xk) + psi2*r2*(Xj-Xi),
                         psi2*r1*(Xk-Xi) + psi2*r2*(Xj-Xi))))
        Y = np.clip(B + mask*d, lo, hi)
        fY = f(Y)
        evals += L
        imp = fY < fB
        B[imp], fB[imp] = Y[imp], fY[imp]
        X, fX = Y, fY
        if w == L-2:
            sched, w = new_sched, 0
        else:
            w += 1
        hist.append(fB.min())
        counts.append(evals)
    if check:
        assert np.all(np.diff(hist) <= 0)
        assert evals == L*(T+1)
    return float(fB.min()), np.array(hist), np.array(counts)


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    algorithm = "LCA"
    output = Path(__file__).resolve().parent
    res, hists, summary = {}, {}, {}
    for name, (f, lo, hi) in FUNCS.items():
        values = {algorithm: [], "PSO": []}
        histories = {algorithm: [], "PSO": []}
        counts = {}
        for seed in range(RUNS):
            for label, method in ((algorithm, lca), ("PSO", pso)):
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
                evaluation_budget=BUDGET, parameters=dict(seasons=20, weeks_per_season=19, p=0.3, psi1=1.0, psi2=1.0),
                res=res, summary=summary, hists=hists)
    with (output / "lca_results.json").open("w", encoding="utf-8") as file:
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
    fig.savefig(output / "lca_convergence.png", dpi=180)
    plt.close(fig)
    print("Saved:", output / "lca_results.json")
    print("Saved:", output / "lca_convergence.png")


if __name__ == "__main__":
    main()
