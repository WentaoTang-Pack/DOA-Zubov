"""Figures and LaTeX tables for the numerical study (reads results/*.jsonl)."""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from examples import EXAMPLES, zeta_true_ex1
from zubov_kernel import KernelZubov, snapshot_integrals, converges, select_threshold
from doa_study import ground_truth, N_VAL

N_DEFAULT = {"ex1": 1000, "ex2": 1000, "ex3": 1000, "ex4": 2000}


def labels(E, X):
    return ground_truth(E["f"], X, E.get("label"))


def hp_of(name):
    """Kernel hyperparameters used in the study (stored in the result records)."""
    return next(r["hp"] for r in load(name, "main") if r["method"] == "kernel")

plt.rcParams.update({"font.size": 9, "axes.titlesize": 9, "figure.dpi": 150,
                     "mathtext.fontset": "cm", "font.family": "serif"})
os.makedirs("figures", exist_ok=True)
C_K, C_E = "#1f4e9c", "#c0392b"


def load(name, mode):
    p = f"results/{name}_{mode}.json"
    return json.load(open(p)) if os.path.exists(p) else []


def fit_seed0(name, n=None):
    E, hp = EXAMPLES[name], hp_of(name)
    n = n or N_DEFAULT[name]
    Xtr = E["sampler"](np.random.default_rng(10 ** 6 + n), n)
    Y, I0, I1 = snapshot_integrals(E["f"], Xtr, hp["dt"])
    m = KernelZubov(hp["sigma"] * E["a"], hp["lam"]).fit(Xtr, Y, 1 - np.exp(-hp["alpha"] * I0), 1 - np.exp(-hp["alpha"] * I1))
    rng = np.random.default_rng(1000)
    Xv = E["sampler"](rng, N_VAL)
    thr = select_threshold(m.predict(Xv), labels(E, Xv))
    return m, thr


def grid2(lo, hi, N):
    g = np.linspace(lo, hi, N)
    A, B = np.meshgrid(g, g)
    return A, B, np.stack([A.ravel(), B.ravel()], 1)


# ---------------------------------------------------------------- Figure: Example 1
def fig_ex1():
    m, thr = fit_seed0("ex1")
    A, B, G = grid2(-1.5, 1.5, 201)
    inside = np.linalg.norm(G, axis=1) <= 1.5
    zh = np.where(inside, m.predict(G), np.nan).reshape(A.shape)
    zt = np.where(inside, zeta_true_ex1(G, hp_of("ex1")["alpha"]), np.nan).reshape(A.shape)
    sw = load("ex1", "sweep")
    fig = plt.figure(figsize=(7.4, 2.4))
    ax = [fig.add_axes([0.05, 0.15, 0.24, 0.72]), fig.add_axes([0.31, 0.15, 0.24, 0.72]),
          fig.add_axes([0.71, 0.18, 0.28, 0.69])]
    cax = fig.add_axes([0.565, 0.15, 0.012, 0.72])
    for a_, Z, t in [(ax[0], zh, r"$\hat\zeta$ (kernel, $n=1000$)"), (ax[1], zt, r"$\zeta=(1-|x|^2)_+^{\alpha/2}$")]:
        im = a_.contourf(A, B, Z, levels=np.linspace(-0.1, 1.0, 23), cmap="viridis", extend="both")
        a_.contour(A, B, np.linalg.norm(np.stack([A, B]), axis=0), levels=[1.0], colors="w", linewidths=0.8, linestyles="--")
        a_.set_aspect("equal"); a_.set_title(t); a_.set_xlabel(r"$x_1$")
    ax[1].set_yticklabels([])
    ax[0].set_ylabel(r"$x_2$")
    fig.colorbar(im, cax=cax, ticks=[0, 0.25, 0.5, 0.75, 1.0])
    for meth, col, lab in [("kernel", C_K, "kernel (Alg. 1)"), ("edmd", C_E, "EDMD")]:
        ns = sorted({r["n"] for r in sw if r["method"] == meth})
        for key, ls, mk in [("sect_err_max", "-", "o"), ("sect_err_mean", ":", "s")]:
            mu = [np.mean([r[key] for r in sw if r["method"] == meth and r["n"] == n]) for n in ns]
            sd = [np.std([r[key] for r in sw if r["method"] == meth and r["n"] == n]) for n in ns]
            ax[2].errorbar(ns, mu, yerr=sd, color=col, ls=ls, marker=mk, ms=3, capsize=2,
                           label=f"{lab}, {'max' if key.endswith('max') else 'mean'}")
    k0 = np.mean([r["sect_err_max"] for r in sw if r["method"] == "kernel" and r["n"] == 250])
    nn = np.array([250, 4000]); ax[2].plot(nn, 2 * k0 * (nn / 250.0) ** (-0.25), "k--", lw=0.8, label=r"rate $n^{-1/4}$ (Thm. 4.7)")
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xticks([250, 1000, 4000]); ax[2].set_xticklabels(["250", "1000", "4000"]); ax[2].minorticks_off()
    ax[2].set_xlabel("sample size $n$"); ax[2].set_ylabel(r"$|\hat\zeta(x)-\zeta(x)|/|x|$ on test set")
    ax[2].legend(fontsize=5.8, frameon=False, loc="center", ncol=2, bbox_to_anchor=(0.5, 0.52), handlelength=1.6, columnspacing=0.8)
    fig.savefig("figures/Ex1_zubov.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure: Examples 2 and 3
def fig_ex23():
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0))
    for a_, name, title in [(ax[0], "ex2", "Example 2: reversed van der Pol"), (ax[1], "ex3", "Example 3: two-machine system")]:
        E = EXAMPLES[name]
        m, thr = fit_seed0(name)
        A, B, G = grid2(-3, 3, 181)
        zh = m.predict(G).reshape(A.shape)
        lab = converges(E["f"], G, T=100.0, h=0.02, tol=1e-2).reshape(A.shape).astype(float)
        im = a_.contourf(A, B, np.log10(np.clip(zh, 1e-4, None)), levels=np.linspace(-4, 0, 17), cmap="viridis", extend="max")
        a_.contour(A, B, lab, levels=[0.5], colors="w", linewidths=1.2)
        a_.contour(A, B, zh, levels=[thr], colors="r", linewidths=0.9, linestyles="--")
        a_.set_title(title); a_.set_xlabel(r"$x_1$"); a_.set_ylabel(r"$x_2$"); a_.set_aspect("equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label(r"$\log_{10}\max(\hat\zeta,10^{-4})$")
    fig.savefig("figures/Ex23_zubov.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure: Example 4 slices
def fig_ex4():
    E = EXAMPLES["ex4"]; m, thr = fit_seed0("ex4")
    A, B, G2 = grid2(-2, 2, 121)
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.0), gridspec_kw=dict(wspace=0.35))
    for a_, (i, j), title in [(ax[0], (0, 1), r"slice $x_3=x_4=0$"), (ax[1], (2, 3), r"slice $x_1=x_2=0$")]:
        G = np.zeros((len(G2), 4)); G[:, i], G[:, j] = G2[:, 0], G2[:, 1]
        zh = m.predict(G).reshape(A.shape)
        lab = converges(E["f"], G, T=100.0, h=0.02, tol=1e-2).reshape(A.shape).astype(float)
        im = a_.contourf(A, B, zh, levels=np.linspace(0, 1, 21), cmap="viridis", extend="both")
        a_.contour(A, B, lab, levels=[0.5], colors="w", linewidths=1.2)
        a_.contour(A, B, zh, levels=[thr], colors="r", linewidths=0.9, linestyles="--")
        a_.set_title(title); a_.set_xlabel(f"$x_{i+1}$"); a_.set_ylabel(f"$x_{j+1}$"); a_.set_aspect("equal")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02); cb.set_label(r"$\hat\zeta$")
    fig.savefig("figures/Ex4_slices.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Figure: sample-size sweep
def fig_sweep():
    fig, ax = plt.subplots(1, 4, figsize=(7.4, 2.1), sharey=False)
    for a_, name, t in zip(ax, ["ex1", "ex2", "ex3", "ex4"], ["Example 1", "Example 2", "Example 3", "Example 4"]):
        sw = load(name, "sweep")
        for meth, col, lab in [("kernel", C_K, "kernel (Alg. 1)"), ("edmd", C_E, "EDMD")]:
            ns = sorted({r["n"] for r in sw if r["method"] == meth})
            v = [[1 - r["ba"] for r in sw if r["method"] == meth and r["n"] == n] for n in ns]
            a_.errorbar(ns, [np.median(x) for x in v],
                        yerr=[[np.median(x) - np.percentile(x, 25) for x in v], [np.percentile(x, 75) - np.median(x) for x in v]],
                        color=col, marker="o", ms=3, capsize=2, label=lab)
        a_.set_xscale("log"); a_.set_yscale("log"); a_.set_title(t); a_.set_xlabel("$n$")
        ns_all = sorted({r["n"] for r in sw}); a_.minorticks_off()
        a_.set_xticks([ns_all[0], ns_all[-1]]); a_.set_xticklabels([str(ns_all[0]), str(ns_all[-1])])
    ax[0].set_ylabel("1 $-$ balanced accuracy"); ax[0].legend(fontsize=6.5, frameon=False)
    fig.tight_layout(); fig.savefig("figures/sweep.pdf", bbox_inches="tight"); plt.close(fig)


# ---------------------------------------------------------------- Tables
def pm(v, pct=True, digits=1):
    v = np.asarray(v) * (100 if pct else 1)
    return f"${np.mean(v):.{digits}f} \\pm {np.std(v):.{digits}f}$"


def tables():
    lines = []
    for name in ["ex1", "ex2", "ex3", "ex4"]:
        R = load(name, "main")
        for meth, lab in [("kernel", "Kernel (Alg.~1)"), ("edmd", "EDMD")]:
            r = [x for x in R if x["method"] == meth]
            if not r:
                continue
            lines.append(" & ".join([f"Ex.~{name[-1]}" if meth == "kernel" else "", lab,
                                     pm([x["fnr"] for x in r]), pm([x["fpr"] for x in r]), pm([x["ba"] for x in r]),
                                     f"${np.mean([x['t_sim'] for x in r]):.2f}$", f"${np.mean([x['t_fit'] for x in r]):.2f}$",
                                     f"${np.mean([x['t_pred_per1000'] for x in r]):.3f}$"]) + r" \\")
        lines.append(r"\hline")
    open("figures/table_main.tex", "w").write("\n".join(lines) + "\n")
    sw_lines = []
    for name in ["ex1", "ex2", "ex3", "ex4"]:
        sw = load(name, "sweep")
        ns = sorted({r["n"] for r in sw})
        for meth in ["kernel", "edmd"]:
            row = [f"Ex.~{name[-1]}" if meth == "kernel" else "", "Kernel" if meth == "kernel" else "EDMD"]
            for n in ns:
                v = [r["ba"] for r in sw if r["method"] == meth and r["n"] == n]
                row.append(f"${100*np.mean(v):.1f}$")
            sw_lines.append(" & ".join(row) + r" \\")
        sw_lines.append(r"\hline")
    open("figures/table_sweep.tex", "w").write("\n".join(sw_lines) + "\n")
    # summary stats for the text
    S = {}
    for name in ["ex1", "ex2", "ex3", "ex4"]:
        R = load(name, "main")
        for meth in ["kernel", "edmd"]:
            r = [x for x in R if x["method"] == meth]
            if r:
                S[f"{name}_{meth}"] = dict(ba_mean=np.mean([x["ba"] for x in r]), ba_sd=np.std([x["ba"] for x in r]),
                                           ba_min=np.min([x["ba"] for x in r]), ba_median=np.median([x["ba"] for x in r]),
                                           doa_frac=np.mean([x["doa_frac_test"] for x in r]),
                                           rho=np.mean([x.get("rhoA", x.get("rhoM", np.nan)) for x in r]),
                                           rho_max=np.max([x.get("rhoA", x.get("rhoM", np.nan)) for x in r]),
                                           n_fail=int(np.sum([x["ba"] < 0.6 for x in r])))
    json.dump(S, open("figures/summary.json", "w"), indent=1)


if __name__ == "__main__":
    import sys
    which = sys.argv[1:] or ["tables", "sweep", "ex1", "ex23", "ex4"]
    for w in which:
        {"tables": tables, "sweep": fig_sweep, "ex1": fig_ex1, "ex23": fig_ex23, "ex4": fig_ex4}[w]()
        print("done", w, flush=True)
