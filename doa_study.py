"""Experiment driver shared by the example notebooks.

run_study(...) evaluates the kernel method (Algorithm 1) and the EDMD baseline over several random
seeds and sample sizes and stores every record in a JSON file in results/.  Records that already exist
in the file are skipped, so an interrupted notebook can simply be re-run to resume.
"""
import os, json, time
import numpy as np
from zubov_kernel import (KernelZubov, EDMDZubov, snapshot_integrals, converges,
                          select_threshold, rates)

N_VAL, N_TEST = 2000, 5000          # validation (threshold selection) and test set sizes
LABEL_T, LABEL_H, LABEL_TOL = 100.0, 0.02, 1e-2   # ground truth: |x(T)| < tol after T time units


def ground_truth(f, X, exact_label=None):
    """DOA labels: exact if a closed form is given, otherwise long-horizon simulation."""
    if exact_label is not None:
        return exact_label(X)
    return converges(f, X, T=LABEL_T, h=LABEL_H, tol=LABEL_TOL)


def fit_method(method, hp, f, Xtr, a):
    """Simulate the training trajectories and fit one method. Returns (model, t_sim, t_fit)."""
    t0 = time.perf_counter()
    Y, I0, I1 = snapshot_integrals(f, Xtr, hp["dt"])          # trajectory segments of length 2*dt
    t_sim = time.perf_counter() - t0
    eta, eta_plus = 1 - np.exp(-hp["alpha"] * I0), 1 - np.exp(-hp["alpha"] * I1)
    t0 = time.perf_counter()
    if method == "kernel":
        model = KernelZubov(hp["sigma"] * a, hp["lam"]).fit(Xtr, Y, eta, eta_plus)
    else:
        model = EDMDZubov(hp["deg"], a, n_iter=int(round(hp["H"] / hp["dt"]))).fit(Xtr, Y, eta)
    return model, t_sim, time.perf_counter() - t0


def evaluate(model, Xv, Lv, Xte, Lte):
    """Threshold from the validation set; FNR, FPR and balanced accuracy on the test set."""
    zv = model.predict(Xv)
    t0 = time.perf_counter(); zt = model.predict(Xte)
    t_pred = (time.perf_counter() - t0) / len(Xte) * 1000
    thr = select_threshold(zv, Lv)
    fnr, fpr, ba = rates(zt, Lte, thr)
    return dict(thr=float(thr), fnr=float(fnr), fpr=float(fpr), ba=float(ba), t_pred_per1000=t_pred), zt


def run_study(name, f, sampler, a, hp_kernel, hp_edmd, seeds, sample_sizes, out_file,
              exact_label=None, exact_zeta=None, verbose=True):
    """Run (or resume) the study and write all records to out_file (a JSON list)."""
    os.makedirs(os.path.dirname(out_file) or ".", exist_ok=True)
    records = json.load(open(out_file)) if os.path.exists(out_file) else []
    done = {(r["seed"], r["n"], r["method"]) for r in records}
    for seed in seeds:
        todo = [(n, m) for n in sample_sizes for m in ("kernel", "edmd") if (seed, n, m) not in done]
        if not todo:
            continue
        rng = np.random.default_rng(1000 + seed)
        Xv, Xte = sampler(rng, N_VAL), sampler(rng, N_TEST)
        Lv, Lte = ground_truth(f, Xv, exact_label), ground_truth(f, Xte, exact_label)
        for n, method in todo:
            Xtr = sampler(np.random.default_rng(10 ** 6 + 1000 * seed + n), n)
            hp = hp_kernel if method == "kernel" else hp_edmd
            model, t_sim, t_fit = fit_method(method, hp, f, Xtr, a)
            rec, zt = evaluate(model, Xv, Lv, Xte, Lte)
            rec.update(example=name, method=method, seed=seed, n=n, t_sim=t_sim, t_fit=t_fit,
                       doa_frac_test=float(Lte.mean()), hp=hp)
            rec.update(dict(rhoA=float(model.rhoA), kbar=str(model.kbar_used)) if method == "kernel"
                       else dict(rhoM=float(model.rhoM)))
            if exact_zeta is not None:     # Zubov function error against a closed form
                z = exact_zeta(Xte); r = np.linalg.norm(Xte, axis=1); mask = r > 0.05
                rec.update(sect_err_max=float(np.max(np.abs(zt - z)[mask] / r[mask])),
                           sect_err_mean=float(np.mean(np.abs(zt - z)[mask] / r[mask])),
                           rmse=float(np.sqrt(np.mean((zt - z) ** 2))))
            records.append(rec)
            json.dump(records, open(out_file, "w"), indent=1)        # save after every record
            if verbose:
                print(f"seed {seed:2d}  n {n:5d}  {method:6s}  BA {100*rec['ba']:5.1f}%  "
                      f"FNR {100*rec['fnr']:5.1f}%  FPR {100*rec['fpr']:5.1f}%  fit {t_fit:.2f}s", flush=True)
    return records


def summarize(records, n=None):
    """Mean +/- std of the metrics for each method (optionally at one sample size)."""
    rows = []
    for method in ("kernel", "edmd"):
        R = [r for r in records if r["method"] == method and (n is None or r["n"] == n)]
        if not R:
            continue
        g = lambda k: np.array([r[k] for r in R])
        rows.append(dict(method=method, runs=len(R),
                         FNR=f"{100*g('fnr').mean():.1f} ± {100*g('fnr').std():.1f}",
                         FPR=f"{100*g('fpr').mean():.1f} ± {100*g('fpr').std():.1f}",
                         BA=f"{100*g('ba').mean():.1f} ± {100*g('ba').std():.1f}",
                         failures=int(np.sum(g("ba") < 0.6)),
                         t_sim=f"{g('t_sim').mean():.3f}", t_fit=f"{g('t_fit').mean():.3f}",
                         t_pred_per1000=f"{g('t_pred_per1000').mean():.4f}"))
    return rows


def print_table(rows):
    if not rows:
        return
    keys = list(rows[0].keys())
    w = {k: max(len(k), *(len(str(r[k])) for r in rows)) for k in keys}
    print("  ".join(k.ljust(w[k]) for k in keys))
    for r in rows:
        print("  ".join(str(r[k]).ljust(w[k]) for k in keys))
