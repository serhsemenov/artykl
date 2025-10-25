# -*- coding: utf-8 -*-
"""
Reproducible generation of Figures 4–12 for the GERT-inspired software process model.
- Two scenarios: AI-enabled vs No-AI
- Fixed RNG seeds for determinism
- Monte Carlo simulation -> CSV
- Figures saved as vector PDF/SVG (+ PNG 600 dpi)
- Manifest with SHA-256 checksums

Dependencies: python>=3.9, numpy, pandas, matplotlib
"""

import os, json, hashlib
from dataclasses import dataclass, asdict
from typing import Dict, Any, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt

# Vector-friendly settings (fonts embedded, no raster effects)
mpl.rcParams.update({
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,   # Type 42 embeds fonts so text stays vector
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})

OUTDIR = "figs_4_12"
DATADIR = os.path.join(OUTDIR, "data")
os.makedirs(OUTDIR, exist_ok=True)
os.makedirs(DATADIR, exist_ok=True)

@dataclass
class ScenarioParams:
    design_arch_mean: float
    design_ux_mean: float
    checks_mean: float
    requirements_mean: float
    review_pass_mean: float
    integration_mean: float
    validation_pass_mean: float
    review_rework_mean: float
    integration_retest_mean: float
    acceptance_rework_mean: float
    p_review_loop: float
    p_integration_retest: float
    p_acceptance_return: float
    p_pivot_7_to_1: float
    p0_review_rework: float
    p0_integration_retest: float
    p0_acceptance_rework: float

def gamma_from_mean_cv(mean: float, cv: float = 0.3) -> Tuple[float, float]:
    var = (cv * mean) ** 2
    k = mean**2 / var if var > 0 else 1.0
    theta = var / mean if mean > 0 else 1.0
    return k, theta

def sample_gamma(mean: float, size: int, cv: float, rng: np.random.Generator) -> np.ndarray:
    k, theta = gamma_from_mean_cv(mean, cv)
    return rng.gamma(shape=k, scale=theta, size=size)

def geometric_count(p_continue: float, rng: np.random.Generator) -> int:
    """# of extra loops: keep looping with prob p_continue; stop with prob (1-p_continue)."""
    c = 0
    while rng.random() < p_continue:
        c += 1
    return c

def simulate(n: int, seed: int, prm: ScenarioParams) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    out = {
        "total_time": np.zeros(n),
        "stage_times": {},
        "review_loops": np.zeros(n, dtype=int),
        "integration_loops": np.zeros(n, dtype=int),
        "acceptance_returns": np.zeros(n, dtype=int),
        "pivot_count": np.zeros(n, dtype=int),
        "review_rework_time": np.zeros(n),
        "integration_retest_time": np.zeros(n),
        "acceptance_rework_time": np.zeros(n),
    }
    # base stages
    out["stage_times"]["Design_Architecture"] = sample_gamma(prm.design_arch_mean, n, 0.25, rng)
    out["stage_times"]["Design_UX"]          = sample_gamma(prm.design_ux_mean,   n, 0.25, rng)
    out["stage_times"]["Automated_Checks_AI"]= sample_gamma(prm.checks_mean,      n, 0.35, rng)
    out["stage_times"]["Requirements"]       = sample_gamma(prm.requirements_mean,n, 0.35, rng)
    out["stage_times"]["Review_Pass"]        = sample_gamma(prm.review_pass_mean, n, 0.35, rng)
    out["stage_times"]["Integration"]        = sample_gamma(prm.integration_mean, n, 0.35, rng)
    out["stage_times"]["Validation_Pass"]    = sample_gamma(prm.validation_pass_mean,n,0.35,rng)

    for i in range(n):
        piv = geometric_count(prm.p_pivot_7_to_1, rng)
        out["pivot_count"][i] = piv

        loops_r = geometric_count(prm.p_review_loop, rng)
        loops_i = geometric_count(prm.p_integration_retest, rng)
        loops_a = geometric_count(prm.p_acceptance_return, rng)
        out["review_loops"][i] = loops_r
        out["integration_loops"][i] = loops_i
        out["acceptance_returns"][i] = loops_a

        r_time = sum(float(sample_gamma(prm.review_rework_mean, 1, 0.5, rng))
                     for _ in range(loops_r) if rng.random() > prm.p0_review_rework)
        i_time = sum(float(sample_gamma(prm.integration_retest_mean, 1, 0.5, rng))
                     for _ in range(loops_i) if rng.random() > prm.p0_integration_retest)
        a_time = sum(float(sample_gamma(prm.acceptance_rework_mean, 1, 0.5, rng))
                     for _ in range(loops_a) if rng.random() > prm.p0_acceptance_rework)
        out["review_rework_time"][i] = r_time
        out["integration_retest_time"][i] = i_time
        out["acceptance_rework_time"][i] = a_time

        t = (
            out["stage_times"]["Design_Architecture"][i]
            + out["stage_times"]["Design_UX"][i]
            + out["stage_times"]["Automated_Checks_AI"][i]
            + out["stage_times"]["Requirements"][i]
            + out["stage_times"]["Review_Pass"][i]
            + out["stage_times"]["Integration"][i]
            + out["stage_times"]["Validation_Pass"][i]
            + r_time + i_time + a_time
            + piv * (
                sample_gamma(prm.requirements_mean, 1, 0.35, rng)[0]
                + sample_gamma(prm.design_arch_mean,  1, 0.25, rng)[0]
                + sample_gamma(prm.design_ux_mean,    1, 0.25, rng)[0]
            )
        )
        out["total_time"][i] = t
    return out

# Parameters (consistent with earlier narrative)
AI_SCENARIO = ScenarioParams(
    design_arch_mean=8.0, design_ux_mean=6.5, checks_mean=1.2, requirements_mean=3.5,
    review_pass_mean=2.8, integration_mean=2.5, validation_pass_mean=1.6,
    review_rework_mean=0.8, integration_retest_mean=0.6, acceptance_rework_mean=1.1,
    p_review_loop=0.15, p_integration_retest=0.16, p_acceptance_return=0.10,
    p_pivot_7_to_1=0.03, p0_review_rework=0.78, p0_integration_retest=0.84, p0_acceptance_rework=0.90,
)
NOAI_SCENARIO = ScenarioParams(
    design_arch_mean=10.5, design_ux_mean=8.5, checks_mean=2.2, requirements_mean=5.0,
    review_pass_mean=3.5, integration_mean=3.2, validation_pass_mean=2.0,
    review_rework_mean=1.1, integration_retest_mean=0.9, acceptance_rework_mean=1.4,
    p_review_loop=0.28, p_integration_retest=0.28, p_acceptance_return=0.15,
    p_pivot_7_to_1=0.06, p0_review_rework=0.56, p0_integration_retest=0.72, p0_acceptance_rework=0.85,
)

N = 20000
SEED_AI = 20250101
SEED_NOAI = 20250102

data_ai = simulate(N, SEED_AI, AI_SCENARIO)
data_no = simulate(N, SEED_NOAI, NOAI_SCENARIO)

# ---- Export raw data (for full transparency)
df_ai = pd.DataFrame({
    "total_time": data_ai["total_time"],
    "review_loops": data_ai["review_loops"],
    "integration_loops": data_ai["integration_loops"],
    "acceptance_returns": data_ai["acceptance_returns"],
    "pivot_count": data_ai["pivot_count"],
    "review_rework_time": data_ai["review_rework_time"],
    "integration_retest_time": data_ai["integration_retest_time"],
    "acceptance_rework_time": data_ai["acceptance_rework_time"],
    **{f"stage_{k}": v for k, v in data_ai["stage_times"].items()}
})
df_no = pd.DataFrame({
    "total_time": data_no["total_time"],
    "review_loops": data_no["review_loops"],
    "integration_loops": data_no["integration_loops"],
    "acceptance_returns": data_no["acceptance_returns"],
    "pivot_count": data_no["pivot_count"],
    "review_rework_time": data_no["review_rework_time"],
    "integration_retest_time": data_no["integration_retest_time"],
    "acceptance_rework_time": data_no["acceptance_rework_time"],
    **{f"stage_{k}": v for k, v in data_no["stage_times"].items()}
})
df_ai.to_csv(os.path.join(DATADIR, "ai_enabled_data.csv"), index=False)
df_no.to_csv(os.path.join(DATADIR, "no_ai_data.csv"), index=False)

# ---- Helpers: ECDF/Survival and vector-friendly KDE (FFT-smoothed histogram)
def ecdf(x):
    x = np.sort(x)
    y = np.arange(1, len(x)+1) / len(x)
    return x, y

def survival(x):
    xs, F = ecdf(x)
    return xs, 1.0 - F

def kde_fft(x, grids=512):
    x = np.asarray(x)
    xmin, xmax = np.percentile(x, 0.1), np.percentile(x, 99.9)
    counts, edges = np.histogram(x, bins=grids, range=(xmin, xmax), density=True)
    centers = 0.5*(edges[:-1] + edges[1:])
    # Silverman's bandwidth:
    std = np.std(x)
    n = len(x)
    h = 1.06 * std * (n ** (-1/5))
    # convert to bins
    bin_w = edges[1] - edges[0]
    sigma_bins = max(1.0, h / bin_w)
    # Gaussian kernel on grid
    grid = np.arange(-grids, grids+1)
    kernel = np.exp(-0.5*(grid/sigma_bins)**2)
    kernel /= kernel.sum()
    # FFT-based convolution
    from numpy.fft import rfft, irfft
    pad = np.zeros_like(counts)
    padded = np.concatenate([counts, pad])
    ker_pad = np.concatenate([kernel[:len(padded)], np.zeros(len(padded)-len(kernel[:len(padded)]))])
    smoothed = irfft(rfft(padded) * rfft(ker_pad))
    smoothed = smoothed[:len(counts)]
    # density re-normalization
    area = np.trapz(smoothed, centers)
    if area > 0:
        smoothed /= area
    return centers, smoothed

def savefig_multi(fig, base):
    for ext in ("pdf", "svg", "png"):
        path = os.path.join(OUTDIR, f"{base}.{ext}")
        if ext == "png":
            fig.savefig(path, dpi=600, facecolor="white", edgecolor="none")
        else:
            fig.savefig(path)  # vector
    plt.close(fig)

# ==== Figure 4: Total iteration time — PDF (KDE + hist)
fig, ax = plt.subplots(figsize=(8,5))
ax.hist(data_ai["total_time"], bins=80, density=True, alpha=0.15, label="AI-enabled")
ax.hist(data_no["total_time"], bins=80, density=True, alpha=0.15, label="No-AI")
xs_ai, ys_ai = kde_fft(data_ai["total_time"])
xs_no, ys_no = kde_fft(data_no["total_time"])
ax.plot(xs_ai, ys_ai, lw=2, label="AI-enabled (KDE)")
ax.plot(xs_no, ys_no, lw=2, label="No-AI (KDE)")
ax.set_title("Total iteration time — PDF (KDE + hist)")
ax.set_xlabel("Time"); ax.set_ylabel("Density"); ax.legend()
savefig_multi(fig, "fig4_total_pdf")

# ==== Figure 5: CDF with quantiles
fig, ax = plt.subplots(figsize=(8,5))
xa, Fa = ecdf(data_ai["total_time"]); xn, Fn = ecdf(data_no["total_time"])
ax.plot(xa, Fa, lw=2, label="AI-enabled"); ax.plot(xn, Fn, lw=2, label="No-AI")
for F, X, name in [(Fa, xa, "AI"), (Fn, xn, "No-AI")]:
    for q, lab in [(0.5, "p50"), (0.9, "p90"), (0.95, "p95")]:
        v = np.interp(q, F, X)
        ax.axvline(v, ls=":", lw=1)
        ax.text(v+0.3, min(0.98, q+0.05), f"{name} {lab}={v:.1f}", rotation=90)
ax.set_title("Total iteration time — CDF")
ax.set_xlabel("Time"); ax.set_ylabel("CDF"); ax.legend()
savefig_multi(fig, "fig5_total_cdf")

# ==== Figure 6: Survival P(T>t)
fig, ax = plt.subplots(figsize=(8,5))
xs, Sa = survival(data_ai["total_time"]); xn2, Sn = survival(data_no["total_time"])
ax.plot(xs, Sa, lw=2, label="AI-enabled"); ax.plot(xn2, Sn, lw=2, label="No-AI")
ax.set_title("Total iteration time — Survival P(T>t)")
ax.set_xlabel("Time"); ax.set_ylabel("P(T>t)"); ax.legend()
savefig_multi(fig, "fig6_total_survival")

# ==== Figure 7: Survival (log scale tail)
fig, ax = plt.subplots(figsize=(8,5))
xs, Sa = survival(data_ai["total_time"]); xn2, Sn = survival(data_no["total_time"])
ax.semilogy(xs, Sa, lw=2, label="AI-enabled"); ax.semilogy(xn2, Sn, lw=2, label="No-AI")
ax.set_title("Total iteration time — Survival (log-scale)")
ax.set_xlabel("Time"); ax.set_ylabel("P(T>t) (log)"); ax.legend()
savefig_multi(fig, "fig7_total_survival_log")

# ==== Figure 8: Deadline attainment curve
fig, ax = plt.subplots(figsize=(8,5))
D = np.linspace(6, np.percentile(np.concatenate([data_ai["total_time"], data_no["total_time"]]), 99.5), 150)
Fa = np.interp(D, *ecdf(data_ai["total_time"]))
Fn = np.interp(D, *ecdf(data_no["total_time"]))
ax.plot(D, Fa, lw=2, label="AI-enabled"); ax.plot(D, Fn, lw=2, label="No-AI")
ax.set_title("Deadline attainment curve")
ax.set_xlabel("Deadline D"); ax.set_ylabel("P(T ≤ D)"); ax.legend()
savefig_multi(fig, "fig8_deadline_curve")

# ==== Figure 9: ΔCDF (AI − No-AI)
fig, ax = plt.subplots(figsize=(8,5))
xa, Fa_all = ecdf(data_ai["total_time"]); xn, Fn_all = ecdf(data_no["total_time"])
grid = np.linspace(min(xa.min(), xn.min()), max(xa.max(), xn.max()), 700)
Fa_g = np.interp(grid, xa, Fa_all); Fn_g = np.interp(grid, xn, Fn_all)
ax.plot(grid, Fa_g - Fn_g, lw=2)
ax.axhline(0, ls="--", color="gray", lw=1)
ax.set_title("Where AI helps most")
ax.set_xlabel("Time"); ax.set_ylabel("ΔCDF (AI − No-AI)")
savefig_multi(fig, "fig9_delta_cdf")

# ==== Figure 10 (aux): Mean stage contributions (полезно для интерпретации)
def bar_stage_means():
    labels = []
    ai_means = []
    no_means = []
    for k in ["Design_Architecture","Design_UX","Automated_Checks_AI","Requirements",
              "Review_Pass","Integration","Validation_Pass"]:
        labels.append(k)
        ai_means.append(data_ai["stage_times"][k].mean())
        no_means.append(data_no["stage_times"][k].mean())
    for k in ["review_rework_time","integration_retest_time","acceptance_rework_time"]:
        labels.append(k); ai_means.append(np.mean(data_ai[k])); no_means.append(np.mean(data_no[k]))
    order = np.argsort(ai_means)[::-1]
    labels = [labels[i] for i in order]; ai_means = [ai_means[i] for i in order]; no_means = [no_means[i] for i in order]
    fig, ax = plt.subplots(figsize=(9,6))
    x = np.arange(len(labels))
    ax.bar(x-0.2, ai_means, width=0.4, label="AI-enabled")
    ax.bar(x+0.2, no_means, width=0.4, label="No-AI")
    ax.set_xticks(x); ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_title("Mean stage time contributions (top)")
    ax.set_ylabel("Mean time"); ax.legend()
    savefig_multi(fig, "fig10_stage_means")

bar_stage_means()

# ==== Figures 11 & 12: PMFs for loops
def pmf_counts(arr, kmax=6):
    xs = np.arange(0, kmax+1)
    pmf = np.array([(arr==k).mean() for k in xs])
    return xs, pmf

# 11: Integration retest counts PMF
fig, ax = plt.subplots(figsize=(8,5))
xs_a, pmf_a = pmf_counts(data_ai["integration_loops"], 6)
xs_n, pmf_n = pmf_counts(data_no["integration_loops"], 6)
ax.bar(xs_a-0.15, pmf_a, width=0.3, label="AI-enabled")
ax.bar(xs_n+0.15, pmf_n, width=0.3, label="No-AI")
ax.set_title("Integration retest counts (11↔10) — PMF")
ax.set_xlabel("count"); ax.set_ylabel("PMF"); ax.legend()
savefig_multi(fig, "fig11_loops_integration_pmf")

# 12: Acceptance returns PMF
fig, ax = plt.subplots(figsize=(8,5))
xs_a, pmf_a = pmf_counts(data_ai["acceptance_returns"], 6)
xs_n, pmf_n = pmf_counts(data_no["acceptance_returns"], 6)
ax.bar(xs_a-0.15, pmf_a, width=0.3, label="AI-enabled")
ax.bar(xs_n+0.15, pmf_n, width=0.3, label="No-AI")
ax.set_title("Acceptance returns (12→4) — PMF")
ax.set_xlabel("count"); ax.set_ylabel("PMF"); ax.legend()
savefig_multi(fig, "fig12_loops_acceptance_pmf")

# ---- Manifest with SHA-256 checksums
def sha256_of_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

manifest = {
    "meta": {
        "n_simulations": int(N),
        "seed_ai": int(SEED_AI),
        "seed_noai": int(SEED_NOAI),
        "scenario_ai": asdict(AI_SCENARIO),
        "scenario_noai": asdict(NOAI_SCENARIO),
        "matplotlib": mpl.__version__,
        "numpy": np.__version__,
    },
    "artifacts": []
}
for base in [
    "fig4_total_pdf","fig5_total_cdf","fig6_total_survival","fig7_total_survival_log",
    "fig8_deadline_curve","fig9_delta_cdf","fig10_stage_means",
    "fig11_loops_integration_pmf","fig12_loops_acceptance_pmf",
]:
    for ext in ("pdf","svg","png"):
        f = os.path.join(OUTDIR, f"{base}.{ext}")
        manifest["artifacts"].append({"file": f, "sha256": sha256_of_file(f)})

with open(os.path.join(OUTDIR, "manifest.json"), "w", encoding="utf-8") as fp:
    json.dump(manifest, fp, ensure_ascii=False, indent=2)

with open(os.path.join(OUTDIR, "README_SUPP.txt"), "w", encoding="utf-8") as fp:
    fp.write(f"""Reproducible Figures 4–12 (Vector PDFs/SVGs)

How to verify:
1) python reproduce_figs.py
2) Check figs_4_12/ for vector PDFs/SVGs (+ 600 dpi PNGs)
3) Underlying Monte Carlo arrays: figs_4_12/data/ai_enabled_data.csv, no_ai_data.csv
4) Integrity: figs_4_12/manifest.json (SHA-256 for every artifact)

Notes:
- All elements (curves, labels) are drawn by Matplotlib in one pass (no bitmap post-edit).
- Use PDF/SVG in the manuscript to avoid any perceived blur from editor downsampling.
""")
print("Done. See folder:", OUTDIR)
