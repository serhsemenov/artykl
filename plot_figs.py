#!/usr/bin/env python3
import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

def kde_silverman(samples, grid):
    x = np.asarray(samples); n = len(x)
    if n<2:
        return np.zeros_like(grid)
    h = 1.06 * np.std(x, ddof=1) * n ** (-1/5)
    if h <= 0: 
        h = 1.0
    diffs = (grid[:,None] - x[None,:]) / h
    dens = np.mean(np.exp(-0.5 * diffs**2) / (np.sqrt(2*np.pi) * h), axis=1)
    return dens

def ecdf(x):
    xs = np.sort(x)
    ys = np.arange(1, len(xs)+1) / len(xs)
    return xs, ys

def pmf_counts(series, max_k=10):
    c = series.value_counts().sort_index()
    idx = np.arange(0, max(max_k, int(c.index.max()) if len(c)>0 else 0)+1)
    probs = np.array([c.get(i, 0)/len(series) for i in idx])
    return idx, probs

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="folder with results")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    outdir = args.outdir or args.root

    df0 = pd.read_csv(os.path.join(args.root, "results_noai.csv"))
    df1 = pd.read_csv(os.path.join(args.root, "results_ai.csv"))

    # PDF (KDE) and CDF
    grid = np.linspace(0, max(df0.total_time.max(), df1.total_time.max()), 400)
    d0 = kde_silverman(df0.total_time.values, grid)
    d1 = kde_silverman(df1.total_time.values, grid)

    plt.figure()
    plt.plot(grid, d0, label="No-AI")
    plt.plot(grid, d1, label="AI-enabled")
    plt.xlabel("Iteration time")
    plt.ylabel("Density")
    plt.legend()
    plt.title("Total iteration time — KDE (Silverman's rule)")
    plt.savefig(os.path.join(outdir, "fig_total_pdf.png"), dpi=180)
    plt.close()

    # CDFs and delta
    xs0, Fy0 = ecdf(df0.total_time.values)
    xs1, Fy1 = ecdf(df1.total_time.values)
    grid_c = np.linspace(0, max(xs0.max(), xs1.max()), 800)
    F0 = np.interp(grid_c, xs0, Fy0, left=0, right=1)
    F1 = np.interp(grid_c, xs1, Fy1, left=0, right=1)
    delta = F1 - F0

    plt.figure()
    plt.plot(grid_c, F0, label="No-AI")
    plt.plot(grid_c, F1, label="AI-enabled")
    plt.xlabel("Time")
    plt.ylabel("CDF")
    plt.legend()
    plt.title("Total iteration time — CDFs")
    plt.savefig(os.path.join(outdir, "fig_total_cdf.png"), dpi=180)
    plt.close()

    plt.figure()
    plt.plot(grid_c, delta)
    plt.xlabel("Time")
    plt.ylabel("ΔCDF (AI − No-AI)")
    plt.title("ΔCDF (AI vs No-AI)")
    plt.savefig(os.path.join(outdir, "fig_dcdf.png"), dpi=180)
    plt.close()

    # PMFs
    for col, name in [("K_97","review–rework (9↔7)"),
                      ("K_1110","integration retest (11↔10)"),
                      ("K_124","acceptance return (12→4)") ]:
        idx0, p0 = pmf_counts(df0[col])
        idx1, p1 = pmf_counts(df1[col])
        Kmax = max(idx0.max(), idx1.max())
        ks = np.arange(0, Kmax+1)
        p0f = np.array([p0[k] if k < len(p0) else 0 for k in ks])
        p1f = np.array([p1[k] if k < len(p1) else 0 for k in ks])

        width = 0.4
        plt.figure()
        plt.bar(ks - width/2, p0f, width=width, label="No-AI")
        plt.bar(ks + width/2, p1f, width=width, label="AI-enabled")
        plt.xlabel("Counts (K)")
        plt.ylabel("PMF")
        plt.title(f"PMF of {name}")
        plt.legend()
        fname = f"pmf_{col}.png"
        plt.savefig(os.path.join(outdir, fname), dpi=180)
        plt.close()

if __name__=="__main__":
    main()
