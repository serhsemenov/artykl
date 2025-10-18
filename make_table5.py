#!/usr/bin/env python3
import argparse, os, json
import numpy as np
import pandas as pd

def quantiles(x, qs):
    return np.quantile(np.asarray(x), qs)

def prob_leq(x, D):
    x = np.asarray(x)
    return float((x <= D).mean())

def dcdf_max(x0, x1):
    xs = np.linspace(0, max(max(x0), max(x1)), 1000)
    F0 = np.interp(xs, np.sort(x0), np.linspace(1/len(x0),1,len(x0)))
    F1 = np.interp(xs, np.sort(x1), np.linspace(1/len(x1),1,len(x1)))
    delta = F1 - F0
    imax = int(np.argmax(delta))
    return float(delta[imax]), float(xs[imax])

def pmf_zero(series):
    s = np.asarray(series)
    return float((s==0).mean())

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--D1", type=float, default=12.0)
    ap.add_argument("--D2", type=float, default=20.0)
    ap.add_argument("--outcsv", default=None)
    ap.add_argument("--outmd", default=None)
    args = ap.parse_args()

    df0 = pd.read_csv(os.path.join(args.root, "results_noai.csv"))
    df1 = pd.read_csv(os.path.join(args.root, "results_ai.csv"))

    med0, p900, p950 = quantiles(df0.total_time, [0.5,0.9,0.95])
    med1, p901, p951 = quantiles(df1.total_time, [0.5,0.9,0.95])

    P0_D1 = prob_leq(df0.total_time, args.D1)
    P1_D1 = prob_leq(df1.total_time, args.D1)
    P0_D2 = prob_leq(df0.total_time, args.D2)
    P1_D2 = prob_leq(df1.total_time, args.D2)

    dmax, Dstar = dcdf_max(df0.total_time.values, df1.total_time.values)

    row = {
        "median_noai": med0, "median_ai": med1,
        "p90_noai": p900, "p90_ai": p901,
        "p95_noai": p950, "p95_ai": p951,
        f"P(T<= {args.D1})_noai": P0_D1, f"P(T<= {args.D1})_ai": P1_D1,
        f"P(T<= {args.D2})_noai": P0_D2, f"P(T<= {args.D2})_ai": P1_D2,
        "max_dcdf": dmax, "D_at_max": Dstar,
        "PMF_K97_zero_noai": pmf_zero(df0.K_97), "PMF_K97_zero_ai": pmf_zero(df1.K_97),
        "PMF_K1110_zero_noai": pmf_zero(df0.K_1110), "PMF_K1110_zero_ai": pmf_zero(df1.K_1110),
        "PMF_K124_zero_noai": pmf_zero(df0.K_124), "PMF_K124_zero_ai": pmf_zero(df1.K_124),
    }
    outcsv = args.outcsv or os.path.join(args.root, "table5_summary.csv")
    pd.DataFrame([row]).to_csv(outcsv, index=False)

    outmd = args.outmd or os.path.join(args.root, "table5_summary.md")
    with open(outmd,"w") as f:
        f.write("| Metric | No-AI | AI-enabled |\n|---|---:|---:|\n")
        f.write(f"| Median | {med0:.3f} | {med1:.3f} |\n")
        f.write(f"| p90 | {p900:.3f} | {p901:.3f} |\n")
        f.write(f"| p95 | {p950:.3f} | {p951:.3f} |\n")
        f.write(f"| P(T<= {args.D1}) | {P0_D1:.3f} | {P1_D1:.3f} |\n")
        f.write(f"| P(T<= {args.D2}) | {P0_D2:.3f} | {P1_D2:.3f} |\n")
        f.write(f"| max ΔCDF at D* | {dmax:.3f} at {Dstar:.2f} | — |\n")

if __name__=="__main__":
    main()
