#!/usr/bin/env python3
import argparse, json, os
import numpy as np
import pandas as pd

def load_params(root, scenario):
    P = pd.read_csv(os.path.join(root, "params_Table3a.csv"))
    D = pd.read_csv(os.path.join(root, "params_Table3b.csv"))
    pcol = "p_ai" if scenario=="ai" else "p_noai"
    kcol = "k_ai" if scenario=="ai" else "k_noai"
    tcol = "theta_ai" if scenario=="ai" else "theta_noai"
    Pm = {tuple(a.strip() for a in row["arc"].split(",")): float(row[pcol]) for _,row in P.iterrows()}
    Dm = {tuple(a.strip() for a in row["arc"].split(",")): (float(row[kcol]), float(row[tcol])) for _,row in D.iterrows()}
    return Pm, Dm

def ggamma(k, theta, rng):
    return rng.gamma(shape=k, scale=theta)

def simulate_one(P, D, rng, iand="max", cap_loops=50):
    T_total = 0.0
    K_97 = 0
    K_1110 = 0
    K_124 = 0
    # 1->2
    k,th = D[("1","2")]; T_total += ggamma(k,th,rng)
    # 2->3 or 2->4
    if rng.random() < P[("2","3")]:
        k,th = D[("2","3")]; T_total += ggamma(k,th,rng)
        k,th = D[("3","4")]; T_total += ggamma(k,th,rng)
    else:
        k,th = D[("2","4")]; T_total += ggamma(k,th,rng)
    # parallel 4-5-7 and 4-6-7
    k,th = D[("4","5")]; T_45 = ggamma(k,th,rng)
    k,th = D[("5","7")]; T_57 = ggamma(k,th,rng)
    T_457 = T_45 + T_57
    k,th = D[("4","6")]; T_46 = ggamma(k,th,rng)
    k,th = D[("6","7")]; T_67 = ggamma(k,th,rng)
    T_467 = T_46 + T_67
    T_merge = max(T_457, T_467) if iand=="max" else (T_457 + T_467)
    T_total += T_merge
    # rare pivot 7->1
    if rng.random() < P[("7","1")]:
        k,th = D[("7","1")]; T_total += ggamma(k,th,rng)
        k,th = D[("1","2")]; T_total += ggamma(k,th,rng)
    # 7->8->9
    k,th = D[("7","8")]; T_total += ggamma(k,th,rng)
    k,th = D[("8","9")]; T_total += ggamma(k,th,rng)
    # review loop 9<->7
    loops = 0
    while True:
        if rng.random() < P[("9","7")] and loops < cap_loops:
            k,th = D[("9","7")]; T_total += ggamma(k,th,rng)
            K_97 += 1
            k,th = D[("7","8")]; T_total += ggamma(k,th,rng)
            k,th = D[("8","9")]; T_total += ggamma(k,th,rng)
            loops += 1
        else:
            k,th = D[("9","10")]; T_total += ggamma(k,th,rng)
            break
    # 10->11
    k,th = D[("10","11")]; T_total += ggamma(k,th,rng)
    # retest 11<->10
    loops = 0
    while True:
        if rng.random() < P[("11","10")] and loops < cap_loops:
            k,th = D[("11","10")]; T_total += ggamma(k,th,rng)
            K_1110 += 1
            k,th = D[("10","11")]; T_total += ggamma(k,th,rng)
            loops += 1
        else:
            k,th = D[("11","12")]; T_total += ggamma(k,th,rng)
            break
    # acceptance 12->13 or 12->4
    loops = 0
    while True:
        if rng.random() < P[("12","4")] and loops < cap_loops:
            k,th = D[("12","4")]; T_total += ggamma(k,th,rng)
            K_124 += 1
            # redo parallel block and return to 9->10->11 again
            k,th = D[("4","5")]; T_45 = ggamma(k,th,rng)
            k,th = D[("5","7")]; T_57 = ggamma(k,th,rng)
            T_457 = T_45 + T_57
            k,th = D[("4","6")]; T_46 = ggamma(k,th,rng)
            k,th = D[("6","7")]; T_67 = ggamma(k,th,rng)
            T_467 = T_46 + T_67
            T_merge = max(T_457, T_467) if iand=="max" else (T_457 + T_467)
            T_total += T_merge
            k,th = D[("7","8")]; T_total += ggamma(k,th,rng)
            k,th = D[("8","9")]; T_total += ggamma(k,th,rng)
            # single pass 9->10->11
            k,th = D[("9","10")]; T_total += ggamma(k,th,rng)
            k,th = D[("10","11")]; T_total += ggamma(k,th,rng)
            loops += 1
        else:
            k,th = D[("12","13")]; T_total += ggamma(k,th,rng)
            break
    return T_total, K_97, K_1110, K_124

def main():
    import argparse, os
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".", help="folder with params_Table3a/b.csv")
    ap.add_argument("--scenario", choices=["noai","ai"], default="noai")
    ap.add_argument("--n", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=1729)
    ap.add_argument("--iand", choices=["max","serialized"], default="max")
    ap.add_argument("--out", default=None, help="output CSV path")
    args = ap.parse_args()
    P,D = load_params(args.root, args.scenario)
    rng = np.random.default_rng(args.seed)
    rows = []
    for i in range(args.n):
        T,K97,K1110,K124 = simulate_one(P,D,rng, iand=args.iand)
        rows.append({"iter":i,"total_time":T,"K_97":K97,"K_1110":K1110,"K_124":K124})
    df = pd.DataFrame(rows)
    out = args.out or os.path.join(args.root, f"results_{args.scenario}.csv")
    df.to_csv(out, index=False)

if __name__=="__main__":
    main()
