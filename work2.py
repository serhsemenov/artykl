
import os, sys, json, csv, argparse, hashlib, platform
from collections import defaultdict, Counter
from typing import List, Dict, Tuple

import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt

mpl.rcParams.update({
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.05,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.unicode_minus": False,
})
plt.rcParams["figure.dpi"] = 300

OUT_DATA = "data"
OUT_FIGS = "figs"
os.makedirs(OUT_DATA, exist_ok=True)
os.makedirs(OUT_FIGS, exist_ok=True)

# RNG
DEFAULT_SEED = 1729
rng = np.random.default_rng(DEFAULT_SEED)

def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()

def save_vector_csv(path: str, arr, col="value"):
    arr = np.asarray(arr, float)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow([col])
        for v in arr: w.writerow([float(v)])

def save_dictrows_csv(path: str, rows: List[Dict[str, float]]):
    keys = sorted({k for r in rows for k in r.keys()})
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for r in rows: w.writerow([r.get(k, 0.0) for k in keys])

def read_vector_csv(path: str) -> np.ndarray:
    vals = []
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        header = next(rdr, None)
        for row in rdr:
            if row: vals.append(float(row[0]))
    return np.asarray(vals, float)

def read_dictrows_csv(path: str) -> List[Dict[str, float]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.reader(f)
        header = next(rdr)
        for row in rdr:
            d = {header[i]: float(row[i]) for i in range(len(header))}
            rows.append(d)
    return rows

def save_provenance(cfg_ai, cfg_no, n_runs: int, and_mode: str, seed: int):
    prov = {
        "rng_seed": int(seed),
        "n_runs": int(n_runs),
        "and_mode": and_mode,
        "ai_edges": {str(k): {"p":e.p,"k":e.k,"theta":e.theta} for k,e in cfg_ai.edges.items()},
        "noai_edges":{str(k): {"p":e.p,"k":e.k,"theta":e.theta} for k,e in cfg_no.edges.items()},
        "env": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "numpy": np.__version__,
            "matplotlib": mpl.__version__,
        }
    }
    with open("provenance.json","w",encoding="utf-8") as f:
        json.dump(prov, f, ensure_ascii=False, indent=2)

def build_manifest():
    items = []
    for root in (OUT_DATA, OUT_FIGS):
        for dirpath, _, files in os.walk(root):
            for fn in files:
                p = os.path.join(dirpath, fn)
                items.append({"file": p, "sha256": sha256(p)})
    with open("manifest.json","w",encoding="utf-8") as f:
        json.dump({"artifacts": items}, f, ensure_ascii=False, indent=2)

def savefig_all(base_no_ext: str):
    """ PDF/SVG/PNG """
    saved = []
    for ext in ("pdf","svg","png"):
        path = os.path.join(OUT_FIGS, f"{base_no_ext}.{ext}")
        if ext == "png":
            plt.savefig(path, dpi=600, facecolor="white", edgecolor="none")
        else:
            plt.savefig(path)
        saved.append(path)
    plt.close()
    print("[figure]", *saved, sep="\n  ")

class Edge:
    __slots__ = ("p","k","theta")
    def __init__(self, p, k, theta):
        self.p = float(p); self.k = float(k); self.theta = float(theta)

class ModelConfig:
    def __init__(self, name, and_mode="serial"):
        self.name = name
        self.and_mode = and_mode   # 'serial' или 'max'
        self.edges: Dict[Tuple[int,int], Edge] = {}
    def set_edge(self, i, j, p, k, theta): self.edges[(i,j)] = Edge(p,k,theta)
    def get_edge(self, i, j) -> Edge: return self.edges[(i,j)]

def gamma_sample(k, theta, size=None):
    return rng.gamma(shape=k, scale=theta, size=size)

def build_config_ai(and_mode="serial"):
    c = ModelConfig("AI-enabled", and_mode)
    c.set_edge(1,2, 1.0, 2.0, 0.10)
    c.set_edge(2,3, 0.60, 2.0, 0.05)   # AI Requirements Assistant
    c.set_edge(2,4, 0.40, 2.0, 0.05)
    c.set_edge(3,4, 1.0,  3.0, 0.50)

    c.set_edge(4,5, 1.0,  4.0, 0.875)
    c.set_edge(5,7, 1.0,  2.0, 0.40)
    c.set_edge(4,6, 1.0,  3.0, 1.00)
    c.set_edge(6,7, 1.0,  2.0, 0.35)
    # Pivot
    c.set_edge(7,1, 0.02, 2.0, 0.50)
    # AI static analysis + build
    c.set_edge(7,8, 0.98, 3.0, 0.40)
    c.set_edge(8,9, 1.0,  2.0, 0.30)

    c.set_edge(9,10, 0.77, 2.0, 0.50)
    c.set_edge(9,7,  0.23, 2.0, 0.875)

    c.set_edge(10,11, 1.0,  5.0, 0.50)
    c.set_edge(11,12, 0.84, 3.0, 0.50)
    c.set_edge(11,10, 0.16, 2.0, 0.56)

    c.set_edge(12,13, 0.90, 2.0, 0.20)
    c.set_edge(12,4,  0.10, 4.0, 0.50)
    return c

def build_config_noai(and_mode="serial"):
    c = ModelConfig("No-AI", and_mode)
    c.set_edge(1,2, 1.0, 2.0, 0.10)
    c.set_edge(2,3, 0.00, 2.0, 0.05)   # AI
    c.set_edge(2,4, 1.00, 2.0, 0.05)
    c.set_edge(3,4, 1.0,  3.0, 0.50)

    c.set_edge(4,5, 1.0,  4.0, 0.875)
    c.set_edge(5,7, 1.0,  2.0, 0.40)
    c.set_edge(4,6, 1.0,  3.0, 1.00)
    c.set_edge(6,7, 1.0,  2.0, 0.35)
    # Pivot
    c.set_edge(7,1, 0.03, 2.0, 0.50)

    c.set_edge(7,8, 0.97, 3.0, 0.40)
    c.set_edge(8,9, 1.0,  2.0, 0.30)

    c.set_edge(9,10, 0.56, 2.0, 0.50)
    c.set_edge(9,7,  0.44, 2.0, 1.05)

    c.set_edge(10,11, 1.0,  5.0, 0.50)
    c.set_edge(11,12, 0.72, 3.0, 0.50)
    c.set_edge(11,10, 0.28, 2.0, 0.70)
    # Приёмка
    c.set_edge(12,13, 0.85, 2.0, 0.20)
    c.set_edge(12,4,  0.15, 4.0, 0.50)
    return c

def simulate_once(cfg: ModelConfig, max_global_loops=2000):
    total_time = 0.0
    per_stage = defaultdict(float)
    loop_counts = Counter({"review_loops":0, "integration_loops":0, "acceptance_returns":0, "pivots":0})

    node = 1; steps = 0
    while node != 13 and steps < max_global_loops:
        steps += 1
        if node == 1:
            e = cfg.get_edge(1,2); t = gamma_sample(e.k, e.theta)
            total_time += t; per_stage["Requirements"] += t; node = 2

        elif node == 2:
            if rng.random() < cfg.get_edge(2,3).p:
                e = cfg.get_edge(2,3); t = gamma_sample(e.k, e.theta); total_time += t; per_stage["Requirements"] += t
                e = cfg.get_edge(3,4); t = gamma_sample(e.k, e.theta); total_time += t; per_stage["Requirements"] += t; node = 4
            else:
                e = cfg.get_edge(2,4); t = gamma_sample(e.k, e.theta); total_time += t; per_stage["Requirements"] += t; node = 4

        elif node == 4:
            #  4→5→7 и 4→6→7
            e1a = cfg.get_edge(4,5); e1b = cfg.get_edge(5,7)
            t1 = gamma_sample(e1a.k, e1a.theta) + gamma_sample(e1b.k, e1b.theta)
            e2a = cfg.get_edge(4,6); e2b = cfg.get_edge(6,7)
            t2 = gamma_sample(e2a.k, e2a.theta) + gamma_sample(e2b.k, e2b.theta)
            per_stage["Design_Architecture"] += t1
            per_stage["Design_UX"] += t2
            total_time += max(t1, t2) if cfg.and_mode=="max" else (t1 + t2)
            node = 7

        elif node == 7:
            if rng.random() < cfg.get_edge(7,1).p:
                e = cfg.get_edge(7,1); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Pivot"] += t; loop_counts["pivots"] += 1; node = 1
            else:
                e = cfg.get_edge(7,8); t = gamma_sample(e.k, e.theta); total_time += t; per_stage["Automated_Checks_AI"] += t
                e = cfg.get_edge(8,9); t = gamma_sample(e.k, e.theta); total_time += t; per_stage["Automated_Checks_AI"] += t; node = 9

        elif node == 9:
            if rng.random() < cfg.get_edge(9,10).p:
                e = cfg.get_edge(9,10); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Review_Pass"] += t; node = 10
            else:
                e = cfg.get_edge(9,7); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Review_Rework"] += t; loop_counts["review_loops"] += 1; node = 7

        elif node == 10:
            e = cfg.get_edge(10,11); t = gamma_sample(e.k, e.theta)
            total_time += t; per_stage["Integration"] += t; node = 11

        elif node == 11:
            if rng.random() < cfg.get_edge(11,12).p:
                e = cfg.get_edge(11,12); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Validation_Pass"] += t; node = 12
            else:
                e = cfg.get_edge(11,10); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Integration_Retest"] += t; loop_counts["integration_loops"] += 1; node = 10

        elif node == 12:
            if rng.random() < cfg.get_edge(12,13).p:
                e = cfg.get_edge(12,13); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Acceptance_Pass"] += t; node = 13
            else:
                e = cfg.get_edge(12,4); t = gamma_sample(e.k, e.theta)
                total_time += t; per_stage["Acceptance_Rework"] += t; loop_counts["acceptance_returns"] += 1; node = 4

    if node != 13:
        return None
    return total_time, per_stage, loop_counts

def simulate_many(cfg: ModelConfig, n_runs=300_000):
    totals=[]; stages=[]; loops=[]
    for _ in range(n_runs):
        res = simulate_once(cfg)
        if res is None: continue
        t, s, l = res
        totals.append(t); stages.append(s); loops.append(l)
    return np.asarray(totals, float), stages, loops

def ecdf(samples):
    x = np.sort(np.asarray(samples)); y = np.arange(1, len(x)+1)/len(x); return x, y

def fd_bins(x):
    x = np.asarray(x)
    iqr = np.subtract(*np.quantile(x, [0.75, 0.25]))
    bw = 2 * iqr * (len(x) ** (-1/3))
    if bw <= 0: bw = (x.max()-x.min()) / 60.0
    bins = int(np.clip(np.ceil((x.max()-x.min())/max(bw, 1e-9)), 20, 200))
    return bins

def kde_silverman(x, grid):
    x = np.asarray(x, dtype=float)
    n = len(x)
    if n == 0: return np.zeros_like(grid)
    std = np.std(x, ddof=1) if n>1 else 0.0
    iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) if n>1 else 0.0
    sigma = min(std, iqr/1.349) if (std>0 and iqr>0) else max(std, iqr/1.349, 1e-9)
    h = 1.06 * sigma * (n ** (-1/5)) if sigma > 0 else (1.06 * (np.abs(x).mean()+1e-9) * (n ** (-1/5)))
    z = (grid[:, None] - x[None, :]) / h
    dens = np.exp(-0.5 * z * z).sum(axis=1) / (np.sqrt(2*np.pi)*h*n)
    return dens

def add_percentile_lines(ax, samples, qs, y_at=0.02, pref=''):
    s = np.sort(np.asarray(samples))
    for q in qs:
        v = float(np.quantile(s, q))
        ax.axvline(v, linestyle=':')
        ax.text(v, y_at, f'{pref}p{int(q*100)}={v:.1f}', rotation=90, va='bottom', ha='right', fontsize=8)

def stage_means(list_of_dicts):
    acc=defaultdict(float); n=len(list_of_dicts)
    for d in list_of_dicts:
        for k,v in d.items(): acc[k]+=v
    return {k: (acc[k]/n if n>0 else 0.0) for k in acc}

def sum_stage(list_of_dicts, keys: List[str]) -> np.ndarray:
    return np.array([sum(d.get(k,0.0) for k in keys) for d in list_of_dicts], dtype=float)

def plot_pdf_kde(x_ai, x_no, title, base_no_ext):
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(x_all.min(), x_all.max(), 800)
    b = fd_bins(x_all)
    plt.figure()
    plt.hist(x_ai, bins=b, density=True, alpha=0.12, label='AI-enabled')
    plt.hist(x_no, bins=b, density=True, alpha=0.12, label='No-AI')
    plt.plot(grid, kde_silverman(x_ai, grid), label='AI-enabled (KDE)')
    plt.plot(grid, kde_silverman(x_no, grid), label='No-AI (KDE)')
    plt.title(title); plt.xlabel('Time [a.u.]'); plt.ylabel('Density'); plt.legend()
    savefig_all(base_no_ext)

def plot_cdf(x_ai, x_no, title, base_no_ext, with_percentiles=True):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    fig = plt.figure(); ax = plt.gca()
    ax.plot(xa, ya, label='AI-enabled'); ax.plot(xb, yb, label='No-AI')
    if with_percentiles:
        add_percentile_lines(ax, x_ai, [0.5, 0.9, 0.95], y_at=0.02, pref='AI ')
        add_percentile_lines(ax, x_no, [0.5, 0.9, 0.95], y_at=0.15, pref='No ')
    ax.set_title(title); ax.set_xlabel('Time [a.u.]'); ax.set_ylabel('CDF'); ax.legend()
    savefig_all(base_no_ext)

def plot_survival(x_ai, x_no, title, base_no_ext, logy=False):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    plt.figure()
    if logy:
        plt.semilogy(xa, 1-ya, label='AI-enabled'); plt.semilogy(xb, 1-yb, label='No-AI')
        plt.ylabel('P(T>t) (log-scale)')
    else:
        plt.plot(xa, 1-ya, label='AI-enabled'); plt.plot(xb, 1-yb, label='No-AI')
        plt.ylabel('P(T>t)')
    plt.title(title); plt.xlabel('Time [a.u.]'); plt.legend()
    savefig_all(base_no_ext)

def plot_deadline_curve(x_ai, x_no, base_no_ext):
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(np.percentile(x_all, 5), np.percentile(x_all, 99), 150)
    Fa = np.searchsorted(np.sort(x_ai), grid, side='right')/len(x_ai)
    Fn = np.searchsorted(np.sort(x_no), grid, side='right')/len(x_no)
    plt.figure()
    plt.plot(grid, Fa, label='AI-enabled'); plt.plot(grid, Fn, label='No-AI')
    plt.xlabel('Deadline D [a.u.]'); plt.ylabel('P(T ≤ D)'); plt.title('Deadline attainment curve'); plt.legend()
    savefig_all(base_no_ext)

def plot_delta_cdf(x_ai, x_no, base_no_ext):
    x = np.linspace(min(np.min(x_ai), np.min(x_no)), max(np.max(x_ai), np.max(x_no)), 400)
    Fai = np.searchsorted(np.sort(x_ai), x, side='right')/len(x_ai)
    Fno = np.searchsorted(np.sort(x_no), x, side='right')/len(x_no)
    plt.figure()
    plt.plot(x, Fai - Fno); plt.axhline(0.0, linestyle='--')
    plt.xlabel('Time [a.u.]'); plt.ylabel('ΔCDF (AI − No-AI)'); plt.title('Where AI helps most')
    savefig_all(base_no_ext)

def plot_stage_means(st_ai, st_no, title, base_no_ext, top_n=10):
    ma = stage_means(st_ai); mn = stage_means(st_no)
    keys = sorted(set(sorted(ma,key=ma.get,reverse=True)[:top_n] + sorted(mn,key=mn.get,reverse=True)[:top_n]),
                  key=lambda k: -(ma.get(k,0.0)+mn.get(k,0.0)))
    idx = np.arange(len(keys)); w = 0.4
    plt.figure()
    plt.bar(idx-w/2, [ma.get(k,0.0) for k in keys], width=w, label='AI-enabled')
    plt.bar(idx+w/2, [mn.get(k,0.0) for k in keys], width=w, label='No-AI')
    plt.title(title); plt.xticks(idx, keys, rotation=45, ha='right'); plt.ylabel('Mean time [a.u.]'); plt.legend()
    savefig_all(base_no_ext)

def plot_pmf_counts(loops_ai, loops_no, key, title, base_no_ext, kmax=8):
    def to_arr(lst): return np.array([d.get(key,0) for d in lst], dtype=int)
    ka, kn = to_arr(loops_ai), to_arr(loops_no)
    def pmf(v):
        c = np.bincount(np.clip(v, 0, kmax))
        if len(c) < kmax+1: c = np.pad(c, (0, kmax+1-len(c)))
        return c / max(c.sum(), 1)
    pa, pn = pmf(ka), pmf(kn)
    k = np.arange(0, kmax+1)
    plt.figure(); w=0.4
    plt.bar(k-w/2, pa, width=w, label='AI-enabled'); plt.bar(k+w/2, pn, width=w, label='No-AI')
    plt.title(title); plt.xlabel('count'); plt.ylabel('PMF'); plt.legend()
    savefig_all(base_no_ext)

def plot_zero_inflated(x_ai, x_no, title, base_no_ext):
    def split(z):
        z = np.asarray(z); p0 = float(np.mean(z==0.0)); zpos = z[z>0.0]; return p0, zpos
    p0a, xa = split(x_ai); p0n, xn = split(x_no)
    plt.figure()
    plt.vlines(0.0, 0.0, p0a, linewidth=3, label=f'AI-enabled p0={p0a:.2f}')
    plt.vlines(0.0, 0.0, p0n, linewidth=3, linestyles='dashed', label=f'No-AI p0={p0n:.2f}')
    if len(xa) > 20:
        grid = np.linspace(0, np.percentile(xa, 99.5), 600)
        plt.plot(grid, kde_silverman(xa, grid)*(1-p0a))
    if len(xn) > 20:
        grid = np.linspace(0, np.percentile(xn, 99.5), 600)
        plt.plot(grid, kde_silverman(xn, grid)*(1-p0n))
    plt.title(title + " (mass at 0 + conditional density)")
    plt.xlabel('Time (>0) [a.u.]'); plt.ylabel('Probability / Density'); plt.legend()
    savefig_all(base_no_ext)

def export_traces(cfg: ModelConfig, n=75, path=os.path.join(OUT_DATA, "traces_sample.csv")):
    def sim_trace():
        node = 1; steps = 0; max_global_loops = 2000
        total = 0.0; log = []
        while node != 13 and steps < max_global_loops:
            steps += 1; prev = node
            if node == 1:
                e = cfg.get_edge(1,2); t = gamma_sample(e.k, e.theta); total += t; log.append((prev, 2, t)); node = 2
            elif node == 2:
                if rng.random() < cfg.get_edge(2,3).p:
                    e = cfg.get_edge(2,3); t = gamma_sample(e.k, e.theta); total += t; log.append((prev, 3, t))
                    e = cfg.get_edge(3,4); t = gamma_sample(e.k, e.theta); total += t; log.append((3, 4, t)); node = 4
                else:
                    e = cfg.get_edge(2,4); t = gamma_sample(e.k, e.theta); total += t; log.append((prev, 4, t)); node = 4
            elif node == 4:
                e1a = cfg.get_edge(4,5); e1b = cfg.get_edge(5,7)
                t1a = gamma_sample(e1a.k, e1a.theta); t1b = gamma_sample(e1b.k, e1b.theta)
                e2a = cfg.get_edge(4,6); e2b = cfg.get_edge(6,7)
                t2a = gamma_sample(e2a.k, e2a.theta); t2b = gamma_sample(e2b.k, e2b.theta)
                log.append((4,5,t1a)); log.append((5,7,t1b))
                log.append((4,6,t2a)); log.append((6,7,t2b))
                total += max(t1a+t1b, t2a+t2b) if cfg.and_mode=="max" else (t1a+t1b + t2a+t2b)
                node = 7
            elif node == 7:
                if rng.random() < cfg.get_edge(7,1).p:
                    e = cfg.get_edge(7,1); t = gamma_sample(e.k, e.theta); total += t; log.append((7,1,t)); node = 1
                else:
                    e = cfg.get_edge(7,8); t = gamma_sample(e.k, e.theta); total += t; log.append((7,8,t))
                    e = cfg.get_edge(8,9); t = gamma_sample(e.k, e.theta); total += t; log.append((8,9,t)); node = 9
            elif node == 9:
                if rng.random() < cfg.get_edge(9,10).p:
                    e = cfg.get_edge(9,10); t = gamma_sample(e.k, e.theta); total += t; log.append((9,10,t)); node = 10
                else:
                    e = cfg.get_edge(9,7); t = gamma_sample(e.k, e.theta); total += t; log.append((9,7,t)); node = 7
            elif node == 10:
                e = cfg.get_edge(10,11); t = gamma_sample(e.k, e.theta); total += t; log.append((10,11,t)); node = 11
            elif node == 11:
                if rng.random() < cfg.get_edge(11,12).p:
                    e = cfg.get_edge(11,12); t = gamma_sample(e.k, e.theta); total += t; log.append((11,12,t)); node = 12
                else:
                    e = cfg.get_edge(11,10); t = gamma_sample(e.k, e.theta); total += t; log.append((11,10,t)); node = 10
            elif node == 12:
                if rng.random() < cfg.get_edge(12,13).p:
                    e = cfg.get_edge(12,13); t = gamma_sample(e.k, e.theta); total += t; log.append((12,13,t)); node = 13
                else:
                    e = cfg.get_edge(12,4); t = gamma_sample(e.k, e.theta); total += t; log.append((12,4,t)); node = 4
        return total, log

    rows = [("run","edge_from","edge_to","duration")]
    for r in range(n):
        _, log = sim_trace()
        for (i,j,t) in log:
            rows.append((r, i, j, t))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerows(rows)

def build_all_figures(tot_ai, tot_no, stages_ai, stages_no, loops_ai, loops_no):

    plot_pdf_kde(tot_ai, tot_no, "Total iteration time – PDF (KDE + hist)", "plot_total_pdf")
    plot_cdf(tot_ai, tot_no, "Total iteration time – CDF", "plot_total_cdf")
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival P(T>t)", "plot_total_survival", logy=False)
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival (log-scale)", "plot_total_survival_log", logy=True)

    plot_deadline_curve(tot_ai, tot_no, "plot_deadline_curve")
    plot_delta_cdf(tot_ai, tot_no, "plot_delta_cdf")

    plot_stage_means(stages_ai, stages_no, "Mean stage time contributions (top)", "plot_stage_means", top_n=10)

    plot_pmf_counts(loops_ai, loops_no, "review_loops", "Review loop counts (9↔7) – PMF", "plot_loops_review_pmf", kmax=8)
    plot_pmf_counts(loops_ai, loops_no, "integration_loops", "Integration retest counts (11↔10) – PMF", "plot_loops_integration_pmf", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "acceptance_returns", "Acceptance returns (12→4) – PMF", "plot_loops_acceptance_pmf", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "pivots", "Strategic pivots (7→1) – PMF", "plot_loops_pivot_pmf", kmax=5)

    z_design_ai = sum_stage(stages_ai, ["Design_Architecture","Design_UX"])
    z_design_no = sum_stage(stages_no, ["Design_Architecture","Design_UX"])
    plot_pdf_kde(z_design_ai, z_design_no, "Design stage time – PDF (KDE + hist)", "plot_design_pdf")

    z_checks_ai = sum_stage(stages_ai, ["Automated_Checks_AI"])
    z_checks_no = sum_stage(stages_no, ["Automated_Checks_AI"])
    plot_pdf_kde(z_checks_ai, z_checks_no, "Automated checks (incl. AI static) – PDF (KDE + hist)", "plot_checks_pdf")

    z_review_ai = sum_stage(stages_ai, ["Review_Rework"])
    z_review_no = sum_stage(stages_no, ["Review_Rework"])
    plot_zero_inflated(z_review_ai, z_review_no, "Review rework time", "plot_review_rework_zero_inflated")

    z_retest_ai = sum_stage(stages_ai, ["Integration_Retest"])
    z_retest_no = sum_stage(stages_no, ["Integration_Retest"])
    plot_zero_inflated(z_retest_ai, z_retest_no, "Integration retest time", "plot_integration_retest_zero_inflated")

    z_accept_ai = sum_stage(stages_ai, ["Acceptance_Rework"])
    z_accept_no = sum_stage(stages_no, ["Acceptance_Rework"])
    plot_zero_inflated(z_accept_ai, z_accept_no, "Acceptance rework time", "plot_acceptance_rework_zero_inflated")

def run_generate(n_runs: int, seed: int, and_mode: str):
    global rng
    rng = np.random.default_rng(seed)

    cfg_ai = build_config_ai(and_mode=and_mode)
    cfg_no = build_config_noai(and_mode=and_mode)

    tot_ai, stages_ai, loops_ai = simulate_many(cfg_ai, n_runs=n_runs)
    tot_no, stages_no, loops_no = simulate_many(cfg_no, n_runs=n_runs)

    build_all_figures(tot_ai, tot_no, stages_ai, stages_no, loops_ai, loops_no)

    # CSV
    save_vector_csv(os.path.join(OUT_DATA, "ai_total_time.csv"), tot_ai, col="total_time")
    save_vector_csv(os.path.join(OUT_DATA, "noai_total_time.csv"), tot_no, col="total_time")
    save_dictrows_csv(os.path.join(OUT_DATA, "stages_ai.csv"), stages_ai)
    save_dictrows_csv(os.path.join(OUT_DATA, "stages_noai.csv"), stages_no)
    save_dictrows_csv(os.path.join(OUT_DATA, "loops_ai.csv"), loops_ai)
    save_dictrows_csv(os.path.join(OUT_DATA, "loops_noai.csv"), loops_no)

    export_traces(cfg_ai, n=75, path=os.path.join(OUT_DATA,"traces_sample_ai.csv"))
    export_traces(cfg_no, n=75, path=os.path.join(OUT_DATA,"traces_sample_noai.csv"))

    def quant(x, q): return float(np.quantile(np.asarray(x), q)) if len(x)>0 else float('nan')
    def mean(x): return float(np.mean(np.asarray(x))) if len(x)>0 else float('nan')
    def pmass_zero(x):
        x=np.asarray(x); return float(np.mean(x==0.0)) if len(x)>0 else float('nan')
    summary = [
        ["scenario","N","mean_total","median_total","p90_total","p95_total"],
        ["AI-enabled", len(tot_ai), mean(tot_ai), quant(tot_ai,0.5), quant(tot_ai,0.9), quant(tot_ai,0.95)],
        ["No-AI",     len(tot_no), mean(tot_no), quant(tot_no,0.5), quant(tot_no,0.9), quant(tot_no,0.95)],
        [],
        ["metric","AI-enabled","No-AI"],
        ["Review rework: P(T=0)", pmass_zero(sum_stage(stages_ai,["Review_Rework"])), pmass_zero(sum_stage(stages_no,["Review_Rework"]))],
        ["Integration retest: P(T=0)", pmass_zero(sum_stage(stages_ai,["Integration_Retest"])), pmass_zero(sum_stage(stages_no,["Integration_Retest"]))],
        ["Acceptance rework: P(T=0)", pmass_zero(sum_stage(stages_ai,["Acceptance_Rework"])), pmass_zero(sum_stage(stages_no,["Acceptance_Rework"]))],
    ]
    with open(os.path.join(OUT_DATA,"summary_totals.csv"),"w",newline="",encoding="utf-8") as f:
        csv.writer(f).writerows(summary)

    # Provenance + manifest
    save_provenance(cfg_ai, cfg_no, n_runs=n_runs, and_mode=and_mode, seed=seed)
    build_manifest()
    print(f"[OK] Generated: {len(tot_ai)} + {len(tot_no)} samples; figures in ./{OUT_FIGS}, data in ./{OUT_DATA}")

def run_from_csv():
    # CSV
    tot_ai = read_vector_csv(os.path.join(OUT_DATA,"ai_total_time.csv"))
    tot_no = read_vector_csv(os.path.join(OUT_DATA,"noai_total_time.csv"))
    stages_ai = read_dictrows_csv(os.path.join(OUT_DATA,"stages_ai.csv"))

    path_no = os.path.join(OUT_DATA,"stages_noai.csv")
    if not os.path.exists(path_no): path_no = os.path.join(OUT_DATA,"stages_no.csv")
    stages_no = read_dictrows_csv(path_no)
    loops_ai = read_dictrows_csv(os.path.join(OUT_DATA,"loops_ai.csv"))
    loops_no = read_dictrows_csv(os.path.join(OUT_DATA,"loops_noai.csv"))

    build_all_figures(tot_ai, tot_no, stages_ai, stages_no, loops_ai, loops_no)
    build_manifest()
    print(f"[OK] Re-plotted figures from CSV into ./{OUT_FIGS}")

# ---------- CLI ----------
def main():
    p = argparse.ArgumentParser(description="GERT Monte Carlo bundle: generate data+figures or replot from CSV.")
    sub = p.add_subparsers(dest="cmd", required=False)
    g = sub.add_parser("generate", help="simulate + save CSV + build figures + manifest")
    g.add_argument("--runs", type=int, default=300_000, help="number of Monte Carlo runs (default: 300000)")
    g.add_argument("--seed", type=int, default=DEFAULT_SEED, help="RNG seed (default: 1729)")
    g.add_argument("--and-mode", choices=["serial","max"], default="serial", help="AND-join policy (default: serial)")
    sub.add_parser("from-csv", help="build figures only from existing CSV in ./data")
    args = p.parse_args()

    if args.cmd in (None, "generate"):
        run_generate(n_runs=getattr(args, "runs", 300_000),
                     seed=getattr(args, "seed", DEFAULT_SEED),
                     and_mode=getattr(args, "and_mode", "serial"))
    elif args.cmd == "from-csv":
        run_from_csv()

if __name__ == "__main__":
    main()



