# -*- coding: utf-8 -*-
# gert_sim_plots_repro.py
# Репликация рисунков из статьи + пакет доказательств воспроизводимости.
# Создаёт ВСЕ 16 рисунков (PNG + PDF), summary_totals.csv и сырые CSV с выборками.

import matplotlib
matplotlib.use("Agg")  # без GUI; важно до import pyplot
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict, Counter
import csv
import json
from pathlib import Path

# --------------------------
# Глобальные настройки
# --------------------------
OUTDIR = Path(".")                  # куда писать файлы
TIME_UNIT = "a.u."                  # подпись единиц времени
AND_MODE  = "serial"                # 'serial' (как в статье) или 'max'
N_RUNS    = 20000                   # 20k для стабильных кривых
RNG_SEED  = 42
SAVE_PDF  = True                    # кроме PNG сохранять PDF (вектор)
FIG_DPI   = 300                     # DPI для PNG

# Визуальная совместимость со старой версией: ограничить ось X на сводных
PAPER_STYLE = True
FORCE_XMAX_TOTAL = 85.0

# Целевые квантили из текста (для калибровки масштаба)
USE_TIME_CALIBRATION = True          # включить подгон масштаба под p50 AI
TARGET_AI_P50 = 9.4
TARGET_AI_P90 = 16.1  # для контроля/отчёта
TARGET_AI_P95 = 19.7
TARGET_NO_P50 = 11.9  # контроль
TARGET_NO_P90 = 23.5
TARGET_NO_P95 = 28.2

rng = np.random.default_rng(RNG_SEED)

# --------------------------
# Модель
# --------------------------
def gamma_sample(k, theta, size=None):
    return rng.gamma(shape=k, scale=theta, size=size)

class Edge:
    __slots__ = ("p", "k", "theta")
    def __init__(self, p, k, theta):
        self.p = float(p); self.k = float(k); self.theta = float(theta)

class ModelConfig:
    def __init__(self, name, and_mode="serial"):
        self.name = name
        self.and_mode = and_mode
        self.edges = {}           # (i,j) -> Edge
    def set_edge(self, i, j, p, k, theta): self.edges[(i, j)] = Edge(p, k, theta)
    def get_edge(self, i, j): return self.edges[(i, j)]

def build_config_ai(and_mode="serial"):
    c = ModelConfig("AI-enabled", and_mode)
    c.set_edge(1,2, 1.0, 1.0, 0.1)
    c.set_edge(2,3, 0.7, 2.0, 0.5)     # AI Requirements Assistant
    c.set_edge(2,4, 0.3, 2.0, 0.4)
    c.set_edge(3,4, 1.0, 2.0, 0.25)
    # параллельный дизайн
    c.set_edge(4,5, 1.0, 5.0, 0.5)
    c.set_edge(5,7, 1.0, 2.0, 0.15)
    c.set_edge(4,6, 1.0, 4.0, 0.5)
    c.set_edge(6,7, 1.0, 2.0, 0.15)
    # pivot
    c.set_edge(7,1, 0.02, 4.0, 0.75)
    # AI static analysis + build
    c.set_edge(7,8, 0.98, 3.0, 0.20)
    c.set_edge(8,9, 1.0, 2.0, 0.10)
    # ревью
    c.set_edge(9,10, 0.80, 3.0, 0.167)
    c.set_edge(9,7,  0.20, 3.0, 0.25)
    # интеграция и валидация
    c.set_edge(10,11, 1.0, 2.0, 0.20)
    c.set_edge(11,12, 0.85, 2.0, 0.15)
    c.set_edge(11,10, 0.15, 2.0, 0.30)
    # приёмка
    c.set_edge(12,13, 0.90, 1.5, 0.133)
    c.set_edge(12,4,  0.10, 3.0, 0.50)
    return c

def build_config_noai(and_mode="serial"):
    c = ModelConfig("No-AI", and_mode)
    c.set_edge(1,2, 1.0, 1.0, 0.1)
    c.set_edge(2,3, 0.0, 2.0, 0.5)
    c.set_edge(2,4, 1.0, 2.0, 0.5)
    c.set_edge(3,4, 1.0, 2.0, 0.25)
    c.set_edge(4,5, 1.0, 5.0, 0.6)
    c.set_edge(5,7, 1.0, 2.0, 0.2)
    c.set_edge(4,6, 1.0, 4.0, 0.6)
    c.set_edge(6,7, 1.0, 2.0, 0.2)
    c.set_edge(7,1, 0.03, 4.0, 0.75)
    c.set_edge(7,8, 0.97, 3.0, 0.233)
    c.set_edge(8,9, 1.0, 2.0, 0.12)
    c.set_edge(9,10, 0.60, 3.0, 0.20)
    c.set_edge(9,7,  0.40, 3.0, 0.25)
    c.set_edge(10,11, 1.0, 2.0, 0.22)
    c.set_edge(11,12, 0.75, 2.0, 0.20)
    c.set_edge(11,10, 0.25, 2.0, 0.35)
    c.set_edge(12,13, 0.85, 1.5, 0.167)
    c.set_edge(12,4,  0.15, 3.0, 0.60)
    return c

def clone_cfg(cfg: ModelConfig):
    c = ModelConfig(cfg.name, cfg.and_mode)
    for (i,j), e in cfg.edges.items():
        c.set_edge(i, j, e.p, e.k, e.theta)
    return c

def scale_thetas(cfg: ModelConfig, factor: float):
    for e in cfg.edges.values():
        e.theta *= factor

# --------------------------
# Симуляция
# --------------------------
def simulate_once(cfg: ModelConfig, max_global_loops=2000):
    total_time = 0.0
    per_stage = defaultdict(float)
    loop_counts = Counter({"review_loops":0, "integration_loops":0, "acceptance_returns":0, "pivots":0})

    node = 1
    steps = 0
    while node != 13 and steps < max_global_loops:
        steps += 1
        if node == 1:
            t = gamma_sample(cfg.get_edge(1,2).k, cfg.get_edge(1,2).theta)
            total_time += t; per_stage["Requirements"] += t; node = 2
        elif node == 2:
            if rng.random() < cfg.get_edge(2,3).p:
                t = gamma_sample(cfg.get_edge(2,3).k, cfg.get_edge(2,3).theta)
                total_time += t; per_stage["Requirements"] += t
                t = gamma_sample(cfg.get_edge(3,4).k, cfg.get_edge(3,4).theta)
                total_time += t; per_stage["Requirements"] += t; node = 4
            else:
                t = gamma_sample(cfg.get_edge(2,4).k, cfg.get_edge(2,4).theta)
                total_time += t; per_stage["Requirements"] += t; node = 4
        elif node == 4:
            t1 = gamma_sample(cfg.get_edge(4,5).k, cfg.get_edge(4,5).theta) + \
                 gamma_sample(cfg.get_edge(5,7).k, cfg.get_edge(5,7).theta)
            t2 = gamma_sample(cfg.get_edge(4,6).k, cfg.get_edge(4,6).theta) + \
                 gamma_sample(cfg.get_edge(6,7).k, cfg.get_edge(6,7).theta)
            per_stage["Design_Architecture"] += t1
            per_stage["Design_UX"] += t2
            if cfg.and_mode == "max":
                total_time += max(t1, t2)
            else:
                total_time += (t1 + t2)
            node = 7
        elif node == 7:
            if rng.random() < cfg.get_edge(7,1).p:
                t = gamma_sample(cfg.get_edge(7,1).k, cfg.get_edge(7,1).theta)
                total_time += t; per_stage["Pivot"] += t; loop_counts["pivots"] += 1; node = 1
            else:
                t = gamma_sample(cfg.get_edge(7,8).k, cfg.get_edge(7,8).theta)
                total_time += t; per_stage["Automated_Checks_AI"] += t
                t = gamma_sample(cfg.get_edge(8,9).k, cfg.get_edge(8,9).theta)
                total_time += t; per_stage["Automated_Checks_AI"] += t; node = 9
        elif node == 9:
            if rng.random() < cfg.get_edge(9,10).p:
                t = gamma_sample(cfg.get_edge(9,10).k, cfg.get_edge(9,10).theta)
                total_time += t; per_stage["Review_Pass"] += t; node = 10
            else:
                t = gamma_sample(cfg.get_edge(9,7).k, cfg.get_edge(9,7).theta)
                total_time += t; per_stage["Review_Rework"] += t; loop_counts["review_loops"] += 1; node = 7
        elif node == 10:
            t = gamma_sample(cfg.get_edge(10,11).k, cfg.get_edge(10,11).theta)
            total_time += t; per_stage["Integration"] += t; node = 11
        elif node == 11:
            if rng.random() < cfg.get_edge(11,12).p:
                t = gamma_sample(cfg.get_edge(11,12).k, cfg.get_edge(11,12).theta)
                total_time += t; per_stage["Validation_Pass"] += t; node = 12
            else:
                t = gamma_sample(cfg.get_edge(11,10).k, cfg.get_edge(11,10).theta)
                total_time += t; per_stage["Integration_Retest"] += t; loop_counts["integration_loops"] += 1; node = 10
        elif node == 12:
            if rng.random() < cfg.get_edge(12,13).p:
                t = gamma_sample(cfg.get_edge(12,13).k, cfg.get_edge(12,13).theta)
                total_time += t; per_stage["Acceptance_Pass"] += t; node = 13
            else:
                t = gamma_sample(cfg.get_edge(12,4).k, cfg.get_edge(12,4).theta)
                total_time += t; per_stage["Acceptance_Rework"] += t; loop_counts["acceptance_returns"] += 1; node = 4

    if node != 13:
        return None
    return total_time, per_stage, loop_counts

def simulate_many(cfg, n_runs=N_RUNS):
    totals=[]; stages=[]; loops=[]
    for _ in range(n_runs):
        r = simulate_once(cfg)
        if r is None: continue
        t, s, l = r
        totals.append(t); stages.append(s); loops.append(l)
    return np.array(totals), stages, loops

# --------------------------
# Утилиты и плоттеры
# --------------------------
def quant(x, q): x = np.asarray(x); return float(np.quantile(x, q)) if len(x)>0 else float('nan')
def mean(x): x = np.asarray(x); return float(np.mean(x)) if len(x)>0 else float('nan')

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
    if n == 0:
        return np.zeros_like(grid)
    std = np.std(x, ddof=1) if n > 1 else 0.0
    iqr = np.subtract(*np.quantile(x, [0.75, 0.25])) if n > 1 else 0.0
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
        ax.text(v, y_at, f'{pref}p{int(q*100)}={v:.1f}', rotation=90,
                va='bottom', ha='right', fontsize=8)

def _xlabel(ax, base="Time"):
    ax.set_xlabel(f"{base} [{TIME_UNIT}]")

def _save(fig, filename):
    png = OUTDIR / filename
    fig.tight_layout()
    fig.savefig(png, dpi=FIG_DPI)
    if SAVE_PDF:
        fig.savefig(OUTDIR / (png.stem + ".pdf"))
    plt.close(fig)
    print(f"[saved] {png}")

def plot_pdf_kde(x_ai, x_no, title, filename, xmax=None):
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(x_all.min(), x_all.max(), 800)
    b = fd_bins(x_all)
    fig, ax = plt.subplots()
    ax.hist(x_ai, bins=b, density=True, alpha=0.12, label='AI-enabled')
    ax.hist(x_no, bins=b, density=True, alpha=0.12, label='No-AI')
    ax.plot(grid, kde_silverman(x_ai, grid), label='AI-enabled (KDE)')
    ax.plot(grid, kde_silverman(x_no, grid), label='No-AI (KDE)')
    ax.set_title(title); _xlabel(ax, "Time"); ax.set_ylabel('Density'); ax.legend()
    if xmax is not None: ax.set_xlim(left=0, right=xmax)
    _save(fig, filename)

def plot_cdf(x_ai, x_no, title, filename, with_percentiles=True, xmax=None):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    fig, ax = plt.subplots()
    ax.plot(xa, ya, label='AI-enabled'); ax.plot(xb, yb, label='No-AI')
    if with_percentiles:
        add_percentile_lines(ax, x_ai, [0.5, 0.9, 0.95], y_at=0.02, pref='AI ')
        add_percentile_lines(ax, x_no, [0.5, 0.9, 0.95], y_at=0.15, pref='No ')
    ax.set_title(title); _xlabel(ax, "Time"); ax.set_ylabel('CDF'); ax.legend()
    if xmax is not None: ax.set_xlim(left=0, right=xmax)
    _save(fig, filename)

def plot_survival(x_ai, x_no, title, filename, logy=False, xmax=None):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    fig, ax = plt.subplots()
    if logy:
        ax.semilogy(xa, 1-ya, label='AI-enabled'); ax.semilogy(xb, 1-yb, label='No-AI')
        ax.set_ylabel('P(T>t) (log-scale)')
    else:
        ax.plot(xa, 1-ya, label='AI-enabled'); ax.plot(xb, 1-yb, label='No-AI')
        ax.set_ylabel('P(T>t)')
    ax.set_title(title); _xlabel(ax, "Time"); ax.legend()
    if xmax is not None: ax.set_xlim(left=0, right=xmax)
    _save(fig, filename)

def stage_means(list_of_dicts):
    acc=defaultdict(float); n=len(list_of_dicts)
    for d in list_of_dicts:
        for k,v in d.items(): acc[k]+=v
    return {k: (acc[k]/n if n>0 else 0.0) for k in acc}

def plot_stage_means(st_ai, st_no, title, filename, top_n=10):
    ma = stage_means(st_ai); mn = stage_means(st_no)
    keys = sorted(set(sorted(ma,key=ma.get,reverse=True)[:top_n] +
                      sorted(mn,key=mn.get,reverse=True)[:top_n]),
                  key=lambda k: -(ma.get(k,0.0)+mn.get(k,0.0)))
    idx = np.arange(len(keys)); w = 0.4
    fig, ax = plt.subplots()
    ax.bar(idx-w/2, [ma.get(k,0.0) for k in keys], width=w, label='AI-enabled')
    ax.bar(idx+w/2, [mn.get(k,0.0) for k in keys], width=w, label='No-AI')
    ax.set_title(title); ax.set_xticks(idx, keys, rotation=45, ha='right'); ax.set_ylabel('Mean time')
    ax.legend()
    _save(fig, filename)

def plot_pmf_counts(loops_ai, loops_no, key, title, filename, kmax=8):
    def to_arr(lst): return np.array([d.get(key,0) for d in lst], dtype=int)
    ka, kn = to_arr(loops_ai), to_arr(loops_no)
    def pmf(v):
        c = np.bincount(np.clip(v, 0, kmax))
        if len(c) < kmax+1: c = np.pad(c, (0, kmax+1-len(c)))
        return c / max(c.sum(), 1)
    pa, pn = pmf(ka), pmf(kn)
    k = np.arange(0, kmax+1)
    fig, ax = plt.subplots()
    w=0.4
    ax.bar(k-w/2, pa, width=w, label='AI-enabled')
    ax.bar(k+w/2, pn, width=w, label='No-AI')
    ax.set_title(title); ax.set_xlabel('count'); ax.set_ylabel('PMF'); ax.legend()
    _save(fig, filename)

def sum_stage(list_of_dicts, keys):
    return np.array([sum(d.get(k,0.0) for k in keys) for d in list_of_dicts], dtype=float)

def plot_zero_inflated(x_ai, x_no, title, filename):
    def split(z):
        z = np.asarray(z); p0 = float(np.mean(z==0.0)); zpos = z[z>0.0]; return p0, zpos
    p0a, xa = split(x_ai); p0n, xn = split(x_no)
    fig, ax = plt.subplots()
    ax.vlines(0.0, 0.0, p0a, linewidth=3, label=f'AI-enabled p0={p0a:.2f}')
    ax.vlines(0.0, 0.0, p0n, linewidth=3, linestyles='dashed', label=f'No-AI p0={p0n:.2f}')
    if len(xa) > 20:
        grid = np.linspace(0, np.percentile(xa, 99.5), 600)
        ax.plot(grid, kde_silverman(xa, grid)*(1-p0a))
    if len(xn) > 20:
        grid = np.linspace(0, np.percentile(xn, 99.5), 600)
        ax.plot(grid, kde_silverman(xn, grid)*(1-p0n))
    ax.set_title(title + " (mass at 0 + conditional density)")
    _xlabel(ax, "Time (>0)"); ax.set_ylabel('Probability / Density'); ax.legend()
    _save(fig, filename)

def basic_quantiles(arr):
    return quant(arr, 0.5), quant(arr, 0.9), quant(arr, 0.95)

def calibrate_by_median(cfg_ai, cfg_no, target_ai_p50=TARGET_AI_P50):
    """ Масштабирует ВСЕ theta линейно так, чтобы медиана AI ≈ target_ai_p50. """
    tmp_ai = clone_cfg(cfg_ai)
    # пробная симуляция на малом N
    totals, _, _ = simulate_many(tmp_ai, n_runs=4000)
    med = quant(totals, 0.5)
    s = target_ai_p50 / max(med, 1e-9)
    res_ai = clone_cfg(cfg_ai); res_no = clone_cfg(cfg_no)
    scale_thetas(res_ai, s); scale_thetas(res_no, s)
    return res_ai, res_no, s

# --------------------------
# Сохранение «сырых» данных
# --------------------------
def write_vector_csv(path: Path, values):
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["value"])
        for v in values: w.writerow([float(v)])

def write_loops_csv(path: Path, loops_list):
    # список Counter -> csv с колонками
    keys = ["review_loops","integration_loops","acceptance_returns","pivots"]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for d in loops_list:
            w.writerow([int(d.get(k,0)) for k in keys])

def write_stages_csv(path: Path, stages_list):
    # собрать все ключи стадий
    all_keys = set()
    for d in stages_list: all_keys.update(d.keys())
    keys = sorted(all_keys)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(keys)
        for d in stages_list:
            w.writerow([float(d.get(k,0.0)) for k in keys])
def plot_deadline_curve(x_ai, x_no, filename):
    """Кривая досягнення дедлайну: D по оси X, P(T ≤ D) по оси Y."""
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(np.percentile(x_all, 5), np.percentile(x_all, 99), 150)
    F_ai = np.searchsorted(np.sort(x_ai), grid, side='right') / len(x_ai)
    F_no = np.searchsorted(np.sort(x_no), grid, side='right') / len(x_no)

    fig, ax = plt.subplots()
    ax.plot(grid, F_ai, label='AI-enabled')
    ax.plot(grid, F_no, label='No-AI')
    ax.set_title('Deadline attainment curve')
    ax.set_ylabel('P(T ≤ D)')
    ax.set_xlabel(f'Deadline D [{TIME_UNIT}]')
    ax.legend()
    _save(fig, filename)


def plot_delta_cdf(x_ai, x_no, filename):
    """ΔCDF(D) = F_AI(D) − F_NoAI(D): где ИИ даёт наибольший выигрыш по времени."""
    x = np.linspace(min(np.min(x_ai), np.min(x_no)),
                    max(np.max(x_ai), np.max(x_no)), 400)
    F_ai = np.searchsorted(np.sort(x_ai), x, side='right') / len(x_ai)
    F_no = np.searchsorted(np.sort(x_no), x, side='right') / len(x_no)

    fig, ax = plt.subplots()
    ax.plot(x, F_ai - F_no)
    ax.axhline(0.0, linestyle='--')
    ax.set_title('Where AI helps most')
    ax.set_ylabel('ΔCDF (AI − No-AI)')
    ax.set_xlabel(f'Time [{TIME_UNIT}]')
    _save(fig, filename)

# --------------------------
# Главный запуск
# --------------------------
if __name__ == "__main__":
    OUTDIR.mkdir(parents=True, exist_ok=True)
    print(f"[info] RNG_SEED={RNG_SEED}, AND_MODE={AND_MODE}, N_RUNS={N_RUNS}")

    cfg_ai = build_config_ai(and_mode=AND_MODE)
    cfg_no = build_config_noai(and_mode=AND_MODE)

    scale_factor = 1.0
    if USE_TIME_CALIBRATION:
        cfg_ai, cfg_no, scale_factor = calibrate_by_median(cfg_ai, cfg_no, TARGET_AI_P50)
        print(f"[info] applied time-scale factor: {scale_factor:.4f} (theta × s)")

    # Основная симуляция
    tot_ai, stages_ai, loops_ai = simulate_many(cfg_ai, n_runs=N_RUNS)
    tot_no, stages_no, loops_no = simulate_many(cfg_no, n_runs=N_RUNS)

    # Сохранить «сырые» данные (доказательство наличия исходных данных)
    write_vector_csv(OUTDIR/"totals_ai.csv", tot_ai)
    write_vector_csv(OUTDIR/"totals_noai.csv", tot_no)
    write_loops_csv(OUTDIR/"loops_ai.csv", loops_ai)
    write_loops_csv(OUTDIR/"loops_noai.csv", loops_no)
    write_stages_csv(OUTDIR/"stages_ai.csv", stages_ai)
    write_stages_csv(OUTDIR/"stages_noai.csv", stages_no)
    print("[info] raw CSV saved (totals, loops, stages).")

    # Рисунки (16 шт.)
    xmax_total = FORCE_XMAX_TOTAL if PAPER_STYLE else None
    plot_pdf_kde(tot_ai, tot_no, "Total iteration time – PDF (KDE + hist)",
                 "plot_total_pdf.png", xmax=xmax_total)
    plot_cdf(tot_ai, tot_no, "Total iteration time – CDF",
             "plot_total_cdf.png", xmax=xmax_total)
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival P(T>t)",
                  "plot_total_survival.png", logy=False, xmax=xmax_total)
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival (log-scale)",
                  "plot_total_survival_log.png", logy=True, xmax=xmax_total)

    plot_deadline_curve(tot_ai, tot_no, "plot_deadline_curve.png")
    plot_delta_cdf(tot_ai, tot_no, "plot_delta_cdf.png")

    plot_stage_means(stages_ai, stages_no, "Mean stage time contributions (top)",
                     "plot_stage_means.png", top_n=10)

    plot_pmf_counts(loops_ai, loops_no, "review_loops",
                    "Review loop counts (9↔7) – PMF", "plot_loops_review_pmf.png", kmax=8)
    plot_pmf_counts(loops_ai, loops_no, "integration_loops",
                    "Integration retest counts (11↔10) – PMF", "plot_loops_integration_pmf.png", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "acceptance_returns",
                    "Acceptance returns (12→4) – PMF", "plot_loops_acceptance_pmf.png", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "pivots",
                    "Strategic pivots (7→1) – PMF", "plot_loops_pivot_pmf.png", kmax=5)

    z_design_ai  = sum_stage(stages_ai, ["Design_Architecture","Design_UX"])
    z_design_no  = sum_stage(stages_no, ["Design_Architecture","Design_UX"])
    plot_pdf_kde(z_design_ai, z_design_no, "Design stage time – PDF (KDE + hist)",
                 "plot_design_pdf.png")

    z_checks_ai  = sum_stage(stages_ai, ["Automated_Checks_AI"])
    z_checks_no  = sum_stage(stages_no, ["Automated_Checks_AI"])
    plot_pdf_kde(z_checks_ai, z_checks_no, "Automated checks (incl. AI static) – PDF (KDE + hist)",
                 "plot_checks_pdf.png")

    z_review_ai  = sum_stage(stages_ai, ["Review_Rework"])
    z_review_no  = sum_stage(stages_no, ["Review_Rework"])
    plot_zero_inflated(z_review_ai, z_review_no, "Review rework time",
                       "plot_review_rework_zero_inflated.png")

    z_retest_ai  = sum_stage(stages_ai, ["Integration_Retest"])
    z_retest_no  = sum_stage(stages_no, ["Integration_Retest"])
    plot_zero_inflated(z_retest_ai, z_retest_no, "Integration retest time",
                       "plot_integration_retest_zero_inflated.png")

    z_accept_ai  = sum_stage(stages_ai, ["Acceptance_Rework"])
    z_accept_no  = sum_stage(stages_no, ["Acceptance_Rework"])
    plot_zero_inflated(z_accept_ai, z_accept_no, "Acceptance rework time",
                       "plot_acceptance_rework_zero_inflated.png")

    # Итоговая сводка
    ai_p50, ai_p90, ai_p95 = basic_quantiles(tot_ai)
    no_p50, no_p90, no_p95 = basic_quantiles(tot_no)

    summary = [
        ["scenario","N","mean_total","median_total","p90_total","p95_total"],
        ["AI-enabled", len(tot_ai), mean(tot_ai), ai_p50, ai_p90, ai_p95],
        ["No-AI",     len(tot_no), mean(tot_no), no_p50, no_p90, no_p95],
        [],
        ["targets_from_paper","AI_p50=9.4","AI_p90=16.1","AI_p95=19.7",
                               "No_p50=11.9","No_p90=23.5","No_p95=28.2"],
        [],
        ["note","time_scale_factor", scale_factor],
    ]
    with (OUTDIR/"summary_totals.csv").open("w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(summary)

    print("[done] plots + csv saved.")
    print(f"[check] AI  : p50={ai_p50:.2f}, p90={ai_p90:.2f}, p95={ai_p95:.2f}")
    print(f"[check] NoAI: p50={no_p50:.2f}, p90={no_p90:.2f}, p95={no_p95:.2f}")
