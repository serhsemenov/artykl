# gert_sim_plots.py
# Monte Carlo дослідження GERT-моделі: порівняння AI-enabled vs No-AI
# Будує PDF (KDE+гістограма), CDF, survival (+log), PMF лічильників циклів,
# zero-inflated стадії, криву досягнення дедлайну, ΔCDF.
# Усі графіки — один рисунок на фігуру, без seaborn, без явних кольорів.

import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict, Counter
import csv

rng = np.random.default_rng(42)

# --------------------------
# Допоміжні функції вибірок
# --------------------------
def gamma_sample(k, theta, size=None):
    # numpy.gamma(shape=k, scale=theta)
    return rng.gamma(shape=k, scale=theta, size=size)

class Edge:
    __slots__ = ("p", "k", "theta")
    def __init__(self, p, k, theta):
        self.p = float(p); self.k = float(k); self.theta = float(theta)

class ModelConfig:
    def __init__(self, name, and_mode="serial"):
        self.name = name
        self.and_mode = and_mode  # 'serial' (апроксимація з паперу) або 'max' (істинний AND-join)
        self.edges = {}           # ключ: (i,j) -> Edge
    def set_edge(self, i, j, p, k, theta): self.edges[(i, j)] = Edge(p, k, theta)
    def get_edge(self, i, j): return self.edges[(i, j)]

# --------------------------
# Параметризація сценаріїв
# --------------------------
def build_config_ai(and_mode="serial"):
    c = ModelConfig("AI-enabled", and_mode)
    c.set_edge(1,2, 1.0, 1.0, 0.1)
    c.set_edge(2,3, 0.7, 2.0, 0.5)     # AI Requirements Assistant
    c.set_edge(2,4, 0.3, 2.0, 0.4)
    c.set_edge(3,4, 1.0, 2.0, 0.25)
    # дизайн паралельно
    c.set_edge(4,5, 1.0, 5.0, 0.5)
    c.set_edge(5,7, 1.0, 2.0, 0.15)
    c.set_edge(4,6, 1.0, 4.0, 0.5)
    c.set_edge(6,7, 1.0, 2.0, 0.15)
    # pivot
    c.set_edge(7,1, 0.02, 4.0, 0.75)
    # AI static analysis + build
    c.set_edge(7,8, 0.98, 3.0, 0.20)
    c.set_edge(8,9, 1.0, 2.0, 0.10)
    # ревʼю
    c.set_edge(9,10, 0.80, 3.0, 0.167)
    c.set_edge(9,7,  0.20, 3.0, 0.25)
    # інтеграція і валідація
    c.set_edge(10,11, 1.0, 2.0, 0.20)
    c.set_edge(11,12, 0.85, 2.0, 0.15)
    c.set_edge(11,10, 0.15, 2.0, 0.30)
    # приймання
    c.set_edge(12,13, 0.90, 1.5, 0.133)
    c.set_edge(12,4,  0.10, 3.0, 0.50)
    return c

def build_config_noai(and_mode="serial"):
    c = ModelConfig("No-AI", and_mode)
    c.set_edge(1,2, 1.0, 1.0, 0.1)
    c.set_edge(2,3, 0.0, 2.0, 0.5)     # шлях AI вимкнено
    c.set_edge(2,4, 1.0, 2.0, 0.5)
    c.set_edge(3,4, 1.0, 2.0, 0.25)
    c.set_edge(4,5, 1.0, 5.0, 0.6)
    c.set_edge(5,7, 1.0, 2.0, 0.2)
    c.set_edge(4,6, 1.0, 4.0, 0.6)
    c.set_edge(6,7, 1.0, 2.0, 0.2)
    c.set_edge(7,1, 0.03, 4.0, 0.75)   # трохи більший ризик pivot
    c.set_edge(7,8, 0.97, 3.0, 0.233)  # довше без AI static
    c.set_edge(8,9, 1.0, 2.0, 0.12)
    c.set_edge(9,10, 0.60, 3.0, 0.20)  # нижчий pass
    c.set_edge(9,7,  0.40, 3.0, 0.25)
    c.set_edge(10,11, 1.0, 2.0, 0.22)
    c.set_edge(11,12, 0.75, 2.0, 0.20)
    c.set_edge(11,10, 0.25, 2.0, 0.35)
    c.set_edge(12,13, 0.85, 1.5, 0.167)
    c.set_edge(12,4,  0.15, 3.0, 0.60)
    return c

# --------------------------
# Симуляція проходу мережі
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
            t = gamma_sample(cfg.get_edge(1,2).k, cfg.get_edge(1,2).theta); total_time += t; per_stage["Requirements"] += t; node = 2
        elif node == 2:
            if rng.random() < cfg.get_edge(2,3).p:
                t = gamma_sample(cfg.get_edge(2,3).k, cfg.get_edge(2,3).theta); total_time += t; per_stage["Requirements"] += t
                t = gamma_sample(cfg.get_edge(3,4).k, cfg.get_edge(3,4).theta); total_time += t; per_stage["Requirements"] += t; node = 4
            else:
                t = gamma_sample(cfg.get_edge(2,4).k, cfg.get_edge(2,4).theta); total_time += t; per_stage["Requirements"] += t; node = 4
        elif node == 4:
            # дві паралельні гілки: 4→5→7 та 4→6→7
            t1 = gamma_sample(cfg.get_edge(4,5).k, cfg.get_edge(4,5).theta) + gamma_sample(cfg.get_edge(5,7).k, cfg.get_edge(5,7).theta)
            t2 = gamma_sample(cfg.get_edge(4,6).k, cfg.get_edge(4,6).theta) + gamma_sample(cfg.get_edge(6,7).k, cfg.get_edge(6,7).theta)
            per_stage["Design_Architecture"] += t1
            per_stage["Design_UX"] += t2
            if cfg.and_mode == "max":
                total_time += max(t1, t2)
            else:
                total_time += (t1 + t2)  # серіалізована апроксимація (консервативно)
            node = 7
        elif node == 7:
            if rng.random() < cfg.get_edge(7,1).p:
                t = gamma_sample(cfg.get_edge(7,1).k, cfg.get_edge(7,1).theta); total_time += t; per_stage["Pivot"] += t; loop_counts["pivots"] += 1; node = 1
            else:
                t = gamma_sample(cfg.get_edge(7,8).k, cfg.get_edge(7,8).theta); total_time += t; per_stage["Automated_Checks_AI"] += t
                t = gamma_sample(cfg.get_edge(8,9).k, cfg.get_edge(8,9).theta); total_time += t; per_stage["Automated_Checks_AI"] += t; node = 9
        elif node == 9:
            if rng.random() < cfg.get_edge(9,10).p:
                t = gamma_sample(cfg.get_edge(9,10).k, cfg.get_edge(9,10).theta); total_time += t; per_stage["Review_Pass"] += t; node = 10
            else:
                t = gamma_sample(cfg.get_edge(9,7).k, cfg.get_edge(9,7).theta); total_time += t; per_stage["Review_Rework"] += t; loop_counts["review_loops"] += 1; node = 7
        elif node == 10:
            t = gamma_sample(cfg.get_edge(10,11).k, cfg.get_edge(10,11).theta); total_time += t; per_stage["Integration"] += t; node = 11
        elif node == 11:
            if rng.random() < cfg.get_edge(11,12).p:
                t = gamma_sample(cfg.get_edge(11,12).k, cfg.get_edge(11,12).theta); total_time += t; per_stage["Validation_Pass"] += t; node = 12
            else:
                t = gamma_sample(cfg.get_edge(11,10).k, cfg.get_edge(11,10).theta); total_time += t; per_stage["Integration_Retest"] += t; loop_counts["integration_loops"] += 1; node = 10
        elif node == 12:
            if rng.random() < cfg.get_edge(12,13).p:
                t = gamma_sample(cfg.get_edge(12,13).k, cfg.get_edge(12,13).theta); total_time += t; per_stage["Acceptance_Pass"] += t; node = 13
            else:
                t = gamma_sample(cfg.get_edge(12,4).k, cfg.get_edge(12,4).theta); total_time += t; per_stage["Acceptance_Rework"] += t; loop_counts["acceptance_returns"] += 1; node = 4

    if node != 13:
        return None
    return total_time, per_stage, loop_counts

def simulate_many(cfg, n_runs=20000):
    totals=[]; stages=[]; loops=[]
    for _ in range(n_runs):
        r = simulate_once(cfg)
        if r is None: continue
        t, s, l = r
        totals.append(t); stages.append(s); loops.append(l)
    return np.array(totals), stages, loops

# --------------------------
# Обчислювальні/графічні утиліти
# --------------------------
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
    # власна Gaussian KDE (Silverman’s rule of thumb)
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
        ax.text(v, y_at, f'{pref}p{int(q*100)}={v:.1f}', rotation=90, va='bottom', ha='right', fontsize=8)

# --------------------------
# Плоттери
# --------------------------
def plot_pdf_kde(x_ai, x_no, title, filename):
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(x_all.min(), x_all.max(), 800)
    # фон-гістограми з розумними бінами
    b = fd_bins(x_all)
    plt.figure()
    plt.hist(x_ai, bins=b, density=True, alpha=0.12, label='AI-enabled')
    plt.hist(x_no, bins=b, density=True, alpha=0.12, label='No-AI')
    # KDE криві
    plt.plot(grid, kde_silverman(x_ai, grid), label='AI-enabled (KDE)')
    plt.plot(grid, kde_silverman(x_no, grid), label='No-AI (KDE)')
    plt.title(title); plt.xlabel('Time, a.u.'); plt.ylabel('Density'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def plot_cdf(x_ai, x_no, title, filename, with_percentiles=True):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    fig = plt.figure()
    ax = plt.gca()
    ax.plot(xa, ya, label='AI-enabled')
    ax.plot(xb, yb, label='No-AI')
    if with_percentiles:
        add_percentile_lines(ax, x_ai, [0.5, 0.9, 0.95], y_at=0.02, pref='AI ')
        add_percentile_lines(ax, x_no, [0.5, 0.9, 0.95], y_at=0.15, pref='No ')
    ax.set_title(title); ax.set_xlabel('Time, a.u.'); ax.set_ylabel('CDF'); ax.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close(fig)

def plot_survival(x_ai, x_no, title, filename, logy=False):
    xa, ya = ecdf(x_ai); xb, yb = ecdf(x_no)
    plt.figure()
    if logy:
        plt.semilogy(xa, 1-ya, label='AI-enabled')
        plt.semilogy(xb, 1-yb, label='No-AI')
        plt.ylabel('P(T>t) (log-scale)')
    else:
        plt.plot(xa, 1-ya, label='AI-enabled')
        plt.plot(xb, 1-yb, label='No-AI')
        plt.ylabel('P(T>t)')
    plt.title(title); plt.xlabel('Time, a.u.'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def stage_means(list_of_dicts):
    acc=defaultdict(float); n=len(list_of_dicts)
    for d in list_of_dicts:
        for k,v in d.items(): acc[k]+=v
    return {k: (acc[k]/n if n>0 else 0.0) for k in acc}

def plot_stage_means(st_ai, st_no, title, filename, top_n=10):
    ma = stage_means(st_ai); mn = stage_means(st_no)
    keys = sorted(set(sorted(ma,key=ma.get,reverse=True)[:top_n] + sorted(mn,key=mn.get,reverse=True)[:top_n]),
                  key=lambda k: -(ma.get(k,0.0)+mn.get(k,0.0)))
    idx = np.arange(len(keys)); w = 0.4
    plt.figure()
    plt.bar(idx-w/2, [ma.get(k,0.0) for k in keys], width=w, label='AI-enabled')
    plt.bar(idx+w/2, [mn.get(k,0.0) for k in keys], width=w, label='No-AI')
    plt.title(title); plt.xticks(idx, keys, rotation=45, ha='right'); plt.ylabel('Mean time'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def plot_pmf_counts(loops_ai, loops_no, key, title, filename, kmax=8):
    def to_arr(lst): return np.array([d.get(key,0) for d in lst], dtype=int)
    ka, kn = to_arr(loops_ai), to_arr(loops_no)
    def pmf(v):
        c = np.bincount(np.clip(v, 0, kmax))
        if len(c) < kmax+1: c = np.pad(c, (0, kmax+1-len(c)))
        return c / max(c.sum(), 1)
    pa, pn = pmf(ka), pmf(kn)
    k = np.arange(0, kmax+1)
    plt.figure()
    w=0.4
    plt.bar(k-w/2, pa, width=w, label='AI-enabled')
    plt.bar(k+w/2, pn, width=w, label='No-AI')
    plt.title(title); plt.xlabel('count'); plt.ylabel('PMF'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def sum_stage(list_of_dicts, keys):
    return np.array([sum(d.get(k,0.0) for k in keys) for d in list_of_dicts], dtype=float)

def plot_zero_inflated(x_ai, x_no, title, filename):
    # маса в нулі + умовна щільність для t>0
    def split(z):
        z = np.asarray(z)
        p0 = float(np.mean(z==0.0))
        zpos = z[z>0.0]
        return p0, zpos
    p0a, xa = split(x_ai); p0n, xn = split(x_no)
    plt.figure()
    # маса в нулі (дві «палиці» різних стилів)
    plt.vlines(0.0, 0.0, p0a, linewidth=3, label=f'AI-enabled p0={p0a:.2f}')
    plt.vlines(0.0, 0.0, p0n, linewidth=3, linestyles='dashed', label=f'No-AI p0={p0n:.2f}')
    # умовні KDE, зважені на (1-p0)
    if len(xa) > 20:
        grid = np.linspace(0, np.percentile(xa, 99.5), 600)
        plt.plot(grid, kde_silverman(xa, grid)*(1-p0a))
    if len(xn) > 20:
        grid = np.linspace(0, np.percentile(xn, 99.5), 600)
        plt.plot(grid, kde_silverman(xn, grid)*(1-p0n))
    plt.title(title + " (mass at 0 + conditional density)")
    plt.xlabel('Time (>0), a.u.'); plt.ylabel('Probability / Density'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def plot_deadline_curve(x_ai, x_no, filename):
    x_all = np.r_[x_ai, x_no]
    grid = np.linspace(np.percentile(x_all, 5), np.percentile(x_all, 99), 150)
    Fa = np.searchsorted(np.sort(x_ai), grid, side='right')/len(x_ai)
    Fn = np.searchsorted(np.sort(x_no), grid, side='right')/len(x_no)
    plt.figure()
    plt.plot(grid, Fa, label='AI-enabled')
    plt.plot(grid, Fn, label='No-AI')
    plt.xlabel('Deadline D, a.u.'); plt.ylabel('P(T ≤ D)'); plt.title('Deadline attainment curve'); plt.legend(); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

def plot_delta_cdf(x_ai, x_no, filename):
    x = np.linspace(min(np.min(x_ai), np.min(x_no)), max(np.max(x_ai), np.max(x_no)), 400)
    Fai = np.searchsorted(np.sort(x_ai), x, side='right')/len(x_ai)
    Fno = np.searchsorted(np.sort(x_no), x, side='right')/len(x_no)
    plt.figure()
    plt.plot(x, Fai - Fno)
    plt.axhline(0.0, linestyle='--')
    plt.xlabel('Time, a.u.'); plt.ylabel('ΔCDF (AI − No-AI)'); plt.title('Where AI helps most'); plt.tight_layout(); plt.savefig(filename, dpi=150); plt.close()

# --------------------------
# Головний запуск
# --------------------------
if __name__ == "__main__":
    # режим AND-join: "serial" (узгоджено з аналітикою статті) або "max"
    AND_MODE = "serial"
    N_RUNS = 20000  # збільшіть до 50к при потребі гладкості

    cfg_ai = build_config_ai(and_mode=AND_MODE)
    cfg_no = build_config_noai(and_mode=AND_MODE)

    tot_ai, stages_ai, loops_ai = simulate_many(cfg_ai, n_runs=N_RUNS)
    tot_no, stages_no, loops_no = simulate_many(cfg_no, n_runs=N_RUNS)

    # 1) Загальні розподіли часу ітерації
    plot_pdf_kde(tot_ai, tot_no, "Total iteration time – PDF (KDE + hist)", "plot_total_pdf.png")
    plot_cdf(tot_ai, tot_no, "Total iteration time – CDF", "plot_total_cdf.png")
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival P(T>t)", "plot_total_survival.png", logy=False)
    plot_survival(tot_ai, tot_no, "Total iteration time – Survival (log-scale)", "plot_total_survival_log.png", logy=True)

    # 2) Крива дедлайну та ΔCDF
    plot_deadline_curve(tot_ai, tot_no, "plot_deadline_curve.png")
    plot_delta_cdf(tot_ai, tot_no, "plot_delta_cdf.png")

    # 3) Середні внески стадій
    plot_stage_means(stages_ai, stages_no, "Mean stage time contributions (top)", "plot_stage_means.png", top_n=10)

    # 4) Розподіли лічильників циклів (PMF)
    plot_pmf_counts(loops_ai, loops_no, "review_loops", "Review loop counts (9↔7) – PMF", "plot_loops_review_pmf.png", kmax=8)
    plot_pmf_counts(loops_ai, loops_no, "integration_loops", "Integration retest counts (11↔10) – PMF", "plot_loops_integration_pmf.png", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "acceptance_returns", "Acceptance returns (12→4) – PMF", "plot_loops_acceptance_pmf.png", kmax=6)
    plot_pmf_counts(loops_ai, loops_no, "pivots", "Strategic pivots (7→1) – PMF", "plot_loops_pivot_pmf.png", kmax=5)

    # 5) Zero-inflated етапи: маса в нулі + умовна щільність
    #    (за потреби додавайте інші ключі з stages_*)
    z_design_ai = sum_stage(stages_ai, ["Design_Architecture","Design_UX"])
    z_design_no = sum_stage(stages_no, ["Design_Architecture","Design_UX"])
    plot_pdf_kde(z_design_ai, z_design_no, "Design stage time – PDF (KDE + hist)", "plot_design_pdf.png")

    z_checks_ai = sum_stage(stages_ai, ["Automated_Checks_AI"])
    z_checks_no = sum_stage(stages_no, ["Automated_Checks_AI"])
    plot_pdf_kde(z_checks_ai, z_checks_no, "Automated checks (incl. AI static) – PDF (KDE + hist)", "plot_checks_pdf.png")

    z_review_re_ai = sum_stage(stages_ai, ["Review_Rework"])
    z_review_re_no = sum_stage(stages_no, ["Review_Rework"])
    plot_zero_inflated(z_review_re_ai, z_review_re_no, "Review rework time", "plot_review_rework_zero_inflated.png")

    z_retest_ai = sum_stage(stages_ai, ["Integration_Retest"])
    z_retest_no = sum_stage(stages_no, ["Integration_Retest"])
    plot_zero_inflated(z_retest_ai, z_retest_no, "Integration retest time", "plot_integration_retest_zero_inflated.png")

    z_accept_ai = sum_stage(stages_ai, ["Acceptance_Rework"])
    z_accept_no = sum_stage(stages_no, ["Acceptance_Rework"])
    plot_zero_inflated(z_accept_ai, z_accept_no, "Acceptance rework time", "plot_acceptance_rework_zero_inflated.png")

    # 6) Коротка табличка під статтю (CSV)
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
        ["Review rework: P(T=0)", pmass_zero(z_review_re_ai), pmass_zero(z_review_re_no)],
        ["Integration retest: P(T=0)", pmass_zero(z_retest_ai), pmass_zero(z_retest_no)],
        ["Acceptance rework: P(T=0)", pmass_zero(z_accept_ai), pmass_zero(z_accept_no)],
    ]
    with open("summary_totals.csv","w",newline="",encoding="utf-8") as f:
        csv.writer(f).writerows(summary)

    print("Done. Saved plot_*.png and summary_totals.csv")


