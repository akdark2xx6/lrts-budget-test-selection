"""Post-hoc analysis of results/v2/main (no model refitting). Usage: python analyze.py"""
import itertools, json
from pathlib import Path
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "results" / "v2" / "main"; OUT = ROOT / "results" / "v2" / "analysis"; OUT.mkdir(exist_ok=True)
DEV = ["activemq", "hadoop", "hive", "jackrabbit-oak"]; CONF = ["hbase", "james", "kafka", "karaf", "log4j"]
runs = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("per_run_*.csv"))], ignore_index=True)
raw = runs.copy()  # keeps the five random realizations separate (review round 1, F1)
runs["method"] = runs.method.str.replace(r"^random\d$", "random", regex=True)
runs = runs.groupby(["project", "run", "method"], as_index=False).mean()
per = pd.read_csv(RES / "per_project.csv")
out = {}
for name, pr in [("all", DEV + CONF), ("dev", DEV), ("conf", CONF)]:
    m = per[per.project.isin(pr)].drop(columns="project").groupby("method").mean()
    m.to_csv(OUT / f"macro_{name}.csv")

def signed_rank(d):
    """exact two-sided Wilcoxon signed-rank p-value"""
    d = np.asarray(d); d = d[d != 0]
    rank = pd.Series(np.abs(d)).rank().to_numpy(); obs = abs(rank[d > 0].sum() - rank.sum() / 2)
    vals = [abs(sum(r for r, s in zip(rank, signs) if s) - rank.sum() / 2) for signs in itertools.product([0, 1], repeat=len(d))]
    return float(np.mean(np.array(vals) >= obs - 1e-9))

def block_boot(a, b, metric, projects, block, B=5000, seed=7):
    """macro mean paired difference; moving-block bootstrap of chronologically ordered runs within project"""
    rng = np.random.default_rng(seed); series = []
    for p in projects:
        x = runs[(runs.project == p) & (runs.method == a)].set_index("run")[metric]
        y = runs[(runs.project == p) & (runs.method == b)].set_index("run")[metric]
        series.append((x - y).dropna().sort_index().to_numpy())
    boot = np.zeros(B)
    for d in series:
        n = len(d); L = min(block, n); k = int(np.ceil(n / L))
        starts = rng.integers(0, n - L + 1, (B, k))
        idx = (starts[:, :, None] + np.arange(L)).reshape(B, -1)[:, :n]
        boot += d[idx].mean(1)
    boot /= len(series)
    return float(np.mean([d.mean() for d in series])), float(np.quantile(boot, .025)), float(np.quantile(boot, .975))

pairs = [("lgbm_per_cost", "latest_fail_per_cost"), ("lgbm_per_cost", "fail_rate_per_cost"), ("lgbm_per_cost", "ewma_per_cost"),
         ("latest_fail_per_cost", "latest_fail_ct"), ("lgbm_per_cost", "lgbm"), ("lgbm_per_cost", "lgbm_no_change_per_cost"),
         ("lgbm_per_cost", "lgbm_no_ntests_per_cost"), ("lgbm_per_cost", "lgbm_failonly_per_cost")]
metrics = ["full_apfdc", "recall2", "recall5", "recall10", "recall30", "drecall10_k1", "drecall10_k8", "newrecall10", "nonchronic_recall10"]
rows = []
for a, b in pairs:
    for met in metrics:
        for sname, pr in [("all", DEV + CONF), ("conf", CONF)]:
            va = per[(per.method == a)].set_index("project").loc[pr, met]; vb = per[per.method == b].set_index("project").loc[pr, met]
            diff = (va - vb)
            row = dict(a=a, b=b, metric=met, set=sname, wins=int((diff > 0).sum()), n=len(pr), p_wilcoxon=signed_rank(diff))
            for block in (1, 20):
                m, lo, hi = block_boot(a, b, met, pr, block)
                row.update({"diff": m, f"lo_b{block}": lo, f"hi_b{block}": hi})
            rows.append(row)
cmp = pd.DataFrame(rows); cmp.to_csv(OUT / "comparisons.csv", index=False)
# Holm correction within the primary family: LGBM vs the three per-cost heuristics x 4 metrics, all projects
fam = cmp[(cmp.set == "all") & (cmp.a == "lgbm_per_cost") & cmp.b.str.match("^(latest_fail|fail_rate|ewma)_per_cost$")
          & cmp.metric.isin(["full_apfdc", "recall10", "drecall10_k1", "drecall10_k8"])].sort_values("p_wilcoxon").copy()
fam["p_holm"] = np.maximum.accumulate(fam.p_wilcoxon.to_numpy() * np.arange(len(fam), 0, -1)).clip(max=1)
fam.to_csv(OUT / "primary_family_holm.csv", index=False)

# budget compliance distribution
over = []
for meth in ["lgbm_per_cost", "latest_fail_per_cost", "fail_rate_per_cost", "ewma_per_cost", "qtf", "random"]:
    for b in [2, 5, 10, 20, 30]:
        vals = []
        for p in DEV + CONF:
            sub = raw[(raw.project == p) & raw.method.str.fullmatch(meth + r"\d?")]
            reps = [(c.mean(), c.median(), c.quantile(.9), (c > 1).mean(), (c > 1.25).mean(), (c > 2).mean())
                    for c in (g[f"cost_ratio{b}"] for _, g in sub.groupby("method"))]
            vals.append(np.mean(reps, 0))  # statistics per realization, then averaged
        v = np.mean(vals, 0)
        over.append(dict(method=meth, budget=b, mean_ratio=v[0], median_ratio=v[1], p90_ratio=v[2], over=v[3], over125=v[4], over200=v[5]))
pd.DataFrame(over).to_csv(OUT / "budget_compliance.csv", index=False)

# dataset table + structural limit of wall deadline with k workers
tab = []
for p in DEV + CONF:
    d = np.load(ROOT / "data" / "features_v2" / f"{p}.npz", allow_pickle=False)
    y, run, dur, pred = d["y"], d["run"], d["dur"], d["pred"]
    role = d["run_role"]; bounds = np.searchsorted(run, np.arange(len(role) + 1))
    rec = dict(project=p, total_runs=int(d["n_runs_total"]), train=int((role == 0).sum()), test=int((role == 1).sum()))
    acc = {}; failed = 0; tests = []; hours = []; nf = []; mae = []
    for r in np.flatnonzero(role == 1):
        s = slice(bounds[r], bounds[r + 1]); yy = y[s].astype(bool); dd = dur[s].astype(float); pp = pred[s].astype(float)
        tests.append(len(yy)); hours.append(dd.sum() / 3600)
        if dd.sum() > 0: mae.append(abs(pp.sum() - dd.sum()) / dd.sum())
        if not yy.any(): continue
        failed += 1; nf.append(yy.sum())
        for k in (1, 8):
            for b in (2, 10, 30):
                acc.setdefault(f"unreachable{b}_k{k}", []).append(float((dd[yy] > b / 100 * pp.sum() / k).mean()))
    rec.update(test_failed=failed, med_tests=float(np.median(tests)), mean_hours=float(np.mean(hours)),
               med_failing_classes=float(np.median(nf)), med_abs_suite_duration_error=float(np.median(mae)),
               **{k: float(np.mean(v)) for k, v in acc.items()})
    tab.append(rec)
pd.DataFrame(tab).to_csv(OUT / "dataset_table.csv", index=False)

m = pd.read_csv(OUT / "macro_all.csv").set_index("method")
shown = [("lgbm_per_cost", "LightGBM p/duration", "-o"), ("latest_fail_per_cost", "Latest-fail/duration", "-s"),
         ("fail_rate_per_cost", "Fail-rate/duration", "-^"), ("latest_fail_ct", "Latest-fail", "--s"), ("qtf", "Quickest first", ":d"), ("random", "Random", ":x")]
bs = [2, 5, 10, 20, 30]
fig, ax = plt.subplots(figsize=(3.5, 2.7))
for key, lab, st in shown: ax.plot(bs, [m.loc[key, f"recall{b}"] for b in bs], st, label=lab, ms=3.5, lw=1.1)
ax.set_xlabel("Time budget (% of predicted suite duration)", fontsize=8); ax.set_ylabel("Failing-class recall", fontsize=8)
ax.tick_params(labelsize=7); ax.set_ylim(0, 1.3); ax.set_yticks([0, .2, .4, .6, .8, 1.0]); ax.legend(fontsize=6, frameon=False, ncol=2, loc="upper center"); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(OUT / "fig_recall_budget.pdf"); fig.savefig(OUT / "fig_recall_budget.png", dpi=300)
fig, ax = plt.subplots(figsize=(3.5, 2.5))
for key, lab, st in [("lgbm_per_cost", "LightGBM p/duration", "o"), ("latest_fail_per_cost", "Latest-fail/duration", "s")]:
    ax.plot([100 * m.loc[key, c] for c in ["overrun10", "overrun10_margin90", "overrun10_margin80"]],
            [m.loc[key, c] for c in ["recall10", "recall10_margin90", "recall10_margin80"]], "-" + st, label=lab, ms=4)
    for c, r, t in [("overrun10", "recall10", "no margin"), ("overrun10_margin90", "recall10_margin90", "10%"), ("overrun10_margin80", "recall10_margin80", "20%")]:
        ax.annotate(t, (100 * m.loc[key, c], m.loc[key, r]), fontsize=6, xytext=(2, 3), textcoords="offset points")
ax.set_xlim(13, 51); ax.set_ylim(.644, .71)
ax.set_xlabel("Runs exceeding the 10% budget (%)", fontsize=8); ax.set_ylabel("Recall at 10% budget", fontsize=8)
ax.tick_params(labelsize=7); ax.legend(fontsize=6.5, frameon=False); ax.grid(alpha=.3); fig.tight_layout()
fig.savefig(OUT / "fig_margin.pdf"); fig.savefig(OUT / "fig_margin.png", dpi=300)

pd.set_option("display.width", 250)
for n in ["dev", "conf"]:
    print(n); print(pd.read_csv(OUT / f"macro_{n}.csv").set_index("method").loc[[s[0] for s in shown] + ["ewma_per_cost", "lgbm"], ["full_apfdc", "recall10", "drecall10_k1", "drecall10_k8", "newrecall10", "nonchronic_recall10"]].round(3).to_string())
print(cmp[(cmp.b == "latest_fail_per_cost") & (cmp.a == "lgbm_per_cost")].drop(columns=["a", "b"]).round(4).to_string(index=False))
print(cmp[(cmp.set == "all") & (cmp.metric.isin(["full_apfdc", "recall10"])) & ~((cmp.b == "latest_fail_per_cost"))].round(4).to_string(index=False))
print(fam[["b", "metric", "wins", "p_wilcoxon", "p_holm"]].round(4).to_string(index=False))
