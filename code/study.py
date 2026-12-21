"""LRTS study, protocol v2 (after results/code_review.md). pilot.py / prepare.py are kept unchanged.

Protocol and assumptions
- Chronological split per project: first 70% of suite runs = history/training period, last 30% = test period.
- History of a run is usable only after start + build_duration <= current start. Keyed by (stage, test class).
- FULL-INFORMATION replay: all test outcomes/durations of finished runs enter history (not selective feedback).
- The candidate test list of a run is taken from its execution report (assumed known before execution).
- Training sample: up to MAX_TRAIN runs drawn from ALL (passing and failing) finished training-period runs;
  all failing rows kept, up to NEG negatives per run with inverse-probability weights.
- Evaluation: up to MAX_TEST evenly spaced test-period runs.
- Budget b: planned cost = b * sum(predicted durations). "recall" = planned subset; "drecall" = failures that
  FINISH before a wall deadline b*sum(pred)/k with k identical workers, minus online overhead.

Usage: python study.py all NAME PROJECT...   |  prepare PROJECT...  |  eval NAME PROJECT..."""
import csv, hashlib, heapq, io, json, platform, re, sys, time, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
try:
    import lightgbm as lgb
except ImportError:
    lgb = None

ROOT = Path(__file__).resolve().parent.parent
ZIP = ROOT / "data" / "long_running_test_suites.zip"
BASE = "long_running_test_suites/"
FDIR = ROOT / "data" / "features_v2"
SEED, TRAIN_FRAC, MAX_TRAIN, MAX_TEST, NEG = 7, 0.70, 1500, 700, 200
BUDGETS = [0.02, 0.05, 0.10, 0.20, 0.30]
WORKERS = [1, 8]
MARGINS = [0.9, 0.8]
PROJECTS = ["activemq", "hadoop", "hbase", "hive", "jackrabbit-oak", "james", "kafka", "karaf", "log4j", "tvm"]
FEATS = ["n_runs", "n_fail", "fail_rate", "ewma_fail", "runs_since_fail", "hours_since_fail",
         "last_fail", "n_flip", "mean_dur", "last_dur", "is_new",
         "has_change", "n_files", "log_churn", "n_java", "test_file_changed",
         "src_name_changed", "pkg_depth", "token_overlap", "n_tests"]
CHANGE = FEATS[11:19]
CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z]|\b|_|\d)|[A-Z]?[a-z]+|\d+")
STOP = {"org", "apache", "src", "main", "test", "tests", "java", "com", "it", "impl"}

def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""): h.update(block)
    return h.hexdigest()

def tokens(s):
    return {t.lower() for t in CAMEL.findall(s)} - STOP

def java_path(filename):
    m = re.search(r"(?:src/(?:main|test)/(?:java|scala)/)(.+)\.(?:java|scala)$", filename)
    return m.group(1).split("/") if m else None

def prepare_one(project, z, meta, json_index):
    m = meta[meta.project == project].copy()
    m = m.sort_values(["build_timestamp", "pr_name", "build_id", "stage_id"], kind="stable").reset_index(drop=True)
    n = len(m)
    starts = m.build_timestamp.to_numpy(float)
    ends = starts + m.build_duration.to_numpy(float)
    first_test = int(n * TRAIN_FRAC)
    rng = np.random.default_rng([SEED, PROJECTS.index(project), 1])
    avail_train = np.flatnonzero(ends[:first_test] <= starts[first_test])
    train = np.sort(rng.choice(avail_train, min(MAX_TRAIN, len(avail_train)), replace=False))
    n_test = min(MAX_TEST, n - first_test)
    test = np.unique(np.linspace(first_test, n - 1, n_test).round().astype(int))
    role = {int(r): 0 for r in train}; role.update({int(r): 1 for r in test})
    ids, toks, pk, token_index = {}, [], [], {}
    cap = 1024
    S = {k: np.zeros(cap) for k in ["n", "f", "ewma", "since", "lastfail", "flip", "sumdur", "lastdur"]}
    S["tfail"] = np.full(cap, np.nan)
    pending, global_durs, global_med = [], [], 1.0
    cols = {k: [] for k in ["X", "y", "run", "dur", "pred", "newfail", "chronic", "test_id"]}
    R = {k: [] for k in ["orig", "role", "start", "avail", "ftime", "key"]}
    for r, row in enumerate(m.itertuples(index=False)):
        now = float(row.build_timestamp)
        while pending and pending[0][0] <= now:
            end, _, idx, out, dur = heapq.heappop(pending)
            had = S["n"][idx] > 0
            S["flip"][idx] += had & (S["lastfail"][idx] != out)
            S["ewma"][idx] = np.where(had, 0.8 * S["ewma"][idx] + 0.2 * out, out)
            S["n"][idx] += 1
            S["f"][idx] += out
            S["since"][idx] = np.where(out == 1, 0, S["since"][idx] + 1)
            S["tfail"][idx] = np.where(out == 1, end, S["tfail"][idx])
            S["lastfail"][idx] = out
            S["sumdur"][idx] += dur
            S["lastdur"][idx] = dur
            global_durs.append(float(np.median(dur)))
            global_med = float(np.median(global_durs[-200:]))
        key = f"{row.pr_name}_build{row.build_id}"
        path = f"{BASE}processed_test_result/{project}/{key}/stage_{row.stage_id}/test_class.csv.zip"
        inner = zipfile.ZipFile(io.BytesIO(z.read(path)))
        t = pd.read_csv(io.BytesIO(inner.read("test_class.csv")), usecols=["testclass", "duration", "outcome"])
        idx = np.empty(len(t), dtype=np.int64)
        for i, name in enumerate(t.testclass):
            ident = (str(row.stage_id), name)
            j = ids.get(ident)
            if j is None:
                j = ids[ident] = len(ids)
                tk = tokens(name.replace(".", " "))
                toks.append(len(tk)); pk.append(name.split("."))
                for w in tk: token_index.setdefault(w, []).append(j)
                if len(ids) > cap:
                    for k in S: S[k] = np.concatenate([S[k], np.full(cap, np.nan if k == "tfail" else 0.0)])
                    cap *= 2
            idx[i] = j
        y = t.outcome.to_numpy(np.int8); dur = t.duration.to_numpy(np.float64)
        heapq.heappush(pending, (float(ends[r]), r, idx, y.astype(np.float64), dur))
        if r not in role: continue
        started = time.perf_counter()
        files = []
        for p in json_index.get(key, []):
            files += json.loads(z.read(p)).get("files", []) or []
        stems, ctoks, prefixes, churn, njava = set(), set(), set(), 0, 0
        for f in files:
            fn = f.get("filename", ""); churn += f.get("changes", 0) or 0
            parts = java_path(fn)
            if parts:
                njava += 1
                stems.add(parts[-1]); ctoks |= tokens(" ".join(parts))
                for k in range(1, len(parts)): prefixes.add(tuple(parts[:k]))
        overlap = np.zeros(len(ids))
        for w in ctoks:
            if w in token_index: overlap[token_index[w]] += 1
        tfc = np.zeros(len(t)); snc = np.zeros(len(t)); depth = np.zeros(len(t))
        for i, j in enumerate(idx):
            parts = pk[j]; simple = parts[-1]
            tfc[i] = simple in stems
            core = re.sub(r"^(Test|IT)|(Tests?|IT|TestCase)$", "", simple)
            snc[i] = core != simple and core in stems
            k = len(parts) - 1
            while k > 0 and tuple(parts[:k]) not in prefixes: k -= 1
            depth[i] = k
        nr = S["n"][idx]; seen = nr > 0; safe = np.maximum(nr, 1)
        mean_dur = np.where(seen, S["sumdur"][idx] / safe, global_med)
        everfail = S["f"][idx] > 0
        rate = S["f"][idx] / safe
        X = np.column_stack([
            nr, S["f"][idx], rate, S["ewma"][idx],
            np.where(everfail, S["since"][idx], -1),
            np.where(everfail, (now - np.nan_to_num(S["tfail"][idx])) / 3600, -1),
            S["lastfail"][idx], S["flip"][idx], mean_dur,
            np.where(seen, S["lastdur"][idx], global_med), ~seen,
            np.full(len(t), bool(files)), np.full(len(t), len(files)), np.full(len(t), np.log1p(churn)),
            np.full(len(t), njava), tfc, snc, depth,
            overlap[idx] / np.maximum(np.array([toks[j] for j in idx]), 1),
            np.full(len(t), len(t))]).astype(np.float32)
        pred = np.maximum(mean_dur, 0.001)
        elapsed = time.perf_counter() - started
        slot = len(R["orig"])
        for k, v in [("X", X), ("y", y), ("run", np.full(len(t), slot, np.int32)), ("dur", dur.astype(np.float32)),
                     ("pred", pred.astype(np.float32)), ("newfail", ((y == 1) & ~everfail).astype(np.int8)),
                     ("chronic", ((nr >= 10) & (rate >= 0.2)).astype(np.int8)), ("test_id", idx.astype(np.int32))]:
            cols[k].append(v)
        for k, v in [("orig", r), ("role", role[r]), ("start", now), ("avail", float(ends[r])), ("ftime", elapsed),
                     ("key", f"{key}/{row.stage_id}")]:
            R[k].append(v)
    FDIR.mkdir(exist_ok=True)
    names = np.array([f"{s}|{c}" for s, c in ids])
    np.savez(FDIR / f"{project}.npz", **{k: np.concatenate(v) for k, v in cols.items()},
             **{"run_" + k: np.array(v) for k, v in R.items()}, feats=np.array(FEATS), test_names=names,
             n_runs_total=n, cutoff=starts[first_test], script_sha=np.array(sha(__file__) + platform.system()))
    print("prepared", project, "total_runs", n, "train", len(train), "test", len(test),
          "rows", sum(map(len, cols["y"])), flush=True)

def prepare(projects):
    z = zipfile.ZipFile(ZIP)
    meta = pd.read_csv(io.BytesIO(z.read(BASE + "dataset.csv")))
    all_names = z.namelist()
    for project in projects:
        target = FDIR / f"{project}.npz"
        if target.exists() and str(np.load(target)["script_sha"]) == sha(__file__) + platform.system():
            print("cached", project, flush=True); continue
        prefix = f"{BASE}shadata/{project}/compare_commits/"
        index = {}
        for name in all_names:
            if name.startswith(prefix) and name.endswith(".json"):
                index.setdefault(name[len(prefix):].split("/")[0], []).append(name)
        t0 = time.time(); prepare_one(project, z, meta, index)
        print("seconds", round(time.time() - t0, 1), flush=True)

def schedule(order, dur, k, wmax):
    """Finish times (by position in order) of tests started before wmax on k identical workers."""
    if k == 1: return np.cumsum(dur[order])
    free = [0.0] * k; out = []
    for i in order.tolist():
        s = free[0]
        if s >= wmax: break
        e = s + float(dur[i]); heapq.heapreplace(free, e); out.append(e)
    return np.array(out)

def eval_one(project):
    d = np.load(FDIR / f"{project}.npz", allow_pickle=False)
    X, y, run, dur, pred, newfail, chronic = (d[k] for k in ["X", "y", "run", "dur", "pred", "newfail", "chronic"])
    f = {str(n): i for i, n in enumerate(d["feats"])}
    role, ftime = d["run_role"], d["run_ftime"]
    bounds = np.searchsorted(run, np.arange(len(role) + 1))
    p_i = PROJECTS.index(project)
    models, info = {}, dict(project=project, total_runs=int(d["n_runs_total"]), train_runs=int((role == 0).sum()),
                            test_runs=int((role == 1).sum()), cutoff=float(d["cutoff"]))
    if lgb is not None:
        rng = np.random.default_rng([SEED, p_i, 2])
        pick, weight = [], []
        for r in np.flatnonzero(role == 0):
            ix = np.arange(bounds[r], bounds[r+1]); pos, neg = ix[y[ix] == 1], ix[y[ix] == 0]
            take = min(NEG, len(neg))
            pick += [pos, rng.choice(neg, take, replace=False)]
            weight += [np.ones(len(pos)), np.full(take, len(neg) / max(take, 1))]
        pick, weight = np.concatenate(pick), np.concatenate(weight)
        params = dict(objective="binary", learning_rate=0.03, num_leaves=31, min_data_in_leaf=100,
                      feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
                      seed=SEED, deterministic=True, verbosity=-1)
        sets = {"lgbm": list(f), "lgbm_no_ntests": [n for n in f if n != "n_tests"],
                "lgbm_no_change": [n for n in f if n not in CHANGE]}
        for name, use in sets.items():
            c = [f[n] for n in use]; t0 = time.perf_counter()
            models[name] = (lgb.train(params, lgb.Dataset(X[pick][:, c], y[pick], weight=weight), num_boost_round=300), c)
            info[f"train_s_{name}"] = time.perf_counter() - t0
        # case-control variant: failing training runs only, unweighted (the v1 pilot design)
        has = np.isin(run[pick], np.unique(run[y == 1]))
        c = list(range(len(f)))
        models["lgbm_failonly"] = (lgb.train(params, lgb.Dataset(X[pick[has]], y[pick[has]]), num_boost_round=300), c)
    rows, cal_p, cal_y = [], 0.0, 0.0
    for r in np.flatnonzero(role == 1):
        s = slice(bounds[r], bounds[r+1])
        x, yy, dd, pp = X[s], y[s].astype(bool), dur[s].astype(float), pred[s].astype(float)
        nf, ch = yy & newfail[s].astype(bool), yy & ~chronic[s].astype(bool)
        n, m, orig = len(yy), int(yy.sum()), int(d["run_orig"][r])
        tie = np.random.default_rng([SEED, p_i, orig, 99]).random(n)
        since = x[:, f["runs_since_fail"]].astype(float)
        recent = np.where(since >= 0, 1 / (1 + np.maximum(since, 0)), 0.0)
        rate, ewma = x[:, f["fail_rate"]].astype(float), x[:, f["ewma_fail"]].astype(float)
        specs = {"qtf": (-pp, False, 0.0),
                 "latest_fail_rt": (recent, False, 0.0), "latest_fail_ct": (recent, True, 0.0),
                 "fail_rate_rt": (rate, False, 0.0), "fail_rate_ct": (rate, True, 0.0),
                 "ewma_rt": (ewma, False, 0.0), "ewma_ct": (ewma, True, 0.0),
                 "latest_fail_per_cost": ((recent + 1e-4) / pp, True, 0.0),
                 "fail_rate_per_cost": ((rate + 1e-4) / pp, True, 0.0),
                 "ewma_per_cost": ((ewma + 1e-4) / pp, True, 0.0)}
        for k in range(5):
            specs[f"random{k}"] = (np.random.default_rng([SEED, p_i, orig, k]).random(n), False, 0.0)
        for name, (model, c) in models.items():
            t0 = time.perf_counter(); p = model.predict(x[:, c]); it = time.perf_counter() - t0
            if name == "lgbm": cal_p += p.sum(); cal_y += m
            specs[name] = (p, False, it)
            specs[name + "_per_cost"] = (p / pp, False, it)
        total = pp.sum()
        for name, (sc, cost_tie, infer) in specs.items():
            t0 = time.perf_counter()
            order = np.lexsort((tie, pp, -sc)) if cost_tie else np.lexsort((tie, -sc))
            sort_s = time.perf_counter() - t0
            overhead = float(ftime[r]) + infer + sort_s
            cp, ca = np.cumsum(pp[order]), np.cumsum(dd[order])
            yo = yy[order]
            rec = dict(project=project, run=orig, method=name, failed=float(m > 0), overhead_s=overhead)
            for b in BUDGETS:
                tag = int(round(b * 100)); lim = b * total
                k = int(np.searchsorted(cp, lim, side="right")); used = ca[k-1] if k else 0.0
                rec[f"cost_ratio{tag}"] = used / lim
                rec[f"overrun{tag}"] = float(used > lim)
                if m:
                    sel = order[:k]
                    rec[f"recall{tag}"] = yy[sel].sum() / m
                    rec[f"hit{tag}"] = float(yy[sel].any())
                    if nf.any(): rec[f"newrecall{tag}"] = nf[sel].sum() / nf.sum()
                    if ch.any(): rec[f"nonchronic_recall{tag}"] = ch[sel].sum() / ch.sum()
            for mg in MARGINS:
                lim = 0.10 * total
                k = int(np.searchsorted(cp, mg * lim, side="right")); used = ca[k-1] if k else 0.0
                rec[f"overrun10_margin{int(mg*100)}"] = float(used > lim)
                if m: rec[f"recall10_margin{int(mg*100)}"] = yo[:k].sum() / m
            if m:
                for w in WORKERS:
                    fin = schedule(order, dd, w, max(BUDGETS) * total / w)
                    for b in BUDGETS:
                        tag = int(round(b * 100))
                        done = yo[:len(fin)] & (fin <= b * total / w - overhead)
                        rec[f"drecall{tag}_k{w}"] = done.sum() / m
                        rec[f"dhit{tag}_k{w}"] = float(done.any())
                if ca[-1] > 0:
                    after = ca[-1] - ca + dd[order]
                    rec["full_apfdc"] = float((after[yo] - 0.5 * dd[order][yo]).sum() / (ca[-1] * m))
            rows.append(rec)
    info["calibration_sum_p_over_sum_y"] = float(cal_p / cal_y) if cal_y else None
    info["test_failed_runs"] = int(sum(y[bounds[r]:bounds[r+1]].any() for r in np.flatnonzero(role == 1)))
    print(json.dumps(info), flush=True)
    return pd.DataFrame(rows), info

def evaluate(name, projects):
    out = ROOT / "results" / "v2" / name; out.mkdir(parents=True, exist_ok=True)
    per, infos = [], []
    for project in projects:
        df, info = eval_one(project)
        df.to_csv(out / f"per_run_{project}.csv", index=False)
        cols = [c for c in df.columns if c not in ("project", "run", "method")]
        per.append(df.groupby(["project", "method"])[cols].mean()); infos.append(info)
    per = pd.concat(per).reset_index()
    per["method"] = per.method.str.replace(r"^random\d$", "random", regex=True)
    per = per.groupby(["project", "method"]).mean()
    per.to_csv(out / "per_project.csv")
    macro = per.groupby("method").mean().sort_values("full_apfdc", ascending=False)
    macro.to_csv(out / "macro.csv")
    manifest = dict(script_sha256=sha(__file__), zip_bytes=ZIP.stat().st_size, seed=SEED, train_frac=TRAIN_FRAC,
                    max_train=MAX_TRAIN, max_test=MAX_TEST, neg=NEG, budgets=BUDGETS, workers=WORKERS,
                    python=platform.python_version(), numpy=np.__version__, pandas=pd.__version__,
                    lightgbm=getattr(lgb, "__version__", None), platform=platform.platform(), projects=infos,
                    feature_files={p: sha(FDIR / f"{p}.npz") for p in projects})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    pd.set_option("display.width", 250)
    show = ["full_apfdc", "recall5", "recall10", "recall30", "drecall10_k1", "drecall10_k8", "overrun10", "overhead_s"]
    print(macro[show].round(4).to_string())

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "prepare": prepare(sys.argv[2:])
    elif cmd == "eval": evaluate(sys.argv[2], sys.argv[3:])
    else: prepare(sys.argv[3:]); evaluate(sys.argv[2], sys.argv[3:])
