import numpy as np, pandas as pd, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
rows = []
for p in ["activemq","hadoop","hive","jackrabbit-oak","hbase","james","kafka","karaf","log4j"]:
    d = np.load(ROOT/"data"/"features_v2"/f"{p}.npz", allow_pickle=False)
    y, run, role = d["y"].astype(bool), d["run"], d["run_role"]
    test = role[run] == 1; tr = role[run] == 0
    f = y & test
    newruns = len(np.unique(run[f & d["newfail"].astype(bool)]))
    rows.append(dict(project=p, test_fail_occ=int(f.sum()), chronic_share=float(d["chronic"][f].mean()),
                     new_share=float(d["newfail"][f].mean()), runs_with_new=newruns,
                     train_rows=int(tr.sum()), train_pos=int((y & tr).sum()), train_failed_runs=len(np.unique(run[y & tr]))))
t = pd.DataFrame(rows); t.to_csv(ROOT/"results"/"v2"/"analysis"/"failure_composition.csv", index=False)
print(t.round(3).to_string(index=False)); print(t.sum(numeric_only=True)); print("macro chronic", t.chronic_share.mean(), "new", t.new_share.mean())
z = pd.read_csv(ROOT/"results"/"v2"/"analysis"/"dataset_table.csv"); print(z[["total_runs","test","test_failed"]].sum())
m = pd.read_csv(ROOT/"results"/"v2"/"analysis"/"macro_all.csv").set_index("method")
print(m.loc[["lgbm_per_cost","latest_fail_per_cost","fail_rate_per_cost","ewma_per_cost","latest_fail_ct","qtf","random","lgbm","lgbm_no_change_per_cost","lgbm_no_ntests_per_cost","lgbm_failonly_per_cost"],["full_apfdc","recall2","recall5","recall10","recall20","recall30","drecall2_k1","drecall10_k1","drecall30_k1","drecall2_k8","drecall10_k8","drecall30_k8","newrecall10","nonchronic_recall10","overrun10"]].round(3).to_string())
