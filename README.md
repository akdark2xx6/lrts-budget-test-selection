# Budget- and latency-aware test selection on LRTS

Data: processed LRTS release from its authors (data/long_running_test_suites.zip, not redistributed here).

Reproduce:
1. python code/study.py all main activemq hadoop hbase hive jackrabbit-oak james kafka karaf log4j
   (protocol v2, frozen; SHA256 in results/v2_protocol_frozen.txt; needs numpy, pandas, lightgbm.
   Versions used are recorded in results/v2/main/manifest.json.)
2. python code/analyze.py       (tables, tests, figures; revised after review round 1, random-order compliance;
                                 previous version: code/analyze_before_review1.py)
3. python code/extra_stats.py   (failure composition)
4. cd paper && pdflatex main.tex (twice)

Not yet included in this repository: the superseded pilot scripts (prepare.py, pilot.py), the review notes
(results/code_review.md, review_round1.md, review_round2.md; produced by ChatGPT/Codex, in Vietnamese) and
per-run outputs (per_run_<project>.csv, written by study.py). The results in results/v2 are aggregates.
