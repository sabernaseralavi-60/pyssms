# Analyses of the SoftwareX update article (configuration, not package code)

Run from this folder with `TRAJFLOW_DATA_HOME` set (NGSIM and highD); each step is resumable and
writes aggregates to `../results/` (highD per-cell values stay local, git-ignored).

1. `python macro.py period <0..5>`, then `python macro.py fd` (NGSIM waves and FD)
2. `python cf.py select`, `python cf.py run <k> <n>` (workers), `python cf.py summary`
3. `python opt.py run <k> 24` (one problem per worker), `python opt.py summary`
4. `python ml.py cells <k> <n>`, `python ml.py bench recording|site`,
   `python ml.py tune random|optuna-tpe|cma-es|nevergrad`, `python ml.py importance`
5. The multiverse comes from `studies/p1_highd_ssm1d` (frozen universe, run separately).

Then `python tools/build_article.py papers/softwarex_update/article.yaml` (from the repository
root) recomputes the facts, writes the table rows and redraws the six figures from `results/`.
