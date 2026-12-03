# model_scale_drop

Analysis 3 of the "Why the recipe works" hub tab: do larger Qwen3.5 models tolerate more FLOP-dropping than 4B?
Record: `records/model-scale-flop-drop.md`. Experiment: `sparsity_scale`.

- `launch.py` (arms per size; wraps `../early_loss_proxy/launch_proxy_beaker.py --scale`), `show.py` (quick print).
- `analyze.py` -> `data/summary.json` (fetched result JSONs in `data/`; `OLD_4B` = the earlier kl16k runs).
- `figs/plot_whyworks_a3.py` -> `figs/whyworks_a3_*.png`; `hub_part.html` = the hub fragment.

Refetch results: `bash ../early_loss_proxy/fetch_beaker_results.sh msd4b|msd9b|msd27b` (S3).
