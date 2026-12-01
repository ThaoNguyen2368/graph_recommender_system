# Milestone D2 (In Progress - Paused for Today)

## Completed So Far
- **D1 (100% Done):** Repo initialized at `/home/fit03/big/graph-filter-recsys`, dependencies installed in `/home/fit03/big/venv`, `selftest.py` (8/8) + `tests/` (9/9) passing, all 4 datasets (`gowalla`, `yelp2018`, `amazon-book`, `ml-20m`) downloaded & prepared, E1 stats (`T1_datasets.md`) and F1 (`f1_degree_dist.png/pdf`) generated.
- **D2 Baselines:**
  - `MostPop` finished on `gowalla` (`Recall@20=0.0416`, `NDCG@20=0.0317`) and `yelp2018` (`Recall@20=0.0124`, `NDCG@20=0.0101`).
  - `ItemKNNScorer` optimized (sparse row top-k) and running/completed on `gowalla` and `yelp2018`.
  - Implemented `src/models/mf_bpr.py` (`BPR-MF`), `src/models/lightgcn.py` (`LightGCN`), `src/eval/run.py`.
- **D3/D4/E6 Code Ready:**
  - Implemented `src/models/poly_filter.py` (`PolyFilterEngine`, `GroupedScorer`), `src/models/gf_cf.py`, `src/models/turbo_cf.py`, `src/tuning/grid.py` (3-stage tuning), and `benchmarks/preprocess_bench.py` (E6).

## Next Session Resume Plan
1. Check `results/gowalla_itemknn.json` and `results/yelp2018_itemknn.json`.
2. Run `BPR-MF` and `LightGCN` on `gowalla` (verify ~10% of LightGCN benchmark: Recall@20 ≈ 0.1830, NDCG@20 ≈ 0.1554) and `yelp2018` (check GPU VRAM first; if GPU is free, optionally install CUDA 12.x PyTorch wheel for faster training).
3. Wire `gfcf`, `turbocf`, `globalpoly`, `ug`, `ig`, `ug_ig` into `src/eval/run.py` and run D3 + D4 (day-4 gate!).

