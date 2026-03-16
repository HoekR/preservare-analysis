# cort-voc-db — Analysis Project Plan

## Context

This project analyses historical Dutch VOC recipe texts to identify and match food terminology.
It uses the `historic-matcher` library (https://github.com/rikhoekstra/historic-matcher) for
variant-aware phrase matching via Word2Vec + FAISS.

## Architecture

```
~/develop/cort-voc-db/          ← this repo (analysis project)
    config.toml                 ← all file paths + hyperparameters
    notebooks/
        01_sanity_check.ipynb   ← inspect w2v model, nearest neighbours
        02_query.ipynb          ← interactive FAISS queries on recipe corpus
        03_evaluate.ipynb       ← precision/recall evaluation
    cort_datasets/              ← source data CSVs (not committed)
    data/                       ← pipeline outputs: corpus.txt, phrases.txt, categories.csv
    models/                     ← w2v.bin, faiss.index (not committed)
    pyproject.toml              ← depends on historic-matcher via GitHub

~/dev/historic-matcher/         ← library repo (on GitHub, separate)
    historic_matcher/
        prepare_corpus.py       ← CLI: CSVs → corpus.txt + categories.csv
        train_w2v.py            ← CLI: corpus.txt → w2v.bin
        build_index.py          ← CLI: w2v.bin + phrases.txt → faiss.index
        normalize.py, cluster.py, faiss_index.py, sif.py, db.py, ollama_utils.py
```

## Pipeline (run from cort-voc-db/)

```bash
# 1. Prepare corpus and vocabulary files
historic-prepare-corpus --config config.toml

# 2. Train Word2Vec model
historic-train-w2v --config config.toml

# 3. Build FAISS index
historic-build-index --config config.toml
```

Source data paths are set in `config.toml`. Outputs go to `data/` and `models/`.

## TODO

### Infrastructure
- [x] `config.toml` created with source paths and hyperparameters
- [x] `pyproject.toml` wired to `historic-matcher` via GitHub
- [x] Moved out of OneDrive to `~/develop/cort-voc-db`
- [x] Git initialised on `main` branch
- [x] Run `uv sync` to install all dependencies including `historic-matcher`
- [x] Run the three pipeline CLIs to produce `data/` and `models/` artifacts

### Analysis notebooks (create in `notebooks/`)
- [x] `01_sanity_check.ipynb` — load w2v, check vocabulary coverage, inspect nearest
      neighbours for seed food terms (boter, suiker, olie, vlees, vis, brood, zout, wijn)
- [x] `02_query.ipynb` — load FAISS index, interactive query of recipe fragments,
      display top-k matching food terms with scores and categories
- [x] `03_evaluate.ipynb` — held-out evaluation: precision/recall per category

### Housekeeping
- [x] Retire old `historic_matcher/` subfolder still present in this repo
      (the real package is now at `~/dev/historic-matcher`)
- [x] Delete or archive `get_data.ipynb` (pipeline logic now in CLIs — not present)
- [x] Add `data/` and `models/` to `.gitignore`

## Key files

| File | Purpose |
|---|---|
| `config.toml` | Source CSV paths + pipeline hyperparameters |
| `pyproject.toml` | Python dependencies (incl. historic-matcher from GitHub) |
| `notebooks/01_sanity_check.ipynb` | W2V inspection |
| `notebooks/02_query.ipynb` | FAISS query interface |
| `notebooks/03_evaluate.ipynb` | Evaluation |
| `cort_datasets/` | Source CSVs (not in git) |
| `data/corpus.txt` | Normalised recipe texts |
| `data/categories.csv` | term → pref_label mapping |
| `models/w2v.bin` | Trained Word2Vec model |
| `models/faiss.index` | FAISS cosine index over phrase vectors |
