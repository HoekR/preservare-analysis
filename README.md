# VOC Recipe Preservation Analysis

Automated detection and analysis of **food preservation techniques** (salting, smoking,
drying, pickling, sugaring, fermentation) in a corpus of Dutch VOC-era recipes (~1625–1812).

The pipeline uses **Word2Vec similarity scoring** and optional **LLM annotation** to classify
recipes, then analyses technique co-occurrence, vocabulary distribution, and temporal trends.

---

## Requirements

- Python 3.12 or higher
- ~200 MB disk space (model + data included)
- For LLM re-annotation (optional): [Ollama](https://ollama.com) (free, local) or an
  [OpenAI API key](https://platform.openai.com/)

---

## Installation

### 1. Clone or download this repository

```bash
git clone https://github.com/YOUR_USERNAME/recepten-preservare-analysis.git
cd recepten-preservare-analysis
```

Or download and unzip the release archive and `cd` into the folder.

### 2. Create a virtual environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

> This installs the analysis stack (~500 MB). The heavy optional packages (PyTorch,
> sentence-transformers) are commented out — only needed for notebooks 05 and 07.

### 4. Start Jupyter

```bash
jupyter lab
```

Then open `notebooks/08_full_analysis.ipynb` and run all cells.

---

## Notebooks

Run the notebooks in order. Each saves its outputs to `data/`.

| Notebook | What it does |
|---|---|
| `01_sanity_check.ipynb` | Inspect the Word2Vec model — vocabulary, nearest neighbours |
| `02_query.ipynb` | Interactive FAISS queries on the recipe corpus |
| `03_evaluate.ipynb` | Precision / recall evaluation of term matching |
| `04_vocab_coverage.ipynb` | Audit vocabulary coverage against the corpus |
| `05_classify_terms.ipynb` | Classify food terms into semantic types (meat, spice, dairy…) |
| `06_preservation_analysis.ipynb` | Early exploration of preservation techniques |
| `07_ollama_preservation.ipynb` | LLM-assisted preservation scoring (earlier version) |
| **`08_full_analysis.ipynb`** | **Main pipeline — start here for the full analysis** |

---

## Main analysis (`notebooks/08_full_analysis.ipynb`)

The notebook runs **without any LLM** by default (`RUN_LLM = False` in cell 2).
Pre-computed labels from `data/ollama_labels.csv` are loaded automatically, so all
sections produce charts and the enriched CSV immediately.

### What each section does

| § | Title | Key output |
|---|---|---|
| 1 | Seed terms | Technique → seed word dictionary |
| 2 | w2v scoring | `data/pres_features.csv` — similarity score per recipe |
| 3 | KWIC extraction | Context windows around seed terms |
| 4 | LLM annotation | *(skipped when `RUN_LLM=False`)* |
| 5 | Aggregate labels | Loads / creates `data/ollama_labels.csv` |
| 6 | Cross-validation | `data/agreement_heatmap.png` |
| 7 | PMI co-occurrence | `data/pmi_heatmap.png` |
| 8 | Temporal trends | `data/temporal_heatmap.png` |
| 9 | Enriched CSV | `data/recipes_enriched.csv` — all labels merged |

---

## Using a different recipe dataset

1. Place your CSV in `source_data/`.
2. Edit `config.toml` — change the `recept_csv` line:
   ```toml
   recept_csv = "source_data/your_file.csv"
   ```
3. Your CSV needs at minimum:
   - a text column containing the recipe (used for w2v scoring and KWIC)
   - an `id` column (used as recipe identifier)
   - optionally a `Lookup Date` column (year) for temporal analysis
   - optionally a `MENTIONS (Foods)` column for ingredient-type counts

---

## Re-running the LLM annotation

### Option A — Ollama (free, runs on your laptop)

1. Install Ollama from <https://ollama.com>
2. Pull a model: `ollama pull llama3.2`
3. Start the server (keep this running): `ollama serve`
4. In notebook 08, cell 2, change:
   ```python
   RUN_LLM     = True
   LLM_BACKEND = "ollama"
   LLM_MODEL   = "llama3.2"
   ```

### Option B — OpenAI

1. Get an API key at <https://platform.openai.com/>
2. Set the key in your terminal **before** starting Jupyter:
   ```bash
   export OPENAI_API_KEY="sk-..."
   ```
3. Install the client: `pip install openai`
4. In notebook 08, cell 2, change:
   ```python
   RUN_LLM     = True
   LLM_BACKEND = "openai"
   LLM_MODEL   = "gpt-4o-mini"
   ```

The annotation is **resumable**: if you stop mid-way, re-running the annotation cell
will continue from where it left off (results streamed to `data/ollama_labels_raw.jsonl`).

---

## Project structure

```
recepten-preservare-analysis/
├── config.toml             ← paths and model hyperparameters (edit recept_csv here)
├── requirements.txt        ← Python dependencies
├── llm_backend.py          ← LLM wrapper: Ollama + OpenAI
├── text_analysis_utils.py  ← text normalisation helpers
├── ollama_analyzer.py      ← legacy Ollama wrapper (kept for compatibility)
├── notebooks/              ← Jupyter notebooks 01–08
├── data/                   ← pre-computed outputs: CSV files + PNG figures
│   ├── pres_features.csv       w2v similarity scores per recipe
│   ├── ollama_labels.csv       LLM binary labels per recipe
│   ├── types_merged.csv        food term → semantic type taxonomy
│   ├── recipes_enriched.csv    ← main output: all labels merged
│   └── *.png                   figures (heatmaps, network, t-SNE, …)
├── models/
│   └── w2v.bin             ← pre-trained Word2Vec model (16 MB)
├── source_data/
│   ├── recipe_dataset_2.csv    input recipes (Dutch VOC era)
│   └── Food_terms.csv          food vocabulary reference list
└── docs/
    ├── analysis_summary.md     analysis write-up with figures
    ├── PLAN.md                 project plan
    └── analysis_plan.md        detailed analysis plan
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: historic_matcher` | Run `pip install -r requirements.txt` again |
| `FileNotFoundError: No w2v model found` | Check that `models/w2v.bin` exists |
| `FileNotFoundError: recipe_dataset_2.csv` | Check `recept_csv` path in `config.toml` |
| Ollama connection refused | Run `ollama serve` in a separate terminal |
| `OPENAI_API_KEY` not found | `export OPENAI_API_KEY="sk-..."` before `jupyter lab` |
| Notebook 05/07 fails on import | Install optional packages: `pip install sentence-transformers torch transformers` |

---

*Analysis by Rik Hoekstra — March 2026*
