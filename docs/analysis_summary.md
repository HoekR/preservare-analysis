# Analysis Summary — VOC Recipe Corpus: Preservation Techniques

**Author:** Rik Hoekstra  
**Date:** March 2026  
**Corpus:** Dutch historical cookbooks, 16th–19th century  
**Focus:** Food preservation techniques (salting, smoking, drying, pickling, sugaring, fermentation)

---

## Pipeline overview

```
Raw recipe corpus (recipe_dataset_2.csv)
         │
         ▼
┌─────────────────────────────────┐
│  Phase 1 · Vocabulary audit     │  notebook 04
│  – token coverage check         │
│  – uncovered_tokens.csv         │
│  – dead_vocab.csv               │
└──────────────┬──────────────────┘
               │
               ▼
┌─────────────────────────────────┐
│  Phase 2 · Term classification  │  notebook 05
│  – w2v seed-based labels        │
│  – SBERT zero-shot labels       │
│  – types_merged.csv             │
└──────────────┬──────────────────┘
               │
         ┌─────┴──────┐
         ▼            ▼
┌──────────────────┐  ┌──────────────────────────────────┐
│  Phase 3 · w2v   │  │  Phase 3B · KWIC → Ollama LLM   │
│  scoring,        │  │  – KWIC context extraction       │
│  clustering &    │  │  – llama3.2 snippet annotation   │
│  network         │  │  – ollama_labels.csv             │
│  notebook 06     │  │  notebook 07                     │
│  pres_features   │  └──────────────┬───────────────────┘
└────────┬─────────┘                 │
         └──────────────┬────────────┘
                        ▼
            ┌───────────────────────┐
            │  Cross-validation     │
            │  ollama_vs_w2v.csv    │
            │  agreement heatmap    │
            │  temporal heatmap     │
            └───────────────────────┘
```

Each phase feeds the next:
- Phase 1 identifies coverage gaps that motivated the extended classification in Phase 2.
- Phase 2's type labels enrich recipe metadata used in Phase 3 clustering.
- Phase 3 produces continuous w2v scores (`pres_features.csv`) as a quantitative baseline.
- Phase 3B uses KWIC snippets to anchor LLM annotation to specific textual evidence, then validates against the Phase 3 baseline.

---

## Phase 1 — Vocabulary Coverage Audit
**Notebook:** `notebooks/04_vocab_coverage.ipynb`  
**Outputs:** `data/uncovered_tokens.csv`, `data/dead_vocab.csv`

Tokenised the corpus, normalised historic spelling with `normalize_hist_dutch`, counted
token frequencies, and cross-referenced against the controlled vocabulary in
`data/categories.csv`.

**Results:**
- Identified high-frequency corpus tokens absent from the vocabulary (candidates for addition).
- Identified vocabulary entries that never appear in the corpus (low priority / dead vocabulary).

---

## Phase 2 — Extended Term Classification
**Notebook:** `notebooks/05_classify_terms.ipynb`  
**Outputs:** `data/types_w2v.csv`, `data/types_sbert.csv`, `data/types_merged.csv`, `data/types_review.csv`

Assigned a semantic type to all vocabulary terms that lacked one, using two complementary methods:

| Method | Approach |
|---|---|
| **w2v seed classification** | Mean vector of hand-picked seeds per class; assign by cosine similarity |
| **SBERT zero-shot** | Encode terms and class labels with `paraphrase-multilingual-MiniLM-L12-v2`; assign by cosine similarity |

Where both methods agree → accepted automatically. Disagreements flagged in `types_review.csv`.

**Target types:** vegetable, fruit, meat, fish, seafood, dairy, grain, nut, spice, herb, flower, sauce, condiment, alcoholic_beverage, preservative, preparation_action, implement, other.

---

## Phase 3 — w2v Preservation Scoring, Clustering & Network
**Notebook:** `notebooks/06_preservation_analysis.ipynb`  
**Outputs:** `data/pres_features.csv`, `data/technique_cooccurrence.csv`, `data/dendrogram.png`, `data/tsne_clusters.png`, `data/cluster_profiles.png`, `data/network_preservation.graphml`, `data/heatmap_period.png`

Scored every recipe on six preservation techniques using word2vec cosine similarity, then
found structure via hierarchical clustering and a similarity network.

| Step | What it does |
|---|---|
| **Seed scoring** | Mean cosine sim of recipe tokens vs. technique seed vectors → `pres_features.csv` |
| **Co-occurrence** | PMI between technique pairs across recipes |
| **Top terms** | Most associated vocabulary terms per technique |
| **Clustering** | Ward hierarchical + k-means (k=4) on feature matrix |
| **Network** | Cosine-threshold graph + Louvain community detection → GraphML |
| **Temporal** | Technique score distribution by collection period (heatmap) |

**Key observations:**
- Positive PMI between *salting* and *fermentation*: reflects historical brined/fermented fish practices.
- *Sugaring* and *pickling* rarely co-occur — competing preservation strategies.
- Four clusters map roughly onto: (1) sugar-based, (2) salt/smoke, (3) vinegar pickling, (4) no clear preservation.
- Louvain network communities closely match k-means cluster assignments.

**Caveat:** w2v scores measure *semantic proximity to seed terms*, not whether the technique is
actually described. A recipe mentioning "azijn" in a salad dressing will score positively for
pickling. Phase 3B addresses this.

---

## Phase 3B — KWIC → Ollama LLM Annotation
**Notebook:** `notebooks/07_ollama_preservation.ipynb`  
**Outputs:** `data/ollama_labels_raw.jsonl`, `data/ollama_labels.csv`, `data/ollama_vs_w2v.csv`, `data/ollama_kwic_review.csv`, `data/ollama_vs_w2v_agreement.png`, `data/ollama_heatmap_period.png`

### Pipeline

```
recipe text
    │
    ▼  normalize_hist_dutch → tokenise
    │
    ├─ for each technique: find seed terms
    │   → extract ±10-token KWIC windows (up to 3, max 400 chars)
    │
    ▼
snippet ──► llama3.2 (via Ollama)
            prompt: "Is this passage describing [technique]?"
            output: {"label": true/false, "confidence": "high/medium/low",
                     "reason": "..."}
    │
    ▼
aggregate snippet labels → recipe-level binary label
  rule: positive if ≥1 high/medium-confidence positive snippet
         OR ≥2 positive snippets at any confidence
    │
    ├── ollama_labels.csv
    └── cross-validate vs pres_features.csv (w2v threshold = 0.30)
```

### Why KWIC rather than full recipes?

- Keeps prompts small and inference fast.
- Focuses the model on the relevant passage.
- Produces a piece of textual evidence alongside each label — auditable by humans.
- Results are cached to `ollama_labels_raw.jsonl`, making long runs resumable.

### Agreement heatmap (LLM vs w2v)

| Quadrant | Meaning |
|---|---|
| **both ✓** | Strong positive — both methods agree the technique is present |
| **LLM only** | LLM found descriptive evidence w2v missed (w2v false negative) |
| **w2v only** | Seed term present but LLM judged it incidental (w2v false positive) |
| **both ✗** | Genuine negative — technique absent |

High "w2v only" for *sugaring* and *pickling* confirms that seed terms like `suiker`
and `azijn` fire in many non-preservation contexts. The LLM discriminates these cases;
w2v alone cannot.

### Temporal trend (provisional)

- Sugar-based techniques dominate the 16th-century collections.
- Smoking and drying gain prominence in the 18th-century middle-class cookbooks.
- Requires verified `data/collection_periods.csv` to be definitive.

---

## Output file register

| File | Phase | Contents |
|---|---|---|
| `data/uncovered_tokens.csv` | 1 | High-frequency corpus tokens not in vocabulary |
| `data/dead_vocab.csv` | 1 | Vocabulary entries never seen in corpus |
| `data/types_w2v.csv` | 2 | w2v seed-based type predictions |
| `data/types_sbert.csv` | 2 | SBERT zero-shot type predictions |
| `data/types_merged.csv` | 2 | Final merged type labels |
| `data/types_review.csv` | 2 | Terms where w2v and SBERT disagreed |
| `data/pres_features.csv` | 3 | Recipe × technique w2v score matrix |
| `data/technique_cooccurrence.csv` | 3 | Technique pair PMI matrix |
| `data/technique_term_association.csv` | 3 | Top vocab terms per technique |
| `data/collection_periods.csv` | 3 | Collection → time-period mapping (needs manual verification) |
| `data/dendrogram.png` | 3 | Hierarchical clustering dendrogram |
| `data/tsne_clusters.png` | 3 | t-SNE recipe embedding coloured by cluster |
| `data/cluster_profiles.png` | 3 | Heatmap of mean technique score per cluster |
| `data/network_preservation.graphml` | 3 | Recipe similarity network (Gephi-ready) |
| `data/network_preservation.png` | 3 | Network visualisation |
| `data/heatmap_period.png` | 3 | Technique scores × time period (w2v) |
| `data/ollama_labels_raw.jsonl` | 3B | One record per (recipe, technique, snippet) |
| `data/ollama_labels.csv` | 3B | Recipe-level binary LLM labels |
| `data/ollama_vs_w2v.csv` | 3B | LLM label vs w2v score comparison |
| `data/ollama_kwic_review.csv` | 3B | LLM–w2v disagreements for manual review |
| `data/ollama_vs_w2v_agreement.png` | 3B | Agreement quadrant heatmap |
| `data/ollama_heatmap_period.png` | 3B | LLM technique labels × time period |

---

## Phase 4 — Full combined analysis (notebook 08)
**Notebook:** `notebooks/08_full_analysis.ipynb`  
**Outputs:** `data/pres_features.csv`, `data/ollama_labels_raw.jsonl`, `data/ollama_labels.csv`, `data/ollama_vs_w2v.csv`, `data/agreement_heatmap.png`, `data/pmi_heatmap.png`, `data/temporal_heatmap.png`

End-to-end standalone notebook reproducing the full pipeline in a single file:

| Section | Method | Output |
|---|---|---|
| **1 Seed terms** | TECHNIQUES dict — 6 techniques, 36 seed forms | in-memory |
| **2 w2v scoring** | Mean cosine sim recipe ↔ seed vectors | `pres_features.csv` (cached) |
| **3 KWIC** | ±10-token windows, up to 3 per recipe-technique | `kwic_df` |
| **4 Ollama annotation** | llama3.2 YES/NO per snippet, streams to JSONL (resumable) | `ollama_labels_raw.jsonl` |
| **5 Aggregate** | Majority vote per (recipe, technique) → wide pivot | `ollama_labels.csv` |
| **6 Cross-validate** | w2v binary (threshold ≥ 0.30) vs LLM label → quadrant heatmap | `agreement_heatmap.png` |
| **7 Co-occurrence PMI** | PMI matrix on LLM labels → coolwarm heatmap | `pmi_heatmap.png` |
| **8 Temporal analysis** | LLM-positive fraction in 25-year bins from `Lookup Date` | `temporal_heatmap.png` |

### Graphs

**§6 Agreement quadrant: w2v vs LLM**

![Agreement heatmap](../data/agreement_heatmap.png)

Each cell shows the count of (recipe, technique) pairs in one of four quadrants: both methods positive, LLM only, w2v only, or both negative.

---

**§7 Technique co-occurrence (PMI)**

![PMI heatmap](../data/pmi_heatmap.png)

Positive values (warm colours) indicate techniques that co-occur more than expected by chance; negative values indicate avoidance.

---

**§8 Temporal analysis — LLM-positive fraction per 25-year period**

![Temporal heatmap](../data/temporal_heatmap.png)

Colour intensity = fraction of recipes in that period labelled positive by the LLM for that technique. Dates sourced from `Lookup Date` column (question marks stripped).

---

### Temporal analysis notes

- Date source: `Lookup Date` column (question marks stripped before parsing).
- Recipes are binned into 25-year periods; the mean LLM-positive fraction per technique is shown as a colour-coded heatmap.
- `temporal_heatmap.png` supersedes the provisional `ollama_heatmap_period.png` from notebook 07.

---

## Output file register

| File | Phase | Contents |
|---|---|---|
| `data/uncovered_tokens.csv` | 1 | High-frequency corpus tokens not in vocabulary |
| `data/dead_vocab.csv` | 1 | Vocabulary entries never seen in corpus |
| `data/types_w2v.csv` | 2 | w2v seed-based type predictions |
| `data/types_sbert.csv` | 2 | SBERT zero-shot type predictions |
| `data/types_merged.csv` | 2 | Final merged type labels |
| `data/types_review.csv` | 2 | Terms where w2v and SBERT disagreed |
| `data/pres_features.csv` | 3/4 | Recipe × technique w2v score matrix |
| `data/technique_cooccurrence.csv` | 3 | Technique pair PMI matrix |
| `data/technique_term_association.csv` | 3 | Top vocab terms per technique |
| `data/collection_periods.csv` | 3 | Collection → time-period mapping (needs manual verification) |
| `data/dendrogram.png` | 3 | Hierarchical clustering dendrogram |
| `data/tsne_clusters.png` | 3 | t-SNE recipe embedding coloured by cluster |
| `data/cluster_profiles.png` | 3 | Heatmap of mean technique score per cluster |
| `data/network_preservation.graphml` | 3 | Recipe similarity network (Gephi-ready) |
| `data/network_preservation.png` | 3 | Network visualisation |
| `data/heatmap_period.png` | 3 | Technique scores × time period (w2v) |
| `data/ollama_labels_raw.jsonl` | 3B/4 | One record per (recipe, technique, snippet) |
| `data/ollama_labels.csv` | 3B/4 | Recipe-level binary LLM labels (wide) |
| `data/ollama_vs_w2v.csv` | 3B/4 | LLM label vs w2v score comparison |
| `data/ollama_kwic_review.csv` | 3B | LLM–w2v disagreements for manual review |
| `data/ollama_vs_w2v_agreement.png` | 3B | Agreement quadrant heatmap (notebook 07) |
| `data/ollama_heatmap_period.png` | 3B | LLM technique labels × time period (notebook 07) |
| `data/agreement_heatmap.png` | 4 | Agreement quadrant heatmap (notebook 08) |
| `data/pmi_heatmap.png` | 4 | PMI co-occurrence heatmap (LLM labels) |
| `data/temporal_heatmap.png` | 4 | LLM-positive fraction per 25-year period |
| `data/recipes_enriched.csv` | 4 | All recipes with w2v scores, LLM labels, and ingredient-type counts |

---

## Next steps

- [ ] Review ~50 rows in `data/ollama_kwic_review.csv` to estimate LLM labelling accuracy
- [ ] Run notebook 08 with `SAMPLE_N = None` for full-corpus annotation
- [ ] Merge LLM labels back into recipe metadata for downstream querying
