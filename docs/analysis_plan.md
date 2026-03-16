# Analysis Plan — VOC Recipe Corpus

## Context

`Food_terms.csv` has ~742 vocabulary terms. The `Type` column is filled for only ~159 rows
(fish, vegetable, meat, fruit, sauce, alcoholic beverage, flower, condiment, seafood,
preservative, nut, grain, bakery, mushroom, dairy). ~583 rows have no type.

The goal is to:
1. Audit vocabulary coverage against the corpus
2. Extend the type classification to all terms using embeddings
3. Add finer-grained semantic classes (including preparation actions and implements)
4. Build a preservation-techniques analysis notebook

---

## Phase 1 — Vocabulary Coverage Audit

**Notebook:** `notebooks/04_vocab_coverage.ipynb`

- [x] Load `data/categories.csv` and `data/corpus.txt`
- [x] Count how many distinct tokens in `corpus.txt` are covered by at least one term in vocabulary
- [x] Identify the most frequent corpus tokens that have **no** vocabulary entry
      (candidates for new terms to add to `Food_terms.csv`)
- [x] Check which existing `Food_terms` entries never appear in the corpus
      (dead vocabulary — low priority)
- [x] Plot: token frequency rank vs. vocabulary coverage (coverage curve)
- [x] Export: `data/uncovered_tokens.csv` (token, freq, nearest_vocab_term, similarity)

---

## Phase 2 — Extended Type Classification

**Goal:** assign every blank-`Type` term to one of the target classes using embeddings.

### Target semantic classes

| Class | Examples |
|---|---|
| `vegetable` | wortel, ui, koolraap, peterselie |
| `fruit` | appel, peer, abrikoos, citroen |
| `meat` | rundvlees, varkensvlees, kip, lam |
| `fish` | snoek, haring, zalm, bokking |
| `seafood` | garnaal, kreeft, oester |
| `dairy` | boter, room, kaas, melk |
| `grain` | tarwe, rogge, meel, brood |
| `nut` | amandel, walnoot, hazelaar |
| `spice` | peper, kaneel, nootmuskaat, gember |
| `herb` | peterselie, tijm, rozemarijn, salie |
| `flower` | rozenwater, viooltje, lavendel |
| `sauce` | mosterd, jus, saus |
| `condiment` | azijn, zout, suiker, olie |
| `alcoholic_beverage` | wijn, bier, brandewijn |
| `preservative` | zout, pekel, azijn, suiker, rook |
| `preparation_action` | koken, braden, stoven, zouten, roken, drogen, pekelen, inmaken |
| `implement` | pan, ketel, pot, zeef, vijzel, braadspit |
| `other` | catch-all |

### Strategy

- [ ] **Step 2a — Seed-based w2v classification**
  - For each class, define 5–10 Dutch seed terms
  - Build mean seed vector per class from the trained `w2v.bin`
  - For each untyped term, assign the class whose seed vector has highest cosine similarity
  - Accept assignment only if similarity > threshold (e.g. 0.45); else mark `needs_review`
  - Save: `data/types_w2v.csv` (term, predicted_type, confidence)

- [ ] **Step 2b — Zero-shot multilingual transformer classification**
  - Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
    (small, fast, handles Dutch well, no fine-tuning needed)
  - Encode each term + encode class label names
  - Assign by cosine similarity
  - Save: `data/types_sbert.csv` (term, predicted_type, confidence)

- [ ] **Step 2c — Combine & review**
  - Where w2v and SBERT agree → high confidence, accept automatically
  - Where they disagree → flag for manual review
  - Merge with existing `Type` labels (existing labels take priority)
  - Save final: `data/types_merged.csv`
  - [ ] Spot-check ~50 low-confidence assignments manually

**Notebook:** `notebooks/05_classify_terms.ipynb`

---

## Phase 3 — Preservation Techniques Analysis

**Goal:** measure how preservation-related terms (salting, smoking, pickling, drying,
sugaring) distribute across recipes, and understand their structure through both a
network approach and a clustering approach. Where time metadata is available, analysis
is stratified by time period.

### Time layer mapping

The recipe dataset (`recipe_dataset_2.csv`) contains recipes from 9 distinct source
collections. Each collection corresponds to a known historical cookbook with a date.
The mapping must be added manually to `data/collection_periods.csv` (created by the
notebook as a skeleton). Approximate dates are given below for reference:

| Collection (Lookup Collection / PART_OF) | Approx. date | Period label |
|---|---|---|
| Een notabel boecxken van cokeryen | 1514 | early-16c |
| Een seer schonen, ende excellenten Coc-boeck | 1560 | mid-16c |
| Koock-boeck ofte familieren kevken-boeck | 1593 | late-16c |
| De Geoefende en Ervaren Keuken-Meester, Of de Verstandige Kok | ~1710 | early-18c |
| De volmaakte Hollandsche keuken-meid | 1746 | mid-18c |
| Aanhangzel van de volmaakte Hollandsche keuken-meid | ~1750 | mid-18c |
| Het Nederlands Kook-Boek | ~1820 | early-19c |
| Nieuwe Vaderlandsche Kookkunst | ~1808 | early-19c |
| Natuurlijk kookboek … | ~1860 | mid-19c |
| Practical texts on fermentation, Recipe dataset v0.2 | mixed | mixed |

> **TODO (manual):** verify dates and fill in `data/collection_periods.csv` before
> running the stratified analysis cells.

### Preservation term clusters to detect

| Technique | Dutch seed terms |
|---|---|
| Salting / pickling (pekel) | zout, pekel, zouten, pekelen, brine |
| Smoking | roken, gerookt, rookoven |
| Drying / curing | drogen, gedroogd, pekelen, gedroogde vis |
| Vinegar pickling | azijn, inleggen, inmaken, zuur |
| Sugar preserving | suiker, siroop, confiture, ingemaakt, kandij |
| Fermentation | gisten, zuren, bier, verzuren |

### Analysis approaches

#### 0 — Term co-occurrence and cross-group association (intermediate)

Before clustering recipes it is useful to understand:
1. **Technique × technique co-occurrence**: how often do the seed-term groups of two
   different techniques appear together in the same recipe?  
   → `data/technique_cooccurrence.csv` (6 × 6 symmetric matrix, counts + PMI)
2. **Top associated terms per technique**: for each technique, which vocabulary terms
   most frequently accompany its seeds?  
   → bar/heatmap across the full vocabulary list
3. **Ingredient type × technique association**: cross-tabulate food-type labels
   (from `data/types_merged.csv`) against which preservation techniques they appear
   with.  
   → `data/type_technique_crosstab.csv` + heatmap

This phase validates the seed vectors, surfaces unexpected co-occurrences (e.g.
salting + fermentation), and provides a richer description of each cluster before
cluster labels are assigned.

#### A — Clustering (stratified by time layer)
- [ ] Score each recipe per technique: mean w2v similarity of recipe tokens to each
      technique seed vector → recipe × technique feature matrix
- [ ] Hierarchical clustering (Ward linkage) on the feature matrix; dendrogram
- [ ] K-means for flat cluster labels (k chosen by elbow / silhouette)
- [ ] Once `collection_periods.csv` is filled: stratify clusters by time period
      (stacked bar or heatmap: cluster composition per period)
- [ ] Cross-tabulate dominant technique with ingredient type

#### B — Network (recipe similarity graph)
- [ ] Build recipe-to-recipe cosine similarity on the preservation feature matrix
- [ ] Threshold edges (e.g. cosine ≥ 0.4) → NetworkX graph
- [ ] Community detection (Louvain) to find preservation-practice communities
- [ ] Node attributes: dominant technique, time period, source collection
- [ ] Visualise with matplotlib spring layout, nodes coloured by community /
      technique, size ∝ degree
- [ ] Export as GraphML for further exploration in Gephi / pyvis if needed

#### C — Stratified temporal analysis (requires filled `collection_periods.csv`)
- [ ] Group recipes by `period_label`
- [ ] Plot technique score distributions per period (box plots or violin plots)
- [ ] Line chart: mean technique score over ordered time periods

**Notebook:** `notebooks/06_preservation_analysis.ipynb`

---

## Phase 3B — LLM Annotation with KWIC context

**Goal:** produce interpretable, per-recipe preservation-technique labels using a
locally-running LLM (Ollama / llama3.2) as the primary classifier. The w2v scoring
from Phase 3 serves as a sanity check; LLM labels are the authoritative output.

### Motivation

Seed-vector scoring measures *semantic proximity* but cannot reliably distinguish
recipes that merely *mention* a term from those that actively *describe* the
technique. An LLM can read a short context window and make that judgement — with its
reasoning visible and auditable.

### KWIC → LLM pipeline

The key insight is to **use KWIC snippets as the LLM input** rather than full
recipes. This:

- Keeps prompts small and inference fast (a KWIC window instead of a full page)
- Focuses the model on the relevant passage
- Produces a piece of textual evidence (the snippet) alongside each label,
  making results interpretable and easy to manually review

```
for each recipe
  for each technique (salting, smoking, drying, pickling, sugaring, fermentation)
    extract KWIC windows (±N tokens) around any seed term that fires
    → pass snippet(s) to Ollama
    → Ollama returns: {"label": true/false, "confidence": "high/medium/low",
                       "reason": "short Dutch explanation"}
  aggregate snippet labels → recipe-level label per technique
```

### Implementation details

- **KWIC window:** ±10 tokens around each matching seed term; combine up to 3
  windows per technique per recipe (truncate at 400 chars total to keep prompts
  small)
- **Prompt language:** English system prompt, recipe text passed as-is (historic
  Dutch); model: `llama3.2` (same as `ollama_analysis.ipynb`)
- **JSON output:** structured response with `label`, `confidence`, `reason`; parse
  with `json.loads`; fall back to regex if model returns prose
- **Batching:** tqdm progress bar; results cached to
  `data/ollama_labels_raw.jsonl` (one JSON object per snippet) so the run is
  resumable
- **Aggregation:** a recipe is labelled positive for a technique if ≥1 snippet
  returns `label: true` with confidence `high` or `medium`, *or* if ≥2 snippets
  return `label: true` at any confidence
- **Cross-validation:** compare LLM labels with w2v scores (ranked correlation,
  confusion matrix at a chosen score threshold); flag disagreements for manual
  review

### Outputs

| File | Contents |
|---|---|
| `data/ollama_labels_raw.jsonl` | one record per (recipe_id, technique, snippet): raw LLM response |
| `data/ollama_labels.csv` | recipe-level binary labels (one column per technique) + confidence |
| `data/ollama_vs_w2v.csv` | comparison table: LLM label, w2v score, agreement flag |
| `data/ollama_kwic_review.csv` | recipes where LLM and w2v disagree — for manual inspection |

**Notebook:** `notebooks/07_ollama_preservation.ipynb`

---

## Phase 4 — Integrate new type labels back into pipeline

- [ ] Add `type` column to `data/categories.csv` (from `types_merged.csv`)
- [ ] Update `config.toml` if needed for new output paths
- [ ] Re-run `historic-build-index` if phrase list changes
- [ ] Re-run `03_evaluate.ipynb` with type-stratified metrics

---

## File overview (after completion)

| File | Purpose |
|---|---|
| `data/uncovered_tokens.csv` | Corpus tokens not in vocabulary |
| `data/types_w2v.csv` | W2v seed-based type predictions |
| `data/types_sbert.csv` | SBERT zero-shot type predictions |
| `data/types_merged.csv` | Final merged type labels |
| `notebooks/04_vocab_coverage.ipynb` | Phase 1 |
| `notebooks/05_classify_terms.ipynb` | Phase 2 |
| `notebooks/06_preservation_analysis.ipynb` | Phase 3 (w2v scoring, clustering, network) |
| `data/ollama_labels_raw.jsonl` | Phase 3B: raw LLM snippet responses |
| `data/ollama_labels.csv` | Phase 3B: recipe-level LLM technique labels |
| `data/ollama_vs_w2v.csv` | Phase 3B: LLM vs w2v comparison |
| `data/ollama_kwic_review.csv` | Phase 3B: disagreements for manual review |
| `notebooks/07_ollama_preservation.ipynb` | Phase 3B (KWIC → Ollama annotation) |
