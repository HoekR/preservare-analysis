"""
text_analysis_utils.py
-----------------------
Reusable utilities for embedding-based text analysis using transformer models
(designed for GysBERT / Dutch historical text, but model-agnostic).

Typical usage in a notebook:
    from text_analysis_utils import GysberEmbedder, get_vocab_stats, extract_food_snippets, ...

    embedder = GysberEmbedder()                   # loads model onto best device
    emb = embedder.get_embedding("een zin")
    batches = embedder.get_embeddings_batch(["zin 1", "zin 2"])
"""

import re
import random
import ast
from typing import Optional

import numpy as np
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel


# ---------------------------------------------------------------------------
# Model wrapper
# ---------------------------------------------------------------------------

class GysberEmbedder:
    """
    Wraps a HuggingFace transformer model and tokenizer for generating
    sentence/token embeddings with mean pooling.

    Args:
        model_name (str): HuggingFace model identifier.
                          Defaults to "emanjavacas/gysbert".
        device (str | None): Force a specific device ("cpu", "mps", "cuda").
                              If None, auto-detects MPS > CUDA > CPU.
    """

    def __init__(
        self,
        model_name: str = "emanjavacas/gysbert",
        device: Optional[str] = None,
    ):
        if device is not None:
            self.device = torch.device(device)
        elif torch.backends.mps.is_available():
            self.device = torch.device("mps")
        elif torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            self.device = torch.device("cpu")

        print(f"Using device: {self.device}")
        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name).to(self.device)

    def get_embedding(self, text: str) -> np.ndarray:
        """Returns a mean-pooled embedding for a single text string."""
        inputs = self.tokenizer(
            text, return_tensors="pt", truncation=True, max_length=512
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.no_grad():
            outputs = self.model(**inputs)
        return outputs.last_hidden_state.mean(dim=1).squeeze().cpu().numpy()

    def get_embeddings_batch(
        self, texts: list[str], batch_size: int = 64
    ) -> np.ndarray:
        """
        Returns mean-pooled embeddings for a list of texts.
        Processes texts in batches to avoid OOM on large inputs.
        """
        all_embeddings = []
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            inputs = self.tokenizer(
                batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=512,
            )
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = self.model(**inputs)
            all_embeddings.append(outputs.last_hidden_state.mean(dim=1).cpu().numpy())
        return np.vstack(all_embeddings)


# ---------------------------------------------------------------------------
# Passage retrieval
# ---------------------------------------------------------------------------

def extract_best_passages(
    text: str,
    query_emb: np.ndarray,
    embedder: GysberEmbedder,
    top_k: int = 3,
) -> list[tuple[float, str]]:
    """
    Splits *text* into sentences and ranks them by cosine similarity to
    *query_emb* using *embedder*.

    Returns:
        List of (score, sentence) tuples, sorted best-first.
    """
    sentences = [
        s.strip()
        for s in text.replace("?", ".").replace("!", ".").split(".")
        if len(s.strip()) > 20
    ]
    if not sentences:
        return []

    sent_embs = embedder.get_embeddings_batch(sentences)

    # Cosine similarity
    norm_sent = sent_embs / np.linalg.norm(sent_embs, axis=1, keepdims=True)
    norm_query = query_emb / np.linalg.norm(query_emb)
    scores = np.dot(norm_sent, norm_query).flatten()

    top_indices = np.argsort(scores)[::-1][:top_k]
    return [(float(scores[idx]), sentences[idx]) for idx in top_indices]


# ---------------------------------------------------------------------------
# Vocabulary scoring
# ---------------------------------------------------------------------------

def get_vocab_stats(text: str, vocab: list[str]) -> tuple[int, list[str]]:
    """
    Counts how many terms from *vocab* appear in *text* (word-boundary match).

    Returns:
        (count, found_terms) where found_terms is the list of matched terms.
    """
    text_lower = text.lower()
    found = []
    count = 0
    for term in vocab:
        if term in text_lower:  # fast pre-check
            if re.search(r"\b" + re.escape(term) + r"\b", text_lower):
                count += 1
                found.append(term)
    return count, found


# ---------------------------------------------------------------------------
# N-gram language model helpers
# ---------------------------------------------------------------------------

def generate_ngrams(tokens: list[str], n: int) -> list[str]:
    """Returns a list of space-joined n-grams from *tokens*."""
    return [" ".join(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def calculate_bigram_probability(ngrams: list[str], ngram: str) -> float:
    """
    Estimates maximum-likelihood bigram probability P(w2 | w1)
    for the given *ngram* ('w1 w2') from *ngrams*.
    """
    prefix = ngram.split(" ")[0]
    count_ngram = ngrams.count(ngram)
    count_prefix = sum(1 for ng in ngrams if ng.startswith(prefix + " "))
    if count_prefix == 0:
        return 0.0
    return count_ngram / count_prefix


def generate_sentences(
    vocab: list[str], bigrams: list[str], num_sentences: int
) -> list[str]:
    """
    Generates *num_sentences* two-token 'sentences' by randomly walking
    a bigram model built from *bigrams*.

    Args:
        vocab: The vocabulary list (used for the starting token).
        bigrams: Space-joined bigrams (from :func:`generate_ngrams`).
        num_sentences: How many sentences to generate.
    """
    sentences = []
    current_word = vocab[0]
    for _ in range(num_sentences):
        candidates = [ng for ng in bigrams if ng.startswith(current_word + " ")]
        if not candidates:
            break
        next_ng = random.choice(candidates)
        next_word = next_ng.split(" ")[1]
        sentences.append(f"{current_word} {next_word}")
        current_word = next_ng.split(" ")[0]
    return sentences


# ---------------------------------------------------------------------------
# Snippet extraction
# ---------------------------------------------------------------------------

def extract_food_snippets(row: pd.Series, window: int = 2) -> list[str]:
    """
    Extracts context snippets around sentences that contain food terms.

    Expects *row* to have 'text' and 'found_terms' fields (as produced by
    :func:`get_vocab_stats` applied to a DataFrame).

    Args:
        row: A pandas Series with at least 'text' and 'found_terms' keys.
        window: Number of sentences before/after the matching sentence to include.

    Returns:
        List of snippet strings (merged windows).
    """
    text = row["text"]
    terms = row["found_terms"]

    if not terms or pd.isna(text):
        return []

    raw_sentences = re.split(r"(?<=[.?!])\s+", text)
    sentences = [s.strip() for s in raw_sentences if s.strip()]
    if not sentences:
        return []

    hit_indices: set[int] = set()
    for idx, sent in enumerate(sentences):
        sent_lower = sent.lower()
        for term in terms:
            if re.search(r"\b" + re.escape(term) + r"\b", sent_lower):
                hit_indices.add(idx)
                break

    if not hit_indices:
        return []

    ranges = [
        (max(0, hit - window), min(len(sentences), hit + window + 1))
        for hit in sorted(hit_indices)
    ]

    # Merge overlapping ranges
    merged: list[tuple[int, int]] = []
    cur_start, cur_end = ranges[0]
    for next_start, next_end in ranges[1:]:
        if next_start < cur_end:
            cur_end = max(cur_end, next_end)
        else:
            merged.append((cur_start, cur_end))
            cur_start, cur_end = next_start, next_end
    merged.append((cur_start, cur_end))

    return [" ".join(sentences[s:e]) for s, e in merged]


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------

def deduplicate_snippets(snippets_df: pd.DataFrame) -> pd.DataFrame:
    """
    Removes exact duplicate snippets and snippets that are substrings of a
    longer snippet from the same document.

    Args:
        snippets_df: DataFrame with at least 'doc_id' and 'snippet' columns.

    Returns:
        Deduplicated DataFrame.
    """
    dedup_df = snippets_df.drop_duplicates(subset=["snippet"])
    dedup_records = []
    for _doc_id, group in dedup_df.groupby("doc_id"):
        group_snippets = group["snippet"].tolist()
        kept = [
            s
            for s in group_snippets
            if not any(
                (s != other) and (s in other) for other in group_snippets
            )
        ]
        dedup_records.extend(
            group[group["snippet"].isin(kept)].to_dict("records")
        )
    return pd.DataFrame(dedup_records)


# ---------------------------------------------------------------------------
# Label mapping
# ---------------------------------------------------------------------------

def get_labels_for_snippet(
    matched_terms, keyword_to_label: dict
) -> list:
    """
    Maps a list of matched terms to their manual cluster labels.

    Args:
        matched_terms: A list of term strings (or a string representation of one).
        keyword_to_label: Mapping from term string to label.

    Returns:
        Deduplicated list of labels for the terms found in *keyword_to_label*.
    """
    if not isinstance(matched_terms, list):
        try:
            matched_terms = ast.literal_eval(matched_terms)
        except Exception:
            return []
    return list(
        {
            keyword_to_label[term]
            for term in matched_terms
            if term in keyword_to_label
        }
    )
