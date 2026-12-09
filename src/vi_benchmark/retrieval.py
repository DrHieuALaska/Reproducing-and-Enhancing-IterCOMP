"""VixSTORY Stage-1 retrieval over fixed, title-free passage bodies."""
from collections import Counter, defaultdict
from dataclasses import asdict
import math
import re
import time

import numpy as np

from itercomp.embedding import create_encoder
from .data import normalize

TOP_K = (10, 15)
BM25_K1 = 1.5
BM25_B = 0.75
HYBRID_DENSE_WEIGHT = 0.6
EMBEDDING_RUNTIME_FIELDS = frozenset({"device", "cache_dir", "local_files_only", "mock_representations"})


class BM25Index:
    def __init__(self, texts):
        documents = [Counter(self.tokens(text)) for text in texts]
        lengths = np.array([sum(tokens.values()) for tokens in documents])
        length_normalization = BM25_K1 * (1 - BM25_B + BM25_B * lengths / (lengths.mean() or 1))
        postings = defaultdict(list)
        for idx, document in enumerate(documents):
            for term, count in document.items():
                saturation = count * (BM25_K1 + 1) / (count + length_normalization[idx])
                postings[term].append((idx, saturation))
        self.size = len(texts)
        self.postings = {}
        for term, occurrences in postings.items():
            indices, weights = zip(*occurrences)
            idf = math.log1p((self.size - len(indices) + 0.5) / (len(indices) + 0.5))
            self.postings[term] = np.asarray(indices), np.asarray(weights) * idf

    @staticmethod
    def tokens(text):
        return re.findall(r"[^\W_]+", normalize(text))

    def score(self, question):
        scores = np.zeros(self.size)
        for term, count in Counter(self.tokens(question)).items():
            match = self.postings.get(term)
            if match is not None:
                indices, weights = match
                scores[indices] += weights * count
        return scores


class HybridIndex:
    def __init__(self, texts, passage_ids, config):
        self.encoder = create_encoder(config)
        try:
            representations = self.encoder.encode(texts, passage_ids)
            self.dense = np.asarray([representation.dense for representation in representations], dtype=np.float32)
            postings = defaultdict(list)
            for idx, representation in enumerate(representations):
                for token, weight in representation.lexical.items():
                    postings[token].append((idx, weight))
            self.postings = {}
            for token, occurrences in postings.items():
                indices, weights = zip(*occurrences)
                self.postings[token] = np.asarray(indices), np.asarray(weights, dtype=np.float32)
        except BaseException:
            self.close()
            raise

    def score_batch(self, questions):
        if not questions:
            return
        ids, texts = zip(*questions)
        queries = self.encoder.encode(list(texts), list(ids))
        dense_scores = np.asarray([representation.dense for representation in queries], dtype=np.float32) @ self.dense.T
        for query, dense in zip(queries, dense_scores, strict=True):
            lexical = np.zeros(len(self.dense), dtype=np.float32)
            for token, weight in query.lexical.items():
                match = self.postings.get(token)
                if match is not None:
                    indices, weights = match
                    lexical[indices] += weight * weights
            yield HYBRID_DENSE_WEIGHT * dense + (1 - HYBRID_DENSE_WEIGHT) * lexical

    def close(self):
        self.encoder.close()


def settings(method, embedding):
    if method == "bm25":
        return {"k1": BM25_K1, "b": BM25_B, "tokenizer": "NFC, casefold, discard Unicode punctuation, Unicode words",
                "fields": ["text"], "tie_break": "passage_id"}
    if method == "hybrid":
        frozen_embedding = {key: value for key, value in asdict(embedding).items()
                            if key not in EMBEDDING_RUNTIME_FIELDS}
        return {"embedding": frozen_embedding, "dense_weight": HYBRID_DENSE_WEIGHT,
                "sparse_weight": 1 - HYBRID_DENSE_WEIGHT, "score": "weighted sum of dense and sparse dot products",
                "fields": ["text"], "tie_break": "passage_id"}
    raise ValueError(f"Unknown retriever: {method}")


def rank_corpus(questions, corpus, method, k, embedding):
    """Accept question IDs and strings only. Record amortized batch time for hybrid."""
    passage_ids = sorted(corpus)
    texts = [corpus[pid]["text"] for pid in passage_ids]
    if k < 1 or k > len(texts):
        raise ValueError(f"Invalid K={k} for {len(texts)} passages")
    start = time.perf_counter()
    index = BM25Index(texts) if method == "bm25" else HybridIndex(texts, passage_ids, embedding)
    build_seconds = time.perf_counter() - start

    def rank(scores):
        if not np.isfinite(scores).all():
            raise ValueError("Retriever returned nonfinite scores")
        return [(passage_ids[idx], float(scores[idx])) for idx in np.argsort(-scores, kind="stable")[:k]]

    try:
        results = []
        batch_size = 1 if method == "bm25" else embedding.batch_size
        for offset in range(0, len(questions), batch_size):
            batch = questions[offset:offset + batch_size]
            start = time.perf_counter()
            scores = ([index.score(question) for _, question in batch] if method == "bm25"
                      else index.score_batch(batch))
            ordered = [rank(row) for row in scores]
            seconds_per_question = (time.perf_counter() - start) / len(batch)
            results.extend((ranking, seconds_per_question) for ranking in ordered)
        return results, build_seconds
    finally:
        if method == "hybrid":
            index.close()


def pool_metrics(gold_ids, passage_ids):
    gold = set(gold_ids)
    matched = gold.intersection(passage_ids)
    return {"recall_at_k": len(matched) / len(gold), "all_support_in_pool": matched == gold,
            "no_gold_in_pool": not matched}


def retrieval_summary(questions, gold, rankings, k):
    rows = [pool_metrics(gold[rid]["gold_passage_ids"], [pid for pid, _ in ranking[:k]])
            for (rid, _), (ranking, _) in zip(questions, rankings, strict=True)]
    return {"n": len(rows), **{key: sum(row[key] for row in rows) / len(rows) for key in rows[0]}}
