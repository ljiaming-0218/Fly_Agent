"""Small persistent BM25 index with Chinese character ngrams and exact identifiers."""

from collections import Counter, defaultdict
import math
from pathlib import Path
import re
import unicodedata

from .corpus import IndexingError, atomic_json, hash_value

TOKENIZER_VERSION = "nfkc-cjk-bigrams-identifiers-v1"
PATTERN = re.compile(r"[a-z0-9_]+(?:[.-][a-z0-9_]+)*|[\u3400-\u4dbf\u4e00-\u9fff]+")


def tokenize(text: str) -> list[str]:
    text = unicodedata.normalize("NFKC", text).lower()
    tokens = []
    for match in PATTERN.finditer(text):
        term = match.group()
        if re.match(r"[\u3400-\u4dbf\u4e00-\u9fff]", term):
            tokens.extend(term[i:i + 2] for i in range(len(term) - 1)) if len(term) > 1 else tokens.append(term)
        else:
            tokens.append(term)
            if re.fullmatch(r"\d+-\d+-\d+", term):
                # Retain the full code; individual numeric components remain searchable.
                tokens.extend(term.split("-"))
    # Preserve field/value queries and common multiword model names as complete terms too.
    tokens.extend(re.findall(r"[a-z_]+\s*=\s*\d+", text))
    tokens = [re.sub(r"\s*=\s*", "=", term) for term in tokens]
    tokens.extend(re.sub(r"\s+", " ", match.group()) for match in re.finditer(
        r"\b(?:matrice|mavic)\s+\d+[a-z]*(?:\s+rtk)?\b", text))
    return tokens


class BM25Index:
    def __init__(self, payload: dict):
        self.payload = payload
        if payload.get("tokenizer_version") != TOKENIZER_VERSION:
            raise IndexingError("BM25 分词版本不匹配，请重新构建。")
        expected = payload.get("payload_sha256")
        if expected != hash_value({k: v for k, v in payload.items() if k != "payload_sha256"}):
            raise IndexingError("BM25 文件校验失败。")
        self.ids = payload["chunk_ids"]
        self.lengths = payload["document_lengths"]
        self.postings = payload["postings"]
        self.k1, self.b = payload["k1"], payload["b"]
        self.average = sum(self.lengths) / len(self.lengths) if self.lengths else 0

    @classmethod
    def build(cls, records: list[dict], version: str, k1: float = 1.2, b: float = 0.75):
        if not records or len({r["chunk_id"] for r in records}) != len(records):
            raise IndexingError("BM25 语料为空或 ID 重复。")
        if not math.isfinite(k1) or k1 <= 0 or not math.isfinite(b) or not 0 <= b <= 1:
            raise IndexingError("BM25 参数无效。")
        postings = defaultdict(list)
        lengths = []
        for index, record in enumerate(records):
            terms = tokenize(record["content"] + " " + " ".join(record.get("aliases") or []))
            counts = Counter(terms)
            lengths.append(len(terms))
            for term, count in counts.items():
                postings[term].append([index, count])
        payload = {"format_version": 1, "tokenizer_version": TOKENIZER_VERSION,
                   "corpus_version": version, "k1": k1, "b": b,
                   "chunk_ids": [r["chunk_id"] for r in records],
                   "content_hashes": {r["chunk_id"]: r["content_sha256"] for r in records},
                   "document_lengths": lengths, "postings": dict(postings)}
        payload["payload_sha256"] = hash_value(payload)
        return cls(payload)

    def save(self, path: Path) -> None:
        atomic_json(path, self.payload)

    @classmethod
    def load(cls, path: Path):
        import json
        try:
            return cls(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise IndexingError(f"BM25 索引无效：{path}") from exc

    def search(self, query: str, limit: int = 20,
               allowed_ids: set[str] | None = None) -> list[dict]:
        if limit <= 0 or not self.average:
            return []
        allowed = None
        if allowed_ids is not None:
            allowed = {index for index, chunk_id in enumerate(self.ids) if chunk_id in allowed_ids}
            if not allowed:
                return []
        scores = defaultdict(float)
        count = len(allowed) if allowed is not None else len(self.ids)
        for term in set(tokenize(query)):
            postings = self.postings.get(term, [])
            if allowed is not None:
                postings = [[index, frequency] for index, frequency in postings if index in allowed]
            if not postings:
                continue
            idf = math.log1p((count - len(postings) + 0.5) / (len(postings) + 0.5))
            for index, frequency in postings:
                denominator = frequency + self.k1 * (1 - self.b + self.b * self.lengths[index] / self.average)
                scores[index] += idf * frequency * (self.k1 + 1) / denominator
        ordered = sorted(scores.items(), key=lambda item: (-item[1], self.ids[item[0]]))[:limit]
        return [{"chunk_id": self.ids[index], "score": score, "rank": rank,
                 "corpus_version": self.payload["corpus_version"]}
                for rank, (index, score) in enumerate(ordered, 1) if score > 0]
