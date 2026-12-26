"""The simple search: passages found by meaning and by words, the best 30 to the model in one call.

It needs no server but a model for embeddings and one that writes. The passages come from a folder
of JSON files, each a list of `{"file": "Radar Basics.pdf", "page": 1, "section": "P-12", "text":
"..."}` (`section` may be missing). In the stored run they were agentic-mmdp's stored text units,
joined within a section and over at most two pages to pieces of up to 1,500 characters: 417
pieces of 34 documents. Method: cosine similarity of the embeddings and BM25 over the words each
rank all passages; a passage's score is the sum of 1/(60 + rank) over its first 200 places."""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from ragbench.client import CallFailed, Model, call
from ragbench.store import Row, Stop

SYSTEM = (
    "You answer questions from the passages shown and from nothing else. Give every value the "
    "passages state for the system asked about, with its unit, and the variant or mode it holds "
    "for, and name the passage. A value of another system does not belong in the answer, even "
    "when it stands beside it. When the passages do not give the value, say so.")
_WORD = re.compile(r"[a-zа-я0-9]+(?:[-/][a-z0-9]+)*")


def _words(text: str) -> list[str]:
    """The words, and the parts of joined ones: `sa-2` is `sa-2`, `sa` and `2`."""
    out = []
    for word in _WORD.findall(re.sub(r"[‐-―−]", "-", text.lower())):
        out += [word, *(p for p in re.split("[-/]", word) if p != word)]
    return out


def _unit(vector: list[float]) -> list[float]:
    size = math.sqrt(sum(x * x for x in vector)) or 1.0
    return [x / size for x in vector]


def embed(model: Model, texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    headers = {"Authorization": f"Bearer {model.key}"} if model.key else None
    for at in range(0, len(texts), 32):
        reply = call("POST", model.url.rstrip("/") + "/embeddings", headers=headers,
                     body={"model": model.name, "input": texts[at:at + 32]})
        try:
            out += [_unit(d["embedding"]) for d in sorted(reply["data"], key=lambda d: d["index"])]
        except (KeyError, TypeError):
            raise CallFailed("the reply holds no embeddings") from None
    return out


class Passages:
    def __init__(self, folder: Path) -> None:
        self.rows: list[Row] = []
        for path in sorted(folder.glob("*.json")):
            rows = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(rows, list) or not all(
                    isinstance(r, dict) and {"file", "page", "text"} <= r.keys() for r in rows):
                raise Stop(f"{path.name}: needs a list of passages with `file`, `page` and `text`")
            self.rows += rows
        if not self.rows:
            raise Stop(f"no passages in {folder}")
        self.texts = [f"{r['file']} | {r.get('section') or ''}\n{r['text']}"[:6000]
                      for r in self.rows]
        self.digest = hashlib.sha256("\0".join(self.texts).encode()).hexdigest()[:16]
        self._counts = [Counter(_words(t)) for t in self.texts]
        self._lengths = [sum(c.values()) for c in self._counts]
        self._in = Counter(w for c in self._counts for w in c)
        self._vectors: list[list[float]] | None = None

    def _by_words(self, question: str) -> list[float]:
        n, mean = len(self.rows), sum(self._lengths) / len(self.rows)
        scores = [0.0] * n
        for word in sorted(set(_words(question)) & self._in.keys()):
            rare = math.log(1 + (n - self._in[word] + 0.5) / (self._in[word] + 0.5))
            for i, c in enumerate(self._counts):
                if word in c:
                    scores[i] += rare * c[word] * 2.2 / (
                        c[word] + 1.2 * (0.25 + 0.75 * self._lengths[i] / mean))
        return scores

    def prepare(self, model: Model) -> None:
        """Embed the passages, once; not part of any answer's time."""
        if self._vectors is None:
            self._vectors = embed(model, self.texts)

    def find(self, question: str, model: Model, count: int) -> list[Row]:
        self.prepare(model)
        asked = embed(model, [question])[0]
        by_meaning = [sum(a * b for a, b in zip(asked, v, strict=True)) for v in self._vectors]
        fused: dict[int, float] = defaultdict(float)
        for scores in (by_meaning, self._by_words(question)):
            for rank, i in enumerate(sorted(range(len(scores)), key=lambda i: -scores[i])[:200]):
                fused[i] += 1 / (60 + rank)
        return [self.rows[i] for i in sorted(fused, key=lambda i: -fused[i])[:count]]


def prompt(question: str, found: list[Row]) -> list[dict[str, str]]:
    passages = "\n\n".join(
        f"[{n}] {r['file']}, page {r['page']}, {r.get('section') or ''}\n{r['text']}"
        for n, r in enumerate(found, 1))
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Question: {question}\n\n{passages}"}]
