from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Protocol, Sequence

from ..retrieval.hybrid import Document

SENTENCE_SPLIT: re.Pattern[str] = re.compile(r"(?<=[.!?؟])\s+")


class GenerationError(Exception):
    pass


class EmptyContextError(GenerationError):
    pass


@dataclass(frozen=True)
class CitedAnswer:
    answer: str
    citations: tuple[str, ...]
    confidence: float


class AnswerGenerator(Protocol):
    def generate(self, query: str, contexts: Sequence[Document]) -> CitedAnswer: ...


class ExtractiveCitedGenerator:
    def __init__(self, min_confidence: float = 0.15) -> None:
        self._min_confidence = min_confidence

    def generate(self, query: str, contexts: Sequence[Document]) -> CitedAnswer:
        if not contexts:
            raise EmptyContextError("no retrieved documents to ground an answer")
        query_terms = {t.lower() for t in re.findall(r"[\w‌]+", query)}
        best_sentence = ""
        best_score = 0.0
        best_source = ""
        for document in contexts:
            for sentence in SENTENCE_SPLIT.split(document.text):
                terms = {w.lower() for w in re.findall(r"[\w‌]+", sentence)}
                if not terms:
                    continue
                overlap = len(terms & query_terms) / max(1, len(terms))
                if overlap > best_score:
                    best_score = overlap
                    best_sentence = sentence.strip()
                    best_source = document.doc_id
        if not best_sentence or best_score < self._min_confidence:
            return CitedAnswer(
                answer="insufficient context to answer",
                citations=(),
                confidence=round(best_score, 4),
            )
        return CitedAnswer(
            answer=best_sentence,
            citations=(best_source,),
            confidence=round(best_score, 4),
        )


class Reranker:
    def rerank(
        self,
        query: str,
        candidates: Sequence[Document],
        keep: int = 3,
    ) -> list[tuple[Document, float]]:
        if keep < 1:
            raise GenerationError("keep must be >= 1")
        query_terms = {t.lower() for t in re.findall(r"[\w‌]+", query)}
        scored: list[tuple[Document, float]] = []
        for document in candidates:
            terms = re.findall(r"[\w‌]+", document.text)
            if not terms:
                scored.append((document, 0.0))
                continue
            hits = sum(1 for token in terms if token.lower() in query_terms)
            scored.append((document, hits / len(terms)))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:keep]


def fuse_answers(answers: Sequence[CitedAnswer]) -> CitedAnswer:
    if not answers:
        raise EmptyContextError("nothing to fuse")
    non_empty = [a for a in answers if a.citations]
    if not non_empty:
        return answers[0]
    winner = max(non_empty, key=lambda a: a.confidence)
    merged_citations: list[str] = []
    for answer in sorted(non_empty, key=lambda a: a.confidence, reverse=True):
        for citation in answer.citations:
            if citation not in merged_citations:
                merged_citations.append(citation)
    return CitedAnswer(
        answer=winner.answer,
        citations=tuple(merged_citations),
        confidence=max(a.confidence for a in non_empty),
    )
