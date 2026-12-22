"""
Reranking par CrossEncoder (fonctionnalité #8 du cahier des charges).

Le retrieval vectoriel (bi-encoder) est rapide mais approximatif : la question
et les chunks sont encodés SÉPARÉMENT. Un cross-encoder, lui, lit la question ET
un chunk ENSEMBLE et produit un score de pertinence bien plus précis — mais il
est plus lent (un calcul par paire question/chunk).

Stratégie en deux temps (retrieve-then-rerank) :
  1. le bi-encoder récupère un large filet de candidats (RERANK_CANDIDATES) ;
  2. le cross-encoder re-note ces candidats et on ne garde que les meilleurs.

On combine ainsi la vitesse du bi-encoder et la précision du cross-encoder.

Modèle utilisé : un cross-encoder MULTILINGUE (variante de ms-marco MiniLM),
adapté au français, local et gratuit.
"""

from __future__ import annotations

import math
from functools import lru_cache

from sentence_transformers import CrossEncoder

from config.settings import settings


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """Charge (une seule fois) le modèle cross-encoder de reranking."""
    return CrossEncoder(settings.RERANK_MODEL)


def _sigmoid(x: float) -> float:
    """Ramène un score brut du cross-encoder dans l'intervalle [0, 1]."""
    return 1.0 / (1.0 + math.exp(-x))


def reclasser(question: str, chunks: list, top_k: int) -> list:
    """Re-classe les chunks candidats avec le cross-encoder et garde les top_k.

    Args:
        question: la question de l'utilisateur.
        chunks: liste de candidats (objets possédant un attribut `.text` et un
                attribut modifiable `.rerank_score`).
        top_k: nombre de chunks à conserver après reranking.

    Returns:
        Les `top_k` chunks les plus pertinents, triés par score de reranking
        décroissant.
    """
    if not chunks:
        return []

    modele = get_reranker()

    # On construit les paires (question, texte du chunk) attendues par le modèle.
    paires = [(question, c.text) for c in chunks]
    scores = modele.predict(paires)  # un score brut par paire

    # On stocke le score normalisé (0-1) sur chaque chunk.
    for chunk, score in zip(chunks, scores):
        chunk.rerank_score = _sigmoid(float(score))

    # Tri par pertinence décroissante, puis on ne garde que les meilleurs.
    chunks_tries = sorted(chunks, key=lambda c: c.rerank_score, reverse=True)
    return chunks_tries[:top_k]
