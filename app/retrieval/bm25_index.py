"""
Index BM25 (recherche par mots-clés) — brique du Hybrid Search (#9).

La recherche dense (embeddings) capte le SENS mais peut rater les correspondances
littérales : numéros (« 080 1000 800 »), codes de procédure (« P-01 »), montants,
termes exacts. BM25 est un algorithme de recherche par MOTS-CLÉS (comme un moteur
de recherche classique) qui excelle précisément sur ces cas.

On construit ici un index BM25 en mémoire sur les mêmes chunks que Qdrant (les
`chunk_id` sont donc alignés entre les deux index, ce qui permet la fusion RRF).
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from app.ingestion.ingest import construire_chunks

# Index BM25 et données des chunks (singletons, construits une seule fois).
_bm25: BM25Okapi | None = None
_chunks_data: list[dict] | None = None


def _tokeniser(texte: str) -> list[str]:
    """Découpe un texte en mots (minuscules). \\w gère les accents en Unicode."""
    return re.findall(r"\w+", texte.lower())


def get_bm25() -> tuple[BM25Okapi, list[dict]]:
    """Construit (une fois) et renvoie l'index BM25 + les données des chunks."""
    global _bm25, _chunks_data
    if _bm25 is None:
        chunks = construire_chunks()
        _chunks_data = [
            {
                "text": c.page_content,
                "source": c.metadata["source"],
                "chunk_id": c.metadata["chunk_id"],
            }
            for c in chunks
        ]
        corpus_tokens = [_tokeniser(c["text"]) for c in _chunks_data]
        _bm25 = BM25Okapi(corpus_tokens)
    return _bm25, _chunks_data


def rechercher_bm25(question: str, limit: int) -> list[tuple[dict, float]]:
    """Renvoie les `limit` chunks les mieux notés par BM25 pour la question.

    Returns:
        Liste de (données_du_chunk, score_bm25), triée par score décroissant.
    """
    bm25, chunks_data = get_bm25()
    tokens = _tokeniser(question)
    scores = bm25.get_scores(tokens)  # un score BM25 par chunk

    ordre = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [(chunks_data[i], float(scores[i])) for i in ordre[:limit]]
