"""
Étape 2 : retrieval (recherche des chunks pertinents).

Ce module prend une question en langage naturel, la vectorise avec le même
modèle d'embeddings que l'indexation, puis interroge Qdrant pour récupérer les
`TOP_K_RESULTS` chunks les plus similaires.

Exécution directe pour tester :
    python -m app.retrieval.retriever
"""

from __future__ import annotations

from dataclasses import dataclass

from app.ingestion.embed_store import ensure_index, get_client, get_embedder
from config.settings import settings


@dataclass
class ChunkPertinent:
    """Un chunk retourné par la recherche.

    - score : similarité cosinus du bi-encoder (retrieval initial).
    - rerank_score : score de pertinence du cross-encoder (None si reranking
      désactivé). C'est ce score qui détermine le classement final.
    """

    text: str
    source: str
    chunk_id: int
    score: float
    rerank_score: float | None = None


def _recherche_dense(texte: str, limite: int) -> list[ChunkPertinent]:
    """Recherche sémantique (bi-encoder) dans Qdrant : les `limite` plus proches.

    `texte` est le texte vectorisé pour la recherche : la question elle-même, ou
    (si HyDE est activé) la réponse hypothétique générée par le LLM.
    """
    client = get_client()
    embedder = get_embedder()
    vecteur = embedder.encode([texte], normalize_embeddings=True)[0].tolist()

    resultats = client.query_points(
        collection_name=settings.QDRANT_COLLECTION,
        query=vecteur,
        limit=limite,
        with_payload=True,
    ).points

    return [
        ChunkPertinent(
            text=r.payload["text"],
            source=r.payload["source"],
            chunk_id=r.payload["chunk_id"],
            score=r.score,
        )
        for r in resultats
    ]


def _fusion_rrf(
    dense: list[ChunkPertinent],
    bm25: list[tuple[dict, float]],
    top_n: int,
) -> list[ChunkPertinent]:
    """Fusionne deux classements (dense + BM25) par Reciprocal Rank Fusion.

    RRF combine des listes classées sans avoir à comparer des scores d'échelles
    différentes : chaque document reçoit, pour chaque liste où il apparaît, un
    apport 1/(k + rang). Un document bien classé dans les DEUX listes ressort en
    tête. C'est robuste et simple.
    """
    k = settings.RRF_K
    scores_rrf: dict[int, float] = {}
    infos: dict[int, tuple[str, str, float]] = {}

    for rang, c in enumerate(dense):
        scores_rrf[c.chunk_id] = scores_rrf.get(c.chunk_id, 0.0) + 1.0 / (k + rang + 1)
        infos[c.chunk_id] = (c.text, c.source, c.score)

    for rang, (d, _score) in enumerate(bm25):
        cid = d["chunk_id"]
        scores_rrf[cid] = scores_rrf.get(cid, 0.0) + 1.0 / (k + rang + 1)
        infos.setdefault(cid, (d["text"], d["source"], 0.0))

    ordre = sorted(scores_rrf, key=lambda cid: scores_rrf[cid], reverse=True)[:top_n]
    return [
        ChunkPertinent(
            text=infos[cid][0],
            source=infos[cid][1],
            chunk_id=cid,
            score=infos[cid][2],
        )
        for cid in ordre
    ]


def rechercher(question: str, top_k: int | None = None) -> list[ChunkPertinent]:
    """Renvoie les chunks les plus pertinents pour une question donnée.

    Pipeline de retrieval (chaque étape est activable via la config) :
      1. Recherche DENSE (Qdrant, sémantique) — large filet de candidats ;
      2. Recherche BM25 (mots-clés) + fusion RRF avec la dense (Hybrid Search) ;
      3. Reranking cross-encoder — re-classe finement et garde les top_k.

    Args:
        question: la question en texte libre.
        top_k: nombre de chunks à retourner (défaut : TOP_K_RESULTS de la config).

    Returns:
        Liste de ChunkPertinent triés par pertinence décroissante.
    """
    top_k = top_k or settings.TOP_K_RESULTS

    # Reranking et hybride travaillent sur un large filet de candidats.
    utilise_pipeline = settings.RERANK_ENABLED or settings.HYBRID_ENABLED
    n_candidats = max(settings.RERANK_CANDIDATES, top_k) if utilise_pipeline else top_k

    # 0) HyDE : texte servant à la recherche DENSE — la question, ou une réponse
    #    hypothétique rédigée par le LLM (plus proche du style des documents).
    texte_dense = question
    if settings.HYDE_ENABLED and settings.has_groq_key:
        from app.retrieval.hyde import generer_document_hypothetique

        texte_dense = generer_document_hypothetique(question)

    # 1) Recherche dense (sémantique) — sur le texte HyDE si activé.
    dense = _recherche_dense(texte_dense, n_candidats)

    # 2) Hybrid Search : fusion RRF avec la recherche BM25 (mots-clés).
    if settings.HYBRID_ENABLED:
        from app.retrieval.bm25_index import rechercher_bm25

        bm25 = rechercher_bm25(question, n_candidats)
        candidats = _fusion_rrf(dense, bm25, n_candidats)
    else:
        candidats = dense

    # 3) Reranking : le cross-encoder re-classe les candidats et garde les top_k.
    if settings.RERANK_ENABLED and candidats:
        from app.retrieval.reranker import reclasser

        return reclasser(question, candidats, top_k)

    return candidats[:top_k]


if __name__ == "__main__":
    # Test manuel : on construit l'index puis on lance quelques questions.
    ensure_index()

    questions_test = [
        "Comment signaler une fuite d'eau ?",
        "Quel est le délai de traitement d'une réclamation ?",
        "Quels documents fournir pour un nouvel abonnement ?",
        "Comment sont calculés les tarifs de l'eau ?",
    ]

    for q in questions_test:
        print("=" * 70)
        print(f"QUESTION : {q}")
        print("-" * 70)
        for i, chunk in enumerate(rechercher(q), start=1):
            apercu = chunk.text.replace("\n", " ")[:160]
            print(f"[{i}] score={chunk.score:.3f} | source={chunk.source} "
                  f"(chunk #{chunk.chunk_id})")
            print(f"    {apercu}...")
        print()
