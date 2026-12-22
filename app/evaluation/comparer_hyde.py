"""
Comparaison HyDE on/off sur le pipeline final (Recall@k / MRR).

Mesure l'apport réel de HyDE : le pipeline final (hybride BM25 + reranking) est
évalué en remplaçant, pour la recherche DENSE, l'embedding de la question par
celui d'une réponse hypothétique générée par le LLM (HyDE). Le reranking reste
fondé sur la vraie question.

Aucune donnée inventée : les chiffres proviennent de cette exécution.

Exécution :
    python -m app.evaluation.comparer_hyde
"""

from __future__ import annotations

from sentence_transformers import CrossEncoder, SentenceTransformer

from app.evaluation.build_testset import get_testset
from app.evaluation.comparer_retrieval import (
    K,
    MODELE_MULTILINGUE,
    N_CANDIDATS,
    _fusion_rrf,
    _metriques,
    _rangs_bm25,
    _rangs_denses,
    _reranker_ordonne,
    calculer_golds,
)
from app.ingestion.ingest import construire_chunks
from app.retrieval.hyde import generer_document_hypothetique
from config.settings import settings


def _rangs_denses_textes(embedder, chunks, textes) -> list[list[int]]:
    """Classement dense pour des textes de requête arbitraires (documents HyDE)."""
    vec_chunks = embedder.encode(
        [c.page_content for c in chunks], normalize_embeddings=True,
        show_progress_bar=False,
    )
    vec_q = embedder.encode(textes, normalize_embeddings=True, show_progress_bar=False)
    classements = []
    for vq in vec_q:
        sims = vec_chunks @ vq
        classements.append(sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True))
    return classements


def main() -> None:
    # Modèle léger pour la génération HyDE (quota gratuit).
    settings.GROQ_MODEL = settings.EVAL_GROQ_MODEL

    print("Chargement des chunks et du jeu de test...")
    chunks = construire_chunks()
    testset = get_testset()
    questions = [item["question"] for item in testset]
    golds = calculer_golds(chunks, testset)
    print(f"{len(chunks)} chunks, {len(questions)} questions.\n")

    emb_ml = SentenceTransformer(MODELE_MULTILINGUE)
    reranker = CrossEncoder(settings.RERANK_MODEL)

    rangs_ml = _rangs_denses(emb_ml, chunks, questions)
    rangs_bm = _rangs_bm25(chunks, questions)

    print("Génération des documents hypothétiques (HyDE) via Groq...")
    hyde_docs = []
    for i, q in enumerate(questions, start=1):
        hyde_docs.append(generer_document_hypothetique(q))
        print(f"  [{i}/{len(questions)}] hypothèse générée")
    rangs_ml_hyde = _rangs_denses_textes(emb_ml, chunks, hyde_docs)

    # Config finale SANS HyDE : hybride (dense question + BM25) + reranking.
    conf_sans = []
    for qi, q in enumerate(questions):
        fusion = _fusion_rrf(rangs_ml[qi], rangs_bm[qi], N_CANDIDATS)[:N_CANDIDATS]
        conf_sans.append(_reranker_ordonne(reranker, q, chunks, fusion))

    # Config AVEC HyDE : dense sur le document hypothétique + BM25 + reranking.
    conf_avec = []
    for qi, q in enumerate(questions):
        fusion = _fusion_rrf(rangs_ml_hyde[qi], rangs_bm[qi], N_CANDIDATS)[:N_CANDIDATS]
        conf_avec.append(_reranker_ordonne(reranker, q, chunks, fusion))

    print("\n" + "=" * 60)
    print(f"COMPARAISON HyDE  (Recall@{K} et MRR, sur {len(questions)} questions)")
    print("=" * 60)
    for nom, classements in [("Sans HyDE (final)", conf_sans), ("Avec HyDE", conf_avec)]:
        recall, mrr = _metriques(classements, golds)
        print(f"  {nom:<22} Recall@{K}={recall:.3f}   MRR={mrr:.3f}")


if __name__ == "__main__":
    main()
