"""
Évaluation COMPARATIVE du retrieval (ablation study).

Objectif : PROUVER, chiffres à l'appui, l'apport de chaque amélioration du
retrieval, en comparant 4 configurations :

    1. Dense (embeddings ANGLAIS)        -> la baseline de départ
    2. Dense (embeddings MULTILINGUES)   -> effet du modèle multilingue
    3. + Reranking (cross-encoder)       -> effet du reranking
    4. + Hybrid (BM25 + fusion RRF)      -> effet du hybrid search (pipeline final)

Métriques (recherche d'information, SANS LLM -> aucun quota Groq) :
    - Recall@k : le « bon » passage est-il dans les k premiers résultats ?
    - MRR      : rang moyen inverse du bon passage (1 = toujours 1er).

Le « bon » passage (gold) de chaque question est déterminé par recouvrement
LEXICAL avec la réponse attendue (ground_truth) — une méthode indépendante des
modèles testés, donc équitable.

Exécution :
    python -m app.evaluation.comparer_retrieval
"""

from __future__ import annotations

import re

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.evaluation.build_testset import get_testset
from app.ingestion.ingest import construire_chunks
from app.retrieval.bm25_index import _tokeniser
from config.settings import settings

# --------------------------------------------------------------------------- #
# Paramètres de la comparaison
# --------------------------------------------------------------------------- #
MODELE_ANGLAIS = "all-MiniLM-L6-v2"
MODELE_MULTILINGUE = "paraphrase-multilingual-MiniLM-L12-v2"
K = settings.TOP_K_RESULTS          # nombre de résultats finaux (défaut 6)
N_CANDIDATS = settings.RERANK_CANDIDATES  # taille du filet avant reranking (20)
RRF_K = settings.RRF_K


# --------------------------------------------------------------------------- #
# Gold labels : le passage attendu pour chaque question (recouvrement lexical)
# --------------------------------------------------------------------------- #
_MOTS_VIDES = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "à", "au",
    "aux", "ou", "est", "sont", "pour", "par", "dans", "sur", "se", "ce", "cette",
    "qui", "que", "quoi", "il", "elle", "vous", "je", "son", "sa", "ses", "d",
    "l", "n", "ne", "pas", "plus", "avec", "peut", "doit", "être", "a", "ont",
}


def _mots_utiles(texte: str) -> set[str]:
    return {t for t in _tokeniser(texte) if t not in _MOTS_VIDES and len(t) > 2}


def _recouvrement(chunk_texte: str, reference: str) -> float:
    """Part des mots utiles de la réponse attendue présents dans le chunk."""
    ref = _mots_utiles(reference)
    if not ref:
        return 0.0
    return len(ref & _mots_utiles(chunk_texte)) / len(ref)


def calculer_golds(chunks, testset) -> list[int]:
    """Pour chaque question, l'indice du chunk le plus proche de la ground_truth."""
    golds = []
    for item in testset:
        scores = [_recouvrement(c.page_content, item["ground_truth"]) for c in chunks]
        golds.append(max(range(len(scores)), key=lambda i: scores[i]))
    return golds


# --------------------------------------------------------------------------- #
# Classements produits par chaque configuration (liste d'indices de chunks)
# --------------------------------------------------------------------------- #
def _rangs_denses(embedder, chunks, questions) -> list[list[int]]:
    """Classement complet des chunks par similarité cosinus, pour chaque question."""
    vec_chunks = embedder.encode(
        [c.page_content for c in chunks], normalize_embeddings=True,
        show_progress_bar=False,
    )
    vec_q = embedder.encode(questions, normalize_embeddings=True, show_progress_bar=False)
    classements = []
    for vq in vec_q:
        sims = vec_chunks @ vq  # produit scalaire = cosinus (vecteurs normalisés)
        ordre = sorted(range(len(chunks)), key=lambda i: sims[i], reverse=True)
        classements.append(ordre)
    return classements


def _rangs_bm25(chunks, questions) -> list[list[int]]:
    from rank_bm25 import BM25Okapi

    bm25 = BM25Okapi([_tokeniser(c.page_content) for c in chunks])
    classements = []
    for q in questions:
        scores = bm25.get_scores(_tokeniser(q))
        ordre = sorted(range(len(chunks)), key=lambda i: scores[i], reverse=True)
        classements.append(ordre)
    return classements


def _fusion_rrf(rang_a: list[int], rang_b: list[int], n: int) -> list[int]:
    score: dict[int, float] = {}
    for r, i in enumerate(rang_a[:n]):
        score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    for r, i in enumerate(rang_b[:n]):
        score[i] = score.get(i, 0.0) + 1.0 / (RRF_K + r + 1)
    return sorted(score, key=lambda i: score[i], reverse=True)


def _reranker_ordonne(reranker, question, chunks, candidats: list[int]) -> list[int]:
    paires = [(question, chunks[i].page_content) for i in candidats]
    scores = reranker.predict(paires)
    return [c for c, _ in sorted(zip(candidats, scores), key=lambda x: x[1], reverse=True)]


# --------------------------------------------------------------------------- #
# Métriques
# --------------------------------------------------------------------------- #
def _metriques(classements: list[list[int]], golds: list[int]) -> tuple[float, float]:
    """Renvoie (Recall@K, MRR) sur l'ensemble des questions."""
    recall, mrr = 0.0, 0.0
    for ordre, gold in zip(classements, golds):
        pos = ordre.index(gold) + 1 if gold in ordre else None
        if pos is not None and pos <= K:
            recall += 1
        if pos is not None:
            mrr += 1.0 / pos
    n = len(golds)
    return recall / n, mrr / n


def main() -> None:
    print("Chargement des chunks et du jeu de test...")
    chunks = construire_chunks()
    testset = get_testset()
    questions = [item["question"] for item in testset]
    golds = calculer_golds(chunks, testset)
    print(f"{len(chunks)} chunks, {len(questions)} questions.\n")

    print("Chargement des modèles (anglais, multilingue, cross-encoder)...")
    emb_en = SentenceTransformer(MODELE_ANGLAIS)
    emb_ml = SentenceTransformer(MODELE_MULTILINGUE)
    reranker = CrossEncoder(settings.RERANK_MODEL)

    # Classements de base réutilisés par plusieurs configs.
    rangs_en = _rangs_denses(emb_en, chunks, questions)
    rangs_ml = _rangs_denses(emb_ml, chunks, questions)
    rangs_bm = _rangs_bm25(chunks, questions)

    # --- Config 1 : Dense anglais ---
    conf1 = rangs_en

    # --- Config 2 : Dense multilingue ---
    conf2 = rangs_ml

    # --- Config 3 : Dense multilingue + reranking ---
    conf3 = []
    for qi, q in enumerate(questions):
        candidats = rangs_ml[qi][:N_CANDIDATS]
        conf3.append(_reranker_ordonne(reranker, q, chunks, candidats))

    # --- Config 4 : Hybrid (dense ML + BM25 + RRF) + reranking ---
    conf4 = []
    for qi, q in enumerate(questions):
        fusion = _fusion_rrf(rangs_ml[qi], rangs_bm[qi], N_CANDIDATS)[:N_CANDIDATS]
        conf4.append(_reranker_ordonne(reranker, q, chunks, fusion))

    configs = [
        ("1. Dense (anglais)", conf1),
        ("2. Dense (multilingue)", conf2),
        ("3. + Reranking", conf3),
        ("4. + Hybrid BM25 (final)", conf4),
    ]

    lignes = []
    print("=" * 60)
    print(f"RÉSULTATS COMPARATIFS  (Recall@{K} et MRR, sur {len(questions)} questions)")
    print("=" * 60)
    for nom, classements in configs:
        recall, mrr = _metriques(classements, golds)
        lignes.append({"configuration": nom, f"recall@{K}": recall, "mrr": mrr})
        print(f"  {nom:<28} Recall@{K}={recall:.3f}   MRR={mrr:.3f}")

    df = pd.DataFrame(lignes)
    dossier = settings.EVAL_RESULTS_DIR
    dossier.mkdir(parents=True, exist_ok=True)
    chemin_csv = dossier / "comparaison_retrieval.csv"
    df.to_csv(chemin_csv, index=False, encoding="utf-8-sig")

    # --- Graphique comparatif ---
    sns.set_theme(style="whitegrid")
    fig, ax = plt.subplots(figsize=(9, 5))
    x = range(len(df))
    largeur = 0.38
    ax.bar([i - largeur / 2 for i in x], df[f"recall@{K}"], largeur,
           label=f"Recall@{K}", color="#2a9d8f")
    ax.bar([i + largeur / 2 for i in x], df["mrr"], largeur, label="MRR",
           color="#e76f51")
    ax.set_xticks(list(x))
    ax.set_xticklabels(df["configuration"], rotation=15, ha="right")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score (0 à 1)")
    ax.set_title(f"Impact de chaque amélioration du retrieval (n={len(questions)})")
    for i in x:
        ax.text(i - largeur / 2, df[f"recall@{K}"][i] + 0.02,
                f"{df[f'recall@{K}'][i]:.2f}", ha="center", fontsize=8, fontweight="bold")
        ax.text(i + largeur / 2, df["mrr"][i] + 0.02, f"{df['mrr'][i]:.2f}",
                ha="center", fontsize=8, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    chemin_png = dossier / "comparaison_retrieval.png"
    plt.savefig(chemin_png, dpi=130)
    plt.close()

    print("\nFichiers générés :")
    print(f"  - {chemin_csv}")
    print(f"  - {chemin_png}")


if __name__ == "__main__":
    main()
