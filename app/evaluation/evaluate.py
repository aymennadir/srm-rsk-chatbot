"""
Étape 5 (partie 2) : évaluation quantitative du chatbot avec RAGAS.

Ce script :
  1. fait tourner le pipeline RAG complet sur tout le jeu de test ;
  2. mesure la latence (retrieval vs génération) de chaque question ;
  3. calcule les 4 métriques RAGAS :
       - faithfulness      (fidélité au contexte, anti-hallucination)
       - answer_relevancy  (pertinence de la réponse)
       - context_precision (précision du retrieval)
       - context_recall    (rappel du retrieval)
  4. sauvegarde les résultats détaillés dans data/evaluation_results/results.csv ;
  5. génère des graphiques (scores moyens, distribution, temps de réponse).

Le « juge » de RAGAS et les embeddings utilisent respectivement Groq (gratuit)
et le modèle local sentence-transformers : aucune API payante n'est requise.

Exécution :
    python -m app.evaluation.evaluate
"""

from __future__ import annotations

import os
import time

import matplotlib

matplotlib.use("Agg")  # backend sans interface graphique (sauvegarde en PNG)
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from ragas import EvaluationDataset, evaluate
from ragas.dataset_schema import SingleTurnSample
from ragas.embeddings import LangchainEmbeddingsWrapper
from ragas.llms import LangchainLLMWrapper
from ragas.metrics import (
    answer_relevancy,
    context_precision,
    context_recall,
    faithfulness,
)
from ragas.run_config import RunConfig

from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings

from app.evaluation.build_testset import get_testset
from app.generation.generator import repondre
from app.ingestion.embed_store import ensure_index
from config.settings import settings

# Noms « lisibles » des métriques pour l'affichage et les graphiques.
METRIQUES = [faithfulness, answer_relevancy, context_precision, context_recall]
NOMS_METRIQUES = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]


# Nombre max de questions à évaluer (None = toutes). Limité par défaut pour
# rester dans les quotas gratuits de l'API Groq (tokens/jour).
EVAL_MAX_QUESTIONS: int | None = 10


def executer_pipeline_sur_testset() -> tuple[EvaluationDataset, list[dict]]:
    """Exécute le pipeline RAG sur chaque question du jeu de test.

    Returns:
        - un EvaluationDataset RAGAS (échantillons question/réponse/contexte/référence) ;
        - une liste de dicts contenant les latences mesurées par question.
    """
    testset = get_testset()
    if EVAL_MAX_QUESTIONS is not None:
        testset = testset[:EVAL_MAX_QUESTIONS]
    echantillons: list[SingleTurnSample] = []
    latences: list[dict] = []

    print(f"Exécution du pipeline RAG sur {len(testset)} questions...\n")
    for i, item in enumerate(testset, start=1):
        question = item["question"]
        reponse = repondre(question)

        echantillons.append(
            SingleTurnSample(
                user_input=question,
                response=reponse.answer,
                retrieved_contexts=[c.text for c in reponse.contexts],
                reference=item["ground_truth"],
            )
        )
        latences.append(
            {
                "question": question,
                "retrieval_time_s": reponse.retrieval_time,
                "generation_time_s": reponse.generation_time,
                "total_time_s": reponse.retrieval_time + reponse.generation_time,
            }
        )
        print(f"  [{i}/{len(testset)}] {question[:55]}... "
              f"({reponse.retrieval_time*1000:.0f}+{reponse.generation_time*1000:.0f} ms)")

    return EvaluationDataset(samples=echantillons), latences


def calculer_metriques_ragas(dataset: EvaluationDataset) -> pd.DataFrame:
    """Calcule les 4 métriques RAGAS sur le dataset via Groq + embeddings locaux."""
    # Juge LLM = modèle Groq léger (EVAL_GROQ_MODEL) pour rester dans les quotas
    # gratuits. Température 0 pour un jugement stable et reproductible.
    llm = LangchainLLMWrapper(
        ChatGroq(
            model=settings.EVAL_GROQ_MODEL,
            api_key=settings.GROQ_API_KEY,
            temperature=0,
        )
    )
    # Embeddings locaux (nécessaires pour answer_relevancy), gratuits.
    embeddings = LangchainEmbeddingsWrapper(
        HuggingFaceEmbeddings(model_name=settings.EMBEDDING_MODEL)
    )

    # IMPORTANT : Groq n'autorise qu'une génération par requête (n <= 1). Or
    # answer_relevancy demande par défaut 3 générations (strictness=3), ce qui
    # provoque une erreur 400. On force strictness=1 pour la compatibilité Groq.
    answer_relevancy.strictness = 1

    # Appels séquentiels (max_workers=1) + retries élevés : évite les rafales qui
    # dépassent la limite tokens/minute (TPM 6000) de l'API Groq gratuite.
    run_config = RunConfig(max_workers=1, timeout=300, max_retries=10)

    print("\nCalcul des métriques RAGAS (juge = Groq)... cela peut prendre "
          "quelques minutes.\n")
    resultat = evaluate(
        dataset=dataset,
        metrics=METRIQUES,
        llm=llm,
        embeddings=embeddings,
        run_config=run_config,
    )
    return resultat.to_pandas()


def generer_graphiques(df: pd.DataFrame, dossier) -> list[str]:
    """Génère les graphiques d'évaluation (scores et temps de réponse)."""
    sns.set_theme(style="whitegrid")
    fichiers = []

    # --- 1. Scores moyens RAGAS (diagramme en barres) ---
    moyennes = df[NOMS_METRIQUES].mean()
    plt.figure(figsize=(8, 5))
    ax = sns.barplot(x=moyennes.index, y=moyennes.values, palette="viridis", hue=moyennes.index, legend=False)
    ax.set_ylim(0, 1)
    ax.set_title("Scores RAGAS moyens du chatbot SRM-RSK")
    ax.set_ylabel("Score moyen (0 à 1)")
    ax.set_xlabel("")
    for i, v in enumerate(moyennes.values):
        ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    f1 = dossier / "ragas_scores_moyennes.png"
    plt.savefig(f1, dpi=130)
    plt.close()
    fichiers.append(str(f1))

    # --- 2. Distribution des scores par métrique (boîtes à moustaches) ---
    plt.figure(figsize=(8, 5))
    ax = sns.boxplot(data=df[NOMS_METRIQUES], palette="Set2")
    ax.set_ylim(0, 1.05)
    ax.set_title("Distribution des scores RAGAS par question")
    ax.set_ylabel("Score (0 à 1)")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    f2 = dossier / "ragas_distribution.png"
    plt.savefig(f2, dpi=130)
    plt.close()
    fichiers.append(str(f2))

    # --- 3. Temps de réponse (histogramme + décomposition) ---
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    sns.histplot(df["total_time_s"], bins=12, kde=True, color="steelblue", ax=ax1)
    ax1.set_title("Distribution du temps de réponse total")
    ax1.set_xlabel("Temps total (secondes)")
    ax1.set_ylabel("Nombre de questions")

    moyennes_temps = pd.DataFrame(
        {
            "étape": ["retrieval", "génération"],
            "temps_moyen_s": [
                df["retrieval_time_s"].mean(),
                df["generation_time_s"].mean(),
            ],
        }
    )
    sns.barplot(data=moyennes_temps, x="étape", y="temps_moyen_s",
                palette="rocket", hue="étape", legend=False, ax=ax2)
    ax2.set_title("Temps moyen : retrieval vs génération")
    ax2.set_ylabel("Temps moyen (secondes)")
    ax2.set_xlabel("")
    for i, v in enumerate(moyennes_temps["temps_moyen_s"]):
        ax2.text(i, v, f"{v:.2f}s", ha="center", va="bottom", fontweight="bold")
    plt.tight_layout()
    f3 = dossier / "temps_reponse.png"
    plt.savefig(f3, dpi=130)
    plt.close()
    fichiers.append(str(f3))

    return fichiers


def main() -> None:
    """Point d'entrée : exécute l'évaluation complète et sauvegarde les résultats."""
    if not settings.has_groq_key:
        print("ERREUR : aucune clé GROQ_API_KEY dans .env.")
        print("RAGAS a besoin d'un LLM comme juge. Renseignez la clé puis relancez.")
        return

    dossier = settings.EVAL_RESULTS_DIR
    dossier.mkdir(parents=True, exist_ok=True)

    # Pour l'évaluation, on utilise le modèle léger EVAL_GROQ_MODEL à la fois
    # pour la génération des réponses ET pour le juge RAGAS, afin de respecter
    # les quotas gratuits (le modèle 70B de production a une limite quotidienne
    # de tokens plus vite atteinte). En production, le chatbot utilise GROQ_MODEL.
    print(f"Modèle utilisé pour l'évaluation : {settings.EVAL_GROQ_MODEL}")
    print("(En production, le chatbot utilise "
          f"{os.getenv('GROQ_MODEL', 'llama-3.3-70b-versatile')}.)\n")
    settings.GROQ_MODEL = settings.EVAL_GROQ_MODEL

    # Prépare l'index une fois pour tout le test.
    ensure_index()

    t0 = time.perf_counter()

    # 1) Pipeline RAG + latences.
    dataset, latences = executer_pipeline_sur_testset()

    # 2) Métriques RAGAS.
    df_scores = calculer_metriques_ragas(dataset)

    # 3) Fusion scores + latences dans un seul tableau.
    df_latences = pd.DataFrame(latences)
    # Aligne sur l'ordre des questions (même ordre que le jeu de test).
    for col in ["retrieval_time_s", "generation_time_s", "total_time_s"]:
        df_scores[col] = df_latences[col].values

    # 4) Sauvegarde CSV.
    chemin_csv = dossier / "results.csv"
    df_scores.to_csv(chemin_csv, index=False, encoding="utf-8-sig")

    # 5) Graphiques.
    fichiers_graph = generer_graphiques(df_scores, dossier)

    duree = time.perf_counter() - t0

    # --- Récapitulatif ---
    print("\n" + "=" * 60)
    print("RÉSULTATS DE L'ÉVALUATION")
    print("=" * 60)
    print(f"Questions évaluées : {len(df_scores)}")
    print(f"Durée totale       : {duree:.0f} s\n")
    print("Scores RAGAS moyens :")
    for nom in NOMS_METRIQUES:
        val = df_scores[nom].mean()
        print(f"  - {nom:<20} : {val:.3f}")
    print("\nTemps de réponse moyens :")
    print(f"  - retrieval        : {df_scores['retrieval_time_s'].mean()*1000:.0f} ms")
    print(f"  - génération       : {df_scores['generation_time_s'].mean()*1000:.0f} ms")
    print(f"  - total            : {df_scores['total_time_s'].mean()*1000:.0f} ms")
    print("\nFichiers générés :")
    print(f"  - {chemin_csv}")
    for f in fichiers_graph:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
