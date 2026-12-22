"""
Étape 5 (partie 1) : construction du jeu de test d'évaluation.

Ce module définit un ensemble de questions/réponses attendues (« ground truth »)
basées sur le CONTENU RÉEL des trois documents de la SRM-RSK (FAQ, procédure de
réclamations, grille tarifaire). Ce jeu de test servira à évaluer objectivement
la qualité du chatbot avec RAGAS.

Chaque entrée contient :
  - question     : la question posée au chatbot ;
  - ground_truth : la réponse de référence (attendue), tirée des documents.

Exécution directe :
    python -m app.evaluation.build_testset
"""

from __future__ import annotations

import json

from config.settings import settings


# --------------------------------------------------------------------------- #
# Jeu de test.
# Le jeu complet (41 questions) reprend le contenu des documents internes de la
# SRM-RSK : il n'est pas publié. Il est lu depuis data/testset_prive.json
# (exclu du dépôt). À défaut, deux exemples génériques permettent de lancer les
# scripts d'évaluation.
# --------------------------------------------------------------------------- #
FICHIER_PRIVE = settings.PROJECT_ROOT / "data" / "testset_prive.json"

EXEMPLES: list[dict[str, str]] = [
    {
        "question": "Comment contacter le service client ?",
        "ground_truth": "Réponse de référence tirée de la documentation.",
    },
    {
        "question": "Comment déposer une réclamation ?",
        "ground_truth": "Réponse de référence tirée de la documentation.",
    },
]

if FICHIER_PRIVE.exists():
    JEU_DE_TEST: list[dict[str, str]] = json.loads(
        FICHIER_PRIVE.read_text(encoding="utf-8")
    )
else:
    JEU_DE_TEST = EXEMPLES


def get_testset() -> list[dict[str, str]]:
    """Renvoie le jeu de test (liste de dicts question/ground_truth)."""
    return JEU_DE_TEST


def sauvegarder_json() -> str:
    """Sauvegarde le jeu de test en JSON dans data/evaluation_results/."""
    settings.EVAL_RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    chemin = settings.EVAL_RESULTS_DIR / "testset.json"
    chemin.write_text(
        json.dumps(JEU_DE_TEST, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return str(chemin)


if __name__ == "__main__":
    chemin = sauvegarder_json()
    print(f"Jeu de test : {len(JEU_DE_TEST)} questions.")
    print(f"Sauvegardé dans : {chemin}\n")
    print("Aperçu des 3 premières questions :")
    for item in JEU_DE_TEST[:3]:
        print(f"  Q: {item['question']}")
        print(f"  R: {item['ground_truth'][:80]}...\n")
