"""
Remplit la base de monitoring avec des données de DÉMONSTRATION.

Insère les questions du jeu de test comme si elles avaient été posées, avec des
temps de réponse plausibles. Utile pour présenter un tableau de bord déjà
« vivant » (KPIs, clustering, historique) lors d'une démo ou d'une soutenance.

Pour repartir d'une base vide : supprimer le fichier data/monitoring.db.

Exécution :
    python -m app.monitoring.seed_demo
"""

from __future__ import annotations

import random

from app.evaluation.build_testset import get_testset
from app.monitoring.logger import compter_interactions, enregistrer_interaction

# Questions volontairement hors périmètre (pour illustrer le KPI anti-hallucination).
HORS_PERIMETRE = [
    "Combien coûte un abonnement Internet ?",
    "Quels sont les horaires des bus à Rabat ?",
    "Puis-je payer ma facture en cryptomonnaie ?",
]


def seed() -> None:
    random.seed(42)
    testset = get_testset()

    # Questions du jeu de test (réponses factices — seules les questions comptent
    # pour le clustering et l'historique).
    for i, item in enumerate(testset):
        enregistrer_interaction(
            session_id=f"demo-{i % 7:02d}",
            question=item["question"],
            reponse="(réponse de démonstration)",
            question_reformulee=None,
            sources="Procedures clients srm rsk.pdf#0",
            nb_sources=6,
            retrieval_ms=random.uniform(10, 40),
            generation_ms=random.uniform(700, 2200),
            mode="groq",
        )

    # Quelques questions hors périmètre.
    for q in HORS_PERIMETRE:
        enregistrer_interaction(
            session_id="demo-99",
            question=q,
            reponse="Je ne dispose pas de cette information dans ma base documentaire.",
            question_reformulee=None,
            sources="",
            nb_sources=6,
            retrieval_ms=random.uniform(10, 40),
            generation_ms=random.uniform(500, 1200),
            mode="groq",
        )

    print(f"Données de démonstration insérées. Total en base : {compter_interactions()}")


if __name__ == "__main__":
    seed()
