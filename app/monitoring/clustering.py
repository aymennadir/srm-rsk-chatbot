"""
Clustering des questions posées au chatbot (fonctionnalité #13).

Regroupe automatiquement les questions par THÈME afin d'identifier les sujets les
plus fréquents (facturation, coupures, abonnements…). Utile pour la SRM : savoir
sur quoi portent les demandes des clients.

Méthode :
  1. chaque question est transformée en embedding (modèle multilingue local) ;
  2. KMeans regroupe les questions en thèmes ;
  3. t-SNE projette les embeddings en 2D pour la visualisation ;
  4. chaque thème est étiqueté par ses mots-clés les plus fréquents.

100 % local et gratuit (sentence-transformers + scikit-learn).
"""

from __future__ import annotations

from collections import Counter
from functools import lru_cache

import numpy as np
import pandas as pd

from app.retrieval.bm25_index import _tokeniser
from config.settings import settings

# Nombre minimal de questions distinctes pour un clustering pertinent.
MIN_QUESTIONS = 6

# Mots vides français à ignorer pour l'étiquetage des thèmes.
_MOTS_VIDES = {
    "le", "la", "les", "de", "des", "du", "un", "une", "et", "en", "à", "au",
    "aux", "ou", "est", "sont", "pour", "par", "dans", "sur", "se", "ce", "cette",
    "qui", "que", "quoi", "quel", "quelle", "quels", "quelles", "il", "elle",
    "vous", "je", "mon", "ma", "mes", "son", "sa", "ses", "comment", "faire",
    "faut", "dois", "peut", "puis", "avec", "pas", "plus", "être", "avoir",
    "cas", "ai", "suis",
}


@lru_cache(maxsize=1)
def _embedder():
    """Charge (une fois) le modèle d'embeddings multilingue."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(settings.EMBEDDING_MODEL)


def _mots_cles(questions: list[str], n: int = 3) -> str:
    """Renvoie les n mots les plus fréquents d'un groupe de questions."""
    compteur: Counter = Counter()
    for q in questions:
        for mot in _tokeniser(q):
            if mot not in _MOTS_VIDES and len(mot) > 2:
                compteur[mot] += 1
    return ", ".join(mot for mot, _ in compteur.most_common(n)) or "divers"


def calculer_clusters(questions: list[str]) -> tuple[pd.DataFrame, dict[int, str]]:
    """Regroupe les questions par thème et renvoie coordonnées 2D + étiquettes.

    Returns:
        - DataFrame avec colonnes : question, cluster, x, y ;
        - dict {numéro_de_cluster: mots-clés du thème}.
    """
    from sklearn.cluster import KMeans
    from sklearn.manifold import TSNE

    n = len(questions)
    vecteurs = _embedder().encode(
        questions, normalize_embeddings=True, show_progress_bar=False
    )
    vecteurs = np.asarray(vecteurs)

    # Nombre de thèmes : adapté à la taille (entre 2 et 5).
    n_clusters = min(5, max(2, n // 4))
    km = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = km.fit_predict(vecteurs)

    # Projection 2D pour la visualisation (perplexité < nb d'échantillons).
    perplexity = min(30, max(2, (n - 1) // 3))
    tsne = TSNE(n_components=2, random_state=42, perplexity=perplexity, init="pca")
    coords = tsne.fit_transform(vecteurs)

    df = pd.DataFrame({
        "question": questions,
        "cluster": labels,
        "x": coords[:, 0],
        "y": coords[:, 1],
    })

    # Étiquette de chaque thème (mots-clés dominants).
    themes: dict[int, str] = {}
    for cl in sorted(set(labels)):
        qs = df[df["cluster"] == cl]["question"].tolist()
        themes[int(cl)] = _mots_cles(qs)

    return df, themes


if __name__ == "__main__":
    # Test manuel sur le jeu de test d'évaluation (41 questions).
    from app.evaluation.build_testset import get_testset

    questions = [item["question"] for item in get_testset()]
    df, themes = calculer_clusters(questions)
    print(f"{len(questions)} questions -> {len(themes)} thèmes\n")
    for cl, mots in themes.items():
        exemples = df[df["cluster"] == cl]["question"].head(3).tolist()
        print(f"Thème {cl + 1} [{mots}] — {len(df[df.cluster == cl])} questions")
        for ex in exemples:
            print(f"    · {ex}")
        print()
