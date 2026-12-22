"""
Étape 1 : vectorisation des chunks et indexation dans Qdrant.

Ce module transforme les chunks produits par `ingest.py` en vecteurs
(embeddings) à l'aide du modèle local sentence-transformers `all-MiniLM-L6-v2`,
puis les indexe dans une collection Qdrant.

Deux modes de fonctionnement, pilotés par la config (`QDRANT_IN_MEMORY`) :
  - Mode mémoire (`:memory:`)  : aucune dépendance Docker, idéal pour les tests.
    ATTENTION : la base ne vit que dans le process Python courant. C'est
    pourquoi on expose un CLIENT SINGLETON partagé par tous les modules
    (retrieval, génération, interface) afin qu'ils interrogent le même index.
  - Mode Docker (HTTP)         : se connecte au conteneur Qdrant
    (docker-compose, port 6333). L'index y est persistant. Pour basculer :
    mettre `QDRANT_IN_MEMORY=false` dans `.env` et lancer `docker compose up -d qdrant`.

Exécution directe pour tester :
    python -m app.ingestion.embed_store
"""

from __future__ import annotations

from functools import lru_cache

from qdrant_client import QdrantClient
from qdrant_client.http import models as qmodels
from sentence_transformers import SentenceTransformer

from app.ingestion.ingest import construire_chunks
from config.settings import settings

# Client Qdrant singleton (indispensable en mode mémoire : voir docstring).
_client: QdrantClient | None = None


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """Charge (une seule fois) le modèle d'embeddings local."""
    return SentenceTransformer(settings.EMBEDDING_MODEL)


def get_client() -> QdrantClient:
    """Renvoie le client Qdrant singleton (mémoire ou Docker selon la config)."""
    global _client
    if _client is None:
        if settings.QDRANT_IN_MEMORY:
            # Base vectorielle entièrement en mémoire (pas de Docker requis).
            _client = QdrantClient(":memory:")
        else:
            # Connexion au conteneur Qdrant (docker-compose).
            _client = QdrantClient(host=settings.QDRANT_HOST, port=settings.QDRANT_PORT)
    return _client


def _embedding_dim() -> int:
    """Dimension des vecteurs produits par le modèle (384 pour all-MiniLM-L6-v2)."""
    embedder = get_embedder()
    # Le nom de la méthode a changé selon les versions de sentence-transformers.
    if hasattr(embedder, "get_embedding_dimension"):
        return embedder.get_embedding_dimension()
    return embedder.get_sentence_embedding_dimension()


def _creer_collection(client: QdrantClient) -> None:
    """(Re)crée la collection Qdrant avec la bonne dimension et distance cosinus."""
    client.recreate_collection(
        collection_name=settings.QDRANT_COLLECTION,
        vectors_config=qmodels.VectorParams(
            size=_embedding_dim(),
            distance=qmodels.Distance.COSINE,
        ),
    )


def index_chunks(recreate: bool = True) -> int:
    """Vectorise les chunks et les indexe dans Qdrant.

    Args:
        recreate: si True, la collection est recréée à zéro avant indexation.

    Returns:
        Le nombre de points (chunks) effectivement indexés.
    """
    client = get_client()
    chunks = construire_chunks()
    embedder = get_embedder()

    if recreate:
        _creer_collection(client)

    # Vectorisation par lot (plus rapide qu'un appel par chunk).
    textes = [c.page_content for c in chunks]
    vecteurs = embedder.encode(
        textes,
        normalize_embeddings=True,  # cohérent avec la distance cosinus
        show_progress_bar=False,
    )

    # Construction des points Qdrant : vecteur + payload (texte et métadonnées).
    points = [
        qmodels.PointStruct(
            id=chunk.metadata["chunk_id"],
            vector=vecteur.tolist(),
            payload={
                "text": chunk.page_content,
                "source": chunk.metadata["source"],
                "chunk_id": chunk.metadata["chunk_id"],
            },
        )
        for chunk, vecteur in zip(chunks, vecteurs)
    ]

    client.upsert(collection_name=settings.QDRANT_COLLECTION, points=points)
    return len(points)


def _collection_existe(client: QdrantClient) -> bool:
    """Indique si la collection cible existe déjà dans Qdrant."""
    return client.collection_exists(settings.QDRANT_COLLECTION)


def ensure_index() -> QdrantClient:
    """Garantit qu'un index exploitable est disponible, puis renvoie le client.

    - En mode mémoire : reconstruit l'index à chaque démarrage de process (la
      base est volatile).
    - En mode Docker  : ne reconstruit que si la collection est absente ou vide.

    Cette fonction est le point d'entrée utilisé par le retrieval et l'UI.
    """
    client = get_client()

    if settings.QDRANT_IN_MEMORY:
        # Base volatile : on (re)construit systématiquement.
        index_chunks(recreate=True)
        return client

    # Mode Docker : on évite de réindexer inutilement.
    if not _collection_existe(client):
        index_chunks(recreate=True)
    else:
        nb = client.count(settings.QDRANT_COLLECTION, exact=True).count
        if nb == 0:
            index_chunks(recreate=True)

    return client


if __name__ == "__main__":
    # Test manuel : indexation puis vérification du nombre de points.
    print(f"Modèle d'embeddings : {settings.EMBEDDING_MODEL}")
    print(
        "Mode Qdrant : "
        + ("MÉMOIRE (:memory:)" if settings.QDRANT_IN_MEMORY else "DOCKER (HTTP)")
    )

    nb_indexes = index_chunks(recreate=True)
    client = get_client()
    nb_points = client.count(settings.QDRANT_COLLECTION, exact=True).count

    print(f"\nChunks indexés          : {nb_indexes}")
    print(f"Points dans la collection: {nb_points}")
    print(f"Dimension des vecteurs   : {_embedding_dim()}")
    assert nb_points == nb_indexes, "Incohérence : tous les chunks ne sont pas indexés !"
    print("\nOK : indexation vérifiée avec succès.")
