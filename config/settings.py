"""
Configuration centralisée du chatbot RAG SRM-RSK.

Toutes les valeurs paramétrables du projet sont regroupées ici et lues depuis
le fichier `.env` (via python-dotenv) afin de ne jamais coder en dur une clé
d'API ou un chemin. Importer ce module suffit pour accéder à la config :

    from config.settings import settings
    print(settings.GROQ_MODEL)
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# --------------------------------------------------------------------------- #
# Chargement du fichier .env
# --------------------------------------------------------------------------- #
# On remonte à la racine du projet (dossier parent de `config/`) pour situer
# les chemins de données de façon absolue, quel que soit le dossier d'exécution.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Charge les variables d'environnement depuis .env s'il existe.
# override=True : le .env a priorité sur une éventuelle variable déjà présente
# dans l'environnement du shell (ex. une GROQ_API_KEY vide héritée du système).
load_dotenv(PROJECT_ROOT / ".env", override=True)


def _get_bool(name: str, default: bool) -> bool:
    """Lit une variable d'environnement booléenne (« true/1/yes » -> True)."""
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in {"1", "true", "yes", "oui", "y"}


class Settings:
    """Regroupe l'ensemble des paramètres du projet."""

    # ----- Chemins ------------------------------------------------------- #
    PROJECT_ROOT: Path = PROJECT_ROOT
    RAW_DOCS_DIR: Path = PROJECT_ROOT / "data" / "raw_documents"
    EVAL_RESULTS_DIR: Path = PROJECT_ROOT / "data" / "evaluation_results"
    # Base SQLite du monitoring (journal des interactions du chatbot).
    MONITORING_DB: Path = PROJECT_ROOT / "data" / "monitoring.db"

    # ----- Découpage des documents (chunking) ---------------------------- #
    # Taille (en caractères) d'un chunk et chevauchement entre deux chunks
    # consécutifs, pour préserver le contexte aux frontières.
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "800"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "120"))

    # ----- Embeddings ---------------------------------------------------- #
    # Modèle sentence-transformers local et gratuit (384 dimensions).
    # On utilise une variante MULTILINGUE de MiniLM : nos documents sont en
    # français, or le modèle anglais (all-MiniLM-L6-v2) matche mal le français
    # (les bons passages ressortaient avec des scores très faibles).
    EMBEDDING_MODEL: str = os.getenv(
        "EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2"
    )

    # ----- Qdrant (base vectorielle) ------------------------------------- #
    QDRANT_COLLECTION: str = os.getenv("QDRANT_COLLECTION", "srm_rsk_docs")
    QDRANT_HOST: str = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT: int = int(os.getenv("QDRANT_PORT", "6333"))
    # Si True, on utilise un Qdrant en mémoire (pratique pour les tests sans
    # Docker). Mettre QDRANT_IN_MEMORY=false dans .env pour viser le conteneur
    # Docker en production.
    QDRANT_IN_MEMORY: bool = _get_bool("QDRANT_IN_MEMORY", True)

    # ----- Retrieval ----------------------------------------------------- #
    # Nombre de chunks les plus pertinents renvoyés pour chaque question.
    TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", "6"))

    # ----- Reranking (CrossEncoder) -------------------------------------- #
    # Active le reranking : le retrieval récupère d'abord un large filet de
    # candidats (RERANK_CANDIDATES), puis un cross-encoder les re-classe finement
    # et on ne garde que les TOP_K_RESULTS meilleurs.
    RERANK_ENABLED: bool = _get_bool("RERANK_ENABLED", True)
    # Cross-encoder MULTILINGUE (variante de ms-marco MiniLM) adapté au français.
    RERANK_MODEL: str = os.getenv(
        "RERANK_MODEL", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    )
    # Nombre de candidats récupérés (bi-encoder) avant reranking.
    RERANK_CANDIDATES: int = int(os.getenv("RERANK_CANDIDATES", "20"))

    # ----- Hybrid Search (dense + BM25, fusion RRF) ---------------------- #
    # Combine la recherche sémantique (dense) et par mots-clés (BM25) via une
    # fusion RRF (Reciprocal Rank Fusion), pour capter à la fois le sens et les
    # correspondances littérales (numéros, codes, termes exacts).
    HYBRID_ENABLED: bool = _get_bool("HYBRID_ENABLED", True)
    # Constante de la fusion RRF (60 = valeur standard de la littérature).
    RRF_K: int = int(os.getenv("RRF_K", "60"))

    # ----- HyDE (Hypothetical Document Embeddings) ----------------------- #
    # Avant la recherche dense, le LLM rédige une réponse HYPOTHÉTIQUE à la
    # question ; c'est l'embedding de cette réponse (plus proche du style des
    # documents) qui sert à la recherche. Désactivé par défaut (coûte un appel
    # LLM supplémentaire).
    HYDE_ENABLED: bool = _get_bool("HYDE_ENABLED", False)

    # ----- LLM (Groq) ---------------------------------------------------- #
    GROQ_API_KEY: str | None = os.getenv("GROQ_API_KEY")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
    # Modèle léger réservé à l'évaluation RAGAS. Le juge RAGAS multiplie les
    # appels ; un modèle 8B (quota gratuit quotidien bien plus large) évite de
    # saturer la limite de tokens du modèle 70B utilisé en production.
    EVAL_GROQ_MODEL: str = os.getenv("EVAL_GROQ_MODEL", "llama-3.1-8b-instant")
    # Température basse = réponses factuelles et déterministes (anti-hallucination).
    LLM_TEMPERATURE: float = float(os.getenv("LLM_TEMPERATURE", "0.1"))
    LLM_MAX_TOKENS: int = int(os.getenv("LLM_MAX_TOKENS", "1024"))

    # ----- Dashboard admin (monitoring) ---------------------------------- #
    # Identifiants d'accès au tableau de bord admin (Streamlit).
    ADMIN_USER: str = os.getenv("ADMIN_USER", "admin")
    ADMIN_PASSWORD: str = os.getenv("ADMIN_PASSWORD", "change-me")

    @property
    def has_groq_key(self) -> bool:
        """Indique si une clé Groq exploitable est configurée."""
        return bool(self.GROQ_API_KEY and self.GROQ_API_KEY.strip())


# Instance unique importée partout dans le projet.
settings = Settings()
