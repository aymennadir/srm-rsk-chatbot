"""
Journalisation des interactions du chatbot (base SQLite locale).

Chaque question posée par un utilisateur est enregistrée dans la base
`data/monitoring.db` : question, reformulation, réponse, sources, temps de
réponse, mode, et indicateur « hors périmètre ». Ces données alimentent ensuite
le tableau de bord admin (Streamlit).

Le module est volontairement AUTONOME (SQLite uniquement) : il ne charge ni les
modèles ni le pipeline, afin de pouvoir être importé par le dashboard sans coût.
"""

from __future__ import annotations

import sqlite3
from datetime import datetime

from config.settings import settings

# Marqueur permettant de repérer une réponse « hors périmètre » (anti-hallucination).
HORS_PERIMETRE_MARQUEUR = "je ne dispose pas de cette information"


def _connexion() -> sqlite3.Connection:
    """Ouvre une connexion SQLite (crée le dossier data/ si nécessaire)."""
    settings.MONITORING_DB.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(str(settings.MONITORING_DB))


def init_db() -> None:
    """Crée la table des interactions (et migre le schéma si nécessaire)."""
    conn = _connexion()
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS interactions (
            id                  INTEGER PRIMARY KEY AUTOINCREMENT,
            date                TEXT NOT NULL,
            session_id          TEXT,
            question            TEXT NOT NULL,
            question_reformulee TEXT,
            reponse             TEXT,
            sources             TEXT,
            nb_sources          INTEGER,
            retrieval_ms        REAL,
            generation_ms       REAL,
            mode                TEXT,
            hors_perimetre      INTEGER,
            feedback            INTEGER
        )
        """
    )
    # Migration : ajoute la colonne feedback aux bases créées avant son ajout.
    colonnes = [r[1] for r in conn.execute("PRAGMA table_info(interactions)").fetchall()]
    if "feedback" not in colonnes:
        conn.execute("ALTER TABLE interactions ADD COLUMN feedback INTEGER")
    conn.commit()
    conn.close()


def enregistrer_interaction(
    *,
    session_id: str,
    question: str,
    reponse: str,
    question_reformulee: str | None = None,
    sources: str = "",
    nb_sources: int = 0,
    retrieval_ms: float = 0.0,
    generation_ms: float = 0.0,
    mode: str = "groq",
) -> int | None:
    """Enregistre une interaction dans la base de monitoring.

    Robuste : en cas d'erreur d'écriture, on n'interrompt pas le chatbot.

    Returns:
        L'identifiant de la ligne insérée (pour y rattacher un feedback), ou None.
    """
    try:
        init_db()
        hors = 1 if HORS_PERIMETRE_MARQUEUR in (reponse or "").lower() else 0
        conn = _connexion()
        cur = conn.execute(
            """
            INSERT INTO interactions
                (date, session_id, question, question_reformulee, reponse,
                 sources, nb_sources, retrieval_ms, generation_ms, mode,
                 hors_perimetre)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                session_id,
                question,
                question_reformulee,
                reponse,
                sources,
                nb_sources,
                round(retrieval_ms, 1),
                round(generation_ms, 1),
                mode,
                hors,
            ),
        )
        row_id = cur.lastrowid
        conn.commit()
        conn.close()
        return row_id
    except Exception as e:  # noqa: BLE001 — le logging ne doit jamais casser le chat
        print(f"[monitoring] Échec de l'enregistrement de l'interaction : {e}")
        return None


def enregistrer_feedback(interaction_id: int, valeur: int) -> None:
    """Enregistre un feedback utilisateur (1 = 👍, -1 = 👎) sur une interaction."""
    try:
        conn = _connexion()
        conn.execute(
            "UPDATE interactions SET feedback = ? WHERE id = ?",
            (valeur, interaction_id),
        )
        conn.commit()
        conn.close()
    except Exception as e:  # noqa: BLE001
        print(f"[monitoring] Échec de l'enregistrement du feedback : {e}")


def charger_interactions():
    """Renvoie toutes les interactions sous forme de DataFrame pandas (récentes d'abord)."""
    import pandas as pd

    init_db()
    conn = _connexion()
    df = pd.read_sql_query("SELECT * FROM interactions ORDER BY id DESC", conn)
    conn.close()
    return df


def compter_interactions() -> int:
    """Nombre total d'interactions enregistrées."""
    init_db()
    conn = _connexion()
    n = conn.execute("SELECT COUNT(*) FROM interactions").fetchone()[0]
    conn.close()
    return int(n)


if __name__ == "__main__":
    # Test manuel : on insère une interaction fictive puis on l'affiche.
    enregistrer_interaction(
        session_id="test-1234",
        question="Comment résilier mon abonnement ?",
        reponse="Pour résilier, suivez la procédure P-02...",
        question_reformulee=None,
        sources="Procedures clients srm rsk.pdf#22; Procedures clients srm rsk.pdf#21",
        nb_sources=2,
        retrieval_ms=18.4,
        generation_ms=812.0,
        mode="groq",
    )
    print(f"Total interactions : {compter_interactions()}")
    df = charger_interactions()
    print(df[["date", "question", "mode", "hors_perimetre"]].head())
