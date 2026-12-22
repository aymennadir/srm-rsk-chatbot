"""
Étape 4 : interface de chat Chainlit.

Cette interface web connecte l'utilisateur au pipeline RAG complet
(retrieval + génération). Pour chaque question, elle affiche la réponse générée
puis, en dessous, les SOURCES utilisées (nom du document + identifiant de chunk),
ce qui rend les réponses traçables et vérifiables.

Lancement :
    chainlit run app/ui/chat_app.py

Puis ouvrir http://localhost:8000 dans le navigateur.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Chainlit exécute ce fichier directement : la racine du projet n'est pas dans
# le chemin d'import. On l'ajoute pour pouvoir importer le package `app` et
# `config`. (parents[2] = dossier racine srm-rsk-chatbot.)
_RACINE_PROJET = Path(__file__).resolve().parents[2]
if str(_RACINE_PROJET) not in sys.path:
    sys.path.insert(0, str(_RACINE_PROJET))

import re
import time
import uuid

import chainlit as cl

from app.generation.generator import (
    ReponseRAG,
    _generer_avec_groq,
    generer_stream,
    preparer_contexte,
    repondre,
)
from app.ingestion.embed_store import ensure_index
from app.monitoring.logger import enregistrer_feedback, enregistrer_interaction, init_db
from app.retrieval.retriever import rechercher
from config.settings import settings

# --------------------------------------------------------------------------- #
# Indexation au démarrage du serveur (une seule fois pour tout le process).
# En mode Qdrant mémoire, l'index est reconstruit ici, puis réutilisé pour
# toutes les sessions de chat.
# --------------------------------------------------------------------------- #
ensure_index()


def _prechauffer_modeles() -> None:
    """Pré-charge tous les modèles au démarrage du serveur (« warm-up »).

    Sans ce warm-up, la PREMIÈRE question de l'utilisateur serait lente : c'est
    elle qui déclencherait, à la volée, le chargement de l'index BM25 et du modèle
    de reranking (cross-encoder). En lançant ici une recherche factice, tous les
    modèles (embeddings, BM25, cross-encoder) sont chargés AVANT la première vraie
    question — l'interface est ainsi réactive dès le premier message.
    """
    try:
        rechercher("initialisation du système")
    except Exception:  # pragma: no cover - le warm-up ne doit jamais bloquer l'app
        pass


_prechauffer_modeles()


# --- Détection des messages sociaux (salutations, politesses) ------------- #
_MOTS_SOCIAUX = {
    "bonjour", "salut", "bonsoir", "coucou", "hello", "hi", "hey", "bjr", "slt",
    "cc", "yo", "merci", "thanks", "au", "revoir", "bye", "ok", "d'accord",
    "daccord", "ça", "ca", "va", "comment", "allez", "vous", "bien", "et",
    "toi", "salam", "salamalikoum", "bonne", "journée", "soirée", "beaucoup",
}
_SALUTATIONS = {
    "bonjour", "salut", "bonsoir", "coucou", "hello", "hi", "hey", "bjr", "slt",
    "cc", "yo", "merci", "thanks", "bye", "revoir", "salam", "salamalikoum",
}

REPONSE_SOCIALE = (
    "Bonjour ! 😊 Je suis l'assistant virtuel de la **SRM-RSK**. Posez-moi votre "
    "question sur l'eau, l'électricité, l'assainissement, vos factures ou vos "
    "démarches, et je vous réponds à partir de la documentation officielle."
)


def _est_message_social(texte: str) -> bool:
    """Vrai pour une salutation / politesse (pas une vraie question documentaire)."""
    mots = re.findall(r"[a-zàâäéèêëïîôöùûüç']+", texte.lower())
    if not mots or len(mots) > 5:
        return False
    return all(m in _MOTS_SOCIAUX for m in mots) and any(m in _SALUTATIONS for m in mots)


def _est_hors_perimetre(texte: str) -> bool:
    """Vrai si la réponse est le message de repli (information absente des documents)."""
    return "ne dispose pas de cette information" in texte.lower()


def _formater_sources(reponse: ReponseRAG) -> str:
    """Construit un bloc markdown listant les sources utilisées.

    Les sources ne sont pas affichées pour une réponse hors périmètre (repli) :
    elles ne fondent pas réellement la réponse.
    """
    if not reponse.contexts or _est_hors_perimetre(reponse.answer):
        return ""
    lignes = ["\n\n---", "**Sources utilisées :**"]
    for c in reponse.contexts:
        lignes.append(
            f"- `{c.source}` — chunk #{c.chunk_id} (similarité : {c.score:.2f})"
        )
    return "\n".join(lignes)


@cl.on_chat_start
async def demarrage():
    """Message d'accueil affiché à l'ouverture d'une nouvelle conversation."""
    message_accueil = (
        "👋 Bonjour ! Je suis l'assistant virtuel de la **SRM-RSK**.\n\n"
        "Je réponds à vos questions sur les services d'eau, d'électricité et "
        "d'assainissement à partir de la documentation officielle "
        "Posez-moi votre question, par exemple :\n"
        "- *Comment signaler une fuite d'eau ?*\n"
        "- *Quel est le délai de traitement d'une réclamation ?*\n"
        "- *Quels documents fournir pour un nouvel abonnement ?*"
    )

    # Avertissement si la clé Groq n'est pas configurée (mode simulé).
    if not settings.has_groq_key:
        message_accueil += (
            "\n\n⚠️ *Aucune clé Groq configurée : le chatbot fonctionne en mode "
            "simulé (il renvoie l'extrait le plus pertinent au lieu d'une réponse "
            "rédigée). Renseignez `GROQ_API_KEY` dans `.env` pour activer la "
            "génération.*"
        )

    # Initialise l'historique de conversation vide pour cette session.
    cl.user_session.set("historique", [])
    # Identifiant unique de session (pour le monitoring).
    cl.user_session.set("session_id", str(uuid.uuid4())[:8])
    init_db()

    await cl.Message(content=message_accueil).send()


# Nombre maximal d'échanges conservés dans l'historique de session.
MAX_HISTORIQUE_SESSION = 5


@cl.on_message
async def traiter_message(message: cl.Message):
    """Traite chaque question de l'utilisateur via le pipeline RAG."""
    question = message.content.strip()

    if not question:
        await cl.Message(content="Merci de saisir une question.").send()
        return

    # Salutations / politesses : réponse conviviale, sans recherche ni sources.
    if _est_message_social(question):
        await cl.Message(content=REPONSE_SOCIALE).send()
        return

    # Mémoire conversationnelle : on récupère l'historique de la session.
    historique = cl.user_session.get("historique") or []

    reponse = await _repondre_en_streaming(question, historique)

    # Assemblage final : réponse + liste des sources.
    contenu = reponse.answer + _formater_sources(reponse)

    # Monitoring : enregistrement de l'interaction (pour rattacher le feedback).
    sources_str = "; ".join(f"{c.source}#{c.chunk_id}" for c in reponse.contexts)
    interaction_id = enregistrer_interaction(
        session_id=cl.user_session.get("session_id") or "inconnu",
        question=question,
        reponse=reponse.answer,
        question_reformulee=reponse.question_reformulee,
        sources=sources_str,
        nb_sources=len(reponse.contexts),
        retrieval_ms=reponse.retrieval_time * 1000,
        generation_ms=reponse.generation_time * 1000,
        mode=reponse.mode,
    )

    # Boutons de feedback 👍 / 👎 ajoutés une fois la réponse complète.
    actions = []
    if interaction_id is not None:
        actions = [
            cl.Action(
                name="feedback",
                label="👍 Utile",
                payload={"id": interaction_id, "valeur": 1},
            ),
            cl.Action(
                name="feedback",
                label="👎 Pas utile",
                payload={"id": interaction_id, "valeur": -1},
            ),
        ]

    # On met à jour le message streamé avec les sources + les boutons.
    msg = reponse._message
    msg.content = contenu
    msg.actions = actions
    await msg.update()

    # Mise à jour de l'historique (limité aux derniers échanges).
    historique.append((question, reponse.answer))
    cl.user_session.set("historique", historique[-MAX_HISTORIQUE_SESSION:])


async def _repondre_en_streaming(question: str, historique) -> ReponseRAG:
    """Prépare le contexte puis génère la réponse en streaming dans un message.

    Le message Chainlit en cours de streaming est stocké sur l'objet renvoyé
    (attribut `_message`) pour être finalisé ensuite (sources + boutons).
    """
    # Sans clé Groq : mode simulé (pas de streaming), on affiche d'un coup.
    if not settings.has_groq_key:
        reponse = await cl.make_async(repondre)(question, None, historique)
        msg = cl.Message(content=reponse.answer)
        await msg.send()
        reponse._message = msg
        return reponse

    # 1) Préparation (bloquante) : reformulation + retrieval.
    chunks, contexte, retrieval_time, q_reformulee = await cl.make_async(
        preparer_contexte
    )(question, None, historique)

    # 2) Génération en streaming, token par token.
    msg = cl.Message(content="")
    await msg.send()
    t1 = time.perf_counter()
    answer = ""
    try:
        async for token in generer_stream(question, contexte, historique):
            answer += token
            await msg.stream_token(token)
    except Exception as e:  # noqa: BLE001 — repli non streaming en cas d'échec
        print(f"[streaming] échec, repli non streaming : {e}")
        answer = ""
    # Repli : si le streaming a échoué, on génère de façon classique (avec retry).
    if not answer.strip():
        answer = await cl.make_async(_generer_avec_groq)(question, contexte, historique)
        await msg.stream_token(answer)
    generation_time = time.perf_counter() - t1

    reponse = ReponseRAG(
        question=question,
        answer=answer,
        contexts=chunks,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        mode="groq",
        question_reformulee=q_reformulee,
    )
    reponse._message = msg
    return reponse


@cl.action_callback("feedback")
async def sur_feedback(action: cl.Action):
    """Enregistre le retour (👍/👎) du client sur une réponse."""
    enregistrer_feedback(action.payload.get("id"), action.payload.get("valeur"))
    if action.payload.get("valeur") == 1:
        message = "Merci pour votre retour ! 🙏"
    else:
        message = (
            "Merci pour votre retour, il nous aide à améliorer le service. "
            "N'hésitez pas à contacter le 080 1000 800 si besoin. 🙏"
        )
    await cl.Message(content=message).send()
