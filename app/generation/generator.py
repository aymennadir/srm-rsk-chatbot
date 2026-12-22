"""
Étape 3 : génération de la réponse (RAG complet).

Ce module assemble le pipeline complet :
    question  ->  retrieval (chunks)  ->  génération (LLM Groq)  ->  réponse

Le prompt système est conçu pour limiter les hallucinations : le modèle doit
répondre UNIQUEMENT à partir du contexte fourni et dire explicitement qu'il ne
sait pas si l'information ne s'y trouve pas.

Si aucune clé Groq n'est configurée (`GROQ_API_KEY` vide dans `.env`), un mode
SIMULÉ de repli est utilisé : il renvoie une réponse basée directement sur le
contexte récupéré, ce qui permet de valider tout le pipeline retrieval avant
d'avoir une clé.

Exécution directe pour tester :
    python -m app.generation.generator
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from app.ingestion.embed_store import ensure_index
from app.retrieval.retriever import ChunkPertinent, rechercher
from config.settings import settings

# --------------------------------------------------------------------------- #
# Prompt système (anti-hallucination)
# --------------------------------------------------------------------------- #
SYSTEM_PROMPT = """Tu es l'assistant virtuel de la SRM-RSK (Société Régionale \
Multiservices Rabat-Salé-Kénitra), opérateur public de distribution d'eau, \
d'électricité et d'assainissement.

Règles impératives :
1. Réponds UNIQUEMENT à partir des informations présentes dans le CONTEXTE \
fourni ci-dessous. N'utilise aucune connaissance externe.
2. Si l'information nécessaire ne figure pas dans le contexte, réponds \
exactement : « Je ne dispose pas de cette information dans ma base \
documentaire. Je vous invite à contacter le centre relation client au \
080 1000 800. » N'invente jamais de réponse.
3. Réponds dans la MÊME LANGUE que la question du client (français ou arabe), \
de façon claire, concise et professionnelle.
4. Ne mentionne pas l'existence du « contexte » dans ta réponse ; réponds \
directement comme un conseiller clientèle.
5. PRIORITÉ SÉCURITÉ ET SANTÉ : si le contexte contient une consigne de \
sécurité, de santé publique ou d'urgence (par exemple « ne pas consommer \
l'eau », danger électrique, risque sanitaire, fuite majeure), tu dois \
COMMENCER ta réponse par cet avertissement, avant d'expliquer les étapes de \
la procédure. Exemple pour une eau de couleur/odeur anormale : commencer par \
« Ne consommez pas cette eau » puis indiquer la démarche à suivre.
"""

USER_TEMPLATE = """CONTEXTE :
{contexte}

QUESTION DU CLIENT : {question}

RÉPONSE :"""

# Prompt de reformulation (mémoire conversationnelle) : transforme une question
# de suivi en une question autonome, à partir de l'historique.
REFORMULATION_PROMPT = """Tu reçois l'historique d'une conversation et une \
question de suivi. Reformule la question de suivi en UNE seule question \
autonome, complète et compréhensible sans l'historique (remplace les pronoms et \
sous-entendus par leur sens explicite). Si la question est déjà autonome, \
renvoie-la telle quelle. Réponds UNIQUEMENT par la question reformulée, sans \
guillemets ni explication."""

# Un échange de l'historique est un couple (question_client, réponse_bot).
Echange = tuple[str, str]

# Nombre d'échanges passés conservés comme contexte conversationnel.
MAX_HISTORIQUE = 3


@dataclass
class ReponseRAG:
    """Résultat complet du pipeline RAG pour une question."""

    question: str
    answer: str
    contexts: list[ChunkPertinent] = field(default_factory=list)
    retrieval_time: float = 0.0  # secondes
    generation_time: float = 0.0  # secondes
    mode: str = "groq"  # "groq" ou "simulé"
    # Question autonome reconstruite à partir de l'historique (None si sans mémoire).
    question_reformulee: str | None = None


def construire_contexte(chunks: list[ChunkPertinent]) -> str:
    """Met en forme les chunks récupérés en un bloc de contexte numéroté."""
    blocs = []
    for i, c in enumerate(chunks, start=1):
        blocs.append(f"[Source {i} — {c.source}]\n{c.text}")
    return "\n\n".join(blocs)


def _appel_groq(messages: list[dict], max_tokens: int, temperature: float) -> str:
    """Appelle l'API Groq avec retry + backoff exponentiel (limite de débit 429)."""
    from groq import Groq, RateLimitError

    client = Groq(api_key=settings.GROQ_API_KEY)

    derniere_erreur = None
    for tentative in range(6):
        try:
            completion = client.chat.completions.create(
                model=settings.GROQ_MODEL,
                temperature=temperature,
                max_tokens=max_tokens,
                messages=messages,
            )
            return completion.choices[0].message.content.strip()
        except RateLimitError as e:
            derniere_erreur = e
            # Backoff : 4s, 8s, 12s… pour laisser la fenêtre de débit se libérer.
            time.sleep(4 * (tentative + 1))

    raise derniere_erreur


def reformuler_question(question: str, historique: list[Echange]) -> str:
    """Réécrit une question de suivi en question autonome via l'historique.

    Cœur de la mémoire conversationnelle : « Et quels documents ? » devient
    « Quels documents faut-il pour résilier un abonnement ? ». Sans historique,
    la question est renvoyée telle quelle (aucun appel LLM).
    """
    if not historique:
        return question

    lignes = []
    for q_client, r_bot in historique[-MAX_HISTORIQUE:]:
        lignes.append(f"Client : {q_client}")
        lignes.append(f"Assistant : {r_bot}")
    contenu = (
        "Historique de la conversation :\n" + "\n".join(lignes)
        + f"\n\nQuestion de suivi : {question}"
    )
    messages = [
        {"role": "system", "content": REFORMULATION_PROMPT},
        {"role": "user", "content": contenu},
    ]
    # Température 0 : reformulation déterministe. max_tokens court (une question).
    return _appel_groq(messages, max_tokens=120, temperature=0)


def _construire_messages(
    question: str, contexte: str, historique: list[Echange] | None = None
) -> list[dict]:
    """Construit la liste de messages (système + historique + question/contexte).

    L'historique est injecté comme de vrais tours de conversation (rôles user /
    assistant) pour que le modèle réponde de façon cohérente et naturelle.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if historique:
        for q_client, r_bot in historique[-MAX_HISTORIQUE:]:
            messages.append({"role": "user", "content": q_client})
            messages.append({"role": "assistant", "content": r_bot})
    messages.append(
        {"role": "user", "content": USER_TEMPLATE.format(contexte=contexte, question=question)}
    )
    return messages


def _generer_avec_groq(
    question: str, contexte: str, historique: list[Echange] | None = None
) -> str:
    """Produit la réponse (non streamée) à partir du contexte et de l'historique."""
    messages = _construire_messages(question, contexte, historique)
    return _appel_groq(
        messages,
        max_tokens=settings.LLM_MAX_TOKENS,
        temperature=settings.LLM_TEMPERATURE,
    )


def _generer_simule(question: str, chunks: list[ChunkPertinent]) -> str:
    """Réponse de repli (sans LLM) : renvoie le passage le plus pertinent.

    Utilisé tant qu'aucune clé Groq n'est disponible, pour valider le pipeline.
    """
    if not chunks:
        return ("Je ne dispose pas de cette information dans ma base "
                "documentaire.")
    meilleur = chunks[0]
    return (
        "[MODE SIMULÉ — sans LLM, clé GROQ_API_KEY absente]\n\n"
        "Extrait le plus pertinent trouvé dans la base documentaire "
        f"(source : {meilleur.source}) :\n\n"
        f"{meilleur.text.strip()}"
    )


def repondre(
    question: str,
    top_k: int | None = None,
    historique: list[Echange] | None = None,
) -> ReponseRAG:
    """Pipeline RAG complet, avec mémoire conversationnelle optionnelle.

    Étapes : reformulation (si historique) -> retrieval -> génération.

    Args:
        question: la question du client (éventuellement une question de suivi).
        top_k: nombre de chunks de contexte (défaut : config).
        historique: liste des échanges précédents (question, réponse) de la
            conversation. S'il est fourni, la question est d'abord reformulée en
            question autonome pour améliorer le retrieval.

    Returns:
        Un objet ReponseRAG (réponse, sources, latences, mode, question reformulée).
    """
    # 0) Mémoire conversationnelle : reformulation de la question de suivi.
    question_recherche = question
    question_reformulee = None
    if settings.has_groq_key and historique:
        question_reformulee = reformuler_question(question, historique)
        question_recherche = question_reformulee

    # 1) Retrieval (mesuré) — effectué sur la question autonome.
    t0 = time.perf_counter()
    chunks = rechercher(question_recherche, top_k=top_k)
    retrieval_time = time.perf_counter() - t0

    # 2) Génération (mesurée) — le modèle reçoit aussi l'historique.
    t1 = time.perf_counter()
    if settings.has_groq_key:
        contexte = construire_contexte(chunks)
        answer = _generer_avec_groq(question, contexte, historique=historique)
        mode = "groq"
    else:
        answer = _generer_simule(question, chunks)
        mode = "simulé"
    generation_time = time.perf_counter() - t1

    return ReponseRAG(
        question=question,
        answer=answer,
        contexts=chunks,
        retrieval_time=retrieval_time,
        generation_time=generation_time,
        mode=mode,
        question_reformulee=question_reformulee,
    )


def preparer_contexte(
    question: str,
    top_k: int | None = None,
    historique: list[Echange] | None = None,
) -> tuple[list[ChunkPertinent], str, float, str | None]:
    """Partie NON streamée du pipeline : reformulation + retrieval + contexte.

    Utilisée par l'interface en mode streaming : on récupère d'abord les passages,
    puis la génération est streamée à part.

    Returns:
        (chunks, contexte formaté, temps de retrieval, question reformulée ou None)
    """
    question_recherche = question
    question_reformulee = None
    if settings.has_groq_key and historique:
        question_reformulee = reformuler_question(question, historique)
        question_recherche = question_reformulee

    t0 = time.perf_counter()
    chunks = rechercher(question_recherche, top_k=top_k)
    retrieval_time = time.perf_counter() - t0

    contexte = construire_contexte(chunks)
    return chunks, contexte, retrieval_time, question_reformulee


async def generer_stream(
    question: str, contexte: str, historique: list[Echange] | None = None
):
    """Génère la réponse en STREAMING : renvoie les tokens au fur et à mesure.

    Générateur asynchrone (à consommer avec `async for`). Utilise le client
    asynchrone de Groq pour ne pas bloquer l'interface.
    """
    from groq import AsyncGroq

    client = AsyncGroq(api_key=settings.GROQ_API_KEY)
    messages = _construire_messages(question, contexte, historique)

    flux = await client.chat.completions.create(
        model=settings.GROQ_MODEL,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        messages=messages,
        stream=True,
    )
    async for morceau in flux:
        delta = morceau.choices[0].delta.content
        if delta:
            yield delta


if __name__ == "__main__":
    # Test manuel du pipeline complet.
    ensure_index()

    if not settings.has_groq_key:
        print("ATTENTION : aucune clé GROQ_API_KEY détectée dans .env.")
        print("-> Le pipeline tourne en MODE SIMULÉ (réponse = extrait pertinent).")
        print("-> Renseigner GROQ_API_KEY dans .env pour activer la vraie génération.\n")

    questions_test = [
        "Comment signaler une fuite d'eau ?",
        "Quel est le délai de traitement d'une réclamation ?",
        "Combien coûte un abonnement à Internet ?",  # hors-sujet : test anti-hallucination
    ]

    for q in questions_test:
        r = repondre(q)
        print("=" * 70)
        print(f"QUESTION : {q}")
        print(f"MODE     : {r.mode} | "
              f"retrieval={r.retrieval_time*1000:.0f} ms | "
              f"génération={r.generation_time*1000:.0f} ms")
        print("-" * 70)
        print(r.answer)
        print("\nSOURCES :")
        for c in r.contexts:
            print(f"  - {c.source} (chunk #{c.chunk_id}, score={c.score:.3f})")
        print()
