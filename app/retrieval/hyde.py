"""
HyDE — Hypothetical Document Embeddings (fonctionnalité #10).

Idée (Gao et al., 2022) : une simple question est parfois « loin » du vocabulaire
des documents. On demande donc au LLM de rédiger une RÉPONSE HYPOTHÉTIQUE à la
question — un court paragraphe dans le style d'un document officiel — puis on
utilise l'embedding de ce paragraphe (et non celui de la question) pour la
recherche dense. Ce texte « ressemble » davantage aux documents cibles, ce qui
peut améliorer la pertinence des passages récupérés.

Le résultat n'est jamais montré à l'utilisateur : il ne sert qu'à la recherche.
"""

from __future__ import annotations

HYDE_PROMPT = """Tu rédiges un extrait de documentation pour la SRM-RSK (eau, \
électricité, assainissement). À partir de la question ci-dessous, écris un court \
paragraphe (2 à 3 phrases) qui pourrait constituer la réponse officielle, dans le \
style d'une FAQ ou d'une procédure. N'ajoute aucune introduction ni commentaire : \
réponds uniquement par ce paragraphe."""


def generer_document_hypothetique(question: str) -> str:
    """Génère une réponse hypothétique à la question (pour la recherche dense).

    En cas d'échec (pas de clé, erreur réseau), on retombe sur la question
    d'origine afin de ne jamais bloquer la recherche.
    """
    # Import local pour éviter tout import circulaire (retriever -> hyde -> generator).
    from app.generation.generator import _appel_groq

    messages = [
        {"role": "system", "content": HYDE_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        texte = _appel_groq(messages, max_tokens=200, temperature=0.3)
        return texte or question
    except Exception as e:  # noqa: BLE001 — HyDE ne doit jamais casser la recherche
        print(f"[HyDE] Échec de la génération hypothétique, repli sur la question : {e}")
        return question
