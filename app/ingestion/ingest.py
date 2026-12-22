"""
Étape d'ingestion : chargement des documents bruts et découpage en chunks.

Ce module lit les fichiers PDF du dossier `data/raw_documents/` (extraction du
texte avec pypdf), puis les découpe en morceaux (chunks) de taille raisonnable
à l'aide d'un splitter récursif. Chaque chunk conserve des métadonnées (document
source, identifiant de chunk) qui serviront plus tard à citer les sources dans
le chatbot.

Exécution directe pour tester :
    python -m app.ingestion.ingest
"""

from __future__ import annotations

from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import settings


def _lire_pdf(chemin: Path) -> str:
    """Extrait le texte d'un PDF, page par page, avec pypdf."""
    from pypdf import PdfReader

    lecteur = PdfReader(str(chemin))
    pages = [(page.extract_text() or "") for page in lecteur.pages]
    return "\n".join(pages)


def charger_documents(docs_dir: Path | None = None) -> list[Document]:
    """Charge tous les PDF du dossier de documents bruts.

    Args:
        docs_dir: dossier contenant les PDF. Par défaut, celui de la config.

    Returns:
        Liste de Documents LangChain (un par fichier), avec métadonnée `source`.
    """
    docs_dir = docs_dir or settings.RAW_DOCS_DIR
    documents: list[Document] = []

    fichiers = sorted(docs_dir.glob("*.pdf"))
    if not fichiers:
        raise FileNotFoundError(
            f"Aucun fichier .pdf trouvé dans {docs_dir}. "
            "Vérifier que les documents bruts sont bien présents."
        )

    for chemin in fichiers:
        texte = _lire_pdf(chemin)
        if not texte.strip():
            # PDF scanné (image) ou fichier vide : on prévient sans planter.
            print(f"[Attention] Aucun texte extrait de {chemin.name} "
                  "(PDF scanné/image ?). Fichier ignoré.")
            continue
        documents.append(
            Document(
                page_content=texte,
                metadata={"source": chemin.name},
            )
        )

    return documents


def decouper_en_chunks(documents: list[Document]) -> list[Document]:
    """Découpe les documents en chunks avec chevauchement.

    On utilise un splitter récursif qui essaie de couper en priorité sur les
    séparateurs « naturels » (sauts de paragraphe, lignes, phrases) afin de ne
    pas casser le sens au milieu d'une phrase.

    Args:
        documents: liste de Documents complets (un par fichier).

    Returns:
        Liste de chunks (Documents) enrichis des métadonnées `chunk_id` et
        `source`.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.CHUNK_SIZE,
        chunk_overlap=settings.CHUNK_OVERLAP,
        # Ordre de préférence des points de coupure.
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    chunks = splitter.split_documents(documents)

    # On numérote chaque chunk pour pouvoir le citer comme source.
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i

    return chunks


def construire_chunks() -> list[Document]:
    """Pipeline complet d'ingestion : chargement puis découpage.

    Returns:
        La liste finale des chunks prêts à être vectorisés.
    """
    documents = charger_documents()
    chunks = decouper_en_chunks(documents)
    return chunks


if __name__ == "__main__":
    # Petit test manuel : on affiche un récapitulatif des chunks produits.
    chunks = construire_chunks()
    print(f"Documents chargés depuis : {settings.RAW_DOCS_DIR}")
    print(f"Nombre total de chunks : {len(chunks)}\n")

    # Répartition des chunks par document source.
    par_source: dict[str, int] = {}
    for c in chunks:
        par_source[c.metadata["source"]] = par_source.get(c.metadata["source"], 0) + 1
    for source, nb in par_source.items():
        print(f"  - {source} : {nb} chunks")

    # Aperçu du premier chunk.
    print("\nAperçu du premier chunk :")
    print("-" * 60)
    print(chunks[0].page_content[:300])
    print("-" * 60)
    print("Métadonnées :", chunks[0].metadata)
