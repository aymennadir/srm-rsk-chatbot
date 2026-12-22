# Assistant Intelligent basé sur une Architecture RAG — SRM-RSK

Chatbot d'assistance client fondé sur une architecture **RAG** (*Retrieval-Augmented
Generation*), conçu pour la **Société Régionale Multiservices Rabat-Salé-Kénitra
(SRM-RSK)**. Il répond aux questions des clients (eau, électricité, assainissement)
**à partir de la documentation officielle**, en citant ses sources et **sans
halluciner**.

L'ensemble repose **exclusivement sur des outils gratuits et open source**.

---

## ✨ Fonctionnalités

- **Pipeline RAG complet** : ingestion PDF → découpage → embeddings → indexation → recherche → génération.
- **Retrieval avancé** : recherche **hybride** (dense + BM25 fusionnés par *Reciprocal Rank Fusion*), **reranking** par cross-encoder, et **HyDE** (optionnel).
- **Anti-hallucination** : prompt système strict, refus explicite hors périmètre, priorité aux consignes de sécurité.
- **Mémoire conversationnelle** : compréhension des questions de suivi.
- **Streaming** des réponses (affichage progressif).
- **Support multilingue** : français et arabe (recherche translingue).
- **Interface de chat** (Chainlit) avec sources et retour de satisfaction.
- **Tableau de bord d'administration** (Streamlit) : indicateurs, clustering thématique des questions, sujets à enrichir, export.
- **Évaluation quantitative** : étude d'ablation (Recall@k / MRR) + framework **RAGAS**.

---

## 🏗️ Architecture

```
Documents PDF ─► Ingestion (chunking + embeddings) ─► Index Qdrant + BM25
                                                            │
Question ─► Recherche hybride + reranking ◄─────────────────┘
                        │
                        ▼
                 Génération (LLM Groq) ─► Réponse + sources
```

Trois couches : **données** (documents, index), **traitement** (pipeline RAG),
**présentation** (chat client + dashboard admin).

---

## 📦 Prérequis

- **Python 3.12**
- Une **clé API Groq** gratuite : <https://console.groq.com/keys>

---

## 🚀 Installation

```bash
# 1. Cloner le dépôt
git clone https://github.com/aymennadir/srm-rsk-chatbot.git
cd srm-rsk-chatbot

# 2. Créer et activer un environnement virtuel
python -m venv .venv
# Windows
.venv\Scripts\activate
# Linux / macOS
source .venv/bin/activate

# 3. Installer les dépendances
pip install -r requirements.txt
```

---

## ⚙️ Configuration

Copier le fichier d'exemple puis renseigner la clé Groq :

```bash
cp .env.example .env
```

Éditer `.env` et renseigner au minimum :

```env
GROQ_API_KEY=votre_cle_groq
```

Les autres paramètres (modèle d'embeddings, taille des chunks, reranking, hybrid,
HyDE, identifiants du dashboard…) ont des valeurs par défaut fonctionnelles et sont
documentés dans `.env.example`.

> ⚠️ Le fichier `.env` contient des secrets (clé API, mot de passe admin) et **ne
> doit jamais être versionné** (il est déjà dans `.gitignore`).

---

## 📄 Ajouter les documents

Déposer les fichiers **PDF** de la documentation dans :

```
data/raw_documents/
```

> 🔒 Les documents de la SRM-RSK, le rapport et la présentation du stage ne sont pas inclus dans ce dépôt.
> Le jeu de test complet (41 questions tirées de ces documents) est lu depuis `data/testset_prive.json`,
> lui aussi exclu : sans ce fichier, les scripts d'évaluation tournent sur deux exemples génériques.

Ils sont chargés et indexés automatiquement au démarrage du chatbot.

---

## ▶️ Utilisation

### Lancer le chatbot (interface client)

```bash
chainlit run app/ui/chat_app.py
```

Puis ouvrir <http://localhost:8000>.

### Lancer le tableau de bord d'administration

```bash
streamlit run app/monitoring/dashboard.py
```

Connexion avec `ADMIN_USER` / `ADMIN_PASSWORD` définis dans `.env`.

### Évaluation

```bash
# Étude comparative du retrieval (Recall@k / MRR, sans LLM)
python -m app.evaluation.comparer_retrieval

# Impact de HyDE (avec / sans)
python -m app.evaluation.comparer_hyde

# Évaluation end-to-end RAGAS (faithfulness, answer relevancy, context precision/recall)
python -m app.evaluation.evaluate
```

Les résultats (CSV + graphiques) sont écrits dans `data/evaluation_results/`.

---

## 📊 Résultats

**Étude d'ablation du retrieval** (41 questions) :

| Configuration | Recall@6 | MRR |
|---|---|---|
| Recherche dense (modèle anglais) | 0,71 | 0,50 |
| Recherche dense (modèle multilingue) | 0,73 | 0,57 |
| + Reranking | 0,90 | 0,74 |
| + Recherche hybride BM25 (finale) | **0,95** | **0,76** |

**Évaluation RAGAS** (10 questions) : faithfulness **0,96** · context precision
**0,96** · context recall **0,91** · answer relevancy 0,61.

---

## 🗂️ Structure du projet

```
srm-rsk-chatbot/
├── app/
│   ├── ingestion/     # Chargement PDF, découpage, embeddings, indexation Qdrant
│   ├── retrieval/     # Recherche dense, BM25, fusion RRF, reranking, HyDE
│   ├── generation/    # Génération de la réponse (LLM Groq, anti-hallucination)
│   ├── ui/            # Interface de chat Chainlit
│   ├── monitoring/    # Dashboard Streamlit, journalisation, clustering
│   └── evaluation/    # Jeu de test, RAGAS, études comparatives
├── config/            # Configuration centralisée (settings.py)
├── data/
│   ├── raw_documents/       # Documents PDF source (non inclus)
│   └── evaluation_results/  # Résultats et graphiques d'évaluation
├── .env.example       # Modèle de configuration
├── requirements.txt   # Dépendances Python
└── README.md
```

---

## 🛠️ Technologies

**IA** : sentence-transformers · CrossEncoder · LLaMA 3.3 70B (API Groq)
**Recherche** : Qdrant · rank-bm25 · SQLite
**Interfaces** : Chainlit · Streamlit · Plotly
**Développement & évaluation** : Python · LangChain · RAGAS · scikit-learn · pandas

---

## 👤 Auteur

**Nadir Aymen** — Projet de stage, filière Intelligence Artificielle et Sciences
des Données, École Marocaine des Sciences de l'Ingénieur (EMSI).
