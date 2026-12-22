"""
Tableau de bord d'administration (monitoring) — Streamlit, design moderne.

Affiche l'activité et la qualité du chatbot SRM-RSK à partir des interactions
enregistrées (base SQLite) et des résultats d'évaluation. L'accès est protégé
par un login administrateur (identifiants dans le .env).

Lancement :
    streamlit run app/monitoring/dashboard.py
"""

from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

RACINE = Path(__file__).resolve().parents[2]
if str(RACINE) not in sys.path:
    sys.path.insert(0, str(RACINE))

import pandas as pd
import plotly.express as px
import streamlit as st

from app.monitoring.clustering import MIN_QUESTIONS, calculer_clusters
from app.monitoring.logger import charger_interactions
from config.settings import settings

DOSSIER_EVAL = settings.EVAL_RESULTS_DIR
LOGO = RACINE / "public" / "logo_light.png"

# Palette de marque SRM.
BLEU = "#0C5AA6"
VERT = "#4AAF47"
ORANGE = "#E8833A"
VIOLET = "#6A5ACD"

st.set_page_config(page_title="Dashboard SRM-RSK", page_icon="📊", layout="wide")


# --------------------------------------------------------------------------- #
# Style (CSS moderne)
# --------------------------------------------------------------------------- #
def injecter_css() -> None:
    st.markdown(
        """
        <style>
        /* Police d'icônes Font Awesome (CDN) — @import en tête de feuille. */
        @import url("https://cdnjs.cloudflare.com/ajax/libs/font-awesome/6.5.2/css/all.min.css");

        /* Fond général et largeur */
        .stApp { background-color: #F5F8FC; }
        .block-container { padding-top: 1.5rem; padding-bottom: 3rem; max-width: 1250px; }
        /* On garde le menu ☰ visible (accès au thème Light/Dark), on masque juste le footer. */
        footer { visibility: hidden; }

        /* Bannière d'en-tête */
        .header-banner {
            background: linear-gradient(120deg, #0C5AA6 0%, #2a7fbf 55%, #4AAF47 100%);
            border-radius: 18px;
            padding: 26px 32px;
            color: #ffffff;
            box-shadow: 0 8px 24px rgba(12,90,166,0.22);
            margin-bottom: 22px;
        }
        .header-banner h1 { color:#fff; font-size: 1.9rem; margin:0; font-weight:700; }
        .header-banner p  { color:#eaf2fb; margin:6px 0 0 0; font-size:0.98rem; }

        /* Cartes KPI */
        .kpi-card {
            background: #ffffff;
            border-radius: 16px;
            padding: 20px 22px;
            box-shadow: 0 4px 16px rgba(30,42,56,0.07);
            border-top: 4px solid var(--accent);
            height: 100%;
        }
        .kpi-icon  { font-size: 1.5rem; color: var(--accent); }
        .kpi-value { font-size: 2.1rem; font-weight: 750; color:#1E2A38; line-height:1.1; margin-top:6px; }
        .kpi-label { font-size: 0.86rem; color:#6B7A90; margin-top:2px; font-weight:600;
                     text-transform: uppercase; letter-spacing:0.03em; }

        /* Titres de section */
        .section-title { font-size: 1.15rem; font-weight: 700; color:#1E2A38;
                         margin: 8px 0 12px 0; }

        /* Cartes conteneurs */
        div[data-testid="stVerticalBlockBorderWrapper"] {
            background:#fff; border-radius:16px;
            box-shadow: 0 4px 16px rgba(30,42,56,0.06);
        }
        /* Boutons */
        .stButton > button { border-radius: 10px; font-weight:600; }
        </style>
        """,
        unsafe_allow_html=True,
    )


def carte_kpi(icone: str, valeur: str, label: str, couleur: str) -> str:
    """icone = classe Font Awesome, ex. « fa-solid fa-comments »."""
    return (
        f'<div class="kpi-card" style="--accent:{couleur}">'
        f'<div class="kpi-icon"><i class="{icone}"></i></div>'
        f'<div class="kpi-value">{valeur}</div>'
        f'<div class="kpi-label">{label}</div>'
        f"</div>"
    )


def titre_section(icone: str, texte: str) -> None:
    """icone = classe Font Awesome."""
    st.markdown(
        f'<div class="section-title"><i class="{icone}" style="color:{BLEU}"></i>'
        f"&nbsp; {texte}</div>",
        unsafe_allow_html=True,
    )


def _mise_en_forme(fig, hauteur: int = 300):
    """Applique un style épuré et cohérent aux figures Plotly."""
    fig.update_layout(
        template="plotly_white",
        height=hauteur,
        margin=dict(l=10, r=10, t=10, b=10),
        font=dict(color="#1E2A38", size=12),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


# --------------------------------------------------------------------------- #
# Authentification administrateur
# --------------------------------------------------------------------------- #
LOGIN_CSS = """
<style>
/* Fond dégradé doux pour la page de connexion */
.stApp {
    background: radial-gradient(1100px 480px at 50% -8%, #d7e7f7 0%, #F5F8FC 46%) fixed;
}
.block-container { padding-top: 3.5rem; }
/* Badge cadenas en dégradé */
.login-badge {
    width: 66px; height: 66px; border-radius: 50%;
    background: linear-gradient(135deg, #0C5AA6, #4AAF47);
    display: flex; align-items: center; justify-content: center;
    margin: 4px auto 12px auto;
    box-shadow: 0 8px 22px rgba(12,90,166,0.35);
}
.login-badge i { color: #fff; font-size: 26px; }
/* Champs plus hauts et arrondis */
.stTextInput input { border-radius: 10px !important; height: 44px; }
/* Bouton de connexion en dégradé SRM */
div[data-testid="stFormSubmitButton"] button {
    background: linear-gradient(120deg, #0C5AA6, #2a7fbf 60%, #4AAF47) !important;
    border: none !important; color: #fff !important; height: 46px;
    font-weight: 700 !important; border-radius: 10px !important;
    box-shadow: 0 6px 16px rgba(12,90,166,0.28);
}
div[data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.05); }
</style>
"""


def page_login() -> None:
    injecter_css()
    st.markdown(LOGIN_CSS, unsafe_allow_html=True)
    col = st.columns([1, 1.25, 1])[1]
    with col:
        st.write("")
        st.write("")
        with st.container(border=True):
            st.markdown(
                '<div class="login-badge"><i class="fa-solid fa-lock"></i></div>'
                '<div style="text-align:center">'
                '<h2 style="margin:2px 0;color:#0C5AA6">Espace administrateur</h2>'
                '<p style="color:#6B7A90;margin:2px 0 8px 0">'
                "Assistant SRM-RSK — Tableau de bord de monitoring</p></div>",
                unsafe_allow_html=True,
            )
            with st.form("login"):
                user = st.text_input("Identifiant", placeholder="admin")
                pwd = st.text_input("Mot de passe", type="password",
                                    placeholder="••••••••")
                ok = st.form_submit_button("Se connecter", use_container_width=True,
                                           type="primary")
            if ok:
                if user == settings.ADMIN_USER and pwd == settings.ADMIN_PASSWORD:
                    st.session_state["authentifie"] = True
                    st.rerun()
                else:
                    st.error("Identifiant ou mot de passe incorrect.")
            st.markdown(
                '<p style="text-align:center;color:#9aa7b8;font-size:0.8rem;'
                'margin-top:6px"><i class="fa-solid fa-shield-halved"></i>'
                "&nbsp; Accès réservé aux administrateurs</p>",
                unsafe_allow_html=True,
            )


def est_authentifie() -> bool:
    return bool(st.session_state.get("authentifie"))


# --------------------------------------------------------------------------- #
# Sections du tableau de bord
# --------------------------------------------------------------------------- #
def section_kpis(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("Aucune interaction enregistrée pour l'instant. Posez des "
                "questions au chatbot pour alimenter le tableau de bord.")
        return

    df["total_ms"] = df["retrieval_ms"].fillna(0) + df["generation_ms"].fillna(0)
    total = len(df)
    temps_moyen = df["total_ms"].mean() / 1000
    taux_hors = df["hors_perimetre"].mean() * 100
    nb_sessions = df["session_id"].nunique()

    cartes = [
        ("fa-solid fa-comments", f"{total}", "Questions posées", BLEU),
        ("fa-solid fa-bolt", f"{temps_moyen:.1f}s", "Temps moyen", VERT),
        ("fa-solid fa-shield-halved", f"{taux_hors:.0f}%", "Hors périmètre", ORANGE),
        ("fa-solid fa-users", f"{nb_sessions}", "Sessions", VIOLET),
    ]
    cols = st.columns(4, gap="medium")
    for col, (ic, val, lab, coul) in zip(cols, cartes):
        col.markdown(carte_kpi(ic, val, lab, coul), unsafe_allow_html=True)


def section_performance(df: pd.DataFrame) -> None:
    if df.empty:
        return
    titre_section("fa-solid fa-gauge-high", "Performance")
    c1, c2 = st.columns(2, gap="medium")

    d = df.copy()
    d["total_s"] = (d["retrieval_ms"].fillna(0) + d["generation_ms"].fillna(0)) / 1000

    with c1:
        with st.container(border=True):
            st.caption("Distribution du temps de réponse total (secondes)")
            fig = px.histogram(d, x="total_s", nbins=12,
                               color_discrete_sequence=[BLEU])
            fig.update_traces(marker_line_color="white", marker_line_width=1,
                              hovertemplate="%{x:.1f}s : %{y} questions<extra></extra>")
            fig.update_layout(xaxis_title="Secondes", yaxis_title="Nb questions")
            st.plotly_chart(_mise_en_forme(fig), use_container_width=True)

    with c2:
        with st.container(border=True):
            st.caption("Temps moyen : retrieval vs génération (ms)")
            moy = pd.DataFrame({
                "étape": ["retrieval", "génération"],
                "ms": [d["retrieval_ms"].mean(), d["generation_ms"].mean()],
            })
            fig = px.bar(moy, x="étape", y="ms", color="étape", text_auto=".0f",
                         color_discrete_sequence=[VERT, ORANGE])
            fig.update_traces(hovertemplate="%{x} : %{y:.0f} ms<extra></extra>")
            fig.update_layout(xaxis_title="", yaxis_title="ms", showlegend=False)
            st.plotly_chart(_mise_en_forme(fig), use_container_width=True)


def section_sujets_a_enrichir(df: pd.DataFrame) -> None:
    titre_section("fa-solid fa-lightbulb", "Sujets à enrichir")
    if df.empty:
        st.info("Aucune donnée pour l'instant.")
        return

    with st.container(border=True):
        # Taux de satisfaction (si des retours 👍/👎 existent).
        if "feedback" in df.columns:
            fb = df["feedback"].dropna()
            if len(fb) > 0:
                taux = (fb == 1).sum() / len(fb) * 100
                st.caption(f"😊 Satisfaction : {taux:.0f} % d'avis positifs "
                           f"sur {len(fb)} retour(s) client.")

        st.caption("Questions sans réponse (hors périmètre) ou ayant reçu un avis "
                   "négatif — pistes concrètes pour compléter la documentation.")

        problemes = []
        for _, r in df[df["hors_perimetre"] == 1].iterrows():
            problemes.append({"Question": r["question"],
                              "Raison": "Hors périmètre (aucune réponse)"})
        if "feedback" in df.columns:
            for _, r in df[df["feedback"] == -1].iterrows():
                problemes.append({"Question": r["question"], "Raison": "Avis négatif 👎"})

        if not problemes:
            st.success("Aucun sujet problématique détecté. 🎉")
            return

        dfp = (pd.DataFrame(problemes)
               .drop_duplicates(subset=["Question"]).reset_index(drop=True))
        st.dataframe(dfp, hide_index=True, use_container_width=True)
        st.caption(f"{len(dfp)} sujet(s) à considérer pour enrichir la base documentaire.")


def section_qualite() -> None:
    titre_section("fa-solid fa-bullseye", "Qualité du système (évaluation)")
    images = [
        ("comparaison_retrieval.png", "Comparaison des configurations "
                                      "(Recall@k, MRR)"),
        ("ragas_scores_moyennes.png", "Scores RAGAS moyens"),
    ]
    presentes = [(f, leg) for f, leg in images if (DOSSIER_EVAL / f).exists()]
    if not presentes:
        st.info("Aucun résultat d'évaluation trouvé. Lancez les scripts "
                "d'évaluation pour générer les graphiques.")
        return
    cols = st.columns(len(presentes), gap="medium")
    for col, (fichier, legende) in zip(cols, presentes):
        with col:
            with st.container(border=True):
                st.image(str(DOSSIER_EVAL / fichier), caption=legende,
                         use_container_width=True)


@st.cache_data(show_spinner=False)
def _clusters_cache(questions: tuple):
    """Calcule les thèmes (mis en cache tant que la liste de questions ne change pas)."""
    return calculer_clusters(list(questions))


def section_clustering(df: pd.DataFrame) -> None:
    titre_section("fa-solid fa-diagram-project", "Analyse des thèmes des questions")
    questions = list(dict.fromkeys(df["question"].dropna().tolist())) if not df.empty else []
    if len(questions) < MIN_QUESTIONS:
        st.info(
            f"Il faut au moins {MIN_QUESTIONS} questions distinctes pour l'analyse "
            f"des thèmes (actuellement {len(questions)}). Continuez à utiliser le "
            "chatbot pour alimenter cette section."
        )
        return

    with st.container(border=True):
        with st.spinner("Analyse des thèmes en cours…"):
            df_c, themes = _clusters_cache(tuple(questions))

        c1, c2 = st.columns([2, 1], gap="medium")
        palette = [BLEU, VERT, ORANGE, VIOLET, "#e76f51"]
        with c1:
            st.caption("Carte des thèmes (survolez un point pour voir la question)")
            df_plot = df_c.copy()
            df_plot["Thème"] = df_plot["cluster"].map(
                lambda c: f"Thème {int(c) + 1} : {themes[int(c)]}")
            fig = px.scatter(
                df_plot, x="x", y="y", color="Thème",
                custom_data=["question"],
                color_discrete_sequence=palette,
            )
            fig.update_traces(
                marker=dict(size=12, opacity=0.85,
                            line=dict(width=0.6, color="white")),
                hovertemplate="%{customdata[0]}<extra></extra>",
            )
            fig.update_layout(
                xaxis=dict(visible=False), yaxis=dict(visible=False),
                legend=dict(orientation="h", yanchor="bottom", y=-0.25,
                            title="", font=dict(size=10)),
            )
            st.plotly_chart(_mise_en_forme(fig, hauteur=430),
                            use_container_width=True)
        with c2:
            st.caption("Répartition")
            recap = df_c.groupby("cluster").size().rename("Questions").reset_index()
            recap["Thème"] = recap["cluster"].map(
                lambda c: f"{c + 1} · {themes[int(c)]}")
            st.dataframe(recap[["Thème", "Questions"]], hide_index=True,
                         use_container_width=True)


@st.cache_data(show_spinner=False)
def _compter_chunks() -> pd.DataFrame:
    from app.ingestion.ingest import construire_chunks

    chunks = construire_chunks()
    compte: dict[str, int] = {}
    for c in chunks:
        s = c.metadata["source"]
        compte[s] = compte.get(s, 0) + 1
    return pd.DataFrame([{"Document": k, "Chunks": v} for k, v in compte.items()])


def section_documents() -> None:
    titre_section("fa-solid fa-file-lines", "Documents indexés")
    with st.container(border=True):
        try:
            df_docs = _compter_chunks()
            st.dataframe(df_docs, use_container_width=True, hide_index=True)
            st.caption(f"{len(df_docs)} documents · "
                       f"{df_docs['Chunks'].sum()} chunks au total.")
        except Exception as e:  # noqa: BLE001
            st.warning(f"Impossible de charger les documents : {e}")


def section_historique(df: pd.DataFrame) -> None:
    titre_section("fa-solid fa-list-check", "Historique des interactions")
    if df.empty:
        return
    with st.container(border=True):
        c1, c2 = st.columns([3, 1])
        with c1:
            recherche = st.text_input("🔍 Rechercher dans les questions", "")
        with c2:
            filtre = st.selectbox("Filtre", ["Toutes", "Hors périmètre", "Répondues"])

        vue = df.copy()
        if recherche:
            vue = vue[vue["question"].str.contains(recherche, case=False, na=False)]
        if filtre == "Hors périmètre":
            vue = vue[vue["hors_perimetre"] == 1]
        elif filtre == "Répondues":
            vue = vue[vue["hors_perimetre"] == 0]

        colonnes = ["date", "question", "nb_sources", "generation_ms", "hors_perimetre"]
        st.dataframe(
            vue[colonnes].rename(columns={
                "date": "Date", "question": "Question", "nb_sources": "Sources",
                "generation_ms": "Génération (ms)", "hors_perimetre": "Hors périmètre",
            }),
            use_container_width=True, hide_index=True,
        )
        st.caption(f"{len(vue)} interaction(s) affichée(s).")


def _exporter_csv(df: pd.DataFrame) -> bytes:
    """Prépare un CSV propre pour Excel : séparateur « ; », sauts de ligne retirés.

    - séparateur « ; » : Excel en configuration française attend ce séparateur ;
    - suppression des retours à la ligne dans les textes (sinon les cellules
      débordent sur plusieurs lignes) ;
    - BOM utf-8-sig : Excel détecte correctement les accents.
    """
    export = df.copy()
    for col in ("question", "question_reformulee", "reponse", "sources"):
        if col in export.columns:
            export[col] = (
                export[col].astype(str).str.replace(r"[\r\n]+", " ", regex=True)
            )
    return export.to_csv(index=False, sep=";").encode("utf-8-sig")


def filtrer_periode(df: pd.DataFrame, periode: str) -> pd.DataFrame:
    """Filtre les interactions selon la période choisie (colonne `date` ISO)."""
    if df.empty or periode == "Tout":
        return df
    dates = pd.to_datetime(df["date"], errors="coerce")
    now = datetime.now()
    if periode == "Aujourd'hui":
        cutoff = now.replace(hour=0, minute=0, second=0, microsecond=0)
    elif periode == "7 derniers jours":
        cutoff = now - timedelta(days=7)
    elif periode == "30 derniers jours":
        cutoff = now - timedelta(days=30)
    else:
        return df
    return df[dates >= cutoff]


# --------------------------------------------------------------------------- #
# Page principale
# --------------------------------------------------------------------------- #
def page_dashboard() -> None:
    injecter_css()
    df_all = charger_interactions()

    with st.sidebar:
        if LOGO.exists():
            st.image(str(LOGO), use_container_width=True)
        st.markdown("### ⚙️ Administration")

        periode = st.selectbox(
            "📅 Période",
            ["Tout", "Aujourd'hui", "7 derniers jours", "30 derniers jours"],
        )
        df = filtrer_periode(df_all, periode)

        st.download_button(
            "⬇️ Exporter (CSV)",
            data=_exporter_csv(df),
            file_name="interactions_srm_rsk.csv",
            mime="text/csv",
            use_container_width=True,
            disabled=df.empty,
        )
        if st.button("🔄 Rafraîchir", use_container_width=True):
            st.cache_data.clear()
            st.rerun()
        if st.button("🚪 Se déconnecter", use_container_width=True):
            st.session_state["authentifie"] = False
            st.rerun()
        st.divider()
        st.caption(f"{len(df)} interaction(s) sur la période\n\n"
                   "Assistant RAG SRM-RSK")

    st.markdown(
        '<div class="header-banner">'
        "<h1><i class=\"fa-solid fa-chart-line\"></i>&nbsp; Tableau de bord — Assistant SRM-RSK</h1>"
        "<p>Suivi de l'activité, des performances et de la qualité du chatbot</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    section_kpis(df)
    st.write("")
    section_performance(df)
    st.write("")
    section_clustering(df)
    st.write("")
    section_sujets_a_enrichir(df)
    st.write("")
    section_qualite()
    st.write("")
    section_documents()
    st.write("")
    section_historique(df)


def main() -> None:
    if not est_authentifie():
        page_login()
    else:
        page_dashboard()


main()
