"""Application Streamlit - Détection de tweets suspects.

Lancement (depuis la racine du projet) :
    streamlit run app/streamlit_app.py
"""

import os
import sys

import streamlit as st

# Permettre l'import du package `src` quel que soit le dossier de lancement
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from src.predict import predict  # noqa: E402

st.set_page_config(
    page_title="Détection de tweets suspects",
    page_icon="🕵️",
    layout="centered",
)

st.title("🕵️ Détection de tweets suspects")
st.caption(
    "Classifieur TF-IDF + Régression logistique (class_weight balanced). "
    "Saisissez un tweet pour savoir s'il est considéré comme suspect."
)


@st.cache_resource
def _warm_up():
    """Charge le modèle une seule fois au démarrage."""
    from src.predict import load_artifacts
    load_artifacts()
    return True


_warm_up()

tweet = st.text_area(
    "Texte du tweet",
    height=150,
    placeholder="Collez ou tapez un tweet ici...",
)

col_btn, _ = st.columns([1, 3])
analyser = col_btn.button("Analyser", type="primary", use_container_width=True)

if analyser:
    if not tweet.strip():
        st.warning("Veuillez saisir un tweet.")
    else:
        with st.spinner("Analyse en cours..."):
            result = predict(tweet)

        label = result["label"]
        proba_suspect = result["proba_suspect"]

        if label == 1:
            st.error(f"⚠️ Tweet **SUSPECT**")
        else:
            st.success(f"✅ Tweet **NON SUSPECT**")

        c1, c2 = st.columns(2)
        c1.metric("Confiance", f"{result['probability']:.1%}")
        c2.metric("P(suspect)", f"{proba_suspect:.1%}")

        st.progress(proba_suspect)

        with st.expander("Détails du prétraitement"):
            st.write("**Texte nettoyé (envoyé au modèle) :**")
            st.code(result["clean_text"] or "(vide après nettoyage)")

st.divider()
st.caption(
    "Projet ML — Pipeline reproductible avec DVC. "
    "Le modèle prédit la classe *suspect (1)* / *non suspect (0)*."
)
