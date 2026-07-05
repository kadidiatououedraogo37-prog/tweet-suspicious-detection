"""Module de prédiction réutilisable.

Charge le modèle et le vectoriseur TF-IDF entraînés, applique exactement
le même prétraitement que lors de l'entraînement, puis renvoie la classe
prédite ainsi que la probabilité associée.

Utilisé à la fois en ligne de commande et par l'application Streamlit.
"""

import logging
from functools import lru_cache

import joblib

from src.preprocessing import clean_text

logger = logging.getLogger(__name__)

MODEL_PATH = "models/best_model.pkl"
VECTORIZER_PATH = "models/tfidf_vectorizer.pkl"

LABELS = {
    0: "Non suspect",
    1: "Suspect",
}


@lru_cache(maxsize=1)
def load_artifacts():
    """Charge (une seule fois) le modèle et le vectoriseur."""
    model = joblib.load(MODEL_PATH)
    vectorizer = joblib.load(VECTORIZER_PATH)
    return model, vectorizer


def predict(text):
    """Prédit si un tweet est suspect.

    Retourne un dictionnaire :
        - clean_text : texte après nettoyage
        - label      : 0 (non suspect) ou 1 (suspect)
        - label_name : libellé lisible
        - probability: probabilité de la classe prédite
        - proba_suspect : probabilité que le tweet soit suspect
    """
    model, vectorizer = load_artifacts()

    cleaned = clean_text(text)
    features = vectorizer.transform([cleaned])

    label = int(model.predict(features)[0])
    proba_suspect = float(model.predict_proba(features)[0, 1])

    probability = proba_suspect if label == 1 else 1.0 - proba_suspect

    return {
        "clean_text": cleaned,
        "label": label,
        "label_name": LABELS[label],
        "probability": probability,
        "proba_suspect": proba_suspect,
    }


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        tweet = " ".join(sys.argv[1:])
    else:
        tweet = input("Entrez un tweet : ")

    result = predict(tweet)

    print(f"Texte nettoyé : {result['clean_text']}")
    print(f"Prédiction     : {result['label_name']} (classe {result['label']})")
    print(f"Confiance      : {result['probability']:.2%}")
    print(f"P(suspect)     : {result['proba_suspect']:.2%}")
