import logging
import os
import joblib
import yaml
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# ---------------------------------------------------
# Logs
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------
# Charger les paramètres
# ---------------------------------------------------

with open("params.yaml", "r") as f:
    params = yaml.safe_load(f)

# ---------------------------------------------------
# Dossiers
# ---------------------------------------------------

os.makedirs("models", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# ---------------------------------------------------
# Chargement des données
# ---------------------------------------------------

logger.info("Chargement des données nettoyées...")

df = pd.read_csv(
    "data/processed/clean_tweets.csv",
    keep_default_na=False
)

X = df["clean_message"]
y = df["label"]

logger.info("Nombre d'exemples : %d", len(df))

# ---------------------------------------------------
# Découpage Train / Test
# ---------------------------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=params["test_size"],
    random_state=params["random_state"],
    stratify=y
)

# Sauvegarde du jeu de test
test_df = pd.DataFrame({
    "clean_message": X_test,
    "label": y_test
})

test_df.to_csv(
    "data/processed/test_data.csv",
    index=False
)

logger.info("Jeu de test sauvegardé.")

# ---------------------------------------------------
# TF-IDF
# ---------------------------------------------------

logger.info("Vectorisation TF-IDF...")

tfidf = TfidfVectorizer(
    max_features=params["tfidf"]["max_features"],
    min_df=params["tfidf"]["min_df"],
    ngram_range=tuple(params["tfidf"]["ngram_range"])
)

X_train_tfidf = tfidf.fit_transform(X_train)

# ---------------------------------------------------
# Entraînement
# ---------------------------------------------------

logger.info("Entraînement du modèle...")

# Régression logistique avec class_weight="balanced".
# Choix motivé par le déploiement : contrairement à LinearSVC, elle fournit
# nativement predict_proba (probabilités réalistes, non ré-ancrées sur le
# prior de la classe majoritaire), ce qui est indispensable pour la courbe
# ROC/AUC et l'affichage de confiance dans l'application Streamlit.
# class_weight="balanced" contrebalance le fort déséquilibre (~90 % / 10 %).
model = LogisticRegression(
    class_weight=params["model"]["class_weight"],
    C=params["model"].get("C", 1.0),
    max_iter=params["model"].get("max_iter", 1000),
    random_state=params["random_state"]
)

model.fit(
    X_train_tfidf,
    y_train
)

# ---------------------------------------------------
# Sauvegarde
# ---------------------------------------------------

joblib.dump(
    model,
    "models/best_model.pkl"
)

joblib.dump(
    tfidf,
    "models/tfidf_vectorizer.pkl"
)

logger.info("Modèle sauvegardé.")
logger.info("Vectoriseur sauvegardé.")
logger.info("Fin de l'entraînement.")