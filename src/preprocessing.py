import logging
import re
import string
import html

import contractions
import emoji
import nltk
import pandas as pd
import spacy

from nltk.corpus import stopwords

# ---------------------------------------------------
# Configuration des logs
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------
# Téléchargement des ressources NLTK
# ---------------------------------------------------

nltk.download("stopwords", quiet=True)

# ---------------------------------------------------
# Chargement du modèle spaCy
# ---------------------------------------------------

nlp = spacy.load("en_core_web_sm", disable=["parser", "ner"])

stop_words = set(stopwords.words("english"))

# ---------------------------------------------------
# Chemins
# ---------------------------------------------------

INPUT_PATH = "data/raw/tweets_suspect.csv"
OUTPUT_PATH = "data/processed/clean_tweets.csv"

# ---------------------------------------------------
# Fonction de nettoyage
# ---------------------------------------------------

def clean_text(text):

    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Développer les contractions
    text = contractions.fix(text)

    # Décoder les entités HTML
    text = html.unescape(text)

    # Supprimer les URLs
    text = re.sub(r"http\S+|www\S+", "", text)

    # Supprimer les mentions
    text = re.sub(r"@\w+", "", text)

    # Supprimer le symbole # uniquement
    text = text.replace("#", "")

    # Supprimer les chiffres
    text = re.sub(r"\d+", "", text)

    # Supprimer les emojis
    text = emoji.replace_emoji(text, replace="")

    # Supprimer la ponctuation
    text = text.translate(
        str.maketrans("", "", string.punctuation)
    )

    # Espaces multiples
    text = re.sub(r"\s+", " ", text).strip()

    # Lemmatisation
    doc = nlp(text)

    words = []

    for token in doc:

        if (
            token.text not in stop_words
            and not token.is_space
            and len(token.text) > 1
        ):
            words.append(token.lemma_)

    return " ".join(words)

# ---------------------------------------------------
# Main
# ---------------------------------------------------

def main():

    logger.info("Chargement du dataset...")

    df = pd.read_csv(INPUT_PATH)

    logger.info("Nombre de tweets : %s", len(df))

    df["clean_message"] = df["message"].apply(clean_text)

    # Suppression des lignes vides
    df = df[df["clean_message"].str.strip() != ""]

    logger.info(
        "Tweets conservés après nettoyage : %s",
        len(df)
    )

    df.to_csv(
        OUTPUT_PATH,
        index=False
    )

    logger.info("Dataset sauvegardé : %s", OUTPUT_PATH)

if __name__ == "__main__":
    main()