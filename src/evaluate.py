import json
import logging
import os

import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    RocCurveDisplay
)

# ---------------------------------------------------
# Logs
# ---------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------
# Création du dossier reports
# ---------------------------------------------------

os.makedirs("reports", exist_ok=True)

# ---------------------------------------------------
# Chargement
# ---------------------------------------------------

logger.info("Chargement du modèle...")

model = joblib.load("models/best_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

test_df = pd.read_csv(
    "data/processed/test_data.csv",
    keep_default_na=False
)

X_test = test_df["clean_message"]
y_test = test_df["label"]

# ---------------------------------------------------
# Transformation TF-IDF
# ---------------------------------------------------

X_test_tfidf = vectorizer.transform(X_test)

# ---------------------------------------------------
# Prédictions
# ---------------------------------------------------

logger.info("Prédiction...")

y_pred = model.predict(X_test_tfidf)

# Probabilités de la classe positive (tweet suspect) pour la ROC / AUC
y_proba = model.predict_proba(X_test_tfidf)[:, 1]

# ---------------------------------------------------
# Métriques
# ---------------------------------------------------

metrics = {
    "accuracy": float(accuracy_score(y_test, y_pred)),
    "precision": float(precision_score(y_test, y_pred)),
    "recall": float(recall_score(y_test, y_pred)),
    "f1_score": float(f1_score(y_test, y_pred)),
    "roc_auc": float(roc_auc_score(y_test, y_proba))
}

with open("reports/metrics.json", "w") as f:
    json.dump(metrics, f, indent=4)

logger.info("Métriques sauvegardées.")

# ---------------------------------------------------
# Rapport de classification
# ---------------------------------------------------

report = classification_report(y_test, y_pred)

with open(
    "reports/classification_report.txt",
    "w"
) as f:
    f.write(report)

logger.info("Rapport sauvegardé.")

# ---------------------------------------------------
# Matrice de confusion
# ---------------------------------------------------

cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(cm)

disp.plot()

plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300
)

plt.close()

logger.info("Matrice sauvegardée.")

# ---------------------------------------------------
# Courbe ROC
# ---------------------------------------------------

plt.figure()

RocCurveDisplay.from_estimator(
    model,
    X_test_tfidf,
    y_test
)

plt.tight_layout()

plt.savefig(
    "reports/roc_curve.png",
    dpi=300
)

plt.close()

logger.info("Courbe ROC sauvegardée.")

logger.info("Evaluation terminée.")