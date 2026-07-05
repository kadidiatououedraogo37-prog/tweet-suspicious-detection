# 🕵️ Détection de Tweets Suspects — Git & DVC

Solution complète de **classification automatique de tweets suspects**, couvrant
tout le cycle de vie d'un projet de Machine Learning : exploration, prétraitement
du texte, représentation TF-IDF, comparaison de modèles, gestion du déséquilibre
des classes, **pipeline reproductible avec DVC**, et déploiement via une
application **Streamlit**.

---

## 📁 Structure du projet

```
tweet-suspicious-detection/
├── data/
│   ├── raw/                 # Dataset brut (versionné par DVC)
│   │   └── tweets_suspect.csv.dvc
│   └── processed/           # Données générées par le pipeline (DVC)
├── src/
│   ├── preprocessing.py     # Nettoyage & lemmatisation du texte
│   ├── train.py             # Vectorisation TF-IDF + entraînement du modèle
│   ├── evaluate.py          # Métriques, matrice de confusion, courbe ROC/AUC
│   └── predict.py           # Module de prédiction réutilisable
├── app/
│   └── streamlit_app.py     # Interface de démonstration
├── notebooks/
│   ├── tweets_suspect.ipynb # Analyse exploratoire (EDA)
│   ├── 02_preprocessing.ipynb
│   └── 03_Modeling.ipynb    # Comparaison des modèles, CV, GridSearch
├── models/                  # Modèle + vectoriseur (DVC)
├── reports/                 # Métriques & figures (DVC)
├── params.yaml              # Hyperparamètres du pipeline
├── dvc.yaml                 # Définition du pipeline DVC
├── dvc.lock                 # Verrou de reproductibilité
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation

```bash
# 1. Cloner le dépôt
git clone <url-du-repo>
cd tweet-suspicious-detection

# 2. Créer et activer un environnement virtuel
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate

# 3. Installer les dépendances
pip install -r requirements.txt

# 4. Télécharger le modèle spaCy anglais
python -m spacy download en_core_web_sm
```

---

## 🔁 Reproduire les résultats (DVC)

Le projet est entièrement reproductible. Après installation :

```bash
# Récupérer les données/artefacts depuis le stockage distant
dvc pull

# Rejouer l'intégralité du pipeline (prétraitement → train → évaluation)
dvc repro
```

Le pipeline comporte trois étapes définies dans `dvc.yaml` :

| Étape        | Script                | Entrées                     | Sorties                                   |
|--------------|-----------------------|-----------------------------|-------------------------------------------|
| `preprocess` | `src/preprocessing.py`| dataset brut                | `data/processed/clean_tweets.csv`         |
| `train`      | `src/train.py`        | tweets nettoyés + `params`  | modèle, vectoriseur TF-IDF, jeu de test   |
| `evaluate`   | `src/evaluate.py`     | modèle + jeu de test        | métriques, matrice de confusion, ROC      |

Visualiser le graphe du pipeline :

```bash
dvc dag
```

Comparer les métriques :

```bash
dvc metrics show
```

---

## 🚀 Déploiement — Application Streamlit

```bash
streamlit run app/streamlit_app.py
```

L'interface permet de saisir un tweet, d'obtenir la prédiction
(**suspect / non suspect**) et la **probabilité** associée.

Prédiction en ligne de commande :

```bash
python -m src.predict "This is the tweet to classify"
```

---

## 🧠 Méthodologie

- **Prétraitement** : minuscules, expansion des contractions, décodage HTML,
  suppression des URLs / mentions / hashtags / chiffres / emojis / ponctuation,
  suppression des *stop words* et **lemmatisation** (spaCy).
- **Représentation** : **TF-IDF** (uni + bigrammes, 5000 features, `min_df=5`).
- **Modèles comparés** (notebook `03_Modeling`) : Logistic Regression,
  Naive Bayes, Linear SVM, Random Forest.
- **Déséquilibre des classes** : `class_weight="balanced"`.
- **Modèle retenu pour le déploiement** : **Régression logistique**
  (`class_weight="balanced"`), retenue pour ses probabilités natives et
  réalistes (indispensables à la ROC et à l'application).
- **Validation** : découpage stratifié train/test + validation croisée 5-fold.
- **Optimisation** : `GridSearchCV` sur le paramètre de régularisation `C`.

---

## 📊 Résultats

Les métriques sont enregistrées dans `reports/metrics.json` et les figures dans
`reports/` (matrice de confusion, courbe ROC). Voir le rapport
[`reports/REPORT.md`](reports/REPORT.md) pour l'analyse détaillée.

---

## 🛠️ Stack technique

Python · pandas · scikit-learn · NLTK · spaCy · DVC · Streamlit · matplotlib · seaborn
