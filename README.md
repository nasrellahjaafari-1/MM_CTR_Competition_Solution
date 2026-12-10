# LSTMCTR – Click-Through Rate Prediction

## 🇬🇧 English Version

### 1. Project Overview

This project implements a Click-Through Rate (CTR) prediction model using an LSTM (Long Short-Term Memory) neural network.

The objective is to predict whether a user will click on a target item based on their historical interactions and item features.

The model combines:
- Multimodal embeddings (128 dimensions).
- Trainable ID embeddings (32 dimensions).
- LSTM for sequential user history modeling.
- MLP for click probability prediction.

### 2. Model Architecture

The following diagram illustrates the complete LSTMCTR pipeline.

```mermaid
flowchart TD
    A["Input Datasets"] --> B["Data Preparation"]
    B --> C["User Interaction History"]
    B --> D["Target Item ID"]

    C --> E["Multimodal Embedding (128D)"]
    C --> F["Trainable ID Embedding (32D)"]

    E --> G["Concatenation + LayerNorm"]
    F --> G

    G --> H["Historical Item Vectors (160D)"]
    H --> I["Padding + Packed Sequences"]
    I --> J["2-Layer LSTM (Hidden = 128)"]
    J --> K["User Representation (128D)"]

    D --> L["Target Item Embeddings (160D)"]

    K --> M["User-Item Fusion (288D)"]
    L --> M

    M --> N["MLP: 288 → 256 → 64 → 1"]
    N --> O["Prediction Logit"]
    O --> P["Sigmoid"]
    P --> Q["Click Probability"]
```

### 3. Dataset Description

The project uses four main datasets:

| File | Description |
|---|---|
| `train.parquet` | Training interactions with click labels |
| `valid.parquet` | Validation interactions with click labels |
| `test_unlabeled.parquet` | Test interactions without labels |
| `item_info.parquet` | Item information and precomputed embeddings |

**Main features:**
- `user_id`: User identifier.
- `item_id`: Target item identifier.
- `hist_seq`: Historical item interaction sequence.
- `hist_seq_ts`: Historical interaction timestamps.
- `label`: Click label (1 = Click, 0 = No Click).
- `item_emb_d128`: Precomputed item embedding (128 dimensions).

### 4. Item Representation

Each item is represented using two embeddings:

| Embedding | Dimensions | Description |
|---|---:|---|
| Multimodal Embedding | 128 | Precomputed and frozen |
| ID Embedding | 32 | Learned during training |
| **Final Item Vector** | **160** | Concatenation + LayerNorm |

The two embeddings are concatenated using `torch.cat()`.

### 5. User Representation

The historical item vectors are processed by a two-layer LSTM.

- Input dimension: 160
- Hidden dimension: 128
- Number of layers: 2
- Output: 128-dimensional user representation.

The LSTM summarizes the user's historical interactions into a single vector.

### 6. User-Item Fusion and Prediction

The user representation is concatenated with the target item representation.

```python
both = torch.cat([user_vec, target_vec], dim=1)
```

- User vector: 128 dimensions.
- Target item vector: 160 dimensions.
- Combined vector: 288 dimensions.

The combined vector is passed through an MLP:

```text
288 → 256 → 64 → 1
```

The model produces a logit, which is converted into a click probability using the Sigmoid function during inference.

### 7. Training Process

The model uses the following components:

| Component | Description |
|---|---|
| Loss Function | BCEWithLogitsLoss |
| Optimizer | AdamW |
| Backpropagation | Gradient calculation |
| Scheduler | ReduceLROnPlateau |
| Evaluation | Validation Loss and ROC-AUC |
| Early Stopping | Prevents unnecessary training |
| Checkpointing | Saves the best and latest model states |

**Trainable components:**
- ID Embeddings.
- LSTM.
- MLP.

**Frozen component:**
- Multimodal Embeddings.

### 8. Technologies Used

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Parquet

### 9. Project Structure

```text
LSTMCTR/
│
├── README.md
├── your_notebook.ipynb
│
└── data/
    ├── train.parquet
    ├── valid.parquet
    ├── test_unlabeled.parquet
    └── item_info.parquet
```

Replace `your_notebook.ipynb` with the actual notebook filename. Dataset files can be stored separately, for example on Kaggle.

### 10. Installation and Execution

Install dependencies:

```bash
pip install numpy pandas pyarrow torch scikit-learn matplotlib
```

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd LSTMCTR
```

Launch Jupyter Notebook:

```bash
jupyter notebook
```

Execute the notebook cells in order, from data loading to test prediction.

### 11. Expected Output

The trained model generates a click probability for each user-item interaction.

- Probability close to 1: High predicted likelihood of a click.
- Probability close to 0: Low predicted likelihood of a click.

---

**Project:** LSTMCTR – Click-Through Rate Prediction  
**Approach:** Multimodal Embeddings + LSTM + MLP

---

# 🇫🇷 Version Française

## 1. Présentation du projet

Ce projet consiste à développer un modèle intelligent de prédiction du taux de clic (CTR – Click-Through Rate) basé sur un réseau de neurones LSTM (Long Short-Term Memory).

L'objectif est de prédire si un utilisateur va cliquer sur un article cible en exploitant son historique d'interactions et les caractéristiques des articles.

Le modèle combine :
- Les embeddings multimodaux (128 dimensions).
- Les embeddings ID entraînables (32 dimensions).
- Un LSTM pour analyser les séquences d'interactions.
- Un MLP pour prédire la probabilité de clic.

## 2. Architecture du modèle

Le diagramme suivant présente le fonctionnement global du modèle LSTMCTR, depuis les données jusqu'à la prédiction.

```mermaid
flowchart TD
    A["Jeux de données"] --> B["Prétraitement des données"]
    B --> C["Historique utilisateur"]
    B --> D["Identifiant article cible"]

    C --> E["Embedding multimodal (128D)"]
    C --> F["Embedding ID entraînable (32D)"]

    E --> G["Concaténation + LayerNorm"]
    F --> G

    G --> H["Vecteurs articles historiques (160D)"]
    H --> I["Padding + Séquences packées"]
    I --> J["LSTM à 2 couches (Hidden = 128)"]
    J --> K["Représentation utilisateur (128D)"]

    D --> L["Embedding article cible (160D)"]

    K --> M["Fusion utilisateur-article (288D)"]
    L --> M

    M --> N["MLP : 288 → 256 → 64 → 1"]
    N --> O["Score de prédiction (Logit)"]
    O --> P["Sigmoid"]
    P --> Q["Probabilité de clic"]
```

## 3. Description des jeux de données

Le projet utilise quatre principaux fichiers :

| Fichier | Description |
|---|---|
| `train.parquet` | Données d'entraînement avec les labels de clic |
| `valid.parquet` | Données de validation avec les labels |
| `test_unlabeled.parquet` | Données de test sans labels |
| `item_info.parquet` | Informations et embeddings des articles |

**Principales variables :**
- `user_id` : Identifiant de l'utilisateur.
- `item_id` : Identifiant de l'article cible.
- `hist_seq` : Historique des articles consultés.
- `hist_seq_ts` : Horodatages des interactions historiques.
- `label` : Label du clic (1 = clic, 0 = absence de clic).
- `item_emb_d128` : Embedding pré-calculé de l'article (128 dimensions).

## 4. Représentation des articles

Chaque article est représenté par deux types d'embeddings :

| Embedding | Dimensions | Description |
|---|---:|---|
| Embedding multimodal | 128 | Pré-calculé et gelé |
| Embedding ID | 32 | Appris pendant l'entraînement |
| **Vecteur final de l'article** | **160** | Concaténation + LayerNorm |

Les deux embeddings sont fusionnés par concaténation avec `torch.cat()`.

## 5. Représentation de l'utilisateur

Les vecteurs des articles de l'historique sont traités par un LSTM à deux couches.

- Dimension d'entrée : 160.
- Dimension cachée : 128.
- Nombre de couches : 2.
- Sortie : vecteur utilisateur de 128 dimensions.

Le LSTM analyse les interactions passées et les résume dans un seul vecteur représentant l'utilisateur.

## 6. Fusion utilisateur-article et prédiction

Le vecteur utilisateur est concaténé avec le vecteur de l'article cible.

```python
both = torch.cat([user_vec, target_vec], dim=1)
```

- Vecteur utilisateur : 128 dimensions.
- Vecteur article cible : 160 dimensions.
- Vecteur fusionné : 288 dimensions.

Le vecteur fusionné est envoyé vers un réseau MLP :

```text
288 → 256 → 64 → 1
```

Le modèle produit un logit, ensuite transformé en probabilité de clic avec la fonction Sigmoid lors de la prédiction.

## 7. Processus d'entraînement

Le modèle utilise les composants suivants :

| Composant | Description |
|---|---|
| Fonction de perte | BCEWithLogitsLoss |
| Optimiseur | AdamW |
| Backpropagation | Calcul des gradients |
| Scheduler | ReduceLROnPlateau |
| Évaluation | Perte de validation et ROC-AUC |
| Early Stopping | Évite un entraînement inutile |
| Checkpointing | Sauvegarde du meilleur modèle et du dernier état |

**Composants entraînables :**
- Embeddings ID.
- LSTM.
- MLP.

**Composant gelé :**
- Embeddings multimodaux.

## 8. Technologies utilisées

- Python
- PyTorch
- Pandas
- NumPy
- Scikit-learn
- Jupyter Notebook
- Parquet

## 9. Structure du projet

```text
LSTMCTR/
│
├── README.md
├── your_notebook.ipynb
│
└── data/
    ├── train.parquet
    ├── valid.parquet
    ├── test_unlabeled.parquet
    └── item_info.parquet
```

Remplacez `your_notebook.ipynb` par le nom réel de votre notebook. Les fichiers de données peuvent être stockés séparément, par exemple sur Kaggle.

## 10. Installation et exécution

Installer les dépendances :

```bash
pip install numpy pandas pyarrow torch scikit-learn matplotlib
```

Cloner le dépôt :

```bash
git clone YOUR_REPOSITORY_URL
cd LSTMCTR
```

Lancer Jupyter Notebook :

```bash
jupyter notebook
```

Exécuter les cellules du notebook dans l'ordre, du chargement des données jusqu'à la prédiction sur les données de test.

## 11. Résultat attendu

Le modèle entraîné génère une probabilité de clic pour chaque interaction utilisateur-article.

- Probabilité proche de 1 : forte probabilité prédite de clic.
- Probabilité proche de 0 : faible probabilité prédite de clic.

---
Academic project – Sequential Recommendation and Machine Learning.
**Projet :** LSTMCTR – Prédiction du taux de clic  
**Approche :** Embeddings multimodaux + LSTM + MLP
