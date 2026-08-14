# 🌸 Data Classification Using AI — Iris Flower Classifier

A supervised learning project that trains a **K-Nearest Neighbors (KNN)** classifier to identify iris flower species from measurements. Built as **Project 2** of the DecodeLabs AI Engineering Training Kit (Batch 2026).

## 📌 About

This project moves beyond rule-based logic (Project 1) into **supervised learning** — instead of writing explicit if-else rules, we provide the machine with historical, labeled data and let it derive the decision boundary itself.

## 🧠 Dataset

The classic **Iris dataset** (built into scikit-learn):
- **150 samples**, perfectly balanced across 3 classes
- **3 classes**: Setosa, Versicolor, Virginica
- **4 features**: sepal length, sepal width, petal length, petal width (all in cm)

## 🏗️ Pipeline (IPO Framework)

| Stage | What Happens |
|---|---|
| **Input** | Load the Iris dataset, inspect shape & class balance |
| **Process** | Scale features (StandardScaler) → shuffle & split (80/20 train-test) → train KNN (k=5) |
| **Output** | Predict on the test set → evaluate with Accuracy, F1 Score, and a Confusion Matrix |

## ✨ Features

- **Feature scaling** — StandardScaler ensures no feature dominates due to unit differences
- **Train-test split** — stratified 80/20 split with shuffling to remove order bias
- **KNN classifier** (`n_neighbors=5`) — classifies based on the majority vote of nearest data points
- **Full evaluation** — accuracy, weighted F1 score, confusion matrix, and per-class precision/recall
- **Bonus prediction** — classifies a brand-new, unseen flower sample with class probabilities

## 🚀 Getting Started

### Prerequisites
```bash
pip install -r requirements.txt
```

### Run it
```bash
python classifier.py
```

### Example Output
```
Accuracy: 93.33%
F1 Score (weighted): 93.27%

Confusion Matrix:
            setosa  versicolor  virginica
setosa          10           0          0
versicolor       0          10          0
virginica        0           2          8
```

## 🔬 Why Not Just "Accuracy"?

On imbalanced datasets, a model can score 99% accuracy while completely failing the minority class. That's why this project also reports the **confusion matrix** and **F1 score** — they reveal false positives and false negatives that raw accuracy hides.

## 🛠️ Tech Stack

- Python 3
- scikit-learn (KNN, StandardScaler, train_test_split, metrics)
- pandas (data exploration)

## 📄 License

This project is open source and available for learning purposes.

---

Built with 🌸 as part of the **DecodeLabs Industrial Training Kit**
