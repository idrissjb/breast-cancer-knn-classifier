# Classification avec KNN — Breast Cancer Dataset

Projet simple de Machine Learning utilisant l'algorithme **K-Nearest Neighbors (KNN)** avec Python et `scikit-learn` pour classer des tumeurs (bénignes vs malignes).

## Étapes réalisées
- Séparation train / test (80% / 20%)
- Normalisation des données avec `StandardScaler`
- Recherche de la valeur optimale de `k` (1 à 25)
- Évaluation via matrice de confusion et rapport de classification

## Courbe de précision selon k
[knn_accuracy.png]

## Lancer le projet
```bash
pip install -r requirements.txt
python knn_breast_cancer.py