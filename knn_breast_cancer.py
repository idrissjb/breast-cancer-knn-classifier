import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler

# 1. Charger les données (déjà incluses dans scikit-learn)
data = load_breast_cancer()
X, y = data.data, data.target

# 2. Séparer en jeu d'entraînement (80%) et de test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# 3. Normaliser les variables (indispensable pour KNN car il calcule des distances)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 4. Tester plusieurs valeurs de k pour trouver la meilleure
k_values = range(1, 26, 2)  # valeurs impaires de 1 à 25
accuracies = []

for k in k_values:
    model = KNeighborsClassifier(n_neighbors=k)
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    accuracies.append(accuracy_score(y_test, preds))

best_k = list(k_values)[accuracies.index(max(accuracies))]
print(f"Meilleur k : {best_k} (précision : {max(accuracies):.2%})")

# 5. Entraîner le modèle final avec le meilleur k
best_model = KNeighborsClassifier(n_neighbors=best_k)
best_model.fit(X_train, y_train)
y_pred = best_model.predict(X_test)

print("\nMatrice de confusion :")
print(confusion_matrix(y_test, y_pred))
print("\nRapport de classification :")
print(classification_report(y_test, y_pred, target_names=data.target_names))

# 6. Sauvegarder le graphique pour l'ajouter dans le README GitHub
plt.plot(k_values, accuracies, marker="o")
plt.title("Précision du modèle KNN selon la valeur de k")
plt.xlabel("Nombre de voisins (k)")
plt.ylabel("Précision (Accuracy)")
plt.grid(True)
plt.savefig("knn_accuracy.png", dpi=150, bbox_inches="tight")
plt.show()