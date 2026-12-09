# ===== 1. Importer les bibliothèques =====
import shutil
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# ===== 2. Lire et préparer les données =====
df = pd.read_csv("churn_data.csv")
X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

# ===== 3. Entraîner le modèle =====
modele = RandomForestClassifier(n_estimators=100, random_state=42)
modele.fit(X, y)

# ===== 4. Écrire le modèle dans le dossier « model » =====
shutil.rmtree("model", ignore_errors=True)
mlflow.sklearn.save_model(modele, "model", serialization_format="cloudpickle")
print("Modèle entraîné et écrit dans le dossier model/")