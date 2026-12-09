import shutil

import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

df = pd.read_csv("churn_data.csv")

X = pd.get_dummies(df.drop(columns=["churn"]), columns=["abonnement"])
y = df["churn"]

model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X, y)

shutil.rmtree("model", ignore_errors=True)
mlflow.sklearn.save_model(model, "model", serialization_format="cloudpickle")
print("Model trained and written to the model/ folder")