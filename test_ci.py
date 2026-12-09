import os

# app.py reads MODEL_URI at import time: point it to the "model" folder
os.environ["MODEL_URI"] = "model"

from fastapi.testclient import TestClient
from app import app

client = TestClient(app)

CUSTOMER = {"age": 35, "salaire": 2500, "abonnement": "Standard",
            "anciennete": 1, "consommation": 10}


def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_at_risk_customer_leaves():
    response = client.post("/predict", json=CUSTOMER)
    assert response.status_code == 200
    assert response.json()["churn"] == 1


def test_loyal_customer_stays():
    loyal = dict(CUSTOMER, age=50, salaire=4000, abonnement="Premium",
                 anciennete=10, consommation=80)
    response = client.post("/predict", json=loyal)
    assert response.status_code == 200
    assert response.json()["churn"] == 0


def test_invalid_data_rejected():
    invalid = dict(CUSTOMER, age="abc")
    response = client.post("/predict", json=invalid)
    assert response.status_code == 422