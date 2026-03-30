import os, json
import numpy as np
from sklearn.ensemble import RandomForestClassifier
import joblib

base = os.path.dirname(__file__)
data_path = os.path.join(base, "..", "data", "sgp.json")
model_path = os.path.join(base, "model.pkl")

if not os.path.exists(data_path):
    print("DATA NOT FOUND:", data_path)
    exit()

# ambil data
with open(data_path) as f:
    data = json.load(f)

results = [int(d["result"]) for d in data if "result" in d]

# buat dataset (input = angka sebelumnya, target = 2 digit depan)
X = []
y = []

for i in range(len(results)-1):
    X.append([results[i]])
    y.append(results[i+1] % 100)  # ambil 2 digit belakang

if not X:
    print("DATA KOSONG")
    exit()

model = RandomForestClassifier()
model.fit(X, y)

joblib.dump(model, model_path)

print("MODEL BERHASIL DIBUAT:", model_path)