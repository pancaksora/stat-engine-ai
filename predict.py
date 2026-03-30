import sys, os, json
import joblib

base = os.path.dirname(__file__)
model_path = os.path.join(base, "model.pkl")

if not os.path.exists(model_path):
    print(json.dumps({"error": "model belum ada"}))
    exit()

model = joblib.load(model_path)

try:
    last = int(sys.argv[1])
except:
    print(json.dumps({"error": "input angka diperlukan"}))
    exit()

probs = model.predict_proba([[last]])[0]

res = {str(i).zfill(2): float(probs[i]) for i in range(len(probs))}
res = dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

print(json.dumps(res))