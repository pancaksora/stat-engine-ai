from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

base = os.path.dirname(__file__)
model_path = os.path.join(base, "model.pkl")

if not os.path.exists(model_path):
    model = None
else:
    model = joblib.load(model_path)

@app.route("/predict")
def predict():

    if model is None:
        return jsonify({"error": "model not found"})

    try:
        last = int(request.args.get("last", 0))
    except:
        return jsonify({"error": "invalid input"})

    probs = model.predict_proba([[last]])[0]

    res = {str(i).zfill(2): float(probs[i]) for i in range(len(probs))}
    res = dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

    return jsonify(res)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)