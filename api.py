from flask import Flask, request, jsonify
import joblib
import os

app = Flask(__name__)

# =========================================
# 🔥 LOAD MODEL
# =========================================
base = os.path.dirname(__file__)
model_path = os.path.join(base, "model.pkl")

if not os.path.exists(model_path):
    model = None
else:
    try:
        model = joblib.load(model_path)
    except Exception as e:
        print("ERROR LOAD MODEL:", e)
        model = None


# =========================================
# 🔥 ROOT (BIAR KETAHUAN HIDUP)
# =========================================
@app.route("/")
def home():
    return jsonify({
        "status": "AI RUNNING",
        "message": "stat-engine-ai active"
    })


# =========================================
# 🔥 PREDICT ENDPOINT
# =========================================
@app.route("/predict")
def predict():

    if model is None:
        return jsonify({"error": "model not found"})

    # ambil parameter
    last_param = request.args.get("last", None)

    if last_param is None:
        return jsonify({"error": "missing parameter: last"})

    try:
        last = int(last_param)
    except:
        return jsonify({"error": "invalid input"})

    try:
        probs = model.predict_proba([[last]])[0]
    except Exception as e:
        return jsonify({"error": "prediction failed", "detail": str(e)})

    # format hasil
    res = {
        str(i).zfill(2): float(probs[i])
        for i in range(len(probs))
    }

    # sort dari terbesar
    res = dict(sorted(res.items(), key=lambda x: x[1], reverse=True))

    return jsonify(res)


# =========================================
# 🔥 RUN SERVER (WAJIB UNTUK RENDER)
# =========================================
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
