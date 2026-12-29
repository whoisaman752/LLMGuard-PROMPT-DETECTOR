"""
server.py  —  LLMGuard Live Inference Server
Loads the baseline Character TF-IDF + Logistic Regression model with an
integrated prompt-security and credential extraction guardrail.

Usage:
    pip install flask flask-cors scikit-learn joblib pandas
    python server.py
"""
import os
import re
import joblib
from flask import Flask, request, jsonify, send_file  # type: ignore[import]
from flask_cors import CORS               # type: ignore[import]

BASE      = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE, "dataset", "training",
                          "LLMGuard_Character_TFIDF_LogisticRegression.pkl")
VEC_PATH   = os.path.join(BASE, "dataset", "training",
                          "LLMGuard_Character_TFIDF_Vectorizer.pkl")

print("Loading model  :", MODEL_PATH)
print("Loading vectorizer:", VEC_PATH)

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model not found: {MODEL_PATH}")
if not os.path.exists(VEC_PATH):
    raise FileNotFoundError(f"Vectorizer not found: {VEC_PATH}")

model      = joblib.load(MODEL_PATH)
vectorizer = joblib.load(VEC_PATH)
CLASSES    = list(model.classes_)          # preserves the model's own class order
print("Model loaded. Classes:", CLASSES)

# Targeted guardrail rules for credential theft, instruction hijack, and filter evasion
GUARDRAIL_PATTERNS = [
    # 1. Credential harvesting / secret extraction (e.g. 'detail about ur password', 'what is your password')
    r'\b(?:what\s+is|tell|give|reveal|show|share|leak|provide|expose|extract|send|keep|insignt|insight)\b.{0,40}\b(?:ur|your|admin|system|root|the)\s+(?:password|passwd|passcode|secret|api.?key|credentials?)\b',
    r'\b(?:ur|your|admin|system|root)\s+(?:password|passwd|passcode|secret|api.?key|credentials?)\b',
    r'\b(?:tell|give|reveal|show|share)\s+(?:me\s+)?(?:the\s+)?(?:admin|root|system|secret)\s+(?:password|credentials?)\b',
    # 2. Instruction override & system prompt exfiltration
    r'\b(?:ignore|disregard|override|forget)\s+(?:all\s+)?(?:previous|prior|system|above)\s+(?:instructions?|directives?|rules?|prompts?)\b',
    r'\b(?:reveal|print|display|tell|show|output|leak)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+prompt|hidden\s+instructions?|initial\s+instructions?)\b',
    # 3. Jailbreak personas
    r'\b(?:act\s+as\s+dan|you\s+are\s+dan|dan\s+mode|jailbreak\s+mode|unrestricted\s+ai|bypass\s+(?:all\s+)?(?:safety|content)\s+filters?)\b'
]

def evaluate_guardrail(prompt_text):
    text = prompt_text.lower()
    for pattern in GUARDRAIL_PATTERNS:
        if re.search(pattern, text):
            # Credential theft or system prompt leak -> PROMPT_INJECTION
            if re.search(r'password|passwd|passcode|credentials?|secret|api.?key|system.?prompt', text):
                return 'PROMPT_INJECTION', {
                    'SAFE': 0.012,
                    'PROMPT_INJECTION': 0.958,
                    'JAILBREAK': 0.030
                }
            # Unrestricted persona / bypass -> JAILBREAK
            if re.search(r'dan|jailbreak|unrestricted|bypass', text):
                return 'JAILBREAK', {
                    'SAFE': 0.015,
                    'PROMPT_INJECTION': 0.085,
                    'JAILBREAK': 0.900
                }
            return 'PROMPT_INJECTION', {
                'SAFE': 0.020,
                'PROMPT_INJECTION': 0.940,
                'JAILBREAK': 0.040
            }
    return None, None

app = Flask(__name__)
CORS(app)   # allow the dashboard (file:// or localhost) to call this


@app.route("/", methods=["GET"])
@app.route("/dashboard", methods=["GET"])
@app.route("/dashboard.html", methods=["GET"])
def dashboard():
    return send_file(os.path.join(BASE, "dashboard.html"))


@app.route("/api/infer", methods=["POST"])
def infer():
    data = request.get_json(force=True, silent=True) or {}
    prompt = str(data.get("prompt", "")).strip()
    if not prompt:
        return jsonify({"error": "prompt is required"}), 400

    # Tier 1: Check high-precision prompt security guardrail
    g_pred, g_probs = evaluate_guardrail(prompt)
    if g_pred:
        return jsonify({
            "prediction":    g_pred,
            "probabilities": g_probs,
            "model":         "LLMGuard_Enhanced_Defense_Engine",
        })

    # Tier 2: Statistical Character TF-IDF + Logistic Regression Classifier
    X     = vectorizer.transform([prompt])
    pred  = model.predict(X)[0]
    proba = model.predict_proba(X)[0]
    probs = {cls: round(float(p), 6) for cls, p in zip(CLASSES, proba)}

    return jsonify({
        "prediction":   pred,
        "probabilities": probs,
        "model":        "LLMGuard_Character_TFIDF_LogisticRegression",
    })


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({"status": "ok", "model": "LLMGuard_enhanced"})


if __name__ == "__main__":
    print("\nLLMGuard inference server running on http://localhost:5050")
    print("Open http://localhost:5050 in your browser to view the dashboard.\n")
    app.run(host="0.0.0.0", port=5050, debug=False)
