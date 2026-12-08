"""Flask app: serves the UI and a small JSON API around QAEngine."""
import logging
import os

from flask import Flask, jsonify, render_template, request

from question_answering_engine import QAEngine

MODEL_PATH = os.environ.get("QA_MODEL_PATH", "models/distilbert_squad_model")
FALLBACK_MODEL = os.environ.get("QA_FALLBACK_MODEL", "")  # e.g. distilbert-base-cased-distilled-squad

MAX_QUESTION_CHARS = 500
MAX_CONTEXT_CHARS = 60_000
MAX_CONTEXTS = 10
MAX_TOP_K = 10

logging.basicConfig(level=logging.INFO)


def create_app(engine: QAEngine | None = None) -> Flask:
    app = Flask(__name__)
    app.json.sort_keys = False
    app.config["ENGINE"] = engine or QAEngine(MODEL_PATH, FALLBACK_MODEL or None)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", **app.config["ENGINE"].info(),
                        "limits": {"max_top_k": MAX_TOP_K,
                                   "max_contexts": MAX_CONTEXTS,
                                   "max_context_chars": MAX_CONTEXT_CHARS}})

    @app.post("/api/answer")
    def answer():
        data = request.get_json(silent=True) or {}
        question = str(data.get("question", "")).strip()
        raw = data.get("contexts", data.get("context", []))
        contexts = [raw] if isinstance(raw, str) else list(raw or [])
        contexts = [str(c) for c in contexts if str(c).strip()]
        try:
            top_k = int(data.get("top_k", 3))
        except (TypeError, ValueError):
            return _error("top_k must be a whole number.")

        if not question:
            return _error("Enter a question.")
        if len(question) > MAX_QUESTION_CHARS:
            return _error(f"Question is too long (max {MAX_QUESTION_CHARS} characters).")
        if not contexts:
            return _error("Add at least one passage to search.")
        if len(contexts) > MAX_CONTEXTS:
            return _error(f"Too many passages (max {MAX_CONTEXTS}).")
        if any(len(c) > MAX_CONTEXT_CHARS for c in contexts):
            return _error(f"A passage is too long (max {MAX_CONTEXT_CHARS:,} characters).")
        if not 1 <= top_k <= MAX_TOP_K:
            return _error(f"top_k must be between 1 and {MAX_TOP_K}.")

        result = app.config["ENGINE"].answer(question, contexts, top_k)
        return jsonify({"question": question, **result})

    return app


def _error(message: str, status: int = 400):
    return jsonify({"error": message}), status


if __name__ == "__main__":
    create_app().run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
