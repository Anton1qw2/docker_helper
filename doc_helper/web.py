"""HTTP interface for the document assistant."""

from pathlib import Path

from flask import Flask, jsonify, render_template, request
from pydantic import ValidationError
from werkzeug.exceptions import RequestEntityTooLarge

from .config import Config
from .dialog import MAX_HISTORY_TURNS, MAX_QUESTION_LENGTH, Dialog, DialogError, HistoryTurn
from .documents import Documents

PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
MAX_REQUEST_SIZE = 1024 * 1024


def create_app(config=None, dialog=None):
    """Create the Flask application with optional injected dependencies."""
    if config is None:
        config = Config.from_env()
    if dialog is None:
        dialog = Dialog(config, Documents(config.docs_dir))

    app = Flask(__name__, static_folder=PUBLIC_DIR, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_SIZE

    @app.get("/")
    @app.get("/static/index.html")
    def index():
        return render_template("index.html", assistant_name=config.assistant_name)

    @app.get("/api/status")
    def status():
        return jsonify(
            provider=config.provider,
            model=config.model,
            configured=config.configured,
        )

    @app.post("/api/ask")
    def ask():
        origin = request.headers.get("Origin")
        if origin is not None and origin.lower() != request.host_url.rstrip("/").lower():
            return jsonify(error="Запросы с других сайтов запрещены."), 403
        if not request.is_json:
            return jsonify(error="Отправьте вопрос в формате JSON."), 415
        try:
            payload = request.get_json(silent=True)
        except RecursionError:
            payload = None
        if not isinstance(payload, dict):
            return jsonify(error="Ожидается объект JSON."), 400
        if payload.keys() - {"question", "history"}:
            return jsonify(error="Допустимы только поля question и history."), 400

        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="Введите вопрос."), 400
        question = question.strip()
        if len(question) > MAX_QUESTION_LENGTH:
            limit = f"{MAX_QUESTION_LENGTH:,}".replace(",", " ")
            return jsonify(error=f"Длина вопроса не должна превышать {limit} символов."), 400

        history = payload.get("history", [])
        if not isinstance(history, list) or len(history) > MAX_HISTORY_TURNS:
            return jsonify(error=f"В списке history должно быть не более {MAX_HISTORY_TURNS} пар вопросов и ответов."), 400
        try:
            turns = [HistoryTurn.model_validate(turn) for turn in history]
        except ValidationError:
            return jsonify(error="Неверный формат истории чата."), 400
        return jsonify(dialog.ask(question, turns))

    @app.errorhandler(ValueError)
    def invalid_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(DialogError)
    def dialog_failure(error):
        return jsonify(error=str(error)), 502

    @app.errorhandler(RequestEntityTooLarge)
    def request_too_large(_error):
        return jsonify(error="Размер запроса слишком велик."), 413

    @app.after_request
    def prevent_api_caching(response):
        if request.path.startswith("/api/"):
            response.cache_control.no_store = True
        return response

    return app
