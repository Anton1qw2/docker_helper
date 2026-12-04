"""HTTP interface for the document assistant."""

from pathlib import Path
from uuid import UUID

from flask import Flask, jsonify, request
from werkzeug.exceptions import RequestEntityTooLarge

from .config import Config
from .dialog import Dialog, DialogError, ThreadNotFound
from .documents import Documents

PUBLIC_DIR = Path(__file__).resolve().parent.parent / "public"
MAX_QUESTION_LENGTH = 16_000
MAX_REQUEST_SIZE = 64 * 1024


def _thread_uuid(value):
    if not isinstance(value, str) or len(value) != 36:
        raise ValueError("Укажите идентификатор чата в формате UUID.")
    try:
        parsed = str(UUID(value))
    except ValueError:
        raise ValueError("Укажите идентификатор чата в формате UUID.") from None
    if parsed != value.lower():
        raise ValueError("Укажите идентификатор чата в формате UUID.")
    return parsed


def create_app(config=None, dialog=None):
    """Create the Flask application with optional injected dependencies."""
    if config is None:
        config = Config.from_env()
    if dialog is None:
        dialog = Dialog(config, Documents(config.docs_dir))

    app = Flask(__name__, static_folder=PUBLIC_DIR, static_url_path="/static")
    app.config["MAX_CONTENT_LENGTH"] = MAX_REQUEST_SIZE

    @app.get("/")
    def index():
        return app.send_static_file("index.html")

    @app.get("/api/status")
    def status():
        return jsonify(
            provider=config.provider,
            model=config.model,
            configured=config.configured,
        )

    @app.get("/api/chats")
    def chats():
        return jsonify(chats=dialog.chats())

    @app.get("/api/chats/<thread_id>")
    def history(thread_id):
        thread_id = _thread_uuid(thread_id)
        turns = dialog.history(thread_id)
        if not turns:
            raise ThreadNotFound(thread_id)
        return jsonify(turns=turns)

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
        if payload.keys() - {"question", "thread_id"}:
            return jsonify(error="Допустимы только поля question и thread_id."), 400

        question = payload.get("question")
        if not isinstance(question, str) or not question.strip():
            return jsonify(error="Введите вопрос."), 400
        question = question.strip()
        if len(question) > MAX_QUESTION_LENGTH:
            limit = f"{MAX_QUESTION_LENGTH:,}".replace(",", " ")
            return jsonify(error=f"Длина вопроса не должна превышать {limit} символов."), 400

        thread_id = payload.get("thread_id")
        if thread_id is not None:
            thread_id = _thread_uuid(thread_id)
        return jsonify(dialog.ask(question, thread_id))

    @app.errorhandler(ValueError)
    def invalid_input(error):
        return jsonify(error=str(error)), 400

    @app.errorhandler(ThreadNotFound)
    def missing_thread(_error):
        return jsonify(error="Чат не найден."), 404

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
