"""Flask web application: a thin JSON API over ExplanationService plus one page."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from flask import Flask, Response, jsonify, render_template, request, send_from_directory

from ..service import ExplanationService

ROOT = Path(__file__).resolve().parents[2]


def create_app(service: ExplanationService | None = None) -> Flask:
    app = Flask(__name__, static_folder="static", template_folder="templates")
    app.json.sort_keys = False
    svc = service or ExplanationService()
    app.config["service"] = svc

    def fail(message: str, status: int) -> tuple[Response, int]:
        return jsonify({"error": message}), status

    @app.get("/")
    def index() -> str:
        return render_template("index.html")

    @app.get("/api/status")
    def status() -> Response:
        return jsonify(svc.status())

    @app.get("/api/patients")
    def patients() -> Response:
        return jsonify(svc.patients())

    @app.get("/api/patients/<pid>")
    def patient(pid: str) -> Any:
        try:
            return jsonify(svc.patient(pid))
        except KeyError:
            return fail(f"unknown patient '{pid}'", 404)

    @app.post("/api/ask")
    def ask() -> Any:
        body = request.get_json(silent=True) or {}
        question = str(body.get("question", "")).strip()
        pid = str(body.get("patient", "")).strip()
        if not question:
            return fail("Type a question first.", 400)
        if len(question) > 500:
            return fail("The question is too long (500 characters at most).", 400)
        try:
            return jsonify(svc.ask(pid, question, strategy=str(body.get("strategy") or "hybrid"),
                                   verbaliser=str(body.get("verbaliser") or "template"),
                                   force_type=body.get("force_type") or None))
        except KeyError:
            return fail(f"unknown patient '{pid}'", 404)
        except ValueError as exc:
            return fail(str(exc), 400)

    @app.get("/api/verify/<explanation_id>")
    def verify(explanation_id: str) -> Any:
        try:
            return jsonify(svc.verify(explanation_id))
        except KeyError:
            return fail(f"unknown explanation '{explanation_id}'", 404)

    @app.get("/api/types")
    def types() -> Response:
        return jsonify(svc.types())

    @app.get("/api/cq")
    def competency_questions() -> Response:
        return jsonify(svc.competency_questions())

    @app.get("/api/cq/<cq_id>")
    def competency_question(cq_id: str) -> Any:
        try:
            return jsonify(svc.run_competency_question(cq_id))
        except KeyError:
            return fail(f"unknown competency question '{cq_id}'", 404)

    @app.post("/api/sparql")
    def sparql() -> Any:
        body = request.get_json(silent=True) or {}
        query = str(body.get("query", ""))
        if not query.strip():
            return fail("Write a SELECT or ASK query first.", 400)
        try:
            return jsonify(svc.sparql(query))
        except ValueError as exc:
            return fail(str(exc), 400)
        except Exception as exc:  # malformed SPARQL: report the parser's message
            return fail(f"The query could not be run: {str(exc)[:400]}", 400)

    @app.get("/api/coverage")
    def coverage() -> Response:
        return jsonify(svc.coverage())

    @app.get("/api/export")
    def export() -> Response:
        return Response(svc.export_session(), mimetype="text/turtle",
                        headers={"Content-Disposition": "attachment; filename=eo-explain-session.ttl"})

    @app.get("/api/experiments")
    def experiments() -> Any:
        path = ROOT / "results" / "results.json"
        if not path.exists():
            return fail("No results yet. Run: python experiments/run_experiments.py", 404)
        return jsonify(json.loads(path.read_text(encoding="utf-8")))

    @app.get("/results/<path:name>")
    def result_file(name: str) -> Any:
        return send_from_directory(ROOT / "results", name)

    return app
