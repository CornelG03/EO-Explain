"""The HTTP API."""
import pytest

from eoexplain.web.app import create_app


@pytest.fixture(scope="module")
def client():
    from eoexplain.service import ExplanationService
    app = create_app(ExplanationService(use_env_llm=False))
    app.testing = True
    return app.test_client()


def test_page_and_static_assets(client):
    page = client.get("/")
    assert page.status_code == 200 and b"EO-Explain" in page.data
    assert client.get("/static/app.js").status_code == 200
    assert client.get("/static/style.css").status_code == 200


def test_status_patients_types(client):
    status = client.get("/api/status").get_json()
    assert status["explanation_types"] == 15 and status["supported_types"] == 12
    assert status["llm"] == {"configured": False}
    assert len(client.get("/api/patients").get_json()) == 8
    types = client.get("/api/types").get_json()
    assert sum(t["supported"] for t in types) == 12
    patient = client.get("/api/patients/P3").get_json()
    assert patient["recommended"] == "SGLT2 inhibitor" and len(patient["options"]) == 7
    assert client.get("/api/patients/NOPE").status_code == 404


def test_ask_roundtrip_and_verify(client):
    r = client.post("/api/ask", json={"patient": "P3", "question": "Why not metformin?"}).get_json()
    assert r["type"] == "contrastive" and r["reasoner"]["conforms"] and r["id"]
    v = client.get(f"/api/verify/{r['id']}").get_json()
    assert v["agrees_with_structural"] is True
    assert client.get("/api/verify/e999").status_code == 404


def test_ask_validation(client):
    assert client.post("/api/ask", json={"patient": "P1", "question": ""}).status_code == 400
    assert client.post("/api/ask", json={"patient": "P1", "question": "x" * 501}).status_code == 400
    assert client.post("/api/ask", json={"patient": "ZZ", "question": "Why?"}).status_code == 404
    assert client.post("/api/ask", json={"patient": "P1", "question": "Why?", "strategy": "magic"}).status_code == 400
    assert client.post("/api/ask", data="not json", content_type="text/plain").status_code == 400


def test_competency_and_sparql_endpoints(client):
    assert len(client.get("/api/cq").get_json()) == 10
    assert client.get("/api/cq/CQ5").get_json()["rows"][0][0]["text"] == "Statistical Explanation"
    assert client.get("/api/cq/CQ99").status_code == 404
    ok = client.post("/api/sparql", json={"query": "SELECT ?p WHERE { ?p a t2d:Patient } ORDER BY ?p"}).get_json()
    assert len(ok["rows"]) == 8
    assert client.post("/api/sparql", json={"query": "DELETE WHERE { ?s ?p ?o }"}).status_code == 400
    assert client.post("/api/sparql", json={"query": "SELECT WHERE {"}).status_code == 400
    assert client.post("/api/sparql", json={"query": ""}).status_code == 400


def test_coverage_and_export(client):
    client.post("/api/ask", json={"patient": "P1", "question": "Is this recommendation biased?"})
    coverage = client.get("/api/coverage").get_json()
    assert coverage["questions"] >= 2 and coverage["unanswered"]["rows"]
    export = client.get("/api/export")
    assert export.mimetype == "text/turtle" and b"ep:Explanation" in export.data
    from rdflib import Graph
    assert len(Graph().parse(data=export.data.decode("utf-8"), format="turtle")) > 50
