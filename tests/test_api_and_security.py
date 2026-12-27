"""API, security, ACL, pagination, and end-to-end tests via FastAPI TestClient."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch


def _register_and_headers(client, username: str, email: str, password: str) -> dict[str, str]:
    resp = client.post(
        "/auth/register",
        json={"username": username, "email": email, "password": password},
    )
    assert resp.status_code == 201, resp.text
    token = resp.json()["access_token"]
    return {"Authorization": f"Bearer {token}"}


def test_health_and_unauthenticated_access_blocked(api_client):
    health = api_client.get("/health")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"

    assert api_client.get("/documents").status_code == 401
    assert api_client.post("/query", json={"question": "test"}).status_code == 401
    assert api_client.delete("/documents/x.pdf").status_code == 401


def test_upload_validation_and_pagination(api_client):
    headers = _register_and_headers(api_client, "alice", "alice@example.com", "AlicePass123!")

    # Unsupported extension -> 415
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("script.py", b"print(1)", "text/plain")},
            headers=headers,
        ).status_code
        == 415
    )

    # Empty upload -> 400
    assert (
        api_client.post(
            "/documents/upload",
            files={"file": ("empty.txt", b"", "text/plain")},
            headers=headers,
        ).status_code
        == 400
    )

    for i in range(3):
        r = api_client.post(
            "/documents/upload",
            files={"file": (f"doc_{i}.txt", f"Document {i} discusses topic {i}.".encode(), "text/plain")},
            headers=headers,
        )
        assert r.status_code == 201

    page = api_client.get("/documents?limit=2&offset=1", headers=headers)
    assert page.status_code == 200
    body = page.json()
    assert body["total"] == 3 and body["limit"] == 2 and body["offset"] == 1
    assert len(body["documents"]) == 2


def test_unauthorized_cross_user_access_and_api_failure(api_client):
    alice_h = _register_and_headers(api_client, "alice", "alice@example.com", "AlicePass123!")
    bob_h = _register_and_headers(api_client, "bob", "bob@example.com", "BobPass123!")

    api_client.post(
        "/documents/upload",
        files={"file": ("bob_secret.txt", b"Bob internal roadmap target is Alpha.", "text/plain")},
        headers=bob_h,
    )
    api_client.post(
        "/documents/upload",
        files={"file": ("alice_doc.txt", b"Alice notes on cloud computing elasticity.", "text/plain")},
        headers=alice_h,
    )

    # Alice querying or deleting Bob's doc -> 403 Forbidden
    assert (
        api_client.post(
            "/query",
            json={"question": "What is Alpha?", "document_ids": ["bob_secret.txt"]},
            headers=alice_h,
        ).status_code
        == 403
    )
    assert api_client.delete("/documents/bob_secret.txt", headers=alice_h).status_code == 403

    # LLM failure -> 503 Service Unavailable
    failing_client = SimpleNamespace(
        models=SimpleNamespace(
            generate_content=lambda model, contents: (_ for _ in ()).throw(
                ValueError("Upstream Gemini failure")
            )
        )
    )
    with patch("backend.generation.llm.get_gemini_client", return_value=failing_client):
        r_fail = api_client.post(
            "/query",
            json={"question": "What is cloud elasticity?", "document_ids": ["alice_doc.txt"]},
            headers=alice_h,
        )
    assert r_fail.status_code == 503


def test_end_to_end_rag_flow_with_api(api_client):
    headers = _register_and_headers(api_client, "student1", "s1@example.com", "StudentPass99!")

    # Upload
    up = api_client.post(
        "/documents/upload",
        files={
            "file": (
                "notes.txt",
                b"1. Reciprocal Rank Fusion\nRRF merges ranked results using 1 / (k + rank).",
                "text/plain",
            )
        },
        headers=headers,
    )
    assert up.status_code == 201

    # Query
    fake_resp = SimpleNamespace(
        text="RRF merges ranked results using 1 / (k + rank) [Source 1].",
        usage_metadata=SimpleNamespace(
            prompt_token_count=60, candidates_token_count=15, total_token_count=75
        ),
    )
    fake_gemini = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda model, contents: fake_resp)
    )
    with patch("backend.generation.llm.get_gemini_client", return_value=fake_gemini):
        q = api_client.post(
            "/query",
            json={"question": "How does Reciprocal Rank Fusion merge rankings?"},
            headers=headers,
        )
    assert q.status_code == 200
    q_json = q.json()
    assert "[Source 1]" in q_json["answer"]
    assert q_json["total_tokens"] == 75
    assert q_json["citations"][0]["document_id"] == "notes.txt"

    # Delete & verify 404 afterward
    assert api_client.delete("/documents/notes.txt", headers=headers).status_code == 200
    assert api_client.delete("/documents/notes.txt", headers=headers).status_code == 404


def test_pptx_upload_list_and_query_regression(api_client, tmp_path):
    """Regression test: PPTX upload must index, appear in /documents, and be queryable."""
    from pptx import Presentation

    headers = _register_and_headers(api_client, "pptxuser", "pptx@example.com", "PptxPass123!")

    pptx_path = tmp_path / "Cloud_Module.pptx"
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[1])
    slide.shapes.title.text = "Service Models"
    slide.placeholders[1].text = "IaaS provides virtual machines, storage, and networking."
    prs.save(str(pptx_path))

    up = api_client.post(
        "/documents/upload",
        files={"file": ("Cloud_Module.pptx", pptx_path.read_bytes())},
        headers=headers,
    )
    assert up.status_code == 201, up.text
    up_body = up.json()
    assert up_body["status"] == "ingested" and up_body["chunk_count"] >= 1

    listing = api_client.get("/documents?limit=10&offset=0&include_public=true", headers=headers)
    assert listing.status_code == 200
    docs = listing.json()["documents"]
    assert len(docs) == 1
    assert docs[0]["document_id"] == "Cloud_Module.pptx"
    assert docs[0]["file_type"] == "pptx"

    fake_resp = SimpleNamespace(
        text="IaaS provides virtual machines, storage, and networking [Source 1].",
        usage_metadata=SimpleNamespace(
            prompt_token_count=55, candidates_token_count=14, total_token_count=69
        ),
    )
    fake_gemini = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda model, contents: fake_resp)
    )
    with patch("backend.generation.llm.get_gemini_client", return_value=fake_gemini):
        q = api_client.post(
            "/query",
            json={
                "question": "What does IaaS provide?",
                "document_ids": ["Cloud_Module.pptx"],
                "include_public": True,
            },
            headers=headers,
        )
    assert q.status_code == 200, q.text
    q_json = q.json()
    assert q_json["citations"][0]["document_id"] == "Cloud_Module.pptx"
    assert q_json["citations"][0]["location"] == "Slide 1"
