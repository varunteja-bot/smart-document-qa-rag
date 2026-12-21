"""Thin HTTP client for connecting Streamlit (or scripts) to the FastAPI backend."""

from __future__ import annotations

from typing import Any, Sequence

import httpx


class APIClientError(RuntimeError):
    """Raised when the FastAPI backend returns an error or is unreachable."""


def _extract_error(response: httpx.Response) -> str:
    try:
        payload = response.json()
        if isinstance(payload, dict) and "detail" in payload:
            return str(payload["detail"])
    except Exception:
        pass
    return f"HTTP {response.status_code}: {response.text[:300]}"


class RAGApiClient:
    """Synchronous HTTP client wrapping the FastAPI RAG endpoints."""

    def __init__(self, base_url: str, timeout: float = 60.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def health(self) -> dict[str, Any]:
        try:
            resp = httpx.get(f"{self.base_url}/health", timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise APIClientError(f"Cannot reach FastAPI server at {self.base_url}: {exc}") from exc
        if resp.status_code >= 400:
            raise APIClientError(_extract_error(resp))
        return resp.json()

    def list_documents(self) -> list[dict[str, Any]]:
        try:
            resp = httpx.get(f"{self.base_url}/documents", timeout=self.timeout)
        except httpx.HTTPError as exc:
            raise APIClientError(f"API request failed: {exc}") from exc
        if resp.status_code >= 400:
            raise APIClientError(_extract_error(resp))
        return list(resp.json().get("documents") or [])

    def upload_document(
        self,
        filename: str,
        data_bytes: bytes,
        replace: bool = False,
    ) -> dict[str, Any]:
        try:
            resp = httpx.post(
                f"{self.base_url}/documents/upload",
                params={"replace": str(replace).lower()},
                files={"file": (filename, data_bytes)},
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise APIClientError(f"Upload via API failed: {exc}") from exc
        if resp.status_code >= 400:
            raise APIClientError(_extract_error(resp))
        return resp.json()

    def delete_document(self, document_id: str) -> dict[str, Any]:
        try:
            resp = httpx.delete(
                f"{self.base_url}/documents/{document_id}",
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise APIClientError(f"Delete via API failed: {exc}") from exc
        if resp.status_code >= 400:
            raise APIClientError(_extract_error(resp))
        return resp.json()

    def query(
        self,
        question: str,
        document_ids: Sequence[str] | None,
        mode: str,
        top_k: int,
        final_k: int,
        use_reranker: bool,
        distance_threshold: float,
        min_rerank_score: float | None,
        chat_history: Sequence[dict[str, str]],
    ) -> dict[str, Any]:
        payload = {
            "question": question,
            "document_ids": list(document_ids) if document_ids else None,
            "mode": mode,
            "top_k": top_k,
            "final_k": final_k,
            "use_reranker": use_reranker,
            "distance_threshold": distance_threshold,
            "min_rerank_score": min_rerank_score,
            "chat_history": list(chat_history),
        }
        try:
            resp = httpx.post(
                f"{self.base_url}/query",
                json=payload,
                timeout=self.timeout,
            )
        except httpx.HTTPError as exc:
            raise APIClientError(f"Query via API failed: {exc}") from exc
        if resp.status_code >= 400:
            raise APIClientError(_extract_error(resp))
        return resp.json()
