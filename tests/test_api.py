import os
import pytest
from fastapi.testclient import TestClient

os.environ.setdefault("DATABASE_URL", "postgresql://test_user:test_pass@localhost:5432/test_db")
os.environ.setdefault("OPENAI_API_KEY", "sk-test")

from api.main import app

client = TestClient(app)

class TestHealth:
    def test_health_check(self):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "timestamp" in data

class TestDocuments:
    def test_ingest_document(self):
        response = client.post(
            "/api/documents",
            json={
                "title": "Test Document",
                "content": "This is a test document about AI and machine learning.",
                "metadata": {"category": "test"}
            }
        )
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "success"
        assert "document" in data
    
    def test_list_documents(self):
        response = client.get("/api/documents")
        assert response.status_code == 200
        assert "documents" in response.json()
    
    def test_get_document_not_found(self):
        response = client.get("/api/documents/99999")
        assert response.status_code == 404

class TestSearch:
    def test_search_documents(self):
        response = client.post(
            "/api/search",
            json={"query": "AI machine learning", "limit": 5}
        )
        assert response.status_code == 200
        data = response.json()
        assert "query" in data
        assert "results" in data

class TestChat:
    def test_rag_chat(self):
        response = client.post(
            "/api/chat",
            json={"question": "What is AI?", "limit": 3}
        )
        assert response.status_code == 200
        data = response.json()
        assert "question" in data
        assert "answer" in data
        assert "sources" in data

class TestStats:
    def test_get_stats(self):
        response = client.get("/api/stats")
        assert response.status_code == 200
        data = response.json()
        assert "total_documents" in data