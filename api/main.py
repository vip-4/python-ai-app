from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List, Dict
import os
import logging
from datetime import datetime

from src.database import DatabaseService
from src.rag import RAGService, EmbeddingService

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Python AI/RAG API",
    description="RAG and AI inference service with Cloudflare Workers AI / OpenAI and Neon pgvector",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

db_service = DatabaseService()
embedding_service = EmbeddingService()
rag_service = RAGService(db_service, embedding_service)

class DocumentRequest(BaseModel):
    title: str
    content: str
    metadata: Optional[Dict] = None

class ChatRequest(BaseModel):
    question: str
    limit: Optional[int] = 5

class SearchRequest(BaseModel):
    query: str
    limit: Optional[int] = 5

@app.on_event("startup")
async def startup():
    db_service.init_schema()

@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "service": "python-ai-api",
        "timestamp": datetime.utcnow().isoformat()
    }

@app.post("/api/documents")
async def ingest_document(request: DocumentRequest):
    try:
        doc = rag_service.ingest_document(
            title=request.title,
            content=request.content,
            metadata=request.metadata
        )
        return {"status": "success", "document": doc}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/api/documents")
async def list_documents(limit: int = 20, offset: int = 0):
    docs = db_service.get_documents(limit=limit, offset=offset)
    return {"documents": docs}

@app.get("/api/documents/{doc_id}")
async def get_document(doc_id: int):
    doc = db_service.get_document(doc_id)
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found")
    return doc

@app.delete("/api/documents/{doc_id}")
async def delete_document(doc_id: int):
    success = db_service.delete_document(doc_id)
    if not success:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "success"}

@app.post("/api/search")
async def search_documents(request: SearchRequest):
    results = rag_service.search(request.query, limit=request.limit)
    return {"query": request.query, "results": results}

@app.post("/api/chat")
async def chat(request: ChatRequest):
    result = rag_service.query(request.question, limit=request.limit)
    return result

@app.get("/api/stats")
async def get_stats():
    docs = db_service.get_documents(limit=1000)
    return {
        "total_documents": len(docs),
        "service": "python-ai-api"
    }

handler = app