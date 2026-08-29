import os
import json
import logging
from typing import List, Dict, Optional
from datetime import datetime

import numpy as np
from openai import OpenAI

logger = logging.getLogger(__name__)

class EmbeddingService:
    def __init__(self):
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        self.model = os.environ.get("EMBEDDING_MODEL", "text-embedding-ada-002")
    
    def create_embedding(self, text: str) -> List[float]:
        try:
            response = self.client.embeddings.create(
                input=text,
                model=self.model
            )
            return response.data[0].embedding
        except Exception as e:
            logger.error(f"Embedding creation failed: {e}")
            return []
    
    def create_embeddings_batch(self, texts: List[str]) -> List[List[float]]:
        try:
            response = self.client.embeddings.create(
                input=texts,
                model=self.model
            )
            return [item.embedding for item in response.data]
        except Exception as e:
            logger.error(f"Batch embedding creation failed: {e}")
            return []
    
    def cosine_similarity(self, a: List[float], b: List[float]) -> float:
        a = np.array(a)
        b = np.array(b)
        return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

class RAGService:
    def __init__(self, db_service, embedding_service: EmbeddingService):
        self.db = db_service
        self.embedding = embedding_service
        self.chat_model = os.environ.get("CHAT_MODEL", "gpt-4o-mini")
        self.client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
    
    def ingest_document(self, title: str, content: str, metadata: Optional[Dict] = None) -> Dict:
        embedding = self.embedding.create_embedding(content)
        if not embedding:
            raise ValueError("Failed to create embedding")
        
        doc = self.db.insert_document(
            title=title,
            content=content,
            embedding=embedding,
            metadata=metadata or {}
        )
        return doc
    
    def search(self, query: str, limit: int = 5) -> List[Dict]:
        query_embedding = self.embedding.create_embedding(query)
        if not query_embedding:
            return []
        
        return self.db.search_similar(query_embedding, limit=limit)
    
    def generate_response(self, query: str, context: List[Dict]) -> str:
        if not context:
            return "I couldn't find any relevant information to answer your question."
        
        context_text = "\n\n".join([
            f"[{i+1}] {doc['content']}" 
            for i, doc in enumerate(context)
        ])
        
        try:
            response = self.client.chat.completions.create(
                model=self.chat_model,
                messages=[
                    {
                        "role": "system",
                        "content": f"""You are a helpful assistant. Use the following context to answer questions. 
                        If the answer is not in the context, say so.
                        
                        Context:
                        {context_text}"""
                    },
                    {
                        "role": "user",
                        "content": query
                    }
                ],
                temperature=0.7,
                max_tokens=500
            )
            return response.choices[0].message.content
        except Exception as e:
            logger.error(f"Chat completion failed: {e}")
            return f"Error generating response: {str(e)}"
    
    def query(self, question: str, limit: int = 5) -> Dict:
        docs = self.search(question, limit=limit)
        response = self.generate_response(question, docs)
        
        return {
            "question": question,
            "answer": response,
            "sources": [
                {
                    "title": doc["title"],
                    "content": doc["content"][:200] + "...",
                    "similarity": doc.get("similarity", 0)
                }
                for doc in docs
            ]
        }