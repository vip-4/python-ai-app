import os
import json
import logging
from typing import List, Dict, Optional
import psycopg2
from psycopg2.extras import RealDictCursor

logger = logging.getLogger(__name__)

class DatabaseService:
    def __init__(self):
        self.db_url = os.environ.get("DATABASE_URL")
        if not self.db_url:
            raise ValueError("DATABASE_URL is required")
    
    def _get_connection(self):
        return psycopg2.connect(self.db_url, cursor_factory=RealDictCursor)
    
    def insert_document(self, title: str, content: str, embedding: List[float], metadata: Optional[Dict] = None) -> Dict:
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        INSERT INTO documents (title, content, embedding, metadata)
                        VALUES (%s, %s, %s::vector, %s)
                        RETURNING id, title, content, metadata, created_at
                    """, (title, content, str(embedding), json.dumps(metadata or {})))
                    
                    result = cur.fetchone()
                    conn.commit()
                    return dict(result)
        except Exception as e:
            logger.error(f"Failed to insert document: {e}")
            raise
    
    def search_similar(self, embedding: List[float], limit: int = 5, min_similarity: float = 0.7) -> List[Dict]:
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, title, content, metadata, created_at,
                              1 - (embedding <=> %s::vector) as similarity
                        FROM documents
                        WHERE embedding IS NOT NULL
                        ORDER BY embedding <=> %s::vector
                        LIMIT %s
                    """, (str(embedding), str(embedding), limit))
                    
                    results = cur.fetchall()
                    return [dict(row) for row in results if row["similarity"] >= min_similarity]
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def get_documents(self, limit: int = 20, offset: int = 0) -> List[Dict]:
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, title, content, metadata, created_at
                        FROM documents
                        ORDER BY created_at DESC
                        LIMIT %s OFFSET %s
                    """, (limit, offset))
                    
                    return [dict(row) for row in cur.fetchall()]
        except Exception as e:
            logger.error(f"Failed to get documents: {e}")
            return []
    
    def get_document(self, doc_id: int) -> Optional[Dict]:
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("""
                        SELECT id, title, content, metadata, created_at
                        FROM documents
                        WHERE id = %s
                    """, (doc_id,))
                    
                    result = cur.fetchone()
                    return dict(result) if result else None
        except Exception as e:
            logger.error(f"Failed to get document: {e}")
            return None
    
    def delete_document(self, doc_id: int) -> bool:
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("DELETE FROM documents WHERE id = %s", (doc_id,))
                    conn.commit()
                    return cur.rowcount > 0
        except Exception as e:
            logger.error(f"Failed to delete document: {e}")
            return False
    
    def init_schema(self):
        try:
            with self._get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS documents (
                            id SERIAL PRIMARY KEY,
                            title TEXT NOT NULL DEFAULT 'Untitled',
                            content TEXT NOT NULL DEFAULT '',
                            embedding vector(1536),
                            metadata JSONB,
                            created_at TIMESTAMPTZ DEFAULT NOW(),
                            updated_at TIMESTAMPTZ DEFAULT NOW()
                        );
                    """)
                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS idx_documents_embedding 
                        ON documents USING ivfflat (embedding vector_cosine_ops)
                        WITH (lists = 100);
                    """)
                    cur.execute("""
                        CREATE TABLE IF NOT EXISTS chat_history (
                            id SERIAL PRIMARY KEY,
                            session_id TEXT NOT NULL,
                            role TEXT NOT NULL,
                            content TEXT NOT NULL,
                            created_at TIMESTAMPTZ DEFAULT NOW()
                        );
                    """)
                    cur.execute("""
                        CREATE INDEX IF NOT EXISTS idx_chat_history_session 
                        ON chat_history(session_id, created_at);
                    """)
                    conn.commit()
                    logger.info("Database schema initialized")
        except Exception as e:
            logger.error(f"Schema initialization failed: {e}")
            raise