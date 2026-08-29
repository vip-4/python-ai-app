# Python AI/RAG Application

A production-ready AI/RAG application built with **FastAPI**, **OpenAI**, **Neon Serverless PostgreSQL + pgvector**, deployed on **Vercel**, with **Cloudflare** for edge security, and **GitHub** for CI/CD.

## Tech Stack

- **Backend**: FastAPI + Python 3.11
- **AI/ML**: OpenAI Embeddings + Chat Completions
- **Vector DB**: Neon Postgres + pgvector
- **Deployment**: Vercel Python Runtime
- **Security**: Cloudflare WAF + DDoS Protection
- **CI/CD**: GitHub Actions
- **Testing**: pytest

## Features

- Document ingestion with automatic embedding generation
- Semantic search using pgvector
- RAG (Retrieval-Augmented Generation) chat
- Chat history tracking
- Health check and stats endpoints
- CORS middleware
- Request logging

## Quick Start

### 1. Clone and Install

```bash
git clone https://github.com/your-username/python-ai-app.git
cd python-ai-app
pip install -r requirements.txt
```

### 2. Database Setup

```bash
# Option A: Local PostgreSQL
docker-compose up -d

# Option B: Neon Cloud
# Update DATABASE_URL in .env
# Enable pgvector extension in Neon SQL Editor:
# CREATE EXTENSION IF NOT EXISTS vector;
```

### 3. Environment Variables

```env
DATABASE_URL="postgresql://user:password@localhost:5432/python_ai_app?sslmode=require"
OPENAI_API_KEY="sk-..."
EMBEDDING_MODEL="text-embedding-ada-002"
CHAT_MODEL="gpt-4o-mini"
```

### 4. Initialize Database

```bash
python -c "from src.database import DatabaseService; DatabaseService().init_schema()"
```

### 5. Run Development Server

```bash
uvicorn api.main:app --reload --port 8000
```

Visit http://localhost:8000/docs for interactive API documentation.

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Health check |
| `/api/documents` | POST | Ingest document with embedding |
| `/api/documents` | GET | List documents |
| `/api/documents/{id}` | GET | Get document by ID |
| `/api/documents/{id}` | DELETE | Delete document |
| `/api/search` | POST | Semantic search |
| `/api/chat` | POST | RAG chat |
| `/api/stats` | GET | API statistics |

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│   Browser   │───▶│  Cloudflare  │───▶│  Vercel Next.js │
│             │    │  WAF + CDN   │    │  + Edge Funcs   │
└─────────────┘    └──────────────┘    └────────┬────────┘
                                                 │
                                    ┌────────────▼────────────┐
                                    │  Vercel Serverless     │
                                    │  Functions (Python)    │
                                    └────────────┬────────────┘
                                                 │
                                    ┌────────────▼────────────┐
                                    │  Neon Postgres + pgvector │
                                    │  (向量存储 + 元数据)     │
                                    └────────────────────────┘
```

## Deployment

### Vercel

```bash
vercel --prod
```

### Environment Variables for Production

Add to Vercel project settings:
- `DATABASE_URL` - Neon connection string
- `OPENAI_API_KEY` - OpenAI API key
- `EMBEDDING_MODEL` - Embedding model name
- `CHAT_MODEL` - Chat model name

### Cloudflare Setup

1. Add domain to Cloudflare
2. Configure DNS to point to Vercel
3. Enable WAF rules for API protection

### GitHub Actions

Auto-deploy on push to main branch with testing.

## License

MIT