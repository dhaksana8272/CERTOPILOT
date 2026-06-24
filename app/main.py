"""
CertPilot AI — FastAPI Backend
"""
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from .api.routes import router
from .rag.vector_store import build_knowledge_base

app = FastAPI(
    title="CertPilot AI",
    description="AI-powered Enterprise Certification Intelligence Platform",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.on_event("startup")
async def startup():
    """Build knowledge base on first startup."""
    try:
        count = build_knowledge_base()
        print(f"✅ Knowledge base ready: {count} chunks indexed")
    except Exception as e:
        print(f"⚠️ KB build warning: {e}")