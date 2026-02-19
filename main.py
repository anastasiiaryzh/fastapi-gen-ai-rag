import sys
import os

from ingestion import fast_ingest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))

from fastapi import FastAPI
from api.v1.router import router as api_router

app = FastAPI(title="KPN RAG API")
app.include_router(api_router, prefix="/api/v1")
