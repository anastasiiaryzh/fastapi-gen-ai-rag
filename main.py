import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "app"))

from fastapi import FastAPI
from api.v1.router import router as api_router
from chainlit.utils import mount_chainlit

app = FastAPI(title="KPN RAG API")
app.include_router(api_router, prefix="/api/v1")
mount_chainlit(app=app, target="ui.py", path="/ui")
