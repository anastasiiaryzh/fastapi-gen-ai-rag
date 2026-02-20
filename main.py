import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.v1.router import router as api_router
from chainlit.utils import mount_chainlit
from app.application.use_cases.seed import seed_if_empty


@asynccontextmanager
async def lifespan(_: FastAPI):
    asyncio.create_task(asyncio.to_thread(seed_if_empty))
    yield


app = FastAPI(title="KPN RAG API", lifespan=lifespan)
app.include_router(api_router, prefix="/api/v1")
mount_chainlit(app=app, target="app/api/v1/ui.py", path="/ui")
