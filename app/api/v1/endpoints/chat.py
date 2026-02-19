from fastapi import APIRouter, Depends, HTTPException

from api.v1.schemas.chat import ChatRequest, ChatResponse
from core.dependencies import get_agent_service
from domain.services.agent import AgentService

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: AgentService = Depends(get_agent_service),
) -> ChatResponse:
    try:
        return await service.answer(request.question)
    except Exception as ex:
        raise HTTPException(status_code=500, detail=str(ex))