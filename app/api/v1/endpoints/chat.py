from fastapi import APIRouter, Depends, HTTPException

from app.api.v1.schemas.chat import ChatRequest, ChatResponse, SourceResponse
from app.application.use_cases.rag import RAGUseCase
from app.core.dependencies import get_rag_use_case

router = APIRouter()


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    use_case: RAGUseCase = Depends(get_rag_use_case),
) -> ChatResponse:
    try:
        result = await use_case.answer(request.question)
        return ChatResponse(
            answer=result.answer,
            sources=[
                SourceResponse(source=s.source, page_number=s.page_number)
                for s in result.sources
            ],
        )
    except Exception as ex:
        raise HTTPException(status_code=500, detail=str(ex))
