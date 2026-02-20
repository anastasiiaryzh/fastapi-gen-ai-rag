from pydantic import BaseModel, field_validator
from typing import List


class ChatRequest(BaseModel):
    question: str


class SourceResponse(BaseModel):
    source: str
    page_number: int


class ChatResponse(BaseModel):
    answer: str
    sources: List[SourceResponse]
