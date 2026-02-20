from dataclasses import dataclass


@dataclass(frozen=True)
class Source:
    source: str
    page_number: int


@dataclass
class AnswerResult:
    answer: str
    sources: list[Source]
