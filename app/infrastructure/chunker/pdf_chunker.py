import uuid
from pathlib import Path

from llama_index.core.node_parser import SentenceSplitter
from llama_index.readers.file import PDFReader

from app.domain.entities.chunk import Chunk
from app.domain.interfaces.document_loader import DocumentLoader


class PdfChunker(DocumentLoader):
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
    ):
        self.splitter = SentenceSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    def load_and_chunk(self, path: str, source: str) -> list[Chunk]:
        docs = PDFReader().load_data(file=Path(path))
        chunks = []
        for page_number, doc in enumerate(docs, start=1):
            text = getattr(doc, "text", None)
            if not text:
                continue
            for chunk_text in self.splitter.split_text(text):
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=source,
                        page_number=page_number,
                        chunk_id=str(uuid.uuid4()),
                    )
                )
        return chunks
