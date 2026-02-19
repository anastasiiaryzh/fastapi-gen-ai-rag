from pathlib import Path

from llama_index.readers.file import PDFReader
from llama_index.core.node_parser import SentenceSplitter

class PdfChunker:
    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50
    ):
        self.splitter = SentenceSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)


    def load_and_chunk(self, pdf_path: str):
        docs = PDFReader().load_data(file=Path(pdf_path))
        texts = [d.text for d in docs if getattr(d, "text", None)]
        chunks = []
        for t in texts:
            chunks.extend(self.splitter.split_text(t))
        return chunks