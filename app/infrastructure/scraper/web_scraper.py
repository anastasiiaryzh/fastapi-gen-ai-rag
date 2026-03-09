import logging
import uuid

from crawl4ai import AsyncWebCrawler, CrawlerRunConfig, HTTPCrawlerConfig
from crawl4ai.async_crawler_strategy import AsyncHTTPCrawlerStrategy
from crawl4ai.content_scraping_strategy import LXMLWebScrapingStrategy
from crawl4ai.deep_crawling import BFSDeepCrawlStrategy
from llama_index.core.node_parser import SentenceSplitter

from app.domain.entities.chunk import Chunk
from app.domain.interfaces.scraper import Scraper

logger = logging.getLogger(__name__)


class WebScraper(Scraper):
    def __init__(self, max_pages: int = 3, max_depth: int = 5, concurrency: int = 8) -> None:
        self._max_pages = max_pages
        self._max_depth = max_depth
        self._concurrency = concurrency
        self._splitter = SentenceSplitter(chunk_size=500, chunk_overlap=50)

    async def scrape_and_chunk(self, source: str) -> list[Chunk]:
        start_url = f"https://{source}"
        chunks: list[Chunk] = []

        config = CrawlerRunConfig(
            deep_crawl_strategy=BFSDeepCrawlStrategy(
                max_depth=self._max_depth,
                include_external=False,
                max_pages=self._max_pages,
            ),
            scraping_strategy=LXMLWebScrapingStrategy(),
            semaphore_count=self._concurrency,
            page_timeout=15000,
            word_count_threshold=50,
        )

        http_strategy = AsyncHTTPCrawlerStrategy(
            browser_config=HTTPCrawlerConfig(follow_redirects=True)
        )
        async with AsyncWebCrawler(crawler_strategy=http_strategy) as crawler:
            results = await crawler.arun(start_url, config=config)

        for result in results:
            if not result.success or not result.markdown:
                logger.warning("Skipping %s: success=%s", result.url, result.success)
                continue

            text = str(result.markdown).strip()
            if not text:
                continue

            for chunk_text in self._splitter.split_text(text):
                chunks.append(
                    Chunk(
                        text=chunk_text,
                        source=result.url,
                        page_number=0,
                        chunk_id=str(uuid.uuid4()),
                    )
                )

        return chunks
