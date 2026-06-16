"""
Knowledge updater: crawl ArXiv cs.CV/cs.MM, Semantic Scholar, and Papers with Code
daily. Score, deduplicate, and append new papers to SECOND-KNOWLEDGE-BRAIN.md.
"""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import List, Optional
from urllib.request import urlopen, Request
from urllib.parse import urlencode
from urllib.error import URLError
import xml.etree.ElementTree as ET
import logging
_logger = logging.getLogger(__name__)
import json

BRAIN_FILE = Path(__file__).parents[1] / "SECOND-KNOWLEDGE-BRAIN.md"

ARXIV_QUERIES = [
    "video generation diffusion model",
    "text-to-video synthesis transformer",
    "video quality evaluation FVD CLIP",
    "temporal video diffusion model",
    "video editing generative AI",
]
ARXIV_CATEGORIES = ["cs.CV", "cs.MM"]
ARXIV_MAX_RESULTS = 50

S2_QUERIES = [
    "video generation diffusion model 2024",
    "text to video synthesis transformer",
    "video quality metric FVD CLIP score",
    "temporal coherence video generation",
    "video diffusion model improvement",
]
S2_API_BASE = "https://api.semanticscholar.org/graph/v1/paper/search"
S2_FIELDS = "title,authors,year,venue,externalIds,abstract,citationCount"
S2_MAX_RESULTS = 20

RECENCY_WINDOW_DAYS = 90
RECENCY_WEIGHT = 0.6
RELEVANCE_WEIGHT = 0.4
MAX_NEW_ENTRIES_PER_RUN = 20

DOMAIN_KEYWORDS = [
    "video", "generation", "diffusion", "text-to-video", "FVD", "CLIP", "temporal",
    "synthesis", "animation", "frame", "optical flow", "motion", "latent",
    "transformer", "quality", "video editing", "video model", "generative video",
]


@dataclass
class PaperEntry:
    title: str
    authors: str
    year: str
    venue: str
    doi_or_url: str
    abstract: str
    key_finding: str
    relevance: str
    recency_score: float = 0.0
    relevance_score: float = 0.0
    final_score: float = 0.0


class KnowledgeUpdater:
    def __init__(self, memory_manager=None, brain_file: Path = BRAIN_FILE):
        self._memory = memory_manager
        self._brain_file = brain_file

    PWC_BASE_URL = "https://paperswithcode.com/task/video-generation"

    def _crawl_papers_with_code(self) -> List[PaperEntry]:
        """Best-effort HTML scrape of Papers with Code video-generation leaderboard."""
        papers = []
        try:
            req = Request(self.PWC_BASE_URL, headers={"User-Agent": "pixelle-video-enhanced/1.0"})
            with urlopen(req, timeout=30) as resp:
                html = resp.read().decode("utf-8")
        except (URLError, Exception):
            _logger.warning("Papers with Code fetch failed; skipping PwC source.")
            return papers

        paper_pattern = re.compile(
            r'<a[^>]+href="(/paper/[^"]+)"[^>]*>([^<]+)</a>',
            re.IGNORECASE,
        )
        seen = set()
        for match in paper_pattern.finditer(html):
            href = match.group(1)
            title = re.sub(r"\s+", " ", match.group(2)).strip()
            if not title or title.lower() in ("video generation", "papers with code", "benchmarks", "datasets"):
                continue
            if href in seen:
                continue
            seen.add(href)
            url = f"https://paperswithcode.com{href}"
            papers.append(PaperEntry(
                title=title,
                authors="",
                year="",
                venue="PapersWithCode",
                doi_or_url=url,
                abstract="",
                key_finding="Leaderboard entry for video generation",
                relevance="Video generation SOTA tracking",
            ))
        return papers[:10]

    def run_update(self) -> dict:
        all_papers: List[PaperEntry] = []

        for query in ARXIV_QUERIES:
            try:
                papers = self._crawl_arxiv(query)
                all_papers.extend(papers)
                time.sleep(1)  # respect ArXiv rate limits
            except Exception:
                _logger.warning(f"ArXiv crawl failed for query: {query}", exc_info=True)

        for query in S2_QUERIES:
            try:
                papers = self._crawl_semantic_scholar(query)
                all_papers.extend(papers)
                time.sleep(0.5)
            except Exception:
                _logger.warning(f"Semantic Scholar crawl failed for query: {query}", exc_info=True)

        try:
            papers = self._crawl_papers_with_code()
            all_papers.extend(papers)
        except Exception:
            _logger.warning("Papers with Code crawl failed; continuing with other sources.", exc_info=True)

        all_papers = self._deduplicate(all_papers)
        scored = self._score_papers(all_papers)
        top_papers = scored[:MAX_NEW_ENTRIES_PER_RUN]

        new_count = self._append_to_brain(top_papers)

        return {
            "papers_fetched": len(all_papers),
            "papers_after_dedup": len(scored),
            "papers_added": new_count,
            "next_run": (datetime.utcnow() + timedelta(days=1)).strftime("%Y-%m-%d 06:00 UTC"),
        }

    def _crawl_arxiv(self, query: str) -> List[PaperEntry]:
        params = {
            "search_query": f"all:{query} AND (cat:cs.CV OR cat:cs.MM)",
            "start": 0,
            "max_results": ARXIV_MAX_RESULTS,
            "sortBy": "submittedDate",
            "sortOrder": "descending",
        }
        url = f"https://export.arxiv.org/api/query?{urlencode(params)}"
        try:
            req = Request(url, headers={"User-Agent": "pixelle-video-enhanced/1.0"})
            with urlopen(req, timeout=30) as resp:
                xml_data = resp.read().decode("utf-8")
        except (URLError, Exception):
            return []

        return self._parse_arxiv_xml(xml_data)

    def _parse_arxiv_xml(self, xml_data: str) -> List[PaperEntry]:
        papers = []
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        try:
            root = ET.fromstring(xml_data)
            for entry in root.findall("atom:entry", ns):
                title_el = entry.find("atom:title", ns)
                summary_el = entry.find("atom:summary", ns)
                published_el = entry.find("atom:published", ns)
                id_el = entry.find("atom:id", ns)

                if title_el is None or id_el is None:
                    continue

                title = re.sub(r"\s+", " ", title_el.text or "").strip()
                abstract = re.sub(r"\s+", " ", (summary_el.text or "")).strip()
                arxiv_url = (id_el.text or "").strip()
                year = ""
                if published_el is not None and published_el.text:
                    year = published_el.text[:4]

                authors_list = [
                    a.find("atom:name", ns).text
                    for a in entry.findall("atom:author", ns)
                    if a.find("atom:name", ns) is not None
                ]
                authors = "; ".join(authors_list[:3])
                if len(authors_list) > 3:
                    authors += " et al."

                key_finding = abstract[:200] + "..." if len(abstract) > 200 else abstract

                papers.append(PaperEntry(
                    title=title,
                    authors=authors,
                    year=year,
                    venue="arXiv",
                    doi_or_url=arxiv_url,
                    abstract=abstract,
                    key_finding=key_finding,
                    relevance="Video generation quality improvement",
                ))
        except ET.ParseError:
            _logger.warning("ArXiv XML parsing failed; returning partial results.")
        return papers

    def _crawl_semantic_scholar(self, query: str) -> List[PaperEntry]:
        params = {
            "query": query,
            "fields": S2_FIELDS,
            "limit": S2_MAX_RESULTS,
        }
        url = f"{S2_API_BASE}?{urlencode(params)}"
        try:
            req = Request(url, headers={"User-Agent": "pixelle-video-enhanced/1.0"})
            with urlopen(req, timeout=30) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (URLError, Exception):
            return []

        return [self._s2_to_paper_entry(item) for item in data.get("data", []) if item.get("title")]

    def _s2_to_paper_entry(self, item: dict) -> PaperEntry:
        title = item.get("title", "")
        year = str(item.get("year", ""))
        venue = item.get("venue", "arXiv")
        abstract = item.get("abstract", "")
        key_finding = abstract[:200] + "..." if len(abstract) > 200 else abstract
        authors_list = [a.get("name", "") for a in (item.get("authors") or [])[:3]]
        authors = "; ".join(authors_list)
        ext_ids = item.get("externalIds") or {}
        doi = ext_ids.get("DOI") or ext_ids.get("ArXiv") or ""
        if doi and not doi.startswith("http"):
            if ext_ids.get("ArXiv"):
                doi = f"https://arxiv.org/abs/{doi}"
            else:
                doi = f"https://doi.org/{doi}"

        return PaperEntry(
            title=title,
            authors=authors,
            year=year,
            venue=venue or "arXiv",
            doi_or_url=doi,
            abstract=abstract,
            key_finding=key_finding,
            relevance="Video generation and quality",
        )

    def _deduplicate(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        seen = set()
        unique = []
        for p in papers:
            key = hashlib.sha256(p.doi_or_url.encode()).hexdigest()
            if self._memory and self._memory.is_known_paper(p.doi_or_url):
                continue
            if key in seen:
                continue
            seen.add(key)
            unique.append(p)
        return unique

    def _score_papers(self, papers: List[PaperEntry]) -> List[PaperEntry]:
        now = datetime.utcnow()
        scored = []
        for p in papers:
            # Recency score
            recency = 0.0
            if p.year and p.year.isdigit():
                pub_date = datetime(int(p.year), 7, 1)
                days_ago = (now - pub_date).days
                recency = max(0.0, 1.0 - days_ago / RECENCY_WINDOW_DAYS)

            # Relevance score: keyword overlap
            text = f"{p.title} {p.abstract}".lower()
            matches = sum(1 for kw in DOMAIN_KEYWORDS if kw.lower() in text)
            relevance = min(1.0, matches / 5.0)

            p.recency_score = recency
            p.relevance_score = relevance
            p.final_score = RECENCY_WEIGHT * recency + RELEVANCE_WEIGHT * relevance
            scored.append(p)

        return sorted(scored, key=lambda x: x.final_score, reverse=True)

    def _append_to_brain(self, papers: List[PaperEntry]) -> int:
        if not papers:
            return 0

        content = self._brain_file.read_text(encoding="utf-8") if self._brain_file.exists() else ""
        added = 0

        new_rows = []
        for p in papers:
            if not p.title or not p.doi_or_url:
                continue
            if self._memory:
                if self._memory.is_known_paper(p.doi_or_url):
                    continue
                self._memory.mark_paper_known(p.doi_or_url, p.title)

            row = (
                f"| {p.title[:80]} | {p.authors[:40]} | {p.year} | "
                f"{p.venue[:20]} | {p.doi_or_url[:80]} | "
                f"{p.key_finding[:100]} | Video generation quality |"
            )
            new_rows.append(row)
            added += 1

        if not new_rows:
            return 0

        date_stamp = datetime.utcnow().strftime("%Y-%m-%d")
        log_entry = f"| {date_stamp} | {added} (auto-crawl) | ArXiv cs.CV, Semantic Scholar | Daily scheduled run |"

        # Insert after table header in Key Research Papers section
        table_marker = "| Title |"
        sep_marker = "|----"
        if table_marker in content and sep_marker in content:
            sep_pos = content.find(sep_marker, content.find(table_marker))
            sep_end = content.find("\n", sep_pos) + 1
            insertion = "\n".join(new_rows) + "\n"
            content = content[:sep_end] + insertion + content[sep_end:]
        else:
            # Append after last table row
            content += "\n" + "\n".join(new_rows) + "\n"

        # Update knowledge update log
        log_marker = "## Knowledge Update Log"
        if log_marker in content:
            log_table_end = content.find("\n", content.find("| Date |", content.find(log_marker)))
            if log_table_end > 0:
                sep_line_pos = content.find("|---", log_table_end)
                sep_end_pos = content.find("\n", sep_line_pos) + 1
                content = content[:sep_end_pos] + log_entry + "\n" + content[sep_end_pos:]

        self._brain_file.write_text(content, encoding="utf-8")
        return added

    def start_scheduled(self):
        try:
            from apscheduler.schedulers.background import BackgroundScheduler
            from apscheduler.triggers.cron import CronTrigger

            scheduler = BackgroundScheduler()
            scheduler.add_job(
                self.run_update,
                trigger=CronTrigger(hour=6, minute=0),
                id="daily_knowledge_update",
                replace_existing=True,
            )
            scheduler.start()
            return scheduler
        except ImportError:
            return None


if __name__ == "__main__":
    updater = KnowledgeUpdater()
    result = updater.run_update()
    _logger.info("Knowledge update complete: %s", result)