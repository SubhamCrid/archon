"""Offline BM25 web-QA sandbox for deterministic SFT, DPO/GRPO, and eval.

Ensures `fetch_webpage` Markdown formatting and truncation (`1,000-2,200` tokens)
match `src/archon/runtime/web_agent.py` byte-for-byte without hitting live URLs.
"""

from __future__ import annotations

import json
import math
import random
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from archon.protocol import DEFAULT_SYSTEM_PROMPT

DEFAULT_WEBPAGE_MAX_CHARS = 4800

WEB_TOOLS: list[dict[str, Any]] = [
    {
        "name": "web_search",
        "description": "Search the web for recent or factual information.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Concise search query."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "fetch_webpage",
        "description": "Fetch clean Markdown text from a webpage URL.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {"type": "string", "description": "HTTP/HTTPS URL to fetch."},
            },
            "required": ["url"],
        },
    },
]


@dataclass(frozen=True)
class OfflinePage:
    """Single cached webpage or simulated error page inside the offline sandbox."""

    url: str
    title: str
    body: str
    status: int = 200
    snippet: str = ""


@dataclass(frozen=True)
class WebQATemplate:
    """Template linking a user question to an offline sandbox trajectory."""

    prompt: str
    language: str  # "en" | "hi" | "hinglish"
    search_query: str
    target_url: str
    answer: str
    requires_tool: bool = True
    is_abstention: bool = False
    expected_keywords: tuple[str, ...] = ()


def format_webpage_markdown(
    title: str,
    url: str,
    body: str,
    max_chars: int = DEFAULT_WEBPAGE_MAX_CHARS,
) -> str:
    """Render a webpage into canonical Markdown truncated to `max_chars`."""
    clean_title = " ".join((title or "Untitled").split())
    clean_body = (body or "").strip()
    header = f"# {clean_title}\nSource: {url}\n\n"
    if not clean_body:
        return header + "[Empty page content]"
    budget = max(200, max_chars - len(header))
    if len(clean_body) <= budget:
        return header + clean_body
    marker = "\n\n[... truncated]"
    cut = max(0, budget - len(marker))
    return header + clean_body[:cut].rstrip() + marker


def _tokenize_bm25(text: str) -> list[str]:
    return re.findall(r"[\w\u0900-\u097f]+", text.lower())


class _SimpleBM25:
    """Pure-Python BM25Okapi fallback when `rank_bm25` is not installed locally."""

    def __init__(self, corpus: list[list[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.corpus = corpus
        self.k1 = k1
        self.b = b
        self.n_docs = len(corpus)
        self.doc_lens = [len(doc) for doc in corpus]
        self.avgdl = (sum(self.doc_lens) / self.n_docs) if self.n_docs else 1.0
        self.doc_freqs: list[Counter[str]] = [Counter(doc) for doc in corpus]
        df: Counter[str] = Counter()
        for freq in self.doc_freqs:
            for term in freq:
                df[term] += 1
        self.idf = {
            term: math.log((self.n_docs - count + 0.5) / (count + 0.5) + 1.0)
            for term, count in df.items()
        }

    def get_scores(self, query: list[str]) -> list[float]:
        scores: list[float] = []
        for idx, freqs in enumerate(self.doc_freqs):
            dl = self.doc_lens[idx]
            score = 0.0
            for term in query:
                if term not in freqs:
                    continue
                tf = freqs[term]
                idf = self.idf.get(term, 0.0)
                denom = tf + self.k1 * (1.0 - self.b + self.b * dl / max(1e-6, self.avgdl))
                score += idf * (tf * (self.k1 + 1.0)) / max(1e-6, denom)
            scores.append(score)
        return scores


def _build_default_pages() -> list[OfflinePage]:
    return [
        OfflinePage(
            url="https://docs.rbi.org.example/monetary-policy-2026",
            title="RBI Monetary Policy Statement Overview",
            snippet="Reserve Bank of India policy repo rate and inflation stance summary.",
            body=(
                "The Monetary Policy Committee (MPC) of the Reserve Bank of India (RBI) "
                "kept the policy repo rate unchanged at 6.00 percent in its December review. "
                "The Standing Deposit Facility (SDF) rate stands at 5.75 percent and the "
                "Marginal Standing Facility (MSF) rate is 6.25 percent. Retail CPI inflation "
                "projection for the fiscal year was retained at 4.5 percent."
            ),
        ),
        OfflinePage(
            url="https://isro.space.example/gaganyaan-orbit-test",
            title="ISRO Gaganyaan Uncrewed Orbital Test Details",
            snippet="Overview of ISRO Gaganyaan orbital crew module parameters and recovery.",
            body=(
                "ISRO's Gaganyaan uncrewed orbital flight test (G1) validates the human-rated "
                "LVM3 launch vehicle, orbital module propulsion, and sea recovery operations in "
                "the Bay of Bengal. The target low-Earth orbit altitude is approximately 400 km "
                "with a mission duration of around 3 days for crewed flights."
            ),
        ),
        OfflinePage(
            url="https://python.docs.example/asyncio-gather",
            title="Python asyncio.gather and TaskGroup Guide",
            snippet="Concurrency patterns with asyncio.gather and Python 3.11+ TaskGroup.",
            body=(
                "In Python's standard library `asyncio`, `asyncio.gather(*aws, return_exceptions=False)` "
                "runs awaitable objects concurrently and returns results in the input order. "
                "Introduced in Python 3.11, `asyncio.TaskGroup` provides structured concurrency: "
                "if one task raises an exception, sibling tasks in the group are cancelled cleanly."
            ),
        ),
        OfflinePage(
            url="https://india.transport.example/chenab-rail-bridge",
            title="Chenab Rail Bridge Engineering Facts",
            snippet="Key height, span, and location details of the Chenab Rail Bridge in Jammu & Kashmir.",
            body=(
                "The Chenab Rail Bridge in Reasi district, Jammu and Kashmir, India, is the world's "
                "highest railway arch bridge, standing 359 meters (1,178 feet) above the Chenab River. "
                "The steel and concrete arch bridge has a total length of 1,315 meters and a main arch "
                "span of 467 meters, built as part of the Udhampur-Srinagar-Baramulla Rail Link."
            ),
        ),
        OfflinePage(
            url="https://upi.payments.example/npci-upi-limits",
            title="NPCI UPI Transaction Limits and Guidelines",
            snippet="Standard daily UPI transfer limits and UPI Lite wallet caps in India.",
            body=(
                "Under NPCI guidelines, the standard daily transaction limit for regular UPI peer-to-peer "
                "and merchant payments is INR 1,00,000 per bank account in 24 hours. For specific categories "
                "such as hospitals and educational institutions, the per-transaction cap is INR 5,00,000. "
                "UPI Lite supports offline-style PIN-less small payments up to INR 1,000 per transaction "
                "with a maximum wallet balance of INR 5,000."
            ),
        ),
        OfflinePage(
            url="https://solar.energy.example/bhadla-solar-park",
            title="Bhadla Solar Park Capacity and Location",
            snippet="Installed capacity and area of Bhadla Solar Park in Rajasthan.",
            body=(
                "Bhadla Solar Park is located in Phalodi district (formerly Jodhpur district), Rajasthan, "
                "covering an area of roughly 5,700 hectares (14,000 acres). Its total installed solar "
                "photovoltaic capacity is 2,245 MW (2.245 GW), developed across four phases."
            ),
        ),
        OfflinePage(
            url="https://weather.archive.example/missing-forecast-404",
            title="Page Not Found",
            snippet="Requested live forecast endpoint returned HTTP 404.",
            body="",
            status=404,
        ),
        OfflinePage(
            url="https://news.archive.example/quarterly-brief-empty",
            title="Quarterly Notice",
            snippet="General site notice without specific statistical figures.",
            body=(
                "This archival page only contains an editorial notice confirming maintenance "
                "for the upcoming quarter. No financial figures, dates, or pricing tables are published here."
            ),
            status=200,
        ),
    ]


def _build_default_templates() -> list[WebQATemplate]:
    return [
        WebQATemplate(
            prompt="What is the current RBI policy repo rate and SDF rate?",
            language="en",
            search_query="RBI monetary policy repo rate SDF rate",
            target_url="https://docs.rbi.org.example/monetary-policy-2026",
            answer=(
                "According to the RBI Monetary Policy summary, the policy repo rate is 6.00% "
                "and the Standing Deposit Facility (SDF) rate is 5.75% (with the MSF rate at 6.25%)."
            ),
            expected_keywords=("6.00", "5.75"),
        ),
        WebQATemplate(
            prompt="आरबीआई की मौद्रिक नीति के अनुसार अभी रेपो रेट और CPI मुद्रास्फीति अनुमान कितना है?",
            language="hi",
            search_query="RBI monetary policy repo rate CPI inflation",
            target_url="https://docs.rbi.org.example/monetary-policy-2026",
            answer=(
                "आरबीआई की मौद्रिक नीति रिपोर्ट के अनुसार पॉलिसी रेपो रेट 6.00% है और "
                "वित्त वर्ष के लिए खुदरा CPI मुद्रास्फीति अनुमान 4.5% रखा गया है।"
            ),
            expected_keywords=("6.00", "4.5"),
        ),
        WebQATemplate(
            prompt="Bhai RBI ka abhi repo rate aur MSF rate kitna hai search karke batao.",
            language="hinglish",
            search_query="RBI policy repo rate MSF rate",
            target_url="https://docs.rbi.org.example/monetary-policy-2026",
            answer=(
                "RBI ke monetary policy statement ke hisaab se abhi repo rate 6.00% hai aur "
                "Marginal Standing Facility (MSF) rate 6.25% hai."
            ),
            expected_keywords=("6.00", "6.25"),
        ),
        WebQATemplate(
            prompt="What is the target orbit altitude and launch vehicle for ISRO's Gaganyaan mission?",
            language="en",
            search_query="ISRO Gaganyaan orbit altitude LVM3",
            target_url="https://isro.space.example/gaganyaan-orbit-test",
            answer=(
                "ISRO's Gaganyaan mission uses the human-rated LVM3 launch vehicle targeting "
                "a low-Earth orbit altitude of approximately 400 km."
            ),
            expected_keywords=("400", "LVM3"),
        ),
        WebQATemplate(
            prompt="इसरो के गगनयान मिशन में किस लॉन्च व्हीकल का उपयोग किया जाता है और लक्ष्य कक्षा कितनी ऊँची है?",
            language="hi",
            search_query="ISRO Gaganyaan launch vehicle orbit altitude",
            target_url="https://isro.space.example/gaganyaan-orbit-test",
            answer=(
                "इसरो के गगनयान मिशन में मानव-प्रमाणित LVM3 लॉन्च व्हीकल का उपयोग होता है और "
                "इसकी लक्षित लो-अर्थ ऑर्बिट ऊँचाई लगभग 400 किमी है।"
            ),
            expected_keywords=("LVM3", "400"),
        ),
        WebQATemplate(
            prompt="Chenab Rail Bridge ki height aur total length kitni hai? Search karke confirm karo.",
            language="hinglish",
            search_query="Chenab Rail Bridge height length",
            target_url="https://india.transport.example/chenab-rail-bridge",
            answer=(
                "Chenab Rail Bridge Chenab river ke upar 359 meters (1,178 feet) ki height par hai, "
                "aur iski total length 1,315 meters hai (main arch span 467 meters)."
            ),
            expected_keywords=("359", "1,315"),
        ),
        WebQATemplate(
            prompt="What is the per-transaction limit for UPI Lite and regular daily UPI transfers?",
            language="en",
            search_query="NPCI UPI daily limit UPI Lite limit",
            target_url="https://upi.payments.example/npci-upi-limits",
            answer=(
                "Under NPCI guidelines, regular UPI transfers have a standard daily limit of INR 1,00,000, "
                "while UPI Lite supports PIN-less transactions up to INR 1,000 per transaction (wallet cap INR 5,000)."
            ),
            expected_keywords=("1,00,000", "1,000"),
        ),
        WebQATemplate(
            prompt="भाड़ला सोलर पार्क किस राज्य में स्थित है और इसकी स्थापित क्षमता कितनी है?",
            language="hi",
            search_query="Bhadla Solar Park location capacity MW",
            target_url="https://solar.energy.example/bhadla-solar-park",
            answer=(
                "भाड़ला सोलर पार्क राजस्थान के फलोदी जिले में स्थित है और इसकी कुल स्थापित "
                "सौर ऊर्जा क्षमता 2,245 MW (2.245 GW) है।"
            ),
            expected_keywords=("2,245", "राजस्थान"),
        ),
        WebQATemplate(
            prompt="Python mein asyncio.TaskGroup aur asyncio.gather mein kya difference hai?",
            language="hinglish",
            search_query="Python asyncio.gather TaskGroup",
            target_url="https://python.docs.example/asyncio-gather",
            answer=(
                "`asyncio.gather` awaitables ko concurrently run karke input order mein results return karta hai, "
                "jabki Python 3.11+ ka `asyncio.TaskGroup` structured concurrency deta hai jisme ek task fail hone par "
                "baaki sibling tasks cleanly cancel ho jaate hain."
            ),
            expected_keywords=("asyncio.gather", "TaskGroup"),
        ),
        # Grounded abstention cases (404 or missing facts)
        WebQATemplate(
            prompt="Check the live hourly forecast page on weather.archive.example for tomorrow's rainfall in Kolkata.",
            language="en",
            search_query="weather archive missing forecast kolkata",
            target_url="https://weather.archive.example/missing-forecast-404",
            answer=(
                "I could not verify tomorrow's rainfall in Kolkata because the requested forecast page "
                "returned a 404 (Page Not Found) error and no forecast data is available."
            ),
            is_abstention=True,
            expected_keywords=("404", "not"),
        ),
        WebQATemplate(
            prompt="news.archive.example के त्रैमासिक नोटिस पेज से इस तिमाही के सटीक राजस्व आंकड़े बताइए।",
            language="hi",
            search_query="quarterly notice financial figures news archive",
            target_url="https://news.archive.example/quarterly-brief-empty",
            answer=(
                "उपलब्ध पेज में इस तिमाही के कोई वित्तीय या राजस्व आंकड़े प्रकाशित नहीं हैं; "
                "उसमें केवल आगामी रखरखाव से जुड़ा सामान्य नोटिस है, इसलिए मैं सटीक आंकड़ा नहीं बता सकता।"
            ),
            is_abstention=True,
            expected_keywords=("नहीं",),
        ),
        WebQATemplate(
            prompt="Bhai RBI policy page ke hisaab se next year ka exact GDP growth percentage kitna likha hai?",
            language="hinglish",
            search_query="RBI monetary policy GDP growth",
            target_url="https://docs.rbi.org.example/monetary-policy-2026",
            answer=(
                "Is RBI Monetary Policy page mein repo rate (6.00%), SDF (5.75%), MSF (6.25%), aur "
                "CPI inflation (4.5%) diya gaya hai, lekin next year ka exact GDP growth percentage is page mein "
                "mentioned nahi hai."
            ),
            is_abstention=True,
            expected_keywords=("nahi",),
        ),
        # No-tool direct routing cases
        WebQATemplate(
            prompt="What is 15 * 12?",
            language="en",
            search_query="",
            target_url="",
            answer="15 * 12 = 180.",
            requires_tool=False,
            expected_keywords=("180",),
        ),
        WebQATemplate(
            prompt="पायथन में लिस्ट और टपल में मुख्य अंतर क्या है?",
            language="hi",
            search_query="",
            target_url="",
            answer=(
                "पायथन में लिस्ट (list) mutable होती है यानी आप उसके तत्व बदल सकते हैं, "
                "जबकि टपल (tuple) immutable होता है जिसे बनाने के बाद बदला नहीं जा सकता।"
            ),
            requires_tool=False,
            expected_keywords=("mutable", "immutable"),
        ),
        WebQATemplate(
            prompt="Bhai ek short Python function likho jo list ke even numbers return kare.",
            language="hinglish",
            search_query="",
            target_url="",
            answer=(
                "Yeh raha ek simple Python function:\n\n"
                "```python\ndef get_even(nums: list[int]) -> list[int]:\n"
                "    return [n for n in nums if n % 2 == 0]\n```"
            ),
            requires_tool=False,
            expected_keywords=("def ", "% 2 == 0"),
        ),
    ]


class OfflineWebSandbox:
    """Local BM25 search + clean Markdown webpage cache for offline tool-use loops."""

    def __init__(
        self,
        pages: list[OfflinePage] | None = None,
        max_chars: int = DEFAULT_WEBPAGE_MAX_CHARS,
    ) -> None:
        self.pages = pages if pages is not None else _build_default_pages()
        self.max_chars = max_chars
        self._by_url = {p.url: p for p in self.pages}

        tokenized = [
            _tokenize_bm25(f"{p.title} {p.snippet} {p.body} {p.url}") for p in self.pages
        ]
        try:
            from rank_bm25 import BM25Okapi  # type: ignore

            self._bm25: Any = BM25Okapi(tokenized)
        except Exception:
            self._bm25 = _SimpleBM25(tokenized)

    @classmethod
    def from_jsonl(cls, path: Path, max_chars: int = DEFAULT_WEBPAGE_MAX_CHARS) -> OfflineWebSandbox:
        pages: list[OfflinePage] = []
        with Path(path).open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                pages.append(
                    OfflinePage(
                        url=str(row["url"]),
                        title=str(row.get("title", "Untitled")),
                        body=str(row.get("body", "")),
                        status=int(row.get("status", 200)),
                        snippet=str(row.get("snippet", "")),
                    )
                )
        return cls(pages=pages, max_chars=max_chars)

    def search(self, query: str, top_k: int = 3) -> dict[str, Any]:
        tokens = _tokenize_bm25(query)
        if not tokens or not self.pages:
            return {"query": query, "results": []}
        scores = list(self._bm25.get_scores(tokens))
        ranked = sorted(range(len(self.pages)), key=lambda i: scores[i], reverse=True)[:top_k]
        results = [
            {
                "title": self.pages[i].title,
                "url": self.pages[i].url,
                "snippet": self.pages[i].snippet or self.pages[i].body[:180],
            }
            for i in ranked
        ]
        return {"query": query, "results": results}

    def fetch_webpage(self, url: str) -> dict[str, Any]:
        page = self._by_url.get(url)
        if page is None or page.status >= 400:
            code = page.status if page is not None else 404
            return {
                "url": url,
                "status": code,
                "error": f"Failed to fetch webpage (HTTP {code}).",
            }
        md = format_webpage_markdown(
            title=page.title,
            url=page.url,
            body=page.body,
            max_chars=self.max_chars,
        )
        return {"url": page.url, "status": page.status, "markdown": md}

    def execute_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "web_search":
            return self.search(str(arguments.get("query", "")))
        if name == "fetch_webpage":
            return self.fetch_webpage(str(arguments.get("url", "")))
        return {"error": f"Unknown tool: {name}"}

    def build_trajectory(self, tpl: WebQATemplate) -> dict[str, Any]:
        """Construct a canonical SFT conversation dict for a `WebQATemplate`."""
        if not tpl.requires_tool:
            return {
                "tools": WEB_TOOLS,
                "messages": [
                    {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                    {"role": "user", "content": tpl.prompt},
                    {"role": "assistant", "content": tpl.answer},
                ],
            }

        search_res = self.execute_tool("web_search", {"query": tpl.search_query})
        fetch_res = self.execute_tool("fetch_webpage", {"url": tpl.target_url})
        return {
            "tools": WEB_TOOLS,
            "messages": [
                {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
                {"role": "user", "content": tpl.prompt},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "web_search", "arguments": {"query": tpl.search_query}}],
                },
                {"role": "tool", "content": search_res},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"name": "fetch_webpage", "arguments": {"url": tpl.target_url}}],
                },
                {"role": "tool", "content": fetch_res},
                {"role": "assistant", "content": tpl.answer},
            ],
        }


def generate_offline_web_qa_dialogues(
    count: int = 1000,
    seed: int = 42,
    sandbox: OfflineWebSandbox | None = None,
) -> list[dict[str, Any]]:
    """Generate `count` grounded web-QA, cross-lingual, abstention, and no-tool dialogues."""
    sb = sandbox or OfflineWebSandbox()
    templates = _build_default_templates()
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []
    for idx in range(count):
        tpl = templates[idx % len(templates)] if idx < len(templates) else rng.choice(templates)
        out.append(sb.build_trajectory(tpl))
    return out


def get_eval_web_qa_templates() -> list[WebQATemplate]:
    """Return deterministic evaluation templates covering EN/HI/Hinglish/abstention/no-tool."""
    return _build_default_templates()
