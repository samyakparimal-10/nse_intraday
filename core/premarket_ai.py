"""Phase 2: Pre-Market AI Brain (8:45 AM IST runner).

Fetches overnight NSE stock news from curated RSS feeds and finance YouTube
channel transcripts, batches them to Gemini or Groq API for sentiment scoring
(BULLISH / BEARISH / NEUTRAL), and outputs data/watchlist_today.json with the
Top 10-15 NSE equities in play.

Read-only analysis only. No local LLMs; no order-placement code.
"""

from __future__ import annotations

import calendar
import html
import json
import logging
import os
import re
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import feedparser
import requests
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from core.universe import get_symbol_sector, is_liquid_nse_symbol

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_SOURCES_PATH = Path("config/sources.json")
DEFAULT_OUTPUT_PATH = Path("data/watchlist_today.json")
DEFAULT_GEMINI_MODEL = "gemini-3.8-flash"
DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "application/rss+xml, application/xml, text/xml, text/html;q=0.9, */*;q=0.8",
}

VALID_SENTIMENTS = {"BULLISH", "BEARISH", "NEUTRAL"}

# Never include indices, derivatives benchmarks, or macro tickers in NSE equity watchlist.
EXCLUDED_NON_EQUITY_SYMBOLS = {
    "NIFTY",
    "NIFTY50",
    "NIFTYBANK",
    "BANKNIFTY",
    "FINNIFTY",
    "MIDCPNIFTY",
    "SENSEX",
    "BSE",
    "NSE",
    "BANKEX",
    "INDIAVIX",
    "VIX",
    "GIFTNIFTY",
    "SGXNIFTY",
    "USDINR",
    "GOLD",
    "SILVER",
    "CRUDEOIL",
    "BRENT",
    "DOW",
    "NASDAQ",
    "SP500",
}

SYSTEM_PROMPT = """You are an expert Indian Equities (NSE) pre-market research analyst.
Analyze the provided batch of overnight financial news headlines and YouTube market-prep transcripts.

STRICT RULES:
1. Extract ONLY individual NSE-listed cash equities (stocks), NEVER indices (no NIFTY, BANKNIFTY, FINNIFTY, SENSEX, INDIAVIX), F&O contracts, commodities, currencies, or non-Indian stocks.
2. Normalize each stock to its clean uppercase NSE ticker symbol without '-EQ' suffix (e.g., RELIANCE, TCS, INFY, HDFCBANK, ICICIBANK, TATAMOTORS, SBIN, LT).
3. Score intraday sentiment strictly as one of: "BULLISH", "BEARISH", or "NEUTRAL".
4. Give a confidence score between 0.0 and 1.0 based on catalyst clarity and materiality (earnings, order wins, block deals, regulatory actions, upgrades/downgrades, M&A, guidance).
5. Provide a concise, factual 1-sentence catalyst summary grounded strictly in the input text. Do not invent numbers or facts.
6. Return valid JSON ONLY matching this exact schema:
{
  "stocks": [
    {
      "symbol": "RELIANCE",
      "sentiment": "BULLISH",
      "confidence": 0.85,
      "catalyst": "Won a major new telecom/energy contract according to morning report.",
      "source_refs": ["ET Markets Stocks"]
    }
  ]
}
If no actionable NSE stocks appear in the batch, return {"stocks": []}."""


class PremarketAIError(RuntimeError):
    """Raised when pre-market configuration or LLM analysis cannot run."""


@dataclass(frozen=True)
class NewsItem:
    """Normalized news headline or YouTube video transcript snippet."""

    source_type: str  # "rss" or "youtube"
    source_name: str
    title: str
    content: str
    published_at_ist: str
    url: str = ""

    def format_for_prompt(self) -> str:
        header = f"[{self.source_type.upper()} | {self.source_name} | {self.published_at_ist}] {self.title}"
        if self.content:
            return f"{header}\n{self.content}"
        return header


@dataclass(frozen=True)
class StockMention:
    """Single LLM-extracted NSE equity sentiment mention."""

    symbol: str
    sentiment: str
    confidence: float
    catalyst: str
    sources: tuple[str, ...]


@dataclass(frozen=True)
class WatchlistEntry:
    """Ranked NSE equity entry written to data/watchlist_today.json."""

    rank: int
    symbol: str
    sentiment: str
    confidence: float
    score: float
    mention_count: int
    catalyst: str
    sources: list[str]


def _clean_text(raw: str) -> str:
    """Strip HTML tags and collapse whitespace."""
    if not raw:
        return ""
    text = html.unescape(raw)
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _parse_entry_datetime(entry: Any) -> datetime | None:
    """Extract timezone-aware IST datetime from a feedparser entry."""
    struct_time = getattr(entry, "published_parsed", None) or getattr(entry, "updated_parsed", None)
    if struct_time is None:
        return None
    try:
        epoch = calendar.timegm(struct_time)
        # feedparser normalizes struct_time to UTC when timezone info is present.
        return datetime.fromtimestamp(epoch, tz=timezone.utc).astimezone(IST)
    except (OverflowError, ValueError, OSError):
        return None


def load_sources_config(sources_path: str | Path = DEFAULT_SOURCES_PATH) -> dict[str, Any]:
    """Load RSS feeds, YouTube channels, and runner settings from config/sources.json."""
    path = Path(sources_path)
    if not path.exists():
        raise PremarketAIError(f"Sources config file not found: {path}")
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise PremarketAIError(f"Invalid JSON in {path}: {exc}") from exc
    return data


def fetch_rss_headlines(
    rss_feeds: list[dict[str, str]],
    lookback_hours: int = 18,
    max_per_feed: int = 25,
    now: datetime | None = None,
    session: requests.Session | None = None,
) -> list[NewsItem]:
    """Fetch and deduplicate recent headlines from curated Indian market RSS feeds."""
    current = now.astimezone(IST) if (now and now.tzinfo) else datetime.now(IST)
    cutoff = current - timedelta(hours=lookback_hours)
    http = session or requests.Session()

    items: list[NewsItem] = []
    seen_titles: set[str] = set()

    for feed_cfg in rss_feeds:
        name = feed_cfg.get("name", "RSS")
        url = feed_cfg.get("url", "").strip()
        if not url:
            continue

        try:
            resp = http.get(url, headers=HTTP_HEADERS, timeout=15)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to fetch RSS feed '%s' (%s): %s", name, url, exc)
            continue

        count = 0
        for entry in getattr(parsed, "entries", []):
            if count >= max_per_feed:
                break

            title = _clean_text(getattr(entry, "title", ""))
            if not title:
                continue

            norm_title = re.sub(r"\W+", " ", title.lower()).strip()
            if norm_title in seen_titles:
                continue

            pub_dt = _parse_entry_datetime(entry)
            if pub_dt is not None and pub_dt < cutoff:
                continue

            summary = _clean_text(
                getattr(entry, "summary", "") or getattr(entry, "description", "")
            )
            if len(summary) > 500:
                summary = summary[:497].rstrip() + "..."

            seen_titles.add(norm_title)
            items.append(
                NewsItem(
                    source_type="rss",
                    source_name=name,
                    title=title,
                    content=summary,
                    published_at_ist=(pub_dt or current).isoformat(timespec="minutes"),
                    url=getattr(entry, "link", ""),
                )
            )
            count += 1

    logger.info("Fetched %d deduplicated RSS items across %d feeds.", len(items), len(rss_feeds))
    return items


def resolve_youtube_channel_id(
    channel_cfg: dict[str, str],
    session: requests.Session | None = None,
) -> str | None:
    """Return a UC... channel ID from config or by resolving a @handle page."""
    cid = (channel_cfg.get("channel_id") or "").strip()
    if cid.startswith("UC"):
        return cid

    handle = (channel_cfg.get("handle") or "").strip()
    if not handle:
        return None
    if not handle.startswith("@"):
        handle = f"@{handle}"

    http = session or requests.Session()
    url = f"https://www.youtube.com/{handle}"
    try:
        resp = http.get(url, headers=HTTP_HEADERS, timeout=15)
        resp.raise_for_status()
        match = re.search(r'"(?:externalId|channelId)"\s*:\s*"(UC[a-zA-Z0-9_-]{20,})"', resp.text)
        if not match:
            match = re.search(r'youtube\.com/channel/(UC[a-zA-Z0-9_-]{20,})', resp.text)
        if match:
            return match.group(1)
    except Exception as exc:
        logger.warning("Could not resolve YouTube handle '%s': %s", handle, exc)

    return None


def _extract_video_id(entry: Any) -> str | None:
    vid = getattr(entry, "yt_videoid", None)
    if vid:
        return str(vid).strip()
    link = getattr(entry, "link", "")
    match = re.search(r"[?&]v=([a-zA-Z0-9_-]{6,})", link)
    return match.group(1) if match else None


def _fetch_transcript_text(
    ytt_api: YouTubeTranscriptApi,
    video_id: str,
    max_chars: int = 3000,
) -> str:
    """Fetch transcript snippets for a YouTube video using youtube-transcript-api."""
    preferred_langs = ["en", "en-IN", "en-US", "en-GB", "hi"]
    try:
        transcript_list = ytt_api.list(video_id)
        try:
            transcript = transcript_list.find_transcript(preferred_langs)
        except Exception:
            available = list(transcript_list)
            if not available:
                return ""
            transcript = available[0]
        fetched = transcript.fetch()
    except Exception:
        # Fallback to direct fetch helper if list() failed
        try:
            fetched = ytt_api.fetch(video_id, languages=tuple(preferred_langs))
        except Exception as exc:
            logger.debug("No transcript available for video %s: %s", video_id, exc)
            return ""

    parts = [
        _clean_text(getattr(snippet, "text", "") or (snippet.get("text", "") if isinstance(snippet, dict) else ""))
        for snippet in fetched
    ]
    text = " ".join(p for p in parts if p)
    if len(text) > max_chars:
        return text[: max_chars - 3].rstrip() + "..."
    return text


def fetch_youtube_transcripts(
    youtube_channels: list[dict[str, str]],
    lookback_hours: int = 18,
    max_videos_per_channel: int = 2,
    max_transcript_chars: int = 3000,
    now: datetime | None = None,
    session: requests.Session | None = None,
    ytt_api: YouTubeTranscriptApi | None = None,
) -> list[NewsItem]:
    """Fetch transcripts for recent videos from curated finance YouTube channels."""
    current = now.astimezone(IST) if (now and now.tzinfo) else datetime.now(IST)
    cutoff = current - timedelta(hours=lookback_hours)
    http = session or requests.Session()
    ytt = ytt_api or YouTubeTranscriptApi()

    items: list[NewsItem] = []

    for ch_cfg in youtube_channels:
        name = ch_cfg.get("name") or ch_cfg.get("handle") or ch_cfg.get("channel_id") or "YouTube"
        channel_id = resolve_youtube_channel_id(ch_cfg, session=http)
        if not channel_id:
            logger.warning("Skipping YouTube channel '%s': could not resolve channel ID.", name)
            continue

        feed_url = f"https://www.youtube.com/feeds/videos.xml?channel_id={channel_id}"
        try:
            resp = http.get(feed_url, headers=HTTP_HEADERS, timeout=15)
            resp.raise_for_status()
            parsed = feedparser.parse(resp.content)
        except Exception as exc:
            logger.warning("Failed to fetch YouTube RSS for '%s': %s", name, exc)
            continue

        videos_checked = 0
        for entry in getattr(parsed, "entries", []):
            if videos_checked >= max_videos_per_channel:
                break

            pub_dt = _parse_entry_datetime(entry)
            if pub_dt is not None and pub_dt < cutoff:
                continue

            video_id = _extract_video_id(entry)
            title = _clean_text(getattr(entry, "title", ""))
            if not video_id or not title:
                continue

            videos_checked += 1
            transcript_text = _fetch_transcript_text(ytt, video_id, max_chars=max_transcript_chars)
            if not transcript_text:
                logger.debug("Skipping video '%s' (%s): no transcript found.", title, video_id)
                continue

            items.append(
                NewsItem(
                    source_type="youtube",
                    source_name=name,
                    title=title,
                    content=transcript_text,
                    published_at_ist=(pub_dt or current).isoformat(timespec="minutes"),
                    url=getattr(entry, "link", f"https://www.youtube.com/watch?v={video_id}"),
                )
            )

    logger.info(
        "Fetched %d YouTube video transcripts across %d channels.",
        len(items),
        len(youtube_channels),
    )
    return items


def build_batches(
    items: list[NewsItem],
    max_items_per_batch: int = 15,
    max_chars_per_batch: int = 7000,
) -> list[list[NewsItem]]:
    """Split collected news/transcript items into bounded prompt batches."""
    batches: list[list[NewsItem]] = []
    current_batch: list[NewsItem] = []
    current_chars = 0

    for item in items:
        item_len = len(item.format_for_prompt())
        if current_batch and (
            len(current_batch) >= max_items_per_batch
            or current_chars + item_len > max_chars_per_batch
        ):
            batches.append(current_batch)
            current_batch = []
            current_chars = 0

        current_batch.append(item)
        current_chars += item_len

    if current_batch:
        batches.append(current_batch)

    return batches


def _extract_json_payload(raw_text: str) -> dict[str, Any]:
    """Parse JSON from LLM output, tolerating optional markdown code fences."""
    text = raw_text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    parsed = json.loads(text)
    if isinstance(parsed, list):
        return {"stocks": parsed}
    if isinstance(parsed, dict):
        return parsed
    raise ValueError(f"Unexpected JSON root type: {type(parsed).__name__}")


_NSE_SYMBOL_ALIASES: dict[str, str] = {
    "DATAPATTERNS": "DATAPATTNS",
    "BAJAJAUTO": "BAJAJ-AUTO",
    "TATAMOTOR": "TATAMOTORS",
    "MAHINDRA": "M&M",
    "JIOPLATFORMS": "JPL",
    "HOMEFIRSTFINANCE": "HOMEFIRST",
    "INDEGENE": "INDGN",
}


def _normalize_symbol(raw_symbol: object) -> str | None:
    """Normalize NSE stock ticker and reject indices/non-equities."""
    if not isinstance(raw_symbol, str):
        return None
    sym = raw_symbol.strip().upper()
    for prefix in ("NSE:", "BSE:"):
        if sym.startswith(prefix):
            sym = sym[len(prefix) :]
    for suffix in ("-EQ", ".NS", ".BO"):
        if sym.endswith(suffix):
            sym = sym[: -len(suffix)]
    sym = re.sub(r"[^A-Z0-9&-]", "", sym)
    sym = _NSE_SYMBOL_ALIASES.get(sym, sym)
    if not sym or len(sym) > 20 or sym in EXCLUDED_NON_EQUITY_SYMBOLS:
        return None
    return sym


def _parse_mentions_from_response(
    payload: dict[str, Any],
    fallback_sources: list[str],
) -> list[StockMention]:
    raw_stocks = payload.get("stocks") or []
    if not isinstance(raw_stocks, list):
        return []

    mentions: list[StockMention] = []
    for entry in raw_stocks:
        if not isinstance(entry, dict):
            continue
        symbol = _normalize_symbol(entry.get("symbol"))
        if not symbol:
            continue

        sentiment = str(entry.get("sentiment", "NEUTRAL")).strip().upper()
        if sentiment not in VALID_SENTIMENTS:
            sentiment = "NEUTRAL"

        try:
            confidence = float(entry.get("confidence", 0.5))
        except (TypeError, ValueError):
            confidence = 0.5
        confidence = max(0.0, min(1.0, confidence))

        catalyst = _clean_text(str(entry.get("catalyst", "")))
        if not catalyst:
            continue

        raw_refs = entry.get("source_refs") or entry.get("sources") or fallback_sources
        if isinstance(raw_refs, str):
            refs = (raw_refs,)
        elif isinstance(raw_refs, list):
            refs = tuple(str(r).strip() for r in raw_refs if str(r).strip()) or tuple(fallback_sources)
        else:
            refs = tuple(fallback_sources)

        mentions.append(
            StockMention(
                symbol=symbol,
                sentiment=sentiment,
                confidence=confidence,
                catalyst=catalyst,
                sources=refs,
            )
        )
    return mentions


def _gemini_candidate_models(preferred_model: str) -> list[str]:
    """Return ordered list of Gemini Flash models to try if a model returns 404."""
    candidates = [
        preferred_model,
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
        "gemini-2.5-flash",
    ]
    seen: list[str] = []
    for m in candidates:
        if m and m not in seen:
            seen.append(m)
    return seen


def _discover_ai_studio_flash_model(
    api_key: str,
    http: requests.Session,
) -> str | None:
    """Query Google AI Studio ListModels to find an available Flash model."""
    try:
        resp = http.get(
            "https://generativelanguage.googleapis.com/v1beta/models",
            headers={"x-goog-api-key": api_key},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        models = resp.json().get("models") or []
        flash_names = [
            str(m.get("name", "")).removeprefix("models/")
            for m in models
            if "generateContent" in (m.get("supportedGenerationMethods") or [])
            and "flash" in str(m.get("name", "")).lower()
            and "tts" not in str(m.get("name", "")).lower()
            and "image" not in str(m.get("name", "")).lower()
        ]
        # Prefer stable non-preview flash models when available.
        flash_names.sort(key=lambda n: ("preview" in n or "exp" in n, n), reverse=False)
        return flash_names[-1] if flash_names else None
    except Exception:
        return None


def _format_http_error(resp: requests.Response, url: str) -> str:
    """Extract readable API error detail without exposing credentials."""
    detail = ""
    try:
        payload = resp.json()
        err = payload.get("error") if isinstance(payload, dict) else None
        if isinstance(err, dict):
            detail = str(err.get("message") or err.get("status") or "")
        elif isinstance(payload, dict) and payload.get("message"):
            detail = str(payload["message"])
    except Exception:
        detail = resp.text[:300].strip()
    return f"HTTP {resp.status_code} on {url}: {detail or resp.reason}"


def _parse_gemini_response(data: dict[str, Any]) -> dict[str, Any]:
    candidates = data.get("candidates") or []
    if not candidates:
        raise PremarketAIError(f"Gemini returned no candidates: {data}")
    parts = candidates[0].get("content", {}).get("parts", [])
    text = "".join(p.get("text", "") for p in parts if isinstance(p, dict))
    return _extract_json_payload(text)


def _parse_retry_delay(resp: requests.Response, default_seconds: float = 15.0) -> float:
    """Extract wait duration from Retry-After header or provider 429 error text."""
    retry_after = resp.headers.get("Retry-After")
    if retry_after:
        try:
            return max(1.0, min(65.0, float(retry_after)))
        except ValueError:
            pass
    match = re.search(r"try again in\s+([0-9]+(?:\.[0-9]+)?)s", resp.text, re.IGNORECASE)
    if match:
        return max(1.0, min(65.0, float(match.group(1)) + 1.5))
    return default_seconds


def _gemini_generation_config(model_name: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "temperature": 0.1,
        "responseMimeType": "application/json",
    }
    lower = model_name.lower()
    if "gemini-3" in lower:
        cfg["thinkingConfig"] = {"thinkingLevel": "low"}
    elif "gemini-2.5" in lower:
        cfg["thinkingConfig"] = {"thinkingBudget": 0}
    return cfg


def _call_gemini(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_GEMINI_MODEL,
    session: requests.Session | None = None,
    system_prompt: str = SYSTEM_PROMPT,
) -> dict[str, Any]:
    """Call Google Gemini API (AI Studio or Vertex Express) via x-goog-api-key header."""
    http = session or requests.Session()
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json",
    }

    def _build_body(model_name: str) -> dict[str, Any]:
        return {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": prompt}]}],
            "generationConfig": _gemini_generation_config(model_name),
        }

    # Vertex Express keys typically start with "AQ."; AI Studio keys start with "AIza".
    if api_key.startswith("AQ."):
        endpoint_templates = [
            "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
            "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        ]
    else:
        endpoint_templates = [
            "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            "https://aiplatform.googleapis.com/v1/publishers/google/models/{model}:generateContent",
        ]

    models_to_try = _gemini_candidate_models(model)
    last_error: Exception | None = None

    for template in endpoint_templates:
        for candidate_model in models_to_try:
            url = template.format(model=candidate_model)
            body = _build_body(candidate_model)
            for attempt in range(5):
                resp = http.post(url, headers=headers, json=body, timeout=90)
                if resp.status_code == 429 and attempt < 4:
                    wait_s = _parse_retry_delay(resp, default_seconds=15.0)
                    logger.info("Gemini 429 rate limit on %s; waiting %.1fs before retry...", candidate_model, wait_s)
                    time.sleep(wait_s)
                    continue
                break

            if resp.status_code in (404, 503):
                last_error = PremarketAIError(_format_http_error(resp, url))
                continue
            if resp.status_code in (401, 403):
                last_error = PremarketAIError(_format_http_error(resp, url))
                break
            if resp.status_code >= 400:
                raise PremarketAIError(_format_http_error(resp, url))
            return _parse_gemini_response(resp.json())

        # If AI Studio returned 404 for all hardcoded candidates, ask ListModels once.
        if (
            "generativelanguage.googleapis.com" in template
            and not api_key.startswith("AQ.")
        ):
            discovered = _discover_ai_studio_flash_model(api_key, http)
            if discovered and discovered not in models_to_try:
                url = template.format(model=discovered)
                resp = http.post(url, headers=headers, json=_build_body(discovered), timeout=90)
                if resp.status_code >= 400:
                    raise PremarketAIError(_format_http_error(resp, url))
                return _parse_gemini_response(resp.json())

    if last_error is not None:
        raise last_error
    raise PremarketAIError("Gemini request failed without a valid response.")


def _discover_groq_chat_model(
    api_key: str,
    http: requests.Session,
) -> str | None:
    """Query Groq /models to pick an available text/chat model if default is unavailable."""
    try:
        resp = http.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if resp.status_code != 200:
            return None
        ids = [str(m.get("id", "")) for m in (resp.json().get("data") or [])]
        excluded = ("whisper", "orpheus", "prompt-guard", "safeguard", "tts", "vision")
        chat_ids = [i for i in ids if i and not any(ex in i.lower() for ex in excluded)]
        for preferred in ("openai/gpt-oss-120b", "qwen/qwen3.8-27b", "openai/gpt-oss-20b"):
            if preferred in chat_ids:
                return preferred
        return chat_ids[0] if chat_ids else None
    except Exception:
        return None


def _call_groq(
    prompt: str,
    api_key: str,
    model: str = DEFAULT_GROQ_MODEL,
    session: requests.Session | None = None,
) -> dict[str, Any]:
    """Call Groq OpenAI-compatible Chat Completions API with JSON object mode."""
    url = "https://api.groq.com/openai/v1/chat/completions"
    http = session or requests.Session()
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    def _post(model_name: str) -> requests.Response:
        body = {
            "model": model_name,
            "temperature": 0.1,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
        }
        for attempt in range(5):
            resp = http.post(url, headers=headers, json=body, timeout=60)
            if resp.status_code == 429 and attempt < 4:
                wait_s = _parse_retry_delay(resp, default_seconds=15.0)
                logger.info("Groq 429 rate limit on %s; waiting %.1fs before retry...", model_name, wait_s)
                time.sleep(wait_s)
                continue
            return resp
        return resp

    resp = _post(model)
    if resp.status_code == 404:
        discovered = _discover_groq_chat_model(api_key, http)
        if discovered and discovered != model:
            resp = _post(discovered)

    if resp.status_code >= 400:
        raise PremarketAIError(_format_http_error(resp, url))
    data = resp.json()

    choices = data.get("choices") or []
    if not choices:
        raise PremarketAIError(f"Groq returned no choices: {data}")
    content = choices[0].get("message", {}).get("content", "")
    return _extract_json_payload(content)


def analyze_batches(
    batches: list[list[NewsItem]],
    provider: str = "auto",
    gemini_api_key: str | None = None,
    groq_api_key: str | None = None,
    gemini_model: str = DEFAULT_GEMINI_MODEL,
    groq_model: str = DEFAULT_GROQ_MODEL,
    session: requests.Session | None = None,
) -> tuple[list[StockMention], str, str]:
    """Send batched headlines/transcripts to Gemini or Groq and return extracted mentions."""
    gemini_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    groq_key = (groq_api_key if groq_api_key is not None else os.getenv("GROQ_API_KEY", "")).strip()

    provider_norm = provider.strip().lower()
    if provider_norm == "gemini":
        if not gemini_key:
            raise PremarketAIError("GEMINI_API_KEY is missing in environment/.env.")
        providers_order = [("gemini", gemini_key, gemini_model)]
    elif provider_norm == "groq":
        if not groq_key:
            raise PremarketAIError("GROQ_API_KEY is missing in environment/.env.")
        providers_order = [("groq", groq_key, groq_model)]
    elif provider_norm == "auto":
        providers_order = []
        if gemini_key:
            providers_order.append(("gemini", gemini_key, gemini_model))
        if groq_key:
            providers_order.append(("groq", groq_key, groq_model))
        if not providers_order:
            raise PremarketAIError(
                "No LLM API key found. Set GEMINI_API_KEY or GROQ_API_KEY in .env."
            )
    else:
        raise PremarketAIError(f"Unsupported provider '{provider}'. Choose auto, gemini, or groq.")

    all_mentions: list[StockMention] = []
    used_provider = providers_order[0][0]
    used_model = providers_order[0][2]

    for idx, batch in enumerate(batches, start=1):
        prompt_lines = [
            f"Analyze batch {idx}/{len(batches)} containing {len(batch)} market items:\n"
        ]
        batch_sources = sorted({item.source_name for item in batch})
        for item_num, item in enumerate(batch, start=1):
            prompt_lines.append(f"--- Item {item_num} ---\n{item.format_for_prompt()}\n")
        prompt = "\n".join(prompt_lines)

        payload: dict[str, Any] | None = None
        last_err: Exception | None = None
        for prov_name, api_key, model_name in providers_order:
            try:
                if prov_name == "gemini":
                    payload = _call_gemini(prompt, api_key=api_key, model=model_name, session=session)
                else:
                    payload = _call_groq(prompt, api_key=api_key, model=model_name, session=session)
                used_provider = prov_name
                used_model = model_name
                break
            except Exception as exc:
                last_err = exc
                logger.warning("Batch %d failed on %s (%s): %s", idx, prov_name, model_name, exc)

        if payload is None:
            raise PremarketAIError(f"All configured LLM providers failed on batch {idx}: {last_err}")

        mentions = _parse_mentions_from_response(payload, fallback_sources=batch_sources)
        logger.info("Batch %d/%d -> extracted %d NSE stock mention(s).", idx, len(batches), len(mentions))
        all_mentions.extend(mentions)

    return all_mentions, used_provider, used_model


def rank_watchlist(
    mentions: list[StockMention],
    top_n: int = 15,
    exclude_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
    liquid_only: bool = False,
    exclude_sectors: set[str] | list[str] | tuple[str, ...] | None = None,
) -> list[WatchlistEntry]:
    """Aggregate, score, and rank the Top N NSE equities in play."""
    excluded = {s.strip().upper().removesuffix("-EQ") for s in (exclude_symbols or []) if s}
    excluded_sec = {s.strip().upper() for s in (exclude_sectors or []) if s}
    grouped: dict[str, list[StockMention]] = defaultdict(list)
    for mention in mentions:
        if mention.symbol in excluded:
            continue
        if liquid_only and not is_liquid_nse_symbol(mention.symbol):
            logger.info("Skipped non-liquid/non-F&O mention %s (LIQUID_UNIVERSE_ONLY enabled).", mention.symbol)
            continue
        if excluded_sec and get_symbol_sector(mention.symbol) in excluded_sec:
            logger.info("Skipped excluded sector %s (%s).", mention.symbol, get_symbol_sector(mention.symbol))
            continue
        grouped[mention.symbol].append(mention)

    scored: list[WatchlistEntry] = []
    for symbol, stock_mentions in grouped.items():
        votes: dict[str, float] = {"BULLISH": 0.0, "BEARISH": 0.0, "NEUTRAL": 0.0}
        sources: set[str] = set()
        catalysts: list[str] = []

        for m in stock_mentions:
            votes[m.sentiment] += m.confidence
            sources.update(m.sources)
            if m.catalyst not in catalysts:
                catalysts.append(m.catalyst)

        # Pick dominant sentiment; prefer directional over NEUTRAL on exact ties.
        dominant_sentiment = max(
            ("BULLISH", "BEARISH", "NEUTRAL"),
            key=lambda s: (votes[s], 1 if s != "NEUTRAL" else 0),
        )
        avg_confidence = sum(m.confidence for m in stock_mentions) / len(stock_mentions)
        source_bonus = min(0.25, 0.05 * max(0, len(sources) - 1))
        directional_bonus = 0.10 if dominant_sentiment in ("BULLISH", "BEARISH") else 0.0
        composite_score = round(min(1.0, avg_confidence + source_bonus + directional_bonus), 4)

        combined_catalyst = " | ".join(catalysts[:2])
        scored.append(
            WatchlistEntry(
                rank=0,
                symbol=symbol,
                sentiment=dominant_sentiment,
                confidence=round(avg_confidence, 4),
                score=composite_score,
                mention_count=len(stock_mentions),
                catalyst=combined_catalyst,
                sources=sorted(sources),
            )
        )

    scored.sort(
        key=lambda e: (
            1 if e.sentiment != "NEUTRAL" else 0,
            e.score,
            e.mention_count,
            e.confidence,
        ),
        reverse=True,
    )

    top_entries = scored[: max(1, top_n)]
    return [
        WatchlistEntry(
            rank=idx,
            symbol=entry.symbol,
            sentiment=entry.sentiment,
            confidence=entry.confidence,
            score=entry.score,
            mention_count=entry.mention_count,
            catalyst=entry.catalyst,
            sources=entry.sources,
        )
        for idx, entry in enumerate(top_entries, start=1)
    ]


def run_premarket_pipeline(
    sources_path: str | Path = DEFAULT_SOURCES_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    provider: str = "auto",
    top_n: int | None = None,
    lookback_hours: int | None = None,
    dry_run: bool = False,
    env_path: str | Path | None = None,
    exclude_symbols: set[str] | list[str] | tuple[str, ...] | None = None,
    liquid_only: bool = False,
    exclude_sectors: set[str] | list[str] | tuple[str, ...] | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 2 pre-market pipeline and write watchlist JSON."""
    load_dotenv(dotenv_path=env_path, override=False)

    cfg = load_sources_config(sources_path)
    settings = cfg.get("settings", {})
    eff_lookback = lookback_hours if lookback_hours is not None else int(settings.get("lookback_hours", 18))
    eff_top_n = top_n if top_n is not None else int(settings.get("top_n", 15))
    max_rss_per_feed = int(settings.get("max_rss_items_per_feed", 25))
    max_videos = int(settings.get("max_videos_per_channel", 2))
    max_tx_chars = int(settings.get("max_transcript_chars", 3000))

    now_ist = datetime.now(IST)
    session = requests.Session()

    rss_items = fetch_rss_headlines(
        cfg.get("rss_feeds", []),
        lookback_hours=eff_lookback,
        max_per_feed=max_rss_per_feed,
        now=now_ist,
        session=session,
    )
    yt_items = fetch_youtube_transcripts(
        cfg.get("youtube_channels", []),
        lookback_hours=eff_lookback,
        max_videos_per_channel=max_videos,
        max_transcript_chars=max_tx_chars,
        now=now_ist,
        session=session,
    )

    all_items = rss_items + yt_items
    batches = build_batches(all_items)

    if dry_run:
        return {
            "generated_at_ist": now_ist.isoformat(timespec="seconds"),
            "date_ist": now_ist.strftime("%Y-%m-%d"),
            "dry_run": True,
            "stats": {
                "rss_items": len(rss_items),
                "youtube_transcripts": len(yt_items),
                "batches_prepared": len(batches),
            },
            "sample_items": [asdict(item) for item in all_items[:10]],
            "watchlist": [],
        }

    if not batches:
        logger.warning("No recent RSS headlines or YouTube transcripts collected.")
        watchlist: list[WatchlistEntry] = []
        reserve_pool: list[WatchlistEntry] = []
        used_provider, used_model = provider, ""
        mentions: list[StockMention] = []
    else:
        gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
        groq_model = os.getenv("GROQ_MODEL", DEFAULT_GROQ_MODEL).strip() or DEFAULT_GROQ_MODEL
        mentions, used_provider, used_model = analyze_batches(
            batches,
            provider=provider,
            gemini_model=gemini_model,
            groq_model=groq_model,
            session=session,
        )
        all_ranked = rank_watchlist(
            mentions,
            top_n=max(len(mentions), eff_top_n),
            exclude_symbols=exclude_symbols,
            liquid_only=liquid_only,
            exclude_sectors=exclude_sectors,
        )
        limit = max(1, eff_top_n)
        watchlist = all_ranked[:limit]
        reserve_pool = all_ranked[limit:]

    result = {
        "generated_at_ist": now_ist.isoformat(timespec="seconds"),
        "date_ist": now_ist.strftime("%Y-%m-%d"),
        "provider": used_provider,
        "model": used_model,
        "stats": {
            "rss_items": len(rss_items),
            "youtube_transcripts": len(yt_items),
            "batches_sent": len(batches),
            "candidates_extracted": len(mentions),
            "watchlist_count": len(watchlist),
            "reserve_count": len(reserve_pool),
        },
        "watchlist": [asdict(entry) for entry in watchlist],
        "reserve_pool": [asdict(entry) for entry in reserve_pool],
    }

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    logger.info("Wrote %d NSE watchlist stocks to %s.", len(watchlist), out)
    return result


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Run Phase 2 Pre-Market AI Brain to generate data/watchlist_today.json."
    )
    parser.add_argument(
        "--sources",
        default=str(DEFAULT_SOURCES_PATH),
        help="Path to curated sources JSON (default: config/sources.json).",
    )
    parser.add_argument(
        "--output",
        default=str(DEFAULT_OUTPUT_PATH),
        help="Output watchlist JSON path (default: data/watchlist_today.json).",
    )
    parser.add_argument(
        "--provider",
        choices=("auto", "gemini", "groq"),
        default="auto",
        help="Cloud LLM provider (default: auto — prefers Gemini, falls back to Groq).",
    )
    parser.add_argument(
        "--lookback-hours",
        type=int,
        default=None,
        help="Hours of overnight news/videos to scan (default: from sources.json).",
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=None,
        help="Maximum watchlist stocks to output (default: 15).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Fetch RSS + YouTube items and print stats without calling LLM APIs.",
    )
    args = parser.parse_args()

    result = run_premarket_pipeline(
        sources_path=args.sources,
        output_path=args.output,
        provider=args.provider,
        top_n=args.top_n,
        lookback_hours=args.lookback_hours,
        dry_run=args.dry_run,
    )

    stats = result["stats"]
    print(
        f"\nPre-Market AI Summary ({result['date_ist']}): "
        f"RSS={stats['rss_items']}, YouTube={stats['youtube_transcripts']}"
    )
    if args.dry_run:
        print(f"Dry run complete. Prepared {stats['batches_prepared']} batch(es).")
        for sample in result.get("sample_items", [])[:5]:
            print(f"  - [{sample['source_type']}:{sample['source_name']}] {sample['title']}")
        return

    print(
        f"Provider={result['provider']} ({result['model']}) | "
        f"Watchlist={stats['watchlist_count']} stocks -> {args.output}\n"
    )
    for item in result["watchlist"]:
        print(
            f"  #{item['rank']:02d} {item['symbol']:<12} | {item['sentiment']:<7} "
            f"| score={item['score']:.2f} | {item['catalyst']}"
        )


if __name__ == "__main__":
    _main()
