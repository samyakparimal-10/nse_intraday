"""Knowledge Base Phase A: Gemini Transcript-to-Strategy Rule Extractor.

Reads raw YouTube transcripts from knowledge_base/inbox/, extracts structured
JSON Entry / Stop-Loss / Target rules using the Gemini API, validates the
executable rule DSL, and writes candidate drafts to knowledge_base/drafts/.

Read-only research pipeline; no local LLMs and no order-placement code.
"""

from __future__ import annotations

import json
import logging
import os
import re
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from youtube_transcript_api import YouTubeTranscriptApi

from core.premarket_ai import DEFAULT_GEMINI_MODEL, _call_gemini, _clean_text

logger = logging.getLogger(__name__)

IST = ZoneInfo("Asia/Kolkata")

DEFAULT_INBOX_DIR = Path("knowledge_base/inbox")
DEFAULT_DRAFTS_DIR = Path("knowledge_base/drafts")

SUPPORTED_TRANSCRIPT_EXTENSIONS = {".txt", ".md", ".json", ".srt", ".vtt"}
SUPPORTED_DIRECTIONS = {"BUY", "SELL"}
SUPPORTED_OPERATORS = {">", ">=", "<", "<=", "==", "crosses_above", "crosses_below"}
SUPPORTED_INDICATOR_TYPES = {
    "orb_high",
    "orb_low",
    "vwap",
    "ema",
    "sma",
    "rsi",
    "atr",
    "sma_volume",
    "prev_day_high",
    "prev_day_low",
    "supertrend_dir",
}
SUPPORTED_SL_TYPES = {"atr", "percent", "orb_low", "orb_high", "candle_low", "candle_high"}
SUPPORTED_TARGET_TYPES = {"rr_ratio", "atr", "percent"}
BASE_BAR_FIELDS = {"open", "high", "low", "close", "volume", "prev_close", "prev_high", "prev_low"}

RULE_EXTRACTION_SYSTEM_PROMPT = """You are a quantitative trading systems architect for Indian NSE Cash Equities (5-minute intraday timeframe).
Convert the provided raw YouTube trading strategy transcript into structured, machine-executable JSON rules.

STRICT RULES:
1. Extract ONLY intraday Indian Equity (NSE cash market, 5-minute timeframe) rules. Never generate F&O, options, or index-only rules.
2. Only extract strategies that explicitly describe concrete Entry conditions, Stop-Loss logic, and Target logic (prefer 1:2 Risk-Reward when R:R is described or unspecified). If the transcript has no concrete rules, return {"strategies": []}.
3. Use ONLY these supported indicator types in "indicators":
   - {"name": "orb_high", "type": "orb_high", "minutes": 15}  (or 30, 45, 60)
   - {"name": "orb_low", "type": "orb_low", "minutes": 15}
   - {"name": "vwap", "type": "vwap"}
   - {"name": "ema_20", "type": "ema", "period": 20}
   - {"name": "sma_50", "type": "sma", "period": 50}
   - {"name": "rsi_14", "type": "rsi", "period": 14}
   - {"name": "atr_14", "type": "atr", "period": 14}
   - {"name": "vol_avg_20", "type": "sma_volume", "period": 20}
   - {"name": "pdh", "type": "prev_day_high"}
   - {"name": "pdl", "type": "prev_day_low"}
   - {"name": "st_dir", "type": "supertrend_dir", "period": 10, "multiplier": 3.0}  (+1 bullish, -1 bearish)
4. Use ONLY these fields/indicators in "entry_rules":
   - Base fields: "open", "high", "low", "close", "volume", "prev_close", "prev_high", "prev_low"
   - Or any indicator "name" defined in "indicators"
   - Operators: ">", ">=", "<", "<=", "==", "crosses_above", "crosses_below"
   - "right" can be an indicator/field string (with optional numeric "multiplier", e.g., 1.5) OR a numeric literal (e.g., 60 for RSI > 60).
5. "stop_loss": {"type": "atr", "multiplier": 1.5} OR {"type": "percent", "percent": 1.0} OR {"type": "orb_low"} / {"type": "orb_high"} / {"type": "candle_low"} / {"type": "candle_high"}.
6. "target": {"type": "rr_ratio", "ratio": 2.0} (default 1:2 R:R) OR {"type": "atr", "multiplier": 3.0} OR {"type": "percent", "percent": 2.0}.
7. Return valid JSON ONLY matching this exact schema:
{
  "strategies": [
    {
      "strategy_id": "short_snake_case_id",
      "name": "Human-readable Strategy Name",
      "description": "1-2 sentence summary grounded in transcript.",
      "direction": "BUY",
      "time_window": {"start_ist": "09:30", "end_ist": "15:00"},
      "indicators": [
        {"name": "orb_high", "type": "orb_high", "minutes": 15},
        {"name": "vwap", "type": "vwap"},
        {"name": "atr_14", "type": "atr", "period": 14},
        {"name": "vol_avg_20", "type": "sma_volume", "period": 20}
      ],
      "entry_rules": [
        {"left": "close", "op": ">", "right": "orb_high"},
        {"left": "close", "op": ">", "right": "vwap"},
        {"left": "volume", "op": ">", "right": "vol_avg_20", "multiplier": 1.5}
      ],
      "stop_loss": {"type": "atr", "multiplier": 1.5},
      "target": {"type": "rr_ratio", "ratio": 2.0},
      "max_trades_per_stock_per_day": 1
    }
  ]
}"""


class RuleExtractionError(RuntimeError):
    """Raised when Gemini rule extraction or validation fails."""


def _slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug[:60] or "strategy"


def _strip_subtitle_markup(raw: str) -> str:
    """Remove SRT/VTT cue numbers and timestamps from subtitle transcripts."""
    lines: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if not stripped or stripped.upper() == "WEBVTT":
            continue
        if re.fullmatch(r"\d+", stripped):
            continue
        if re.match(r"\d{2}:\d{2}(?::\d{2})?[.,]\d{3}\s*-->\s*\d{2}:\d{2}", stripped):
            continue
        lines.append(stripped)
    return _clean_text(" ".join(lines))


def read_transcript_file(path: str | Path) -> tuple[str, str]:
    """Read a transcript file from inbox/ and return (title, clean_text)."""
    file_path = Path(path)
    if not file_path.exists():
        raise RuleExtractionError(f"Transcript file not found: {file_path}")

    raw = file_path.read_text(encoding="utf-8")
    ext = file_path.suffix.lower()

    if ext == ".json":
        try:
            data = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise RuleExtractionError(f"Invalid JSON transcript in {file_path}: {exc}") from exc
        if isinstance(data, dict):
            title = str(data.get("title") or file_path.stem)
            text = str(data.get("transcript") or data.get("content") or data.get("text") or "")
            return title.strip(), _clean_text(text)
        raise RuleExtractionError(f"Expected JSON object in transcript file {file_path}.")

    if ext in (".srt", ".vtt"):
        return file_path.stem, _strip_subtitle_markup(raw)

    return file_path.stem, _clean_text(raw)


def _infer_indicator_spec(name: str) -> dict[str, Any] | None:
    """Infer a standard indicator spec if referenced in entry_rules but omitted in indicators."""
    low = name.strip().lower()
    if low in ("vwap",):
        return {"name": name, "type": "vwap"}
    if low in ("pdh", "prev_day_high"):
        return {"name": name, "type": "prev_day_high"}
    if low in ("pdl", "prev_day_low"):
        return {"name": name, "type": "prev_day_low"}

    m_orb = re.fullmatch(r"orb_(high|low)(?:_(\d+))?", low)
    if m_orb:
        return {
            "name": name,
            "type": f"orb_{m_orb.group(1)}",
            "minutes": int(m_orb.group(2) or 15),
        }

    m_period = re.fullmatch(r"(ema|sma|rsi|atr)_(\d+)", low)
    if m_period:
        return {
            "name": name,
            "type": m_period.group(1),
            "period": int(m_period.group(2)),
        }

    m_vol = re.fullmatch(r"vol_avg_(\d+)", low)
    if m_vol:
        return {
            "name": name,
            "type": "sma_volume",
            "period": int(m_vol.group(1)),
        }

    return None


def _validate_time_hhmm(value: object, default: str) -> str:
    text = str(value or default).strip()
    if re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", text):
        return text
    return default


def normalize_and_validate_strategy(
    raw: dict[str, Any],
    source_file: str,
) -> dict[str, Any]:
    """Validate and normalize an LLM-extracted strategy dictionary into executable JSON."""
    if not isinstance(raw, dict):
        raise RuleExtractionError("Strategy payload must be a JSON object.")

    name = _clean_text(str(raw.get("name") or "")).strip()
    if not name:
        raise RuleExtractionError("Strategy missing required 'name'.")

    strategy_id = _slugify(str(raw.get("strategy_id") or name))
    direction = str(raw.get("direction") or "BUY").strip().upper()
    if direction not in SUPPORTED_DIRECTIONS:
        raise RuleExtractionError(f"Unsupported direction '{direction}' in strategy '{strategy_id}'.")

    raw_window = raw.get("time_window") if isinstance(raw.get("time_window"), dict) else {}
    time_window = {
        "start_ist": _validate_time_hhmm(raw_window.get("start_ist"), "09:30"),
        "end_ist": _validate_time_hhmm(raw_window.get("end_ist"), "15:00"),
    }

    indicators: list[dict[str, Any]] = []
    defined_names: set[str] = set()
    for ind in raw.get("indicators") or []:
        if not isinstance(ind, dict):
            continue
        ind_type = str(ind.get("type") or "").strip().lower()
        ind_name = str(ind.get("name") or "").strip()
        if ind_type not in SUPPORTED_INDICATOR_TYPES or not ind_name:
            raise RuleExtractionError(
                f"Unsupported or invalid indicator {ind!r} in strategy '{strategy_id}'."
            )
        spec: dict[str, Any] = {"name": ind_name, "type": ind_type}
        if ind_type in ("orb_high", "orb_low"):
            spec["minutes"] = max(5, min(120, int(ind.get("minutes", 15))))
        elif ind_type in ("ema", "sma", "rsi", "atr", "sma_volume"):
            spec["period"] = max(2, min(200, int(ind.get("period", 14))))
        elif ind_type == "supertrend_dir":
            spec["period"] = max(2, min(100, int(ind.get("period", 10))))
            spec["multiplier"] = float(ind.get("multiplier", 3.0))
        indicators.append(spec)
        defined_names.add(ind_name)

    raw_rules = raw.get("entry_rules") or []
    if not isinstance(raw_rules, list) or not raw_rules:
        raise RuleExtractionError(f"Strategy '{strategy_id}' has no entry_rules.")

    entry_rules: list[dict[str, Any]] = []
    for rule in raw_rules:
        if not isinstance(rule, dict):
            continue
        left = str(rule.get("left") or "").strip()
        op = str(rule.get("op") or "").strip()
        right = rule.get("right")
        if not left or op not in SUPPORTED_OPERATORS or right is None:
            raise RuleExtractionError(
                f"Invalid entry rule {rule!r} in strategy '{strategy_id}'."
            )

        for ref in (left, right) if isinstance(right, str) else (left,):
            if ref not in BASE_BAR_FIELDS and ref not in defined_names:
                inferred = _infer_indicator_spec(ref)
                if inferred is None:
                    raise RuleExtractionError(
                        f"Unknown field/indicator '{ref}' in entry_rules of '{strategy_id}'."
                    )
                indicators.append(inferred)
                defined_names.add(ref)

        norm_rule: dict[str, Any] = {
            "left": left,
            "op": op,
            "right": float(right) if isinstance(right, (int, float)) else str(right).strip(),
        }
        if "multiplier" in rule and rule["multiplier"] is not None:
            norm_rule["multiplier"] = float(rule["multiplier"])
        entry_rules.append(norm_rule)

    if not entry_rules:
        raise RuleExtractionError(f"Strategy '{strategy_id}' produced zero valid entry_rules.")

    raw_sl = raw.get("stop_loss") if isinstance(raw.get("stop_loss"), dict) else {}
    sl_type = str(raw_sl.get("type") or "atr").strip().lower()
    if sl_type not in SUPPORTED_SL_TYPES:
        raise RuleExtractionError(f"Unsupported stop_loss type '{sl_type}' in '{strategy_id}'.")

    stop_loss: dict[str, Any] = {"type": sl_type}
    if sl_type == "atr":
        stop_loss["multiplier"] = max(0.25, float(raw_sl.get("multiplier", 1.5)))
        if not any(i["type"] == "atr" for i in indicators):
            indicators.append({"name": "atr_14", "type": "atr", "period": 14})
    elif sl_type == "percent":
        stop_loss["percent"] = max(0.1, float(raw_sl.get("percent", 1.0)))
    elif sl_type in ("orb_low", "orb_high"):
        minutes = int(raw_sl.get("minutes", 15))
        stop_loss["minutes"] = minutes
        if not any(i["type"] == sl_type for i in indicators):
            indicators.append({"name": sl_type, "type": sl_type, "minutes": minutes})

    raw_tgt = raw.get("target") if isinstance(raw.get("target"), dict) else {}
    tgt_type = str(raw_tgt.get("type") or "rr_ratio").strip().lower()
    if tgt_type not in SUPPORTED_TARGET_TYPES:
        raise RuleExtractionError(f"Unsupported target type '{tgt_type}' in '{strategy_id}'.")

    target: dict[str, Any] = {"type": tgt_type}
    if tgt_type == "rr_ratio":
        target["ratio"] = max(0.5, float(raw_tgt.get("ratio", 2.0)))
    elif tgt_type == "atr":
        target["multiplier"] = max(0.5, float(raw_tgt.get("multiplier", 3.0)))
        if not any(i["type"] == "atr" for i in indicators):
            indicators.append({"name": "atr_14", "type": "atr", "period": 14})
    elif tgt_type == "percent":
        target["percent"] = max(0.2, float(raw_tgt.get("percent", 2.0)))

    return {
        "strategy_id": strategy_id,
        "name": name,
        "description": _clean_text(str(raw.get("description") or "")),
        "market": "NSE",
        "timeframe": "5m",
        "direction": direction,
        "time_window": time_window,
        "indicators": indicators,
        "entry_rules": entry_rules,
        "stop_loss": stop_loss,
        "target": target,
        "max_trades_per_stock_per_day": max(1, int(raw.get("max_trades_per_stock_per_day", 1))),
        "source_file": source_file,
        "extracted_at_ist": datetime.now(IST).isoformat(timespec="seconds"),
    }


def extract_rules_from_transcript(
    transcript_text: str,
    source_file: str,
    title: str = "",
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    session: requests.Session | None = None,
) -> list[dict[str, Any]]:
    """Call Gemini API to convert a raw YouTube transcript into validated strategy JSONs."""
    text = _clean_text(transcript_text)
    if not text:
        return []

    api_key = (gemini_api_key if gemini_api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
    if not api_key:
        raise RuleExtractionError("GEMINI_API_KEY is missing. Set it in .env to extract strategy rules.")

    model = (gemini_model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL)).strip() or DEFAULT_GEMINI_MODEL
    if len(text) > 30000:
        text = text[:30000]

    prompt = (
        f"Source Title: {title or source_file}\n"
        f"Source File: {source_file}\n\n"
        f"Transcript:\n{text}"
    )
    payload = _call_gemini(
        prompt=prompt,
        api_key=api_key,
        model=model,
        session=session,
        system_prompt=RULE_EXTRACTION_SYSTEM_PROMPT,
    )

    raw_strategies = payload.get("strategies") or []
    if not isinstance(raw_strategies, list):
        return []

    validated: list[dict[str, Any]] = []
    for raw_strat in raw_strategies:
        try:
            validated.append(normalize_and_validate_strategy(raw_strat, source_file=source_file))
        except RuleExtractionError as exc:
            logger.warning("Skipping invalid extracted strategy from %s: %s", source_file, exc)

    return validated


def fetch_youtube_transcript_to_inbox(
    video_url_or_id: str,
    inbox_dir: str | Path = DEFAULT_INBOX_DIR,
    ytt_api: YouTubeTranscriptApi | None = None,
) -> Path:
    """Optional helper to download a YouTube video's transcript into knowledge_base/inbox/."""
    match = re.search(r"(?:v=|youtu\.be/)([a-zA-Z0-9_-]{6,})", video_url_or_id)
    video_id = match.group(1) if match else video_url_or_id.strip()
    if not re.fullmatch(r"[a-zA-Z0-9_-]{6,}", video_id):
        raise RuleExtractionError(f"Could not parse YouTube video ID from '{video_url_or_id}'.")

    ytt = ytt_api or YouTubeTranscriptApi()
    preferred = ["en", "en-IN", "en-US", "en-GB", "hi"]
    try:
        t_list = ytt.list(video_id)
        try:
            transcript = t_list.find_transcript(preferred)
        except Exception:
            available = list(t_list)
            if not available:
                raise RuleExtractionError(f"No transcript available for video {video_id}.")
            transcript = available[0]
        fetched = transcript.fetch()
    except RuleExtractionError:
        raise
    except Exception:
        fetched = ytt.fetch(video_id, languages=tuple(preferred))

    text = " ".join(
        _clean_text(getattr(s, "text", "") or (s.get("text", "") if isinstance(s, dict) else ""))
        for s in fetched
    ).strip()
    if not text:
        raise RuleExtractionError(f"Fetched transcript for {video_id} was empty.")

    out_dir = Path(inbox_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"youtube_{video_id}.txt"
    out_path.write_text(text, encoding="utf-8")
    return out_path


def process_inbox(
    inbox_dir: str | Path = DEFAULT_INBOX_DIR,
    drafts_dir: str | Path = DEFAULT_DRAFTS_DIR,
    target_file: str | Path | None = None,
    gemini_api_key: str | None = None,
    gemini_model: str | None = None,
    env_path: str | Path | None = None,
    session: requests.Session | None = None,
) -> list[Path]:
    """Scan knowledge_base/inbox/ transcripts, extract structured JSON rules, and save drafts."""
    load_dotenv(dotenv_path=env_path, override=False)

    inbox = Path(inbox_dir)
    drafts = Path(drafts_dir)
    drafts.mkdir(parents=True, exist_ok=True)

    if target_file is not None:
        files = [Path(target_file)]
    else:
        if not inbox.exists():
            logger.warning("Inbox directory %s does not exist.", inbox)
            return []
        files = sorted(
            p
            for p in inbox.iterdir()
            if p.is_file()
            and p.suffix.lower() in SUPPORTED_TRANSCRIPT_EXTENSIONS
            and not p.name.startswith(".")
        )

    written_drafts: list[Path] = []
    for file_path in files:
        title, text = read_transcript_file(file_path)
        if not text:
            logger.warning("Skipping empty transcript file: %s", file_path)
            continue

        strategies = extract_rules_from_transcript(
            transcript_text=text,
            source_file=file_path.name,
            title=title,
            gemini_api_key=gemini_api_key,
            gemini_model=gemini_model,
            session=session,
        )
        for strat in strategies:
            draft_path = drafts / f"{strat['strategy_id']}.json"
            suffix = 2
            while draft_path.exists():
                draft_path = drafts / f"{strat['strategy_id']}_{suffix}.json"
                suffix += 1
            strat["strategy_id"] = draft_path.stem
            draft_path.write_text(json.dumps(strat, indent=2), encoding="utf-8")
            written_drafts.append(draft_path)
            logger.info("Saved strategy draft: %s (%s)", draft_path, strat["name"])

    return written_drafts


def _main() -> None:
    import argparse

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    parser = argparse.ArgumentParser(
        description="Extract structured JSON NSE intraday rules from knowledge_base/inbox/ transcripts via Gemini."
    )
    parser.add_argument(
        "--inbox",
        default=str(DEFAULT_INBOX_DIR),
        help="Transcript inbox directory (default: knowledge_base/inbox).",
    )
    parser.add_argument(
        "--drafts",
        default=str(DEFAULT_DRAFTS_DIR),
        help="Draft strategy JSON directory (default: knowledge_base/drafts).",
    )
    parser.add_argument(
        "--file",
        default=None,
        help="Optional single transcript file to process.",
    )
    parser.add_argument(
        "--fetch-video",
        default=None,
        help="Optional YouTube URL or video ID to download into inbox/ before extracting.",
    )
    args = parser.parse_args()

    target = args.file
    if args.fetch_video:
        fetched_path = fetch_youtube_transcript_to_inbox(args.fetch_video, inbox_dir=args.inbox)
        print(f"Downloaded transcript -> {fetched_path}")
        if target is None:
            target = str(fetched_path)

    drafts = process_inbox(
        inbox_dir=args.inbox,
        drafts_dir=args.drafts,
        target_file=target,
    )
    print(f"Extracted {len(drafts)} strategy draft(s):")
    for p in drafts:
        print(f"  - {p}")


if __name__ == "__main__":
    _main()
