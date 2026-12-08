"""Unit tests for Phase 2: Pre-Market AI Brain (RSS + YouTube + Gemini/Groq)."""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from core.premarket_ai import (
    IST,
    NewsItem,
    PremarketAIError,
    StockMention,
    analyze_batches,
    build_batches,
    fetch_rss_headlines,
    fetch_youtube_transcripts,
    load_sources_config,
    rank_watchlist,
    resolve_youtube_channel_id,
    run_premarket_pipeline,
)


def _mock_response(content: bytes | str = b"", json_data: dict | None = None, status_code: int = 200) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content if isinstance(content, bytes) else content.encode("utf-8")
    resp.text = content.decode("utf-8") if isinstance(content, bytes) else content
    resp.raise_for_status = MagicMock()
    if json_data is not None:
        resp.json.return_value = json_data
    return resp


def test_sources_config_loads_valid_structure() -> None:
    cfg = load_sources_config("config/sources.json")
    assert len(cfg["rss_feeds"]) >= 5
    assert len(cfg["youtube_channels"]) >= 5
    assert 10 <= cfg["settings"]["top_n"] <= 15


def test_fetch_rss_headlines_filters_stale_and_deduplicates() -> None:
    now = datetime(2026, 12, 5, 8, 45, tzinfo=IST)
    recent_utc = (now - timedelta(hours=2)).astimezone(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")
    old_utc = (now - timedelta(hours=40)).astimezone(timezone.utc).strftime("%a, %d %b %Y %H:%M:%S GMT")

    rss_xml_1 = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Feed 1</title>
      <item>
        <title>Reliance wins big <b>green energy</b> order</title>
        <description>&lt;p&gt;Details on Reliance order win.&lt;/p&gt;</description>
        <pubDate>{recent_utc}</pubDate>
        <link>https://example.com/1</link>
      </item>
      <item>
        <title>Old news item</title>
        <pubDate>{old_utc}</pubDate>
      </item>
    </channel></rss>"""

    rss_xml_2 = f"""<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel><title>Feed 2</title>
      <item>
        <title>Reliance wins big green energy order</title>
        <pubDate>{recent_utc}</pubDate>
      </item>
      <item>
        <title>TCS announces Q3 deal pipeline update</title>
        <pubDate>{recent_utc}</pubDate>
      </item>
    </channel></rss>"""

    session = MagicMock()
    session.get.side_effect = [
        _mock_response(rss_xml_1),
        _mock_response(rss_xml_2),
    ]

    feeds = [
        {"name": "ET", "url": "https://example.com/et.xml"},
        {"name": "MC", "url": "https://example.com/mc.xml"},
    ]
    items = fetch_rss_headlines(feeds, lookback_hours=18, now=now, session=session)
    assert len(items) == 2
    assert items[0].title == "Reliance wins big green energy order"
    assert items[0].content == "Details on Reliance order win."
    assert items[1].title == "TCS announces Q3 deal pipeline update"


def test_resolve_youtube_channel_id_from_handle() -> None:
    session = MagicMock()
    session.get.return_value = _mock_response(
        '<html><script>var x = {"externalId":"UC1234567890abcdefghijkl"};</script></html>'
    )
    cid = resolve_youtube_channel_id({"name": "ET NOW", "handle": "@ETNow"}, session=session)
    assert cid == "UC1234567890abcdefghijkl"
    assert resolve_youtube_channel_id({"channel_id": "UCdirectChannel1234567890"}) == "UCdirectChannel1234567890"


def test_fetch_youtube_transcripts_parses_atom_and_snippets() -> None:
    now = datetime(2026, 12, 5, 8, 45, tzinfo=IST)
    recent_iso = (now - timedelta(hours=3)).astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    atom_xml = f"""<?xml version="1.0" encoding="UTF-8"?>
    <feed xmlns:yt="http://www.youtube.com/xml/schemas/2015" xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <yt:videoId>vid12345678</yt:videoId>
        <title>Morning Market Setup: HDFC Bank &amp; Infosys in Focus</title>
        <link rel="alternate" href="https://www.youtube.com/watch?v=vid12345678"/>
        <published>{recent_iso}</published>
      </entry>
    </feed>"""

    @dataclass
    class DummySnippet:
        text: str

    mock_transcript = MagicMock()
    mock_transcript.fetch.return_value = [
        DummySnippet("HDFC Bank credit growth"),
        DummySnippet("looks strong while Infosys won a deal."),
    ]
    mock_list = MagicMock()
    mock_list.find_transcript.return_value = mock_transcript
    mock_ytt = MagicMock()
    mock_ytt.list.return_value = mock_list

    session = MagicMock()
    session.get.return_value = _mock_response(atom_xml)

    items = fetch_youtube_transcripts(
        [{"name": "Finance Channel", "channel_id": "UC1234567890abcdefghijkl"}],
        lookback_hours=18,
        max_transcript_chars=100,
        now=now,
        session=session,
        ytt_api=mock_ytt,
    )
    assert len(items) == 1
    assert items[0].source_type == "youtube"
    assert "HDFC Bank credit growth looks strong" in items[0].content


def test_build_batches_respects_limits() -> None:
    items = [
        NewsItem("rss", "ET", f"Title {i}", "X" * 40, "2026-12-05T08:00+05:30")
        for i in range(5)
    ]
    batches = build_batches(items, max_items_per_batch=2, max_chars_per_batch=10000)
    assert [len(b) for b in batches] == [2, 2, 1]


def test_analyze_batches_gemini_fallback_to_groq_and_filters_indices() -> None:
    items = [NewsItem("rss", "ET", "Reliance & Nifty outlook", "Reliance wins contract", "2026-12-05T08:00+05:30")]
    batches = build_batches(items)

    groq_payload = {
        "choices": [
            {
                "message": {
                    "content": json.dumps(
                        {
                            "stocks": [
                                {
                                    "symbol": "NSE:RELIANCE-EQ",
                                    "sentiment": "BULLISH",
                                    "confidence": 0.9,
                                    "catalyst": "Won a major contract.",
                                    "source_refs": ["ET"],
                                },
                                {
                                    "symbol": "NIFTY",
                                    "sentiment": "BULLISH",
                                    "confidence": 0.95,
                                    "catalyst": "Index should be filtered out.",
                                },
                                {
                                    "symbol": "BANKNIFTY",
                                    "sentiment": "BEARISH",
                                    "confidence": 0.8,
                                    "catalyst": "Index should be filtered out.",
                                },
                            ]
                        }
                    )
                }
            }
        ]
    }

    session = MagicMock()
    # First call (Gemini) raises, second call (Groq fallback) succeeds.
    session.post.side_effect = [
        RuntimeError("Gemini 429 rate limit"),
        _mock_response(json_data=groq_payload),
    ]

    mentions, provider, model = analyze_batches(
        batches,
        provider="auto",
        gemini_api_key="gem_key",
        groq_api_key="groq_key",
        session=session,
    )

    assert provider == "groq"
    assert len(mentions) == 1
    assert mentions[0].symbol == "RELIANCE"
    assert mentions[0].sentiment == "BULLISH"


def test_gemini_vertex_express_key_uses_header_and_aiplatform() -> None:
    items = [NewsItem("rss", "ET", "TCS news", "TCS wins contract", "2026-12-05T08:00+05:30")]
    batches = build_batches(items)

    gemini_payload = {
        "candidates": [
            {
                "content": {
                    "parts": [
                        {
                            "text": json.dumps(
                                {
                                    "stocks": [
                                        {
                                            "symbol": "TCS",
                                            "sentiment": "BULLISH",
                                            "confidence": 0.91,
                                            "catalyst": "Won a large contract.",
                                            "source_refs": ["ET"],
                                        }
                                    ]
                                }
                            )
                        }
                    ]
                }
            }
        ]
    }
    session = MagicMock()
    session.post.return_value = _mock_response(json_data=gemini_payload)

    mentions, provider, _ = analyze_batches(
        batches,
        provider="gemini",
        gemini_api_key="AQ.test_vertex_key",
        session=session,
    )
    assert provider == "gemini"
    assert len(mentions) == 1
    assert mentions[0].symbol == "TCS"

    called_url = session.post.call_args.args[0]
    called_headers = session.post.call_args.kwargs["headers"]
    assert "aiplatform.googleapis.com" in called_url
    assert "key=" not in called_url
    assert called_headers["x-goog-api-key"] == "AQ.test_vertex_key"


def test_groq_429_retries_after_parsed_delay(monkeypatch: pytest.MonkeyPatch) -> None:
    items = [NewsItem("rss", "ET", "INFY deal", "Infosys wins deal", "2026-12-05T08:00+05:30")]
    batches = build_batches(items)

    rate_limit_resp = _mock_response(
        content=json.dumps({"error": {"message": "Rate limit reached. Please try again in 3.5s."}}),
        json_data={"error": {"message": "Rate limit reached. Please try again in 3.5s."}},
        status_code=429,
    )
    rate_limit_resp.headers = {}

    ok_resp = _mock_response(
        json_data={
            "choices": [
                {
                    "message": {
                        "content": json.dumps(
                            {
                                "stocks": [
                                    {
                                        "symbol": "INFY",
                                        "sentiment": "BULLISH",
                                        "confidence": 0.85,
                                        "catalyst": "Won a deal.",
                                    }
                                ]
                            }
                        )
                    }
                }
            ]
        }
    )

    sleeps: list[float] = []
    monkeypatch.setattr("core.premarket_ai.time.sleep", sleeps.append)

    session = MagicMock()
    session.post.side_effect = [rate_limit_resp, ok_resp]

    mentions, provider, _ = analyze_batches(
        batches,
        provider="groq",
        groq_api_key="gsk_test",
        session=session,
    )
    assert provider == "groq"
    assert len(mentions) == 1
    assert mentions[0].symbol == "INFY"
    assert sleeps == [5.0]


def test_analyze_batches_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    with pytest.raises(PremarketAIError):
        analyze_batches([[]], provider="auto", gemini_api_key="", groq_api_key="")


def test_rank_watchlist_aggregates_and_caps_top_15() -> None:
    mentions = [
        StockMention("RELIANCE", "BULLISH", 0.85, "Order win", ("ET",)),
        StockMention("RELIANCE", "BULLISH", 0.90, "Brokerage upgrade", ("CNBC-TV18",)),
        StockMention("INFY", "BEARISH", 0.80, "Guidance cut", ("MC",)),
    ]
    for i in range(18):
        mentions.append(StockMention(f"STK{i}", "NEUTRAL", 0.50, f"Routine news {i}", ("ET",)))

    ranked = rank_watchlist(mentions, top_n=15)
    assert len(ranked) == 15
    assert ranked[0].rank == 1
    assert ranked[0].symbol == "RELIANCE"
    assert ranked[0].mention_count == 2
    assert ranked[0].sources == ["CNBC-TV18", "ET"]
    assert ranked[1].symbol == "INFY"


def test_run_premarket_pipeline_writes_watchlist_json(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(
        json.dumps(
            {
                "rss_feeds": [{"name": "ET", "url": "https://example.com/rss"}],
                "youtube_channels": [],
                "settings": {"lookback_hours": 18, "top_n": 10},
            }
        ),
        encoding="utf-8",
    )
    out_file = tmp_path / "watchlist_today.json"

    monkeypatch.setattr(
        "core.premarket_ai.fetch_rss_headlines",
        lambda *a, **kw: [NewsItem("rss", "ET", "TCS deal win", "Large European deal", "2026-12-05T07:30+05:30")],
    )
    monkeypatch.setattr("core.premarket_ai.fetch_youtube_transcripts", lambda *a, **kw: [])
    monkeypatch.setattr(
        "core.premarket_ai.analyze_batches",
        lambda *a, **kw: (
            [StockMention("TCS", "BULLISH", 0.88, "Won large European deal.", ("ET",))],
            "gemini",
            "gemini-2.5-flash",
        ),
    )

    result = run_premarket_pipeline(sources_path=sources_file, output_path=out_file)
    assert out_file.exists()
    written = json.loads(out_file.read_text(encoding="utf-8"))
    assert written["watchlist"][0]["symbol"] == "TCS"
    assert result["stats"]["watchlist_count"] == 1


def test_premarket_ai_is_read_only_and_no_local_llm() -> None:
    source = Path("core/premarket_ai.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    called_attrs = {
        node.func.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
    }
    assert called_attrs.isdisjoint({"place_order", "modify_order", "cancel_order", "exit_order"})
    assert "ollama" not in source.lower()
