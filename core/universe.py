"""NSE F&O / NIFTY 200 liquid equity universe and sector correlation map.

Shared single source of truth used by:
  - core/premarket_ai.py (filter out thin/illiquid cash-only penny stocks)
  - core/risk_manager.py (enforce max concurrent exposure per sector & direction)
"""

from __future__ import annotations

NSE_SECTOR_SYMBOLS: dict[str, tuple[str, ...]] = {
    "BANKING_FINANCE": (
        "HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK",
        "BANKBARODA", "PNB", "CANBK", "UNIONBANK", "FEDERALBNK", "IDFCFIRSTB",
        "AUBANK", "BANDHANBNK", "RBLBANK", "BAJFINANCE", "BAJAJFINSV", "SHRIRAMFIN",
        "CHOLAFIN", "MUTHOOTFIN", "MANAPPURAM", "PFC", "RECLTD", "IRFC", "HUDCO",
        "LICHSGFIN", "LTF", "ABCAPITAL", "MFSL", "SBICARD", "SBILIFE", "HDFCLIFE",
        "ICICIGI", "ICICIPRULI", "HDFCAMC", "JIOFIN", "CDSL", "BSE", "MCX",
        "ANGELONE", "CAMS", "KFINTECH", "PAYTM", "POLICYBZR", "HOMEFIRST",
    ),
    "IT": (
        "TCS", "INFY", "HCLTECH", "WIPRO", "TECHM", "LTIM", "PERSISTENT",
        "COFORGE", "MPHASIS", "LTTS", "KPITTECH", "TATAELXSI", "OFSS", "NAUKRI",
        "CYIENT", "ZENSARTECH", "BSOFT", "AFFLE", "INDIAMART",
    ),
    "AUTO": (
        "TATAMOTORS", "TMPV", "TMCV", "M&M", "MARUTI", "BAJAJ-AUTO", "EICHERMOT", "HEROMOTOCO",
        "TVSMOTOR", "ASHOKLEY", "BHARATFORG", "MOTHERSON", "EXIDEIND",
        "AMARAJABAT", "BALKRISIND", "MRF", "APOLLOTYRE", "TIINDIA", "SONACOMS",
        "UNOMINDA", "GABRIEL",
    ),
    "PHARMA_HEALTH": (
        "SUNPHARMA", "CIPLA", "DRREDDY", "DIVISLAB", "APOLLOHOSP", "MAXHEALTH",
        "FORTIS", "AUROPHARMA", "LUPIN", "TORNTPHARM", "BIOCON", "LAURUSLABS",
        "GLENMARK", "GRANULES", "ALKEM", "IPCALAB", "ZYDUSLIFE", "SYNGENE", "INDGN",
    ),
    "METALS_MINING": (
        "TATASTEEL", "JSWSTEEL", "HINDALCO", "VEDL", "JINDALSTEL", "SAIL",
        "NMDC", "NATIONALUM", "COALINDIA", "HINDCOPPER",
    ),
    "ENERGY_POWER": (
        "RELIANCE", "ONGC", "BPCL", "IOC", "HPCL", "GAIL", "IGL", "MGL",
        "PETRONET", "NTPC", "POWERGRID", "TATAPOWER", "JSWENERGY", "TORNTPOWER",
        "ADANIGREEN", "ADANIPOWER", "ADANIENSOL", "NHPC", "SJVN", "CESC",
    ),
    "CAPITAL_DEFENCE": (
        "LT", "BEL", "HAL", "MAZDOCK", "COCHINSHIP", "GRSE", "BDL", "BEML",
        "DATAPATTNS", "BHEL", "ABB", "SIEMENS", "CUMMINSIND", "CGPOWER",
        "POLYCAB", "KEI", "APARINDS", "HAVELLS", "VOLTAS", "BLUESTARCO",
        "DIXON", "KAYNES", "SOLARINDS", "THERMAX",
    ),
    "FMCG_CONSUMER": (
        "ITC", "HINDUNILVR", "NESTLEIND", "BRITANNIA", "TATACONSUM", "GODREJCP",
        "DABUR", "MARICO", "COLPAL", "VBL", "UBL", "TRENT", "TITAN", "DMART",
        "JUBLFOOD", "INDHOTEL", "KALYANKJIL", "PAGEIND", "ASIANPAINT", "BERGEPAINT",
        "PIDILITIND", "ETERNAL", "ZOMATO", "NYKAA", "BATAINDIA", "CROMPTON",
    ),
    "TELECOM_MEDIA_LOGISTICS": (
        "BHARTIARTL", "INDUSTOWER", "TATACOMM", "IDEA", "ADANIENT", "ADANIPORTS",
        "INDIGO", "CONCOR", "IRCTC", "RVNL", "DELHIVERY", "JPL",
    ),
    "REALTY_CEMENT_CHEM": (
        "ULTRACEMCO", "GRASIM", "AMBUJACEM", "ACC", "SHREECEM", "DALBHARAT",
        "DLF", "GODREJPROP", "OBEROIRLTY", "LODHA", "PRESTIGE", "NBCC", "NCC",
        "SRF", "PIIND", "UPL", "TATACHEM", "DEEPAKNTR", "NAVINFLUOR",
        "COROMANDEL", "ASTRAL", "SUPREMEIND",
    ),
}

NSE_SYMBOL_TO_SECTOR: dict[str, str] = {
    sym: sector
    for sector, symbols in NSE_SECTOR_SYMBOLS.items()
    for sym in symbols
}

NSE_LIQUID_FO_SYMBOLS: frozenset[str] = frozenset(NSE_SYMBOL_TO_SECTOR.keys())


def is_liquid_nse_symbol(symbol: str) -> bool:
    """Return True if symbol belongs to the curated NIFTY 200 / NSE F&O liquid tier."""
    sym = (symbol or "").strip().upper().removesuffix("-EQ")
    return sym in NSE_LIQUID_FO_SYMBOLS


def get_symbol_sector(symbol: str) -> str:
    """Return canonical NSE sector group for correlation checks (or 'OTHER')."""
    sym = (symbol or "").strip().upper().removesuffix("-EQ")
    return NSE_SYMBOL_TO_SECTOR.get(sym, "OTHER")
