"""
data.py — 국내 주식 시세 수집 / 종목 검색 / 시간프레임 리샘플링 / 이동평균선

FinanceDataReader(국내 KOSPI/KOSDAQ 지원)를 사용한다.
"""
from __future__ import annotations
import pandas as pd
import FinanceDataReader as fdr

# ----------------------------------------------------------------------------
# 종목 목록 / 검색
# ----------------------------------------------------------------------------
def get_krx_listing() -> pd.DataFrame:
    """KRX 전체 상장 종목 (Code, Name)."""
    df = fdr.StockListing("KRX")
    # fdr 버전에 따라 컬럼명이 다를 수 있어 유연하게 매핑
    cols = {c.lower(): c for c in df.columns}
    code_col = cols.get("code") or cols.get("symbol") or "Code"
    name_col = cols.get("name") or "Name"
    out = df[[code_col, name_col]].copy()
    out.columns = ["Code", "Name"]
    out["Code"] = out["Code"].astype(str).str.zfill(6)
    out = out.dropna(subset=["Name"]).drop_duplicates("Code")
    return out.reset_index(drop=True)


def resolve_ticker(query: str, listing: pd.DataFrame) -> tuple[str, str] | None:
    """종목명 또는 6자리 코드 → (code, name). 못 찾으면 None."""
    q = (query or "").strip()
    if not q:
        return None
    # 6자리 숫자 → 코드
    digits = q.replace(" ", "")
    if digits.isdigit() and len(digits) == 6:
        hit = listing[listing["Code"] == digits]
        if len(hit):
            return digits, hit.iloc[0]["Name"]
        return digits, digits  # 목록에 없어도 코드로 시도
    # 이름 완전일치 → 부분일치
    exact = listing[listing["Name"] == q]
    if len(exact):
        r = exact.iloc[0]
        return r["Code"], r["Name"]
    part = listing[listing["Name"].str.contains(q, case=False, na=False)]
    if len(part):
        r = part.iloc[0]
        return r["Code"], r["Name"]
    return None


def search_candidates(query: str, listing: pd.DataFrame, limit: int = 10) -> pd.DataFrame:
    """부분일치 후보 목록 (선택 UI용)."""
    q = (query or "").strip()
    if not q:
        return listing.head(0)
    return listing[listing["Name"].str.contains(q, case=False, na=False)].head(limit)


# ----------------------------------------------------------------------------
# 시세 수집
# ----------------------------------------------------------------------------
def fetch_ohlc(code: str, start: str = "2015-01-01") -> pd.DataFrame:
    """일봉 OHLCV. index=Date, cols=[Open,High,Low,Close,Volume]."""
    df = fdr.DataReader(code, start)
    keep = [c for c in ["Open", "High", "Low", "Close", "Volume"] if c in df.columns]
    df = df[keep].dropna(subset=["Close"]).copy()
    df.index = pd.to_datetime(df.index)
    return df


# 시간프레임 리샘플 규칙
_RESAMPLE_RULE = {
    "일봉": None,          # 원본
    "주봉": "W-FRI",
    "월봉": "ME",          # month end
    "연봉": "YE",          # year end
}


def resample_ohlc(daily: pd.DataFrame, timeframe: str) -> pd.DataFrame:
    """일봉 → 주/월/연봉."""
    rule = _RESAMPLE_RULE.get(timeframe)
    if rule is None:
        return daily.copy()
    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last"}
    if "Volume" in daily.columns:
        agg["Volume"] = "sum"
    out = daily.resample(rule).agg(agg).dropna(subset=["Close"])
    return out


def add_moving_averages(df: pd.DataFrame, periods=(5, 10, 20, 60, 120, 240)) -> pd.DataFrame:
    """종가 기준 단순이동평균선 컬럼 추가 (MA5, MA10, ...)."""
    out = df.copy()
    for p in periods:
        out[f"MA{p}"] = out["Close"].rolling(p).mean()
    return out


AVAILABLE_TIMEFRAMES = list(_RESAMPLE_RULE.keys())
