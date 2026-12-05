"""
patterns.py — 차트보이 패턴 탐지 엔진

지식베이스/패턴라이브러리.md 의 규칙을 코드로 구현.
각 탐지 함수는 OHLC + 이동평균선이 포함된 DataFrame 을 받아
occurrence(발생) 목록을 반환한다.

occurrence = {
    "pattern": 패턴명,
    "date": 패턴 완성 캔들 날짜,
    "trigger": 매수 트리거 가격,
    "status": 상태코드,
    "status_kr": 사람이 읽는 상태,
    "mark_idx": 차트에 표시할 캔들 위치 index 리스트,
    "note": 보조 설명,
}

status 코드:
    FORMING  = 패턴형성(트리거 대기)
    BUY      = 매수신호(트리거 돌파)
    WAIT     = 관망(언덕이 과도하게 멂 등)
    INVALID  = 무효(패턴 깨짐)
"""
from __future__ import annotations
import pandas as pd

STATUS_KR = {
    "FORMING": "🟡 패턴형성 (트리거 대기)",
    "BUY": "🟢 매수신호 (트리거 돌파)",
    "WAIT": "⚪ 관망 (돌파 대기)",
    "INVALID": "🔴 무효 (패턴 깨짐)",
    "SELL": "🔻 매도신호 (매도선 이탈)",
    "WARN": "🟠 경고 (매도패턴 형성)",
}


def _is_bull(row) -> bool:
    return row["Close"] > row["Open"]


def _is_bear(row) -> bool:
    return row["Close"] < row["Open"]


def _body(row) -> float:
    return abs(float(row["Close"]) - float(row["Open"]))


def _range(row) -> float:
    return max(float(row["High"]) - float(row["Low"]), 1e-9)


# ----------------------------------------------------------------------------
# 패턴 1 — 양양음
# ----------------------------------------------------------------------------
def detect_yangyangeum(df: pd.DataFrame, ma5_tol: float = 0.01, **kwargs) -> list[dict]:
    """
    음봉 → 양봉 → (5선 돌파)양봉 → (조건)음봉.
    매수 트리거 = 두 번째 양봉의 고점 돌파.

    ma5_tol: 음봉 저점이 5선을 살짝 밑도는 것 허용 비율 (0.01 = 1%)
    """
    if "MA5" not in df.columns or len(df) < 5:
        return []
    out = []
    idx = df.index
    for i in range(3, len(df)):
        c0, c1, c2, c3 = df.iloc[i - 3], df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
        if pd.isna(c2["MA5"]) or pd.isna(c3["MA5"]):
            continue
        if not (_is_bear(c0) and _is_bull(c1) and _is_bull(c2) and _is_bear(c3)):
            continue
        if not (c2["Close"] > c2["MA5"]):              # 양봉2가 5선 돌파
            continue
        if not (c3["Low"] >= c3["MA5"] * (1 - ma5_tol)):  # 음봉 저점이 5선 이탈 X
            continue
        if not (c3["High"] <= c2["High"]):             # 음봉 고점 ≤ 양봉2 고점
            continue

        trigger = float(c2["High"])
        # c3 이후 봉들에서 트리거 돌파 여부 확인
        after = df.iloc[i + 1:]
        status = "FORMING"
        note = "두 번째 양봉 고점을 넘을 때 매수"
        if len(after):
            broke = after[after["High"] > trigger]
            if len(broke):
                status = "BUY"
                note = f"{broke.index[0].date()} 에 트리거({trigger:,.0f}) 돌파"
            else:
                # 돌파 전 음봉 저점을 크게 깨면 약화(무효 처리)
                if (after["Close"] < c3["MA5"] * (1 - ma5_tol * 3)).any():
                    status = "INVALID"
                    note = "트리거 돌파 전 5선 하향 이탈 → 패턴 약화"
        out.append({
            "pattern": "양양음",
            "date": idx[i],
            "trigger": trigger,
            "status": status,
            "status_kr": STATUS_KR[status],
            "mark_idx": [idx[i - 2], idx[i - 1], idx[i]],
            "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 보조 — 스윙 고점(피벗) 탐지
# ----------------------------------------------------------------------------
def _pivot_highs(df: pd.DataFrame, n: int = 3) -> list[tuple]:
    """좌우 n봉보다 높은 고점(피벗). [(date, price), ...]"""
    highs = []
    h = df["High"].values
    for i in range(n, len(df) - n):
        window = h[i - n:i + n + 1]
        if h[i] == window.max() and (window == h[i]).sum() == 1:
            highs.append((df.index[i], float(h[i])))
    return highs


# ----------------------------------------------------------------------------
# 패턴 2 — 이동평균선 3선 돌파
# ----------------------------------------------------------------------------
def detect_ma_breakout(df: pd.DataFrame, pivot_n: int = 3,
                       far_ratio: float = 1.5, **kwargs) -> list[dict]:
    """
    하나의 양봉 몸통이 5/10/20 이평선을 모두 관통.
    매수 트리거 = 바로 위 언덕(현재가 위 가장 가까운 스윙 고점) 돌파.

    pivot_n   : 스윙 고점 탐지 좌우 봉 수
    far_ratio : 언덕이 돌파가 대비 이 배수 이상 멀면 '관망'
    """
    need = ["MA5", "MA10", "MA20"]
    if any(c not in df.columns for c in need) or len(df) < 25:
        return []
    out = []
    idx = df.index
    pivots = _pivot_highs(df, pivot_n)
    for i in range(len(df)):
        c = df.iloc[i]
        if any(pd.isna(c[m]) for m in need):
            continue
        if not _is_bull(c):
            continue
        ma_lo = min(c["MA5"], c["MA10"], c["MA20"])
        ma_hi = max(c["MA5"], c["MA10"], c["MA20"])
        # 몸통(시가~종가)이 세 이평선을 모두 감싼다
        if not (c["Open"] < ma_lo and c["Close"] > ma_hi):
            continue

        brk_close = float(c["Close"])
        # 돌파 캔들 이후, 현재가 위에 있는 가장 가까운 스윙 고점 = 언덕
        overhead = [p for (d, p) in pivots if d <= idx[i] and p > c["High"]]
        # 돌파 캔들 '왼쪽'의 직전 고점을 언덕으로 본다 (영상 설명과 일치)
        trigger = min(overhead) if overhead else float(c["High"])
        has_hill = bool(overhead)

        after = df.iloc[i + 1:]
        if not has_hill:
            status = "FORMING"
            note = "위에 저항(언덕) 없음 → 돌파 양봉 고점 상회 시 매수 고려"
        elif trigger > brk_close * far_ratio:
            status = "WAIT"
            note = f"언덕({trigger:,.0f})이 과도하게 높음 → 돌파 전 매수 보류"
        else:
            status = "FORMING"
            note = f"언덕({trigger:,.0f}) 돌파 시 매수"

        if len(after):
            broke = after[after["High"] > trigger]
            if len(broke):
                status = "BUY"
                note = f"{broke.index[0].date()} 에 언덕({trigger:,.0f}) 돌파"

        out.append({
            "pattern": "이평선 3선 돌파",
            "date": idx[i],
            "trigger": trigger,
            "status": status,
            "status_kr": STATUS_KR[status],
            "mark_idx": [idx[i]],
            "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 3 — 하락 3묶음 (상승종목 찾는법 1)
# ----------------------------------------------------------------------------
def detect_down_three_bundles(df: pd.DataFrame, min_bundles: int = 3,
                              min_cap_body_ratio: float = 0.0,
                              require_descending: bool = True, **kwargs) -> list[dict]:
    """
    하락 3묶음 — '묶음'은 양봉으로 끊긴 연속 음봉 덩어리 1개.
    고점 이후 하락 묶음이 3개(저점이 계단식으로 낮아지며) 완성되면 대상승 초입.
    각 묶음을 끊은 양봉의 고점('언덕')을 돌파할 때마다 매수.

    min_cap_body_ratio: 작은 반등 양봉(몸통비율 미만)은 묶음 구분에서 제외(노이즈 필터).
    """
    n = len(df)
    if n < (min_bundles * 2 + 2):
        return []
    idx = df.index
    up = (df["Close"] > df["Open"]).values
    body = (df["Close"] - df["Open"]).abs().astype(float).values
    rng = (df["High"] - df["Low"]).astype(float).clip(lower=1e-9).values
    high = df["High"].values
    low = df["Low"].values
    # 구분자(cap) = 몸통이 충분한 양봉. 그 외(음봉·도지·작은양봉)는 묶음 내부.
    sep = up & ((body / rng) >= min_cap_body_ratio)

    bundles = []  # {s, e, low, cap, cap_high}
    i = 0
    while i < n:
        if not sep[i]:
            s = i
            while i < n and not sep[i]:
                i += 1
            cap = i if i < n else None
            e = (cap - 1) if cap is not None else n - 1
            bundles.append({
                "s": s, "e": e, "low": float(low[s:e + 1].min()),
                "cap": cap, "cap_high": (float(high[cap]) if cap is not None else None),
            })
            i = (cap + 1) if cap is not None else n
        else:
            i += 1

    confirmed = [b for b in bundles if b["cap"] is not None]
    out = []
    for k in range(0, len(confirmed) - min_bundles + 1):
        seq = confirmed[k:k + min_bundles]
        if require_descending:
            lows = [b["low"] for b in seq]
            if not all(lows[t] > lows[t + 1] for t in range(len(lows) - 1)):
                continue
        third = seq[-1]
        trigger = third["cap_high"]            # 가장 가까운 '언덕'(직전 묶음을 끊은 양봉 고점)
        after = df.iloc[third["cap"] + 1:]
        status = "WAIT"
        note = f"하락 {min_bundles}묶음 완성 — 직전 언덕({trigger:,.0f}) 돌파 시 매수"
        if len(after):
            broke = after[after["High"] > trigger]
            new_low = after[after["Low"] < third["low"]]
            if len(broke):
                status = "BUY"
                note = f"{broke.index[0].date()} 언덕({trigger:,.0f}) 돌파 → 매수"
            elif len(new_low):
                status = "INVALID"
                note = "돌파 전 신저가 → 하락 연장(묶음 추가)으로 무효"
        out.append({
            "pattern": "하락 3묶음",
            "date": idx[third["cap"]],
            "trigger": trigger,
            "status": status,
            "status_kr": STATUS_KR[status],
            "mark_idx": [idx[b["cap"]] for b in seq],
            "note": note,
        })

    # 진행중: (min_bundles-1)개 확정 + 마지막 덩어리 미확정 → 형성중
    if bundles and bundles[-1]["cap"] is None and len(confirmed) >= (min_bundles - 1):
        tail = confirmed[-(min_bundles - 1):]
        lows = [b["low"] for b in tail] + [bundles[-1]["low"]]
        ok = (not require_descending) or all(lows[t] > lows[t + 1] for t in range(len(lows) - 1))
        if ok and tail:
            trig = tail[-1]["cap_high"]
            out.append({
                "pattern": "하락 3묶음",
                "date": idx[-1],
                "trigger": trig,
                "status": "FORMING",
                "status_kr": STATUS_KR["FORMING"],
                "mark_idx": [idx[b["cap"]] for b in tail],
                "note": f"하락 묶음 진행중({len(confirmed)}묶음 확정) — 3묶음 마무리 양봉 대기",
            })
    return out


# ----------------------------------------------------------------------------
# 패턴 4 — 바닥 빵빵빵 (상승종목 찾는법 4)
# ----------------------------------------------------------------------------
def detect_bottom_bbb(df: pd.DataFrame, bbb_drop_min: float = 0.40,
                      bbb_lookback: int = 12, bbb_near_bottom_tol: float = 0.15,
                      bbb_require_rising: bool = True, **kwargs) -> list[dict]:
    """
    바닥 빵빵빵 — 대폭 하락 후 바닥권에서 양봉 3개 연속.
    세 양봉의 최고가(묶음 고점)를 돌파할 때 매수(월/주봉 권장).

    bbb_drop_min: 선행 고점 대비 최소 하락률. bbb_lookback: 선행 구간(봉).
    bbb_near_bottom_tol: 저점 근접 허용폭. bbb_require_rising: 계단식 상승 강제.
    """
    n = len(df)
    if n < (bbb_lookback + 4):
        return []
    idx = df.index
    out = []
    for i in range(2, n):
        c1, c2, c3 = df.iloc[i - 2], df.iloc[i - 1], df.iloc[i]
        if not (_is_bull(c1) and _is_bull(c2) and _is_bull(c3)):
            continue
        if bbb_require_rising and not (c2["Close"] >= c1["Close"] and c3["Close"] >= c2["Close"]):
            continue
        lb_start = max(0, i - 2 - bbb_lookback)
        if (i - 2) - lb_start < bbb_lookback // 2:   # 선행 데이터 부족
            continue
        prior = df.iloc[lb_start:i - 2]
        prior_high = float(prior["High"].max())
        prior_low = float(prior["Low"].min())
        local_low = float(min(c1["Low"], c2["Low"], c3["Low"]))
        if prior_high <= 0:
            continue
        big_drop = (prior_high - local_low) / prior_high >= bbb_drop_min
        near_bottom = local_low <= prior_low * (1 + bbb_near_bottom_tol)
        if not (big_drop and near_bottom):
            continue
        trigger = float(max(c1["High"], c2["High"], c3["High"]))
        after = df.iloc[i + 1:]
        status = "FORMING"
        note = f"바닥 양봉3연속 — 고점({trigger:,.0f}) 돌파 시 매수(최소 1봉 조정 후)"
        if len(after):
            broke = after[after["High"] > trigger]
            if len(broke):
                status = "BUY"
                note = f"{broke.index[0].date()} 빵빵빵 고점({trigger:,.0f}) 돌파 → 매수"
        out.append({
            "pattern": "바닥 빵빵빵",
            "date": idx[i],
            "trigger": trigger,
            "status": status,
            "status_kr": STATUS_KR[status],
            "mark_idx": [idx[i - 2], idx[i - 1], idx[i]],
            "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 5 — 총쏘는 모양 (하락종목2 / 강력한 매도시그널1 통합)
# ----------------------------------------------------------------------------
def detect_chongssoneun(df: pd.DataFrame, doji_body_ratio: float = 0.1,
                        bull_min_body_ratio: float = 0.5, high_lookback: int = 20,
                        **kwargs) -> list[dict]:
    """
    총쏘는 모양 — 고점에서 (장대)양봉 → 도지 → 결정캔들.
      · 결정캔들이 양봉 '종가'를 하향 이탈 → 매도(SELL)
      · 결정캔들이 도지 '고점'을 상향 돌파 → 매수(BUY)
    매도선(양봉 종가)과 매수선(도지 고점)이 서로 다름에 주의.

    doji_body_ratio: 도지 몸통/범위 상한. bull_min_body_ratio: 양봉 장대성 하한.
    high_lookback: 고점(꼭지) 판정 신고가 구간.
    """
    n = len(df)
    if n < 4:
        return []
    idx = df.index
    out = []
    for j in range(1, n - 1):
        big = df.iloc[j]
        doji = df.iloc[j + 1]
        if not _is_bull(big):
            continue
        if _body(big) / _range(big) < bull_min_body_ratio:
            continue
        if _body(doji) / _range(doji) > doji_body_ratio:
            continue
        lb_start = max(0, j - high_lookback)
        prior_high = float(df.iloc[lb_start:j]["High"].max()) if j > lb_start else float(big["High"])
        if not (float(doji["High"]) >= prior_high):      # 고점(꼭지)에서 발생
            continue
        if not (float(doji["High"]) >= float(big["Close"])):  # 도지가 양봉 위
            continue
        sell_line = float(big["Close"])
        buy_line = float(doji["High"])
        after = df.iloc[j + 2:]
        status = "WARN"
        trigger = sell_line
        note = (f"양봉+도지 형성 — 양봉종가({sell_line:,.0f}) 이탈 시 매도 / "
                f"도지고점({buy_line:,.0f}) 돌파 시 매수")
        if len(after):
            sell_hit = after[after["Close"] < sell_line]
            buy_hit = after[after["High"] > buy_line]
            sd = sell_hit.index[0] if len(sell_hit) else None
            bd = buy_hit.index[0] if len(buy_hit) else None
            if sd is not None and (bd is None or sd <= bd):
                status, trigger = "SELL", sell_line
                note = f"{sd.date()} 양봉종가({sell_line:,.0f}) 하향이탈 → 매도"
            elif bd is not None:
                status, trigger = "BUY", buy_line
                note = f"{bd.date()} 도지고점({buy_line:,.0f}) 상향돌파 → 매수"
        out.append({
            "pattern": "총쏘는 모양",
            "date": idx[j + 1],
            "trigger": trigger,
            "status": status,
            "status_kr": STATUS_KR[status],
            "mark_idx": [idx[j], idx[j + 1]],
            "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 통합 실행
# ----------------------------------------------------------------------------
DETECTORS = {
    "양양음": detect_yangyangeum,
    "이평선 3선 돌파": detect_ma_breakout,
    "하락 3묶음": detect_down_three_bundles,
    "바닥 빵빵빵": detect_bottom_bbb,
    "총쏘는 모양": detect_chongssoneun,
}


def run_all(df: pd.DataFrame, enabled: list[str] | None = None, **params) -> list[dict]:
    """선택된 패턴 전부 탐지해 occurrence 목록 반환. (패턴 하나가 오류나도 전체는 진행)"""
    enabled = enabled or list(DETECTORS.keys())
    results = []
    for name in enabled:
        fn = DETECTORS.get(name)
        if fn is None:
            continue
        try:
            results += fn(df, **params)
        except Exception:
            continue
    results.sort(key=lambda r: r["date"])
    return results


def latest_per_pattern(occurrences: list[dict]) -> dict:
    """패턴별 가장 최근 발생만 추림."""
    latest = {}
    for o in occurrences:
        p = o["pattern"]
        if p not in latest or o["date"] > latest[p]["date"]:
            latest[p] = o
    return latest
