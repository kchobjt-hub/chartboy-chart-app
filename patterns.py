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
import numpy as np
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


def _swing_high_pos(df: pd.DataFrame, n: int = 3) -> list[int]:
    """좌우 n봉보다 높은 고점(피벗 하이)의 정수 위치 목록."""
    h = df["High"].values
    out = []
    for i in range(n, len(df) - n):
        w = h[i - n:i + n + 1]
        if h[i] == w.max() and (w == h[i]).sum() == 1:
            out.append(i)
    return out


def _swing_low_pos(df: pd.DataFrame, n: int = 3) -> list[int]:
    """좌우 n봉보다 낮은 저점(피벗 로우)의 정수 위치 목록."""
    l = df["Low"].values
    out = []
    for i in range(n, len(df) - n):
        w = l[i - n:i + n + 1]
        if l[i] == w.min() and (w == l[i]).sum() == 1:
            out.append(i)
    return out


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
# 패턴 6 — 언덕 돌파 (매수타점 찾는법 1)
# ----------------------------------------------------------------------------
def detect_hill_breakout(df: pd.DataFrame, pivot_n: int = 3, hill_retrace: float = 0.03,
                         recent: int = 120, **kwargs) -> list[dict]:
    """
    직전 스윙 고점('언덕'=저항)을 상향 돌파할 때 매수.
    언덕 자격: 고점 이후 hill_retrace 이상 되돌림(눌림)이 있었던 피크.
    """
    n = len(df)
    if n < pivot_n * 2 + 3:
        return []
    idx = df.index
    high = df["High"].values
    low = df["Low"].values
    close = df["Close"].values
    out = []
    for p in _swing_high_pos(df, pivot_n):
        hill = float(high[p])
        pulled = False
        minlow = hill
        broke_pos = None
        for j in range(p + 1, n):
            minlow = min(minlow, low[j])
            if not pulled and (hill - minlow) / hill >= hill_retrace:
                pulled = True
            if pulled and close[j] > hill:
                broke_pos = j
                break
        if not pulled:
            continue
        if broke_pos is not None:
            if broke_pos < n - recent:      # 오래된 돌파는 생략
                continue
            out.append({
                "pattern": "언덕 돌파", "date": idx[broke_pos], "trigger": hill,
                "status": "BUY", "status_kr": STATUS_KR["BUY"],
                "mark_idx": [idx[p]],
                "note": f"{idx[broke_pos].date()} 언덕({hill:,.0f}) 돌파 → 매수",
            })
        elif hill > close[-1]:              # 현재가 위 미돌파 언덕 → 대기
            out.append({
                "pattern": "언덕 돌파", "date": idx[-1], "trigger": hill,
                "status": "WAIT", "status_kr": STATUS_KR["WAIT"],
                "mark_idx": [idx[p]],
                "note": f"직전 언덕({hill:,.0f}) 돌파 시 매수",
            })
    return out


# ----------------------------------------------------------------------------
# 패턴 7 — 삼봉언덕 (매수타점 찾는법 2)
# ----------------------------------------------------------------------------
def detect_three_peaks(df: pd.DataFrame, pivot_n: int = 3, cluster_max_span: int = 40,
                       dispersion_max: float = 0.15, recent: int = 150, **kwargs) -> list[dict]:
    """
    스윙 고점 3개가 한 덩어리(간격·높이 유사)를 이룬 '삼봉언덕' →
    셋 중 최고봉을 상향 돌파할 때 매수.
    """
    idx = df.index
    high = df["High"].values
    close = df["Close"].values
    sh = _swing_high_pos(df, pivot_n)
    out = []
    for t in range(len(sh) - 2):
        a, b, c = sh[t], sh[t + 1], sh[t + 2]
        if c - a > cluster_max_span:
            continue
        peaks = [high[a], high[b], high[c]]
        if (max(peaks) - min(peaks)) / max(peaks) > dispersion_max:
            continue
        resist = float(max(peaks))
        after = df.iloc[c + 1:]
        status, date, note = "WAIT", idx[c], f"삼봉 최고봉({resist:,.0f}) 돌파 시 매수"
        if len(after):
            broke = after[after["Close"] > resist]
            if len(broke):
                bpos = df.index.get_loc(broke.index[0])
                if bpos < len(df) - recent:
                    continue
                status, date = "BUY", broke.index[0]
                note = f"{broke.index[0].date()} 삼봉 최고봉({resist:,.0f}) 돌파 → 매수"
        out.append({
            "pattern": "삼봉언덕", "date": date, "trigger": resist,
            "status": status, "status_kr": STATUS_KR[status],
            "mark_idx": [idx[a], idx[b], idx[c]], "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 8 — 가운데자리 돌파 (상승종목 찾는법 3) : 동일 고점 더블탑형
# ----------------------------------------------------------------------------
def detect_middle_breakout(df: pd.DataFrame, pivot_n: int = 3, equal_tol: float = 0.01,
                           recent: int = 150, **kwargs) -> list[dict]:
    """
    거의 같은 고점 2개가 만든 수평 저항선을 상향 돌파할 때 매수.
    ('가운데자리'=두 번째 동일고점 캔들. 중간값 아님)
    """
    idx = df.index
    high = df["High"].values
    sh = _swing_high_pos(df, pivot_n)
    out = []
    for t in range(len(sh) - 1):
        p1, p2 = sh[t], sh[t + 1]
        h1, h2 = float(high[p1]), float(high[p2])
        if abs(h1 - h2) / h1 > equal_tol:
            continue
        line = float(max(h1, h2))
        after = df.iloc[p2 + 1:]
        status, date, note = "WAIT", idx[p2], f"동일고점 저항선({line:,.0f}) 돌파 시 매수"
        if len(after):
            broke = after[after["Close"] > line]
            if len(broke):
                bpos = df.index.get_loc(broke.index[0])
                if bpos < len(df) - recent:
                    continue
                status, date = "BUY", broke.index[0]
                note = f"{broke.index[0].date()} 저항선({line:,.0f}) 돌파 → 매수"
        out.append({
            "pattern": "가운데자리 돌파", "date": date, "trigger": line,
            "status": status, "status_kr": STATUS_KR[status],
            "mark_idx": [idx[p1], idx[p2]], "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 9 — 또로록 (매수타점 찾는법 3)
# ----------------------------------------------------------------------------
def detect_ttorok(df: pd.DataFrame, big_body_mult: float = 1.5, body_lookback: int = 20,
                  recent: int = 120, **kwargs) -> list[dict]:
    """
    긴 양봉 1개 + 그 뒤 음봉 3개가 계단식으로 흘러내림(또로록) →
    기준 양봉의 고가(조정 직전 고점)를 돌파할 때 매수.
    """
    n = len(df)
    if n < body_lookback + 5:
        return []
    idx = df.index
    o = df["Open"].values
    c = df["Close"].values
    high = df["High"].values
    bodies = np.abs(c - o)
    out = []
    for k in range(body_lookback, n - 3):
        base = df.iloc[k]
        if not _is_bull(base):
            continue
        avg_body = bodies[k - body_lookback:k].mean()
        if avg_body <= 0 or bodies[k] < avg_body * big_body_mult:
            continue
        b1, b2, b3 = k + 1, k + 2, k + 3
        if not (c[b1] < o[b1] and c[b2] < o[b2] and c[b3] < o[b3]):   # 음봉 3개
            continue
        if not (high[b1] <= high[k] and high[b2] <= high[b1] and high[b3] <= high[b2]):  # 계단식
            continue
        trigger = float(high[k])
        after = df.iloc[b3 + 1:]
        status, date = "FORMING", idx[b3]
        note = f"또로록(양봉+음봉3) — 고가({trigger:,.0f}) 돌파 시 매수"
        if len(after):
            broke = after[after["High"] > trigger]
            if len(broke):
                bpos = df.index.get_loc(broke.index[0])
                if bpos < len(df) - recent:
                    continue
                status, date = "BUY", broke.index[0]
                note = f"{broke.index[0].date()} 고가({trigger:,.0f}) 돌파 → 매수"
        out.append({
            "pattern": "또로록", "date": date, "trigger": trigger,
            "status": status, "status_kr": STATUS_KR[status],
            "mark_idx": [idx[k], idx[b1], idx[b2], idx[b3]], "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 10 — 쌍바닥 (상승종목 찾는법 5)
# ----------------------------------------------------------------------------
def detect_double_bottom(df: pd.DataFrame, pivot_n: int = 3, bottom_tol: float = 0.04,
                         recent: int = 150, timeframe: str | None = None, **kwargs) -> list[dict]:
    """
    거의 같은 두 저점(W) + 가운데 반등 고점(넥라인) 돌파 시 매수.
    시간프레임 이평선 필터: 주봉→MA120, 일봉→MA240 근처 쌍바닥만(월/연봉 필터 없음).
    """
    idx = df.index
    high = df["High"].values
    low = df["Low"].values
    sl = _swing_low_pos(df, pivot_n)
    sh = _swing_high_pos(df, pivot_n)
    ma_col = {"주봉": "MA120", "일봉": "MA240"}.get(timeframe or "")
    out = []
    for t in range(len(sl) - 1):
        p1, p2 = sl[t], sl[t + 1]
        v1, v2 = float(low[p1]), float(low[p2])
        if abs(v1 - v2) / v1 > bottom_tol:
            continue
        between = [q for q in sh if p1 < q < p2]
        if between:
            neck_pos = max(between, key=lambda q: high[q])
            neck = float(high[neck_pos])
        else:
            neck_pos = None
            seg = high[p1:p2 + 1]
            neck = float(seg.max())
        # 시간프레임 이평선 필터(걸쳐 있는 쌍바닥만)
        if ma_col and ma_col in df.columns:
            m1, m2 = df[ma_col].values[p1], df[ma_col].values[p2]
            if pd.isna(m1) or pd.isna(m2):
                continue
            if not (m1 * 0.85 <= v1 <= m1 * 1.20 and m2 * 0.85 <= v2 <= m2 * 1.20):
                continue
        after = df.iloc[p2 + 1:]
        status, date = "WAIT", idx[p2]
        note = f"쌍바닥 — 넥라인({neck:,.0f}) 돌파 시 매수"
        if len(after):
            broke = after[after["Close"] > neck]
            new_low = after[after["Low"] < min(v1, v2)]
            if len(broke):
                bpos = df.index.get_loc(broke.index[0])
                if bpos < len(df) - recent:
                    continue
                status, date = "BUY", broke.index[0]
                note = f"{broke.index[0].date()} 넥라인({neck:,.0f}) 돌파 → 매수"
            elif len(new_low):
                status = "INVALID"
                note = "두 저점 아래로 신저가 → 쌍바닥 붕괴"
        mark = [idx[p1], idx[p2]] + ([idx[neck_pos]] if neck_pos is not None else [])
        out.append({
            "pattern": "쌍바닥", "date": date, "trigger": neck,
            "status": status, "status_kr": STATUS_KR[status],
            "mark_idx": mark, "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 11 — 컵위드핸들 (Cup with Handle)
# ----------------------------------------------------------------------------
def detect_cup_handle(df: pd.DataFrame, pivot_n: int = 3, cup_depth_min: float = 0.20,
                      rim_tol: float = 0.05, handle_depth_max: float = 0.25,
                      min_cup_bars: int = 8, max_cup_bars: int = 250,
                      recent: int = 160, **kwargs) -> list[dict]:
    """
    선행하락 → 둥근 바닥(컵) → 좌고점 미달 우고점 → 짧은 핸들 눌림 →
    넥라인(좌=우 고점 저항)을 '통으로' 돌파할 때 매수.
    """
    idx = df.index
    high = df["High"].values
    low = df["Low"].values
    sh = _swing_high_pos(df, pivot_n)
    sl = _swing_low_pos(df, pivot_n)
    if not sh or not sl:
        return []
    out = []
    for lh in sh:
        lows_after = [q for q in sl if q > lh]
        if not lows_after:
            continue
        bottom = min(lows_after, key=lambda q: low[q])
        depth = (high[lh] - low[bottom]) / high[lh]
        if depth < cup_depth_min:
            continue
        rights = [q for q in sh if q > bottom]
        if not rights:
            continue
        rh = rights[0]
        if not (high[lh] * (1 - rim_tol) <= high[rh] <= high[lh]):   # 우고점이 넥라인 근처·미달
            continue
        if not (min_cup_bars <= rh - lh <= max_cup_bars):
            continue
        after_rh = df.iloc[rh + 1:]
        if len(after_rh) == 0:
            continue
        handle_low = float(after_rh["Low"].min())
        if (high[rh] - handle_low) / high[rh] > handle_depth_max:    # 핸들 너무 깊음
            continue
        neck = float(max(high[lh], high[rh]))
        status, date = "FORMING", idx[rh]
        note = f"컵+핸들 — 넥라인({neck:,.0f}) 통으로 돌파 시 매수"
        broke = after_rh[after_rh["Close"] > neck]
        if len(broke):
            bpos = df.index.get_loc(broke.index[0])
            if bpos < len(df) - recent:
                continue
            status, date = "BUY", broke.index[0]
            note = f"{broke.index[0].date()} 넥라인({neck:,.0f}) 돌파 → 매수"
        out.append({
            "pattern": "컵위드핸들", "date": date, "trigger": neck,
            "status": status, "status_kr": STATUS_KR[status],
            "mark_idx": [idx[lh], idx[bottom], idx[rh]], "note": note,
        })
    return out


# ----------------------------------------------------------------------------
# 패턴 12 — 매물대 돌파 (매물대 차트 매매법)
# ----------------------------------------------------------------------------
def detect_supply_zone(df: pd.DataFrame, sz_bins: int = 50, sz_concentration_min: float = 0.20,
                       sz_secondary_min: float = 0.05, **kwargs) -> list[dict]:
    """
    가격대별 누적 거래량(매물대) 프로파일에서 최대 매물대(POC)를 찾아,
    현재가가 그 상단을 종가로 돌파하면 매수(월봉 전체기간 권장).
    """
    if "Volume" not in df.columns or len(df) < 20:
        return []
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    if hi <= lo:
        return []
    edges = np.linspace(lo, hi, sz_bins + 1)
    vol = np.zeros(sz_bins)
    tp = ((df["High"] + df["Low"] + df["Close"]) / 3).values
    vv = df["Volume"].fillna(0).values
    for price, v in zip(tp, vv):
        b = int((price - lo) / (hi - lo) * sz_bins)
        b = min(max(b, 0), sz_bins - 1)
        vol[b] += v
    total = vol.sum()
    if total <= 0:
        return []
    poc = int(vol.argmax())
    share = vol[poc] / total
    if share < sz_concentration_min:          # '몰빵' 매물대 아님
        return []
    zone_top = float(edges[poc + 1])
    zone_bottom = float(edges[poc])
    last_close = float(df["Close"].iloc[-1])
    # 위쪽 2차 매물대
    upper = [i for i in range(poc + 1, sz_bins) if vol[i] / total >= sz_secondary_min]
    upper_top = float(edges[max(upper) + 1]) if upper else None
    if last_close > zone_top:
        if upper and last_close < upper_top:
            status = "WARN"
            note = f"최대매물대({zone_top:,.0f}) 돌파했으나 위 2차 매물대 저항 — 눌림 주의"
        else:
            status = "BUY"
            note = f"최대매물대({zone_top:,.0f}) 상단 돌파 — 위 매물 소화(집중도 {share*100:.0f}%)"
    elif last_close >= zone_bottom:
        status = "FORMING"
        note = f"최대매물대({zone_bottom:,.0f}~{zone_top:,.0f}) 내부 — 상단 돌파 대기"
    else:
        status = "WAIT"
        note = f"최대매물대 상단({zone_top:,.0f}) 돌파 시 매수(집중도 {share*100:.0f}%)"
    return [{
        "pattern": "매물대 돌파", "date": df.index[-1], "trigger": zone_top,
        "status": status, "status_kr": STATUS_KR[status],
        "mark_idx": [], "note": note,
    }]


# ----------------------------------------------------------------------------
# 통합 실행
# ----------------------------------------------------------------------------
DETECTORS = {
    "양양음": detect_yangyangeum,
    "이평선 3선 돌파": detect_ma_breakout,
    "하락 3묶음": detect_down_three_bundles,
    "바닥 빵빵빵": detect_bottom_bbb,
    "총쏘는 모양": detect_chongssoneun,
    "언덕 돌파": detect_hill_breakout,
    "삼봉언덕": detect_three_peaks,
    "가운데자리 돌파": detect_middle_breakout,
    "또로록": detect_ttorok,
    "쌍바닥": detect_double_bottom,
    "컵위드핸들": detect_cup_handle,
    "매물대 돌파": detect_supply_zone,
}


def _valid_trigger(t) -> bool:
    """트리거 가격이 정상 양수인지 확인 (0·NaN·inf·음수 제외)."""
    try:
        return bool(np.isfinite(t)) and float(t) > 0
    except (TypeError, ValueError):
        return False


def run_all(df: pd.DataFrame, enabled: list[str] | None = None, **params) -> list[dict]:
    """선택된 패턴 전부 탐지해 occurrence 목록 반환. (패턴 하나가 오류나도 전체는 진행)

    트리거가 비정상(0·NaN·음수)인 발생은 제외한다. 액면분할·거래정지 등으로
    고가가 0/결측인 구간에서 생기는 엉뚱한 트리거선·행을 걸러낸다.
    """
    enabled = enabled or list(DETECTORS.keys())
    results = []
    for name in enabled:
        fn = DETECTORS.get(name)
        if fn is None:
            continue
        try:
            results += [r for r in fn(df, **params) if _valid_trigger(r.get("trigger"))]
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
