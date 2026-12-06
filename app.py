"""
차트보이 차트분석 앱 (Streamlit)

종목명/코드를 넣으면 국내 시세를 받아 차트보이TV 교육영상에서 학습한
매매 패턴(양양음, 이평선 3선 돌파, 하락 3묶음, 바닥 빵빵빵, 총쏘는 모양)을 자동 탐지한다.

실행:  streamlit run app.py
"""
from __future__ import annotations
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import patterns as P

st.set_page_config(page_title="차트보이 차트분석", page_icon="📈", layout="wide")

MA_COLORS = {"MA5": "#8e44ad", "MA10": "#2e86de", "MA20": "#f1c40f",
             "MA60": "#27ae60", "MA120": "#e67e22", "MA240": "#2c3e50"}


@st.cache_data(ttl=3600, show_spinner=False)
def _listing():
    return D.get_krx_listing()


@st.cache_data(ttl=1800, show_spinner=False)
def _ohlc(code: str, start: str):
    return D.fetch_ohlc(code, start)


def make_chart(df: pd.DataFrame, title: str, occ_latest: dict, show_mas) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="가격", increasing_line_color="#e74c3c", decreasing_line_color="#3498db",
    ))
    for ma in show_mas:
        if ma in df.columns:
            fig.add_trace(go.Scatter(
                x=df.index, y=df[ma], mode="lines", name=ma,
                line=dict(width=1.2, color=MA_COLORS.get(ma, "#888")),
            ))
    # 패턴 표시: 트리거 라인 + 발생 캔들 마커
    for occ in occ_latest.values():
        trig = occ["trigger"]
        fig.add_hline(y=trig, line=dict(color="#16a085", width=1, dash="dot"),
                      annotation_text=f"{occ['pattern']} 트리거 {trig:,.0f}",
                      annotation_position="top left")
        for d in occ["mark_idx"]:
            if d in df.index:
                row = df.loc[d]
                fig.add_annotation(x=d, y=row["High"], text="▲", showarrow=False,
                                   yshift=12, font=dict(color="#16a085", size=14))
    fig.update_layout(
        title=title, height=520, xaxis_rangeslider_visible=False,
        margin=dict(l=10, r=10, t=40, b=10), legend=dict(orientation="h", y=1.02),
        hovermode="x unified",
    )
    return fig


# ===========================================================================
# 사이드바 — 입력
# ===========================================================================
st.sidebar.header("🔎 분석 설정")
query = st.sidebar.text_input("종목명 또는 코드", value="", placeholder="예: 삼성전자 / 005930")
start = st.sidebar.date_input("조회 시작일", value=pd.Timestamp("2018-01-01")).strftime("%Y-%m-%d")

timeframes = st.sidebar.multiselect(
    "시간프레임", D.AVAILABLE_TIMEFRAMES, default=["일봉", "주봉", "월봉"])
enabled = st.sidebar.multiselect(
    "탐지 패턴", list(P.DETECTORS.keys()), default=list(P.DETECTORS.keys()))

st.sidebar.markdown("##### 고급 파라미터")
ma5_tol = st.sidebar.slider("양양음: 5선 허용오차(%)", 0.0, 5.0, 1.0, 0.5) / 100
pivot_n = st.sidebar.slider("이평선돌파: 언덕 탐지 민감도(좌우 봉)", 1, 7, 3)
far_ratio = st.sidebar.slider("이평선돌파: 언덕 과대거리 배수", 1.1, 3.0, 1.5, 0.1)
with st.sidebar.expander("신규 패턴 파라미터"):
    bbb_drop_min = st.slider("빵빵빵: 선행 하락률(%)", 20, 70, 40, 5) / 100
    doji_body_ratio = st.slider("총쏘는: 도지 몸통비율 상한", 0.02, 0.30, 0.10, 0.01)
    bull_min_body_ratio = st.slider("총쏘는: 양봉 장대성 하한", 0.30, 0.80, 0.50, 0.05)
    require_descending = st.checkbox("하락3묶음: 계단식(저점 하락) 강제", True)
show_mas = st.sidebar.multiselect("차트 이평선", list(MA_COLORS.keys()),
                                  default=["MA5", "MA10", "MA20"])
run = st.sidebar.button("📊 분석하기", type="primary", use_container_width=True)

# ===========================================================================
# 본문
# ===========================================================================
st.title("📈 차트보이 차트분석 앱")
st.caption("차트보이TV 교육영상 학습 기반 · 패턴 12종 (매수 10 · 매도 1 · 양방향 1)")

with st.expander("ℹ️ 이 앱이 보는 패턴 (요약)", expanded=False):
    st.markdown("""
**캔들 조합**
- **양양음**: 음봉→양봉→(5선 돌파)양봉→(5선 유지)음봉. **두 번째 양봉 고점 돌파 시 매수.**
- **또로록**: 긴 양봉 1개 + 음봉 3개 계단 하락. **기준 양봉 고가 돌파 시 매수.**
- **바닥 빵빵빵**: 대폭 하락 후 바닥 양봉 3연속. **세 양봉 고점 돌파 시 매수(월/주봉).**
- **총쏘는 모양**: 고점 (장대)양봉→도지→결정캔들. **양봉 종가 이탈 시 🔻매도 / 도지 고점 돌파 시 매수.**

**저항·언덕 돌파**
- **이평선 3선 돌파**: 양봉 몸통이 5·10·20선 관통 → 직전 언덕 돌파 시 매수.
- **언덕 돌파**: 직전 스윙 고점(언덕) 돌파 시 매수.
- **삼봉언덕**: 스윙 고점 3개 덩어리 → 최고봉 돌파 시 매수.
- **가운데자리 돌파**: 거의 같은 고점 2개(수평저항) 돌파 시 매수.
- **매물대 돌파**: 가격대별 최대 누적물량(POC) 상단 돌파 시 매수(월봉 권장).

**바닥·추세**
- **하락 3묶음**: 고점 이후 음봉 덩어리 3묶음 → 직전 언덕 돌파 시 매수.
- **쌍바닥**: 두 저점(W) + 넥라인 돌파 시 매수(주봉 120선·일봉 240선 필터).
- **컵위드핸들**: 둥근 바닥(컵)+짧은 핸들 → 넥라인 통으로 돌파 시 매수.

공통: 추세 역행 금지 · 선취매 금지 · 전 시간프레임 적용 · 몸통(시가~종가) 기준.
""")

if not run:
    st.info("왼쪽에서 종목명(또는 6자리 코드)을 입력하고 **분석하기**를 누르세요.")
    st.stop()

if not query.strip():
    st.warning("종목명 또는 코드를 입력하세요.")
    st.stop()

# 종목 해석
try:
    listing = _listing()
except Exception as e:
    st.error(f"상장목록 로딩 실패: {e}")
    st.stop()

resolved = D.resolve_ticker(query, listing)
if resolved is None:
    st.error("종목을 찾지 못했습니다. 아래 후보 중에서 다시 입력해 보세요.")
    st.dataframe(D.search_candidates(query, listing), use_container_width=True)
    st.stop()

code, name = resolved
st.subheader(f"{name}  ·  {code}")

try:
    daily = _ohlc(code, start)
except Exception as e:
    st.error(f"시세 수집 실패: {e}")
    st.stop()

if daily.empty:
    st.error("시세 데이터가 비었습니다. 코드/기간을 확인하세요.")
    st.stop()

# ---- 전체 요약 테이블 ----
# 시간프레임별 "최근성" 창(이 봉수 이내 발생이면 현재 유효 신호로 간주)
RECENCY = {"일봉": 15, "주봉": 8, "월봉": 4, "연봉": 2}

summary_rows = []
tf_results = {}
for tf in timeframes:
    tdf = D.resample_ohlc(daily, tf)
    tdf = D.add_moving_averages(tdf)
    occ = P.run_all(tdf, enabled=enabled, ma5_tol=ma5_tol, pivot_n=pivot_n,
                    far_ratio=far_ratio, bbb_drop_min=bbb_drop_min,
                    doji_body_ratio=doji_body_ratio, bull_min_body_ratio=bull_min_body_ratio,
                    require_descending=require_descending, timeframe=tf)
    latest = P.latest_per_pattern(occ)
    tf_results[tf] = (tdf, occ, latest)
    n = len(tdf)
    win = RECENCY.get(tf, 10)
    for pat, o in latest.items():
        try:
            bars_ago = n - 1 - tdf.index.get_loc(o["date"])
        except Exception:
            bars_ago = None
        recent = bars_ago is not None and bars_ago <= win
        summary_rows.append({
            "시간프레임": tf, "패턴": pat, "상태": o["status_kr"],
            "현재성": "🔥 최근" if recent else "과거",
            "경과": f"{bars_ago}봉 전" if bars_ago is not None else "-",
            "발생일": o["date"].date(), "트리거가": f"{o['trigger']:,.0f}",
            "설명": o["note"],
            "_status": o["status"], "_recent": recent,
            "_bars": bars_ago if bars_ago is not None else 10**9,
        })


def _show(rows, cols=("시간프레임", "패턴", "경과", "트리거가", "설명")):
    df_ = pd.DataFrame(rows)[list(cols)]
    st.dataframe(df_, use_container_width=True, hide_index=True)


# ===========================================================================
# 🎯 지금 주목할 신호 (최근성 기반)
# ===========================================================================
st.markdown("### 🎯 지금 주목할 신호")
st.caption(f"최근성 기준 — 일봉 {RECENCY['일봉']}봉 · 주봉 {RECENCY['주봉']}봉 · "
           f"월봉 {RECENCY['월봉']}봉 · 연봉 {RECENCY['연봉']}봉 이내 발생")

act = [r for r in summary_rows if r["_recent"]]
buy_wait = sorted([r for r in act if r["_status"] in ("FORMING", "WAIT")], key=lambda r: r["_bars"])
buy_recent = sorted([r for r in act if r["_status"] == "BUY"], key=lambda r: r["_bars"])
sell_recent = sorted([r for r in act if r["_status"] in ("SELL", "WARN")], key=lambda r: r["_bars"])

if buy_wait:
    st.success(f"🟡 매수 대기 — 관심종목 후보 {len(buy_wait)}건 "
               "(아직 트리거 **미돌파** · 지금 담아두고 돌파 시 진입)")
    _show(buy_wait)
if buy_recent:
    st.info(f"🟢 최근 매수 트리거 돌파 {len(buy_recent)}건 "
            "(이미 돌파 — 진입 타이밍이 지났을 수 있음, 눌림 확인)")
    _show(buy_recent)
if sell_recent:
    st.error(f"🔻 매도·경고 {len(sell_recent)}건 (보유 중이면 주시)")
    _show(sell_recent)
if not act:
    st.info("최근 구간에 새로 주목할 신호가 없습니다. 아래 '전체 종합 진단'에서 과거 이력을 확인하세요.")

# ---- 전체 종합 진단 (접이식) ----
with st.expander(f"📋 전체 종합 진단 — 패턴별 최근 발생 ({len(summary_rows)}건)", expanded=False):
    if summary_rows:
        order = {"BUY": 0, "SELL": 1, "WARN": 2, "FORMING": 3, "WAIT": 4, "INVALID": 5}
        rows = sorted(summary_rows,
                      key=lambda r: (not r["_recent"], order.get(r["_status"], 9), r["_bars"]))
        sdf = pd.DataFrame(rows)[["시간프레임", "패턴", "상태", "현재성", "경과",
                                  "발생일", "트리거가", "설명"]]
        st.dataframe(sdf, use_container_width=True, hide_index=True)
        st.caption("※ 전체 행은 '패턴별 가장 최근 발생' 1건씩입니다. '과거'로 표시된 🟢는 "
                   "예전에 트리거를 돌파했던 이력(지금 매수신호 아님)입니다.")
    else:
        st.info("선택한 시간프레임에서 탐지된 패턴이 없습니다.")

# ---- 시간프레임별 차트 ----
st.markdown("### 🕯️ 시간프레임별 차트")
tabs = st.tabs(timeframes)
for tab, tf in zip(tabs, timeframes):
    with tab:
        tdf, occ, latest = tf_results[tf]
        if latest:
            cols = st.columns(len(latest))
            for col, (pat, o) in zip(cols, latest.items()):
                col.metric(f"{pat}", o["status_kr"].split(" ", 1)[1].split(" (")[0],
                           help=o["note"])
        fig = make_chart(tdf.tail(180), f"{name} {tf}", latest, show_mas)
        st.plotly_chart(fig, use_container_width=True)
        if occ:
            with st.expander(f"{tf} — 과거 패턴 발생 이력 ({len(occ)}건)"):
                hist = pd.DataFrame([{
                    "날짜": o["date"].date(), "패턴": o["pattern"],
                    "상태": o["status_kr"], "트리거가": f"{o['trigger']:,.0f}",
                } for o in occ])
                st.dataframe(hist, use_container_width=True, hide_index=True)

st.divider()
st.caption("⚠️ 본 앱은 차트보이TV 영상 내용을 학습·정리한 정보 제공용이며 투자 권유가 아닙니다. "
           "패턴 사례는 생존편향 가능성이 있으니 반드시 본인 판단과 백테스트 후 투자하세요.")
