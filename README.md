# 📈 차트보이 차트분석 앱

종목명/코드를 넣으면 국내 주식 시세를 받아 **차트보이TV 교육영상 기반 매매 패턴**을 자동 탐지하는 Streamlit 웹앱입니다.

## 탐지 패턴
- **양양음** — 음봉→양봉→(5선 돌파)양봉→(5선 유지)음봉, 두 번째 양봉 고점 돌파 시 매수
- **이평선 3선 돌파** — 양봉 몸통이 5·10·20선 관통, 직전 언덕 돌파 시 매수
- **하락 3묶음** — 고점 이후 음봉 덩어리 3묶음, 언덕 돌파 시 매수
- **바닥 빵빵빵** — 대폭 하락 후 바닥 양봉 3연속, 고점 돌파 시 매수(월/주봉)
- **총쏘는 모양** — 고점 양봉+도지+결정캔들, 양봉종가 이탈 시 🔻매도 / 도지고점 돌파 시 매수

## 로컬 실행
```bash
pip install -r requirements.txt
streamlit run app.py
```
브라우저에서 http://localhost:8501 접속.

## 🌐 공유 URL로 배포 (Streamlit Community Cloud · 무료)

1. 이 폴더를 GitHub **공개 저장소**로 올립니다(아래 "GitHub 올리기" 참고).
2. https://share.streamlit.io 접속 → GitHub 로그인.
3. **Create app → Deploy a public app from GitHub** 선택.
4. Repository = 방금 올린 저장소, Branch = `main`, **Main file path = `app.py`**.
5. **Deploy** 클릭 → 수 분 후 `https://<이름>.streamlit.app` 공유 링크 생성.

> 코드를 수정해 GitHub에 push하면 배포 앱이 **자동 갱신**됩니다.

### GitHub 올리기 (최초 1회)
로컬에 이미 git 커밋이 되어 있습니다. GitHub에서 **빈 저장소**(README 체크 해제)를 만든 뒤, 그 저장소 주소로:
```bash
git remote add origin https://github.com/<your-id>/<repo>.git
git branch -M main
git push -u origin main
```

## 구성
| 파일 | 역할 |
|---|---|
| `app.py` | Streamlit 화면 |
| `data.py` | 시세 수집·종목검색·리샘플링·이동평균 (FinanceDataReader) |
| `patterns.py` | 패턴 탐지 엔진 |
| `지식베이스/패턴라이브러리.md` | 학습한 패턴 사양 |

## ⚠️ 면책
차트보이TV 영상 내용을 정보 정리·학습 목적으로 구조화한 것이며, **투자 권유가 아닙니다.** 영상 사례는 생존편향 가능성이 있으니 본인 판단·백테스트 후 투자하세요. 시세는 FinanceDataReader(네이버/KRX 공개데이터) 기준이며 실시간이 아닐 수 있습니다.
