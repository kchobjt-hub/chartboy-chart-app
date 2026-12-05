@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================
echo   차트보이 차트분석 앱 실행
echo ============================================
echo 브라우저가 자동으로 열립니다. 종료하려면 이 창에서 Ctrl+C.
echo.
python -m streamlit run app.py
pause
