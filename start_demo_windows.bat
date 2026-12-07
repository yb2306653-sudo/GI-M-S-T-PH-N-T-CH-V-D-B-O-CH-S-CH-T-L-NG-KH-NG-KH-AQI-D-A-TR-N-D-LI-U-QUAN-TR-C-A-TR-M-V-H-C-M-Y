@echo off
chcp 65001 >nul
cd /d "%~dp0"
if not exist "results\hourly.csv" (
  echo CHUA CO DU LIEU XU LY. CAN CHAY CAC BUOC 1..5 TRONG 00_BAT_DAU_O_DAY.md
  pause
  exit /b 1
)
if not exist "results\predictions.csv" (
  echo CHUA CO DU BAO. CAN CHAY BUOC 5 TRUOC KHI MO DEMO.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo Chua co moi truong .venv trong thu muc. Xem 00_BAT_DAU_O_DAY.md
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m streamlit run app.py
pause
