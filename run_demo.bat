@echo off
REM UNICANCER AI: start the demo app, then open http://127.0.0.1:8765
cd /d "%~dp0"
if not exist .venv (
  echo First run: creating a virtual environment and installing packages. This takes 5-10 minutes.
  python -m venv .venv
  .venv\Scripts\python -m pip install --upgrade pip
  .venv\Scripts\python -m pip install -r requirements.txt
)
start "" http://127.0.0.1:8765
.venv\Scripts\python -m uvicorn --app-dir app server:app --port 8765
pause
