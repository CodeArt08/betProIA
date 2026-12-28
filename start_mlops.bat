@echo off
set "PYTHON_CMD=python"
if exist "%~dp0.venv\Scripts\python.exe" set "PYTHON_CMD=%~dp0.venv\Scripts\python.exe"
if exist "D:\dev-tools\betpro-venv\Scripts\python.exe" set "PYTHON_CMD=D:\dev-tools\betpro-venv\Scripts\python.exe"

echo Demarrage de MLflow UI (port 5000)...
start "BetPro MLflow" cmd /c "cd /d %~dp0 && ""%PYTHON_CMD%"" -m mlflow ui --backend-store-uri file:./mlruns --port 5000"

timeout /t 2 /nobreak > nul

echo Demarrage de l'API FastAPI (port 8000)...
start "BetPro Backend" cmd /c "cd /d %~dp0backend && ""%PYTHON_CMD%"" -m uvicorn app.main:app --reload --port 8000"

timeout /t 3 /nobreak > nul

echo Demarrage du dashboard React (port 3000)...
start "BetPro Frontend" cmd /c "cd /d %~dp0frontend && npm run dev"

echo.
echo Dashboard : http://localhost:3000
echo MLOps     : http://localhost:3000/mlops
echo API Docs  : http://localhost:8000/docs
echo Metriques : http://localhost:8000/metrics
echo Drift     : http://localhost:8000/api/mlops/monitoring/report
echo MLflow    : http://localhost:5000
echo.
pause
