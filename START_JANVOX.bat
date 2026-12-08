@echo off
title JANVOX AI - SheInnovates
cd /d "%~dp0"

echo Starting Backend...
start "JANVOX Backend" powershell -NoExit -Command "Set-Location -LiteralPath 'C:\Users\Niharika Dhote\Documents\JANVOX-AI'; .\.venv\Scripts\python.exe -m uvicorn backend.main:app --reload --host 127.0.0.1 --port 8000"

timeout /t 5 /nobreak >nul

echo Starting Frontend...
start "JANVOX Frontend" powershell -NoExit -Command "Set-Location -LiteralPath 'C:\Users\Niharika Dhote\Documents\JANVOX-AI\frontend'; npm run dev"

timeout /t 8 /nobreak >nul
start "" "http://localhost:5173/"

echo JANVOX AI Started!