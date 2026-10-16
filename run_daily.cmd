@echo off
rem Daily NBA and Finnish predictions for the portfolio. Scheduled at 18:00 and 00:30 Finnish time.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m research.daily_job >> "data\live\daily_job.log" 2>&1
