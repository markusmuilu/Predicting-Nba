@echo off
rem NBA predictions (every 15 minutes) and Finnish ratings (with --finland). See research/daily_job.py.
cd /d "%~dp0"
".venv\Scripts\python.exe" -m research.daily_job %* >> "data\live\daily_job.log" 2>&1
