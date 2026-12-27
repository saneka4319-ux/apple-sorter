@echo off
cd /d D:\apple-sorter
set APPLE_SMALL_MAX_PX=180
set APPLE_MEDIUM_MAX_PX=260
start "" http://127.0.0.1:8000/
.\.venv\Scripts\uvicorn.exe backend.app:app --reload
pause