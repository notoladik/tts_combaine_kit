@echo off
chcp 65001 >nul
cd /d "%~dp0"
set PYTHONIOENCODING=utf-8
if exist "C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe" (
    "C:\Users\oladik\AppData\Local\Programs\Python\Python310\python.exe" pc_tools\pc_gui.py
) else (
    python pc_tools\pc_gui.py
)
pause
