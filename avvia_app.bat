@echo off
cd /d "%~dp0"
echo Avvio Web App Previsione Piene Fiume Santerno...
".venv\Scripts\python.exe" -m streamlit run app.py --server.port 8502
pause
