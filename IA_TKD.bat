@echo off
rem Lanzador de la aplicacion. Doble clic y listo.
rem pythonw no abre ventana de consola; si algo falla queda en error.log
cd /d "%~dp0"
start "" ".venv\Scripts\pythonw.exe" app.py %*
