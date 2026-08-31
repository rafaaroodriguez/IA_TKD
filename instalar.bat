@echo off
rem Instalacion en un ordenador nuevo. Doble clic y esperar.
cd /d "%~dp0"

echo.
echo === 1/3  Entorno con Python 3.12 ===
py -3.12 -m venv .venv || goto sinpython

echo.
echo === 2/3  Dependencias (tarda un par de minutos) ===
".venv\Scripts\python.exe" -m pip install --upgrade pip --quiet
".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error

echo.
echo === 3/3  Generando los patrones de referencia ===
rem Los .npz no viajan en el repositorio: hay que generarlos aqui.
rem Los recortes de cada video estan en su recorte.json, asi que salen igual
rem que en el ordenador de origen.
".venv\Scripts\python.exe" rebuild_references.py || goto error

echo.
echo ================================================
echo  Listo. Abre IA_TKD.bat para usar la aplicacion.
echo ================================================
pause
exit /b 0

:sinpython
echo.
echo ERROR: hace falta Python 3.12 (mediapipe no funciona en 3.13 ni 3.14).
echo Descargalo de python.org y marca "Add python.exe to PATH".
pause
exit /b 1

:error
echo.
echo ERROR durante la instalacion. Revisa los mensajes de arriba.
pause
exit /b 1
