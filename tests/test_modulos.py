"""
test_modulos.py
Comprueba que TODOS los modulos se importan y que sus comandos arrancan.

Existe por un fallo real: una sustitucion automatica dejo un `\\n` literal en
medio de una linea de `live_capture.py`, que es un error de sintaxis. Las 14
pruebas del motor siguieron en verde porque ninguna importaba los modulos de
interfaz, asi que el fichero estuvo roto sin que saltara nada. Un banco de
pruebas que no toca la mitad del proyecto no protege esa mitad.
"""

import importlib
import os
import subprocess
import sys

import pytest

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RAIZ)

MODULOS = ["silencio", "pose_utils", "features", "scoring", "catalog",
           "session", "panel", "live_capture", "analyze_tul", "diagnosticar",
           "rebuild_references", "recalcular", "demo_casos", "app"]

# Los que se ejecutan desde la linea de comandos: --help tiene que responder
COMANDOS = ["analyze_tul", "diagnosticar", "rebuild_references", "recalcular",
            "demo_casos", "panel", "live_capture", "app"]


@pytest.mark.parametrize("nombre", MODULOS)
def test_el_modulo_se_importa(nombre):
    """Sintaxis correcta e imports resueltos."""
    importlib.import_module(nombre)


@pytest.mark.parametrize("nombre", COMANDOS)
def test_el_comando_arranca(nombre):
    """
    `--help` tiene que salir en 0. Es barato y detecta lo que un import no ve:
    errores al construir el parser de argumentos o en el codigo de arranque.
    """
    r = subprocess.run([sys.executable, os.path.join(RAIZ, nombre + ".py"), "--help"],
                       capture_output=True, text=True, timeout=120, cwd=RAIZ)
    assert r.returncode == 0, "%s.py --help fallo:\n%s" % (nombre, r.stderr[-800:])
    assert "usage" in r.stdout.lower() or "uso" in r.stdout.lower()
