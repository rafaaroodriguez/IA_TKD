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
           "session", "ficha", "visor", "panel", "live_capture", "analyze_tul",
           "diagnosticar", "rebuild_references", "recalcular", "demo_casos", "app"]

# Los que se ejecutan desde la linea de comandos: --help tiene que responder
COMANDOS = ["analyze_tul", "diagnosticar", "rebuild_references", "recalcular",
            "demo_casos", "panel", "live_capture", "app", "visor"]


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


def test_la_ficha_no_lleva_datos_del_cuerpo():
    """
    La ficha anonima no puede contener nada que describa el cuerpo del alumno.

    Es la razon de ser del formato: se guardan las DIRECCIONES de los huesos,
    que son la tecnica, y se tiran las LONGITUDES, que son la persona. Si algun
    dia se cuela un centimetraje o una coordenada absoluta, esta prueba avisa.
    """
    import json
    import numpy as np

    import ficha
    from pose_utils import PoseSequence

    rng = np.random.default_rng(0)
    n, k = 40, 19
    seq = PoseSequence(rng.normal(0, .3, (n, k, 3)), rng.random((n, k, 2)),
                       np.arange(n) / 30.0, np.ones((n, k)))

    crudo = json.dumps(ficha.construir(seq))
    for prohibido in ("_cm", "world", "xy", "estatura", "escala"):
        assert prohibido not in crudo, "la ficha contiene %r" % prohibido

    # y las direcciones tienen que ser unitarias: si no, llevan tamano dentro
    d = np.asarray(ficha.construir(seq)["direcciones"])
    normas = np.linalg.norm(d, axis=2)
    assert np.allclose(normas, 1.0, atol=2e-3), "las direcciones no son unitarias"


def test_la_ficha_conserva_los_angulos():
    """
    Reconstruir con longitudes de muneco tiene que dar los mismos angulos.
    Es lo que garantiza que se conserva la tecnica y solo se pierde el cuerpo.
    """
    import numpy as np

    import catalog
    import features as F
    import ficha

    tecnicas = [t for t in catalog.cargar_catalogo() if t.lista_para_evaluar]
    if not tecnicas:
        pytest.skip("No hay referencias generadas")

    seq = tecnicas[0].cargar_referencia()
    puntos, orden = ficha.reconstruir(ficha.construir(seq))
    i = {n: j for j, n in enumerate(orden)}

    def angulo(p, q, r, pts, idx):
        ba = pts[:, idx[p]] - pts[:, idx[q]]
        bc = pts[:, idx[r]] - pts[:, idx[q]]
        cos = np.sum(ba * bc, axis=1) / np.maximum(
            np.linalg.norm(ba, axis=1) * np.linalg.norm(bc, axis=1), 1e-9)
        return np.degrees(np.arccos(np.clip(cos, -1, 1)))

    original = F.joint_angles(seq.world)[:, F.ANGLE_NAMES.index("codo_der")]
    recon = angulo("right_shoulder", "right_elbow", "right_wrist", puntos, i)

    assert abs(np.nanmedian(original) - np.nanmedian(recon)) < 1.0


def test_listar_no_confunde_fichas_con_sesiones(tmp_path):
    """
    Las fichas anonimas se llaman `.ficha.json` y encajan con `*.json`.

    Si se cuelan en el listado, cada sesion se cuenta dos veces y aparece un
    alumno fantasma llamado "Sin nombre", porque la ficha no lleva el nombre.
    Paso de verdad: el panel decia 24 sesiones y 4 alumnos donde habia 12 y 3.
    """
    import json

    import session

    d = tmp_path / "Sesiones"
    d.mkdir()
    (d / "Rafa_tecnica_20260101_000000.json").write_text(
        json.dumps({"alumno": "Rafa", "tecnica": "t", "nota_10": 8.0}), encoding="utf-8")
    (d / "Rafa_tecnica_20260101_000000.ficha.json").write_text(
        json.dumps({"formato": 1, "direcciones": []}), encoding="utf-8")

    encontradas = session.listar(str(d))
    assert len(encontradas) == 1, "se ha colado la ficha: %d entradas" % len(encontradas)
    assert encontradas[0]["alumno"] == "Rafa"
