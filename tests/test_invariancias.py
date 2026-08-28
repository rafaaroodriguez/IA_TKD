"""
test_invariancias.py
Banco de pruebas del motor de nota.

Cada prueba aplica una perturbacion a una ejecucion de referencia y comprueba
que la nota reacciona como debe. Es lo que destapo que el motor anterior no
discriminaba: daba 28.6 al ruido aleatorio, 34.1 a una tecnica distinta y 98.1
a la misma tecnica hecha con el brazo cambiado, mientras las ejecuciones reales
sacaban entre 23 y 49.

Las perturbaciones "neutras" (mismo movimiento, distinta camara o distintos
fps) deben conservar la nota. Las que si son un error deben hundirla.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pose_utils import IDX, KEYPOINT_NAMES, PoseSequence  # noqa: E402
from scoring import estimate_tolerance, score_technique  # noqa: E402

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REF_TECNICA = os.path.join(
    RAIZ, "Videos", "tecnica", "Makgi",
    "Gunnun So Bakat Palmok Nopunde Baro Yop Makgi", "reference_pose.npz")
REF_OTRA = os.path.join(
    RAIZ, "Videos", "tul", "Chon-Ji", "reference_pose.npz")

pytestmark = pytest.mark.skipif(
    not os.path.exists(REF_TECNICA),
    reason="Faltan las referencias. Genera con: python rebuild_references.py")


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

@pytest.fixture(scope="session")
def referencia():
    return PoseSequence.load(REF_TECNICA)


@pytest.fixture(scope="session")
def tolerancia(referencia):
    # Se estima una sola vez: es cara y no depende del caso de prueba.
    return estimate_tolerance(referencia)


def nota(alumno, referencia, tolerancia):
    return score_technique(alumno, referencia, tolerance=tolerancia)["nota_final"]


def _permutacion_izq_der():
    """Indices que intercambian cada punto izquierdo con su equivalente derecho."""
    perm = list(range(len(KEYPOINT_NAMES)))
    for i, nombre in enumerate(KEYPOINT_NAMES):
        if nombre.startswith("left_"):
            perm[i] = IDX["right_" + nombre[5:]]
        elif nombre.startswith("right_"):
            perm[i] = IDX["left_" + nombre[6:]]
    return perm


def espejo(seq):
    """
    Refleja la ejecucion: niega el eje izquierda-derecha e intercambia las
    etiquetas de los dos lados. Es literalmente la misma tecnica hecha con el
    brazo contrario.
    """
    s = seq.copy()
    s.world[:, :, 0] *= -1.0
    s.xy[:, :, 0] = 1.0 - s.xy[:, :, 0]
    perm = _permutacion_izq_der()
    s.world = s.world[:, perm]
    s.xy = s.xy[:, perm]
    s.vis = s.vis[:, perm]
    return s


# --------------------------------------------------------------------------
# Perturbaciones neutras: la nota NO debe bajar
# --------------------------------------------------------------------------

def test_identica(referencia, tolerancia):
    """La referencia contra si misma es el techo de la escala."""
    assert nota(referencia, referencia, tolerancia) >= 97


def test_relacion_de_aspecto(referencia, tolerancia):
    """
    Misma pose grabada con una camara de otra relacion de aspecto.
    Era el fallo que costaba 17 puntos: MediaPipe normaliza x por el ancho e y
    por el alto, y las referencias son 16:9 mientras la webcam es 4:3.
    """
    s = referencia.copy()
    s.xy[:, :, 0] = 0.5 + (s.xy[:, :, 0] - 0.5) * (4 / 3) / (16 / 9)
    assert nota(s, referencia, tolerancia) >= 92


def test_mitad_de_fps(referencia, tolerancia):
    """
    Misma ejecucion capturada a la mitad de fps (referencias a 25, camara en
    vivo a 12-15). Costaba 13 puntos por si solo.
    """
    assert nota(referencia.slice(slice(None, None, 2)), referencia, tolerancia) >= 92


def test_practicante_de_otro_tamano(referencia, tolerancia):
    """Un practicante mas alto o mas bajo hace la misma tecnica igual de bien."""
    s = referencia.copy()
    s.world *= 0.85
    assert nota(s, referencia, tolerancia) >= 92


def test_pausa_inicial(referencia, tolerancia):
    """
    Dos segundos parado antes de arrancar. Costaba 20 puntos porque el DTW
    tenia que alinear la pausa contra el movimiento.
    """
    s = referencia.copy()
    n_pausa = int(2.0 * 25)
    dt = float(np.median(np.diff(s.t)))
    s.world = np.concatenate([np.repeat(s.world[:1], n_pausa, axis=0), s.world])
    s.xy = np.concatenate([np.repeat(s.xy[:1], n_pausa, axis=0), s.xy])
    s.vis = np.concatenate([np.repeat(s.vis[:1], n_pausa, axis=0), s.vis])
    s.t = np.arange(len(s.world)) * dt
    assert nota(s, referencia, tolerancia) >= 90


# --------------------------------------------------------------------------
# Errores reales: la nota SI debe hundirse
# --------------------------------------------------------------------------

def test_espejo_brazo_cambiado(referencia, tolerancia):
    """
    La prueba que un sabum-nim hara la primera. El motor anterior daba 98.1 a
    hacer el bloqueo con el brazo equivocado, porque solo comparaba angulos
    articulares y los angulos de una imagen reflejada son identicos.
    """
    r = score_technique(espejo(referencia), referencia, tolerance=tolerancia)
    assert r["nota_final"] <= 40
    assert r["diagnostico"]["espejo"] is True
    assert any("lado cambiado" in e for e in r["errores"])


def test_tecnica_distinta(referencia, tolerancia):
    """Un tul completo no puede aprobar como si fuera un bloqueo suelto."""
    if not os.path.exists(REF_OTRA):
        pytest.skip("Falta la referencia de Chon-Ji")
    otra = PoseSequence.load(REF_OTRA)
    assert nota(otra, referencia, tolerancia) <= 25


def test_ruido_aleatorio(referencia, tolerancia):
    """Datos que ni siquiera son un cuerpo humano. Antes sacaban 28.6."""
    rng = np.random.default_rng(0)
    n = 200
    ruido = PoseSequence(
        world=rng.normal(0.0, 0.4, (n, len(KEYPOINT_NAMES), 3)),
        xy=rng.random((n, len(KEYPOINT_NAMES), 2)),
        t=np.arange(n) / 25.0,
        vis=np.ones((n, len(KEYPOINT_NAMES))),
    )
    assert nota(ruido, referencia, tolerancia) <= 10
