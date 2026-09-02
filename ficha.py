"""
ficha.py
Representacion anonima de una tecnica.

La idea es separar dos cosas que en la nube de puntos van pegadas:

    la DIRECCION de cada hueso  ->  es la tecnica
    la LONGITUD  de cada hueso  ->  es la persona

Guardando solo las direcciones se conserva el movimiento entero -- los angulos
articulares salen identicos, comprobado -- y se tira la estatura, las
proporciones y el tamano. Al dibujarla se aplican longitudes de un muneco
estandar, asi que el alumno ve su tecnica sobre una figura que no es su cuerpo.

Que se guarda y que no:

    SI   direcciones de hueso, medidas relativas al ancho de hombros,
         nota, errores, duracion
    NO   coordenadas absolutas, longitudes de hueso, estatura, centimetros,
         coordenadas de imagen, nada del video

Aviso honesto: esto es dato PSEUDONIMIZADO, no anonimo. La forma de moverse
sigue siendo un rasgo personal, y una ficha asociada a un nombre sigue siendo
dato personal. Lo que si es cierto es que es mucho menos sensible que el
esqueleto completo, y muchisimo menos que el video.
"""

import json
import os

import numpy as np

import features as F
from pose_utils import IDX

FORMATO = 1

# Cadena de huesos, de la cadera hacia fuera. El orden importa: al reconstruir
# se recorre en este orden, asi que el padre tiene que ir siempre antes.
HUESOS = [
    ("hip_c", "shoulder_c"),
    ("shoulder_c", "nose"),
    ("shoulder_c", "left_shoulder"), ("shoulder_c", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("hip_c", "left_hip"), ("hip_c", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("left_ankle", "left_foot_index"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("right_ankle", "right_foot_index"),
]

# Longitudes del muneco, en anchos de hombro. Son las MISMAS para todo el
# mundo: es lo que hace que la figura no sea el cuerpo de nadie.
MUNECO = {
    ("hip_c", "shoulder_c"): 1.40,
    ("shoulder_c", "nose"): 0.55,
    ("shoulder_c", "left_shoulder"): 0.50, ("shoulder_c", "right_shoulder"): 0.50,
    ("left_shoulder", "left_elbow"): 0.60, ("left_elbow", "left_wrist"): 0.58,
    ("right_shoulder", "right_elbow"): 0.60, ("right_elbow", "right_wrist"): 0.58,
    ("hip_c", "left_hip"): 0.32, ("hip_c", "right_hip"): 0.32,
    ("left_hip", "left_knee"): 0.95, ("left_knee", "left_ankle"): 0.92,
    ("left_ankle", "left_foot_index"): 0.30,
    ("right_hip", "right_knee"): 0.95, ("right_knee", "right_ankle"): 0.92,
    ("right_ankle", "right_foot_index"): 0.30,
}

# Medidas que se conservan: todas relativas al ancho de hombros, o sea sin
# tamano corporal. Las versiones en centimetros se quedan fuera a proposito,
# porque para pasarlas a centimetros hace falta saber lo ancho que es el chaval.
MEDIDAS_ANONIMAS = (
    "brazo_ejecutor", "altura_tecnica", "altura_tecnica_ratio",
    "apertura_lateral_hombros", "separacion_pies_hombros",
    "postura_fondo_hombros", "onda_amplitud_hombros", "duracion_s",
)


def _punto(canon, nombre):
    """Posicion de un punto del esqueleto, incluidos los virtuales."""
    n = len(canon)
    if nombre == "hip_c":
        return np.zeros((n, 3))
    if nombre == "shoulder_c":
        return (canon[:, IDX["left_shoulder"]] + canon[:, IDX["right_shoulder"]]) / 2.0
    return canon[:, IDX[nombre]]


def _recortar_al_tramo_evaluado(seq, resultado):
    """
    Se queda con el tramo que el motor ha evaluado.

    Sin esto la ficha guarda la grabacion entera: 783 fotogramas y 253 KB para
    una tecnica de 2.5 segundos, con el alumno de pie casi todo el rato. Lo que
    hay que ensenarle es su tecnica, no la espera.
    """
    if not resultado:
        return seq
    tramo = (resultado.get("diagnostico") or {}).get("segmento_evaluado")
    if not tramo:
        return seq

    dentro = np.where((seq.t >= tramo[0]) & (seq.t <= tramo[1]))[0]
    if len(dentro) < 5:
        return seq
    return seq.slice(slice(int(dentro[0]), int(dentro[-1]) + 1))


def construir(seq, resultado=None, fps=25.0):
    """
    De una PoseSequence a una ficha anonima.

    `resultado` es la salida de score_technique, opcional: si se pasa, se
    guardan tambien la nota y los errores, y la ficha se recorta al tramo que
    de verdad se ha evaluado.
    """
    seq = _recortar_al_tramo_evaluado(seq, resultado)
    if len(seq) > 1:
        paso = float(np.median(np.diff(seq.t)))
        if paso > 1e-6:
            fps = 1.0 / paso

    canon, _escala = F.canonical_frame(seq.world)

    direcciones = []
    for a, b in HUESOS:
        v = _punto(canon, b) - _punto(canon, a)
        largo = np.linalg.norm(v, axis=1, keepdims=True)
        direcciones.append(v / np.maximum(largo, 1e-8))   # <- aqui se tira el tamano
    direcciones = np.stack(direcciones, axis=1)

    ficha = {
        "formato": FORMATO,
        "fps": round(float(fps), 2),
        "n_frames": int(len(seq)),
        "huesos": ["%s>%s" % (a, b) for a, b in HUESOS],
        "direcciones": np.round(direcciones, 3).tolist(),
    }

    if resultado:
        ficha["nota_10"] = resultado.get("nota_10")
        ficha["desglose"] = resultado.get("desglose")
        ficha["errores"] = resultado.get("errores", [])
        medidas = resultado.get("metricas", {})
        ficha["medidas"] = {k: medidas[k] for k in MEDIDAS_ANONIMAS if k in medidas}

    return ficha


def guardar(ficha, ruta):
    os.makedirs(os.path.dirname(ruta) or ".", exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(ficha, f, ensure_ascii=False, separators=(",", ":"))
    return ruta


def cargar(ruta):
    with open(ruta, encoding="utf-8") as f:
        return json.load(f)


def reconstruir(ficha):
    """
    Ficha -> posiciones del muneco, (n_frames, n_puntos, 3).

    Devuelve tambien el orden de los puntos. Las longitudes son las del muneco
    estandar, no las de nadie.
    """
    direcciones = np.asarray(ficha["direcciones"], dtype=np.float64)
    n = len(direcciones)

    puntos = {"hip_c": np.zeros((n, 3))}
    for i, clave in enumerate(ficha["huesos"]):
        a, b = clave.split(">")
        largo = MUNECO[(a, b)]
        puntos[b] = puntos[a] + direcciones[:, i, :] * largo

    orden = list(puntos.keys())
    return np.stack([puntos[k] for k in orden], axis=1), orden


def dimensiones(ficha):
    """Cuanto ocupa la ficha y que se ha descartado. Para poder explicarlo."""
    direcciones = np.asarray(ficha["direcciones"])
    return {
        "frames": int(direcciones.shape[0]),
        "huesos": int(direcciones.shape[1]),
        "kb": round(len(json.dumps(ficha)) / 1024, 1),
    }
