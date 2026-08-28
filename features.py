"""
features.py
Convierte una PoseSequence en las magnitudes que de verdad se evaluan en
taekwondo, y en un vector de caracteristicas apto para comparar dos
ejecuciones.

La pieza central es el marco canonico del tronco: cada punto se expresa en una
base ligada al cuerpo (derecha / arriba / adelante, con origen en la cadera) y
se escala por el ancho de hombros. Eso da tres cosas de golpe:

  - invariancia a la orientacion de la camara (un tul gira 90/180/270 grados)
  - invariancia al tamano del practicante (nino o adulto dan la misma medida)
  - y, a diferencia de los angulos articulares, CONSERVA el signo izquierda /
    derecha. Ese es el motivo por el que el sistema anterior daba 98.1 a una
    ejecucion en espejo: solo miraba 4 angulos, y los angulos de una imagen
    reflejada son identicos. Las posiciones canonicas no lo son.
"""

import numpy as np

from pose_utils import IDX, KEYPOINT_NAMES, N_KEYPOINTS

# Angulos articulares (invariantes al espejo, pero robustos)
JOINT_ANGLES = {
    "codo_izq": ("left_shoulder", "left_elbow", "left_wrist"),
    "codo_der": ("right_shoulder", "right_elbow", "right_wrist"),
    "rodilla_izq": ("left_hip", "left_knee", "left_ankle"),
    "rodilla_der": ("right_hip", "right_knee", "right_ankle"),
    "hombro_izq": ("left_elbow", "left_shoulder", "left_hip"),
    "hombro_der": ("right_elbow", "right_shoulder", "right_hip"),
    "cadera_izq": ("left_shoulder", "left_hip", "left_knee"),
    "cadera_der": ("right_shoulder", "right_hip", "right_knee"),
}
ANGLE_NAMES = list(JOINT_ANGLES.keys())

# Puntos cuya posicion canonica entra en la comparacion. Son los que llevan la
# informacion de lateralidad y de forma de la tecnica.
POSITION_POINTS = [
    "left_wrist", "right_wrist",
    "left_elbow", "right_elbow",
    "left_ankle", "right_ankle",
    "left_knee", "right_knee",
    "left_foot_index", "right_foot_index",
]


def _unit(v, axis=-1):
    n = np.linalg.norm(v, axis=axis, keepdims=True)
    return v / np.maximum(n, 1e-8)


def canonical_frame(world):
    """
    (n, K, 3) en coordenadas del mundo -> (n, K, 3) en el marco del tronco,
    en unidades de "anchos de hombro".

    Devuelve tambien la escala (ancho de hombros en metros por frame), que se
    usa luego para poder dar medidas en centimetros.
    """
    hip_c = (world[:, IDX["left_hip"]] + world[:, IDX["right_hip"]]) / 2.0
    sho_c = (world[:, IDX["left_shoulder"]] + world[:, IDX["right_shoulder"]]) / 2.0

    up = _unit(sho_c - hip_c)
    # Eje derecha a partir de las caderas, ortogonalizado contra "arriba"
    right_raw = world[:, IDX["right_hip"]] - world[:, IDX["left_hip"]]
    right = _unit(right_raw - np.sum(right_raw * up, axis=-1, keepdims=True) * up)
    fwd = np.cross(up, right)

    shoulder_w = np.linalg.norm(
        world[:, IDX["right_shoulder"]] - world[:, IDX["left_shoulder"]], axis=-1)
    scale = np.maximum(shoulder_w, 1e-6)

    rel = world - hip_c[:, None, :]
    canon = np.stack([
        np.einsum("nkc,nc->nk", rel, right),
        np.einsum("nkc,nc->nk", rel, up),
        np.einsum("nkc,nc->nk", rel, fwd),
    ], axis=-1)

    return canon / scale[:, None, None], scale


def _angle_batch(a, b, c):
    """Angulo en b, en grados, para lotes de puntos (n, 3)."""
    ba = a - b
    bc = c - b
    cos = np.sum(ba * bc, axis=-1) / np.maximum(
        np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1), 1e-8)
    return np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))


def joint_angles(world):
    """(n, K, 3) -> (n, n_angulos) en grados."""
    out = np.zeros((len(world), len(ANGLE_NAMES)))
    for j, name in enumerate(ANGLE_NAMES):
        p1, p2, p3 = JOINT_ANGLES[name]
        out[:, j] = _angle_batch(world[:, IDX[p1]], world[:, IDX[p2]], world[:, IDX[p3]])
    return out


def feature_matrix(seq, w_position=1.0, w_angle=0.6):
    """
    Vector de caracteristicas por frame para comparar dos ejecuciones.

    Mezcla posiciones canonicas (sensibles a izquierda/derecha) con angulos
    articulares (robustos al ruido de deteccion). Ambos son adimensionales y
    ninguno depende de la camara.
    """
    canon, _ = canonical_frame(seq.world)
    pos = np.concatenate([canon[:, IDX[p], :] for p in POSITION_POINTS], axis=1)
    ang = joint_angles(seq.world) / 180.0
    return np.concatenate([w_position * pos, w_angle * ang], axis=1)


# --------------------------------------------------------------------------
# Lateralidad
# --------------------------------------------------------------------------

def _lr_permutation():
    """Indices que intercambian cada punto izquierdo con su equivalente derecho."""
    perm = list(range(N_KEYPOINTS))
    for i, nombre in enumerate(KEYPOINT_NAMES):
        if nombre.startswith("left_"):
            perm[i] = IDX["right_" + nombre[5:]]
        elif nombre.startswith("right_"):
            perm[i] = IDX["left_" + nombre[6:]]
    return perm


LR_PERM = _lr_permutation()


def mirror_sequence(seq):
    """
    Refleja una ejecucion: niega el eje izquierda-derecha e intercambia las
    etiquetas de ambos lados. Es exactamente "la misma tecnica hecha con el
    brazo contrario".
    """
    s = seq.copy()
    s.world[:, :, 0] *= -1.0
    s.xy[:, :, 0] = 1.0 - s.xy[:, :, 0]
    s.world = s.world[:, LR_PERM]
    s.xy = s.xy[:, LR_PERM]
    s.vis = s.vis[:, LR_PERM]
    return s


def executing_arm(seq):
    """
    Brazo que ejecuta la tecnica: el que mas RECORRIDO hace, es decir el que
    viaja de la preparacion al bloqueo. El otro se queda mas o menos donde
    esta.

    Elegir por alcance maximo no funciona, aunque parezca lo natural: en un
    an palmok makgi los dos punos acaban a una distancia parecida del cuerpo
    (2.096 y 2.110 anchos de hombro, un 0.7% de diferencia), asi que el maximo
    decide practicamente al azar -- sobre doce repeticiones de la MISMA
    ejecucion daba siete veces "izquierdo" y cinco "derecho". El recorrido, en
    cambio, separa de sobra: 1.41 contra 0.67.

    Devuelve (lado, detalle). `detalle["confianza"]` va de 0 a 1 y dice cuanto
    se puede fiar uno de la respuesta.
    """
    canon, _ = canonical_frame(seq.world)
    recorrido = {}
    for side in ("left", "right"):
        r = np.linalg.norm(canon[:, IDX[side + "_wrist"], :], axis=1)
        r = r[~np.isnan(r)]
        if len(r) < 3:
            recorrido[side] = 0.0
            continue
        # percentiles en los dos extremos: el maximo y el minimo crudos se van
        # con cualquier pico suelto de deteccion
        recorrido[side] = float(np.percentile(r, 95) - np.percentile(r, 5))

    lado = "izquierdo" if recorrido["left"] > recorrido["right"] else "derecho"
    mayor = max(recorrido["left"], recorrido["right"])
    menor = min(recorrido["left"], recorrido["right"])
    confianza = float((mayor - menor) / mayor) if mayor > 1e-6 else 0.0

    detalle = dict(recorrido)
    detalle["confianza"] = round(confianza, 2)
    return lado, detalle


# --------------------------------------------------------------------------
# Metricas que un sabum-nim reconoce
# --------------------------------------------------------------------------

def key_pose_index(seq):
    """
    Frame de la pose clave: maxima extension del brazo ejecutor. Para una
    tecnica suelta es el final del movimiento, que es donde se corrige.

    Se usa nanargmax y no argmax: con frames sin deteccion (una caratula al
    principio del video, por ejemplo) argmax devuelve el indice del primer NaN,
    o sea el frame 0. En pantalla eso salia como que la "pose clave" del patron
    era la caratula del video.
    """
    canon, _ = canonical_frame(seq.world)
    side = executing_arm(seq)[0]
    key = "left_wrist" if side == "izquierdo" else "right_wrist"
    p = canon[:, IDX[key], :]
    if np.all(np.isnan(p[:, 0])):
        raise ValueError("La secuencia no tiene ningun frame con deteccion.")

    # Se busca donde la tecnica SE PARA justo despues de su momento mas rapido:
    # el "chasquido y sujecion" del final. Antes se cogia el frame de maximo
    # alcance, y en un bloqueo eso caia a menudo en la preparacion, que puede
    # extenderse mas que la posicion final: la pose clave salia en cualquier
    # sitio y las medidas con ella.
    dt = np.diff(seq.t)
    vel = np.linalg.norm(np.diff(p, axis=0), axis=1) / np.maximum(dt, 1e-6)
    if np.all(np.isnan(vel)):
        return int(len(seq) // 2)

    i_rapido = int(np.nanargmax(vel))
    cola = vel[i_rapido:]
    if len(cola) < 3 or np.all(np.isnan(cola)):
        return min(i_rapido + 1, len(seq) - 1)
    return int(i_rapido + np.nanargmin(cola))


def depth_reliability(canon):
    """
    Cuanto se puede confiar en la profundidad (eje z) de MediaPipe.

    Se mide sobre el pie, que es un segmento RIGIDO: su longitud tiene que ser
    constante, asi que toda la variacion que se observe es error de estimacion.
    En el video de referencia varia un 21%, lo que significa que la componente
    de profundidad no sirve para dar medidas absolutas. Afecta al largo de la
    postura (que va en profundidad) pero no a la apertura lateral ni a la
    altura, que viven en el plano de la imagen.

    Se arregla de verdad con dos camaras a 90 grados, o calibrando el suelo de
    una camara fija del dojang.
    """
    lp = np.linalg.norm(canon[:, IDX["left_foot_index"]] - canon[:, IDX["left_heel"]], axis=1)
    lp = lp[~np.isnan(lp)]
    if len(lp) < 5 or np.mean(lp) < 1e-6:
        return 0.0
    return float(np.clip(1.0 - (np.std(lp) / np.mean(lp)) / 0.25, 0.0, 1.0))


def stance_metrics(canon, scale, i, ventana=8):
    """
    Medidas de la postura alrededor del frame i.

    Se toma la MEDIANA de una ventana de frames, no el valor de uno solo.
    Medido en un unico frame, la misma ejecucion correcta daba aperturas entre
    1.00 y 2.34 anchos de hombro -- mas de un ancho de hombros de dispersion --
    porque se juntan el error de deteccion de ese frame concreto y el hecho de
    que la pose clave se desplaza un poco de una repeticion a otra. Con eso era
    imposible distinguir una postura corta de verdad del ruido de medida.

    Se separan ademas las magnitudes segun su fiabilidad: la apertura lateral y
    la separacion total viven (sobre todo) en el plano de la imagen y son
    solidas; el fondo depende de la profundidad y solo vale para COMPARAR
    contra la referencia, nunca como un centimetraje absoluto.
    """
    lo = max(0, i - ventana)
    hi = min(len(canon), i + ventana + 1)
    d = canon[lo:hi, IDX["right_ankle"]] - canon[lo:hi, IDX["left_ankle"]]

    lateral = float(np.nanmedian(np.abs(d[:, 0])))
    separacion = float(np.nanmedian(np.linalg.norm(d, axis=1)))
    fondo = float(np.nanmedian(np.abs(d[:, 2])))
    cm = float(np.nanmedian(scale[lo:hi])) * 100.0
    return {
        "apertura_lateral_hombros": round(lateral, 2),
        "apertura_lateral_cm": round(lateral * cm, 1),
        "separacion_pies_hombros": round(separacion, 2),
        "separacion_pies_cm": round(separacion * cm, 1),
        "postura_fondo_hombros": round(fondo, 2),  # solo comparativo: usa z
    }


def block_height(canon, i, side, ventana=8):
    """
    Altura de la muneca ejecutora alrededor del frame i, como fraccion del
    recorrido cadera (0) -> hombro (1). Es lo que separa najunde / kaunde /
    nopunde.

    Igual que en la postura, se toma la mediana de una ventana y no el valor de
    un solo frame: medido en uno solo, la dispersion entre ejecuciones correctas
    llegaba a 0.66 sobre un valor base de 0.31, o sea mas del doble del propio
    valor, y saltaban avisos de altura en ejecuciones que estaban bien.
    """
    key = "left_wrist" if side == "izquierdo" else "right_wrist"
    lo = max(0, i - ventana)
    hi = min(len(canon), i + ventana + 1)
    sho_y = (canon[lo:hi, IDX["left_shoulder"], 1]
             + canon[lo:hi, IDX["right_shoulder"], 1]) / 2.0
    wrist_y = canon[lo:hi, IDX[key], 1]
    return float(np.nanmedian(wrist_y / np.maximum(sho_y, 1e-6)))


def _altura_nombre(ratio):
    """
    Traduce la altura de la muneca a la nomenclatura ITF.

    OJO con la fiabilidad: los umbrales estan calibrados con solo DOS ejemplos
    etiquetados, los dos videos cuyo nombre lleva la altura --
    "an palmok KAUNDE" da 0.31 y "bakat palmok NOPUNDE" da 1.30. Separan bien
    esos dos casos, pero no hay ningun ejemplo de najunde y el umbral bajo es
    una suposicion. Cuando se graben tecnicas en el dojang conviene rehacer
    esta calibracion antes de fiarse de la etiqueta.
    """
    if ratio < 0.15:
        return "najunde (baja)"
    if ratio < 0.85:
        return "kaunde (media)"
    return "nopunde (alta)"


def hip_rotation(canon, i):
    """Giro de hombros respecto a la cadera, en grados (el 'girar la cadera')."""
    sho = canon[i, IDX["right_shoulder"]] - canon[i, IDX["left_shoulder"]]
    return float(np.degrees(np.arctan2(sho[2], sho[0])))


def sine_wave(canon):
    """
    Movimiento sinusoidal ITF: oscilacion vertical del cuerpo.

    Nota tecnica: las coordenadas world de MediaPipe tienen el origen EN la
    cadera, asi que el desplazamiento vertical global del cuerpo no aparece en
    ellas. Se mide de forma intrinseca, como la altura de la cadera sobre los
    tobillos: al flexionar y estirar las piernas esa distancia sube y baja, que
    es exactamente la onda. Y asi no depende de que la camara este quieta.
    """
    ankle_y = (canon[:, IDX["left_ankle"], 1] + canon[:, IDX["right_ankle"], 1]) / 2.0
    altura = -ankle_y  # altura de la cadera sobre los tobillos
    return {
        "onda_amplitud_hombros": round(float(np.percentile(altura, 95)
                                             - np.percentile(altura, 5)), 3),
        "altura_cadera_media": round(float(np.mean(altura)), 3),
    }


def technique_metrics(seq):
    """Todas las metricas legibles de una ejecucion, en la pose clave."""
    canon, scale = canonical_frame(seq.world)
    i = key_pose_index(seq)
    side, _ = executing_arm(seq)

    ratio = block_height(canon, i, side)
    m = {
        "brazo_ejecutor": side,
        "altura_tecnica_ratio": round(ratio, 2),
        "altura_tecnica": _altura_nombre(ratio),
        "rotacion_hombros_grados": round(hip_rotation(canon, i), 1),
        "duracion_s": round(seq.duration, 2),
        "pose_clave_s": round(float(seq.t[i] - seq.t[0]), 2),
    }
    m.update(stance_metrics(canon, scale, i))
    m.update(sine_wave(canon))
    m["fiabilidad_profundidad"] = round(depth_reliability(canon), 2)
    return m
