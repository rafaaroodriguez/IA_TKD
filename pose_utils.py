"""
pose_utils.py
Extraccion de pose y representacion invariante.

Cambio de fondo respecto a la version anterior: se usan las coordenadas
"world" de MediaPipe (metricas, en metros, con origen en la cadera) en lugar
de las coordenadas normalizadas de imagen. Las de imagen normalizan x por el
ancho e y por el alto, asi que la misma pose real medida con una camara 16:9
y con una 4:3 daba angulos distintos (medido: 17 puntos de nota perdidos por
nada). Las world no dependen del encuadre, ni de la distancia, ni de la
relacion de aspecto.

Ademas se guarda el timestamp real de cada frame, para medir en segundos en
vez de en frames, y los frames sin deteccion se conservan como NaN en vez de
descartarse en silencio (descartarlos destruia la linea de tiempo: las
referencias antiguas solo conservaban el 40-50% de los frames del video).
"""

import os
import numpy as np

import silencio  # tiene que ir antes de mediapipe: pone variables de entorno

try:
    import cv2
    import mediapipe as mp
    _MEDIAPIPE_OK = True
except ImportError:
    _MEDIAPIPE_OK = False


# Puntos que usamos. Respecto a la version anterior se anaden nariz (direccion
# de la mirada), talones y punta del pie (necesarios para medir la postura) e
# indice de la mano (direccion del brazo ejecutor).
KEYPOINT_NAMES = [
    "nose",
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_index", "right_index",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle",
    "left_heel", "right_heel",
    "left_foot_index", "right_foot_index",
]

_MP_INDEX = {
    "nose": 0,
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_index": 19, "right_index": 20,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28,
    "left_heel": 29, "right_heel": 30,
    "left_foot_index": 31, "right_foot_index": 32,
}

IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}
N_KEYPOINTS = len(KEYPOINT_NAMES)

FORMAT_VERSION = 2


class PoseSequence:
    """
    Secuencia de poses de una ejecucion.

    world : (n, K, 3) coordenadas metricas, origen en la cadera
    xy    : (n, K, 2) coordenadas normalizadas de imagen, solo para dibujar
    t     : (n,)      segundos desde el inicio de la grabacion
    vis   : (n, K)    confianza 0..1 de cada punto
    """

    def __init__(self, world, xy, t, vis, camera_id="cam0", source=""):
        self.world = np.asarray(world, dtype=np.float64)
        self.xy = np.asarray(xy, dtype=np.float64)
        self.t = np.asarray(t, dtype=np.float64)
        self.vis = np.asarray(vis, dtype=np.float64)
        self.camera_id = camera_id
        self.source = source

    def __len__(self):
        return len(self.t)

    @property
    def duration(self):
        return float(self.t[-1] - self.t[0]) if len(self.t) > 1 else 0.0

    @property
    def detection_rate(self):
        """Fraccion de frames en los que se detecto a la persona."""
        if len(self) == 0:
            return 0.0
        ok = ~np.isnan(self.world[:, :, 0]).all(axis=1)
        return float(ok.mean())

    def copy(self):
        return PoseSequence(self.world.copy(), self.xy.copy(), self.t.copy(),
                            self.vis.copy(), self.camera_id, self.source)

    def slice(self, sl):
        return PoseSequence(self.world[sl], self.xy[sl], self.t[sl],
                            self.vis[sl], self.camera_id, self.source)

    def save(self, path):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(
            path, world=self.world, xy=self.xy, t=self.t, vis=self.vis,
            camera_id=self.camera_id, source=self.source,
            version=FORMAT_VERSION, keypoints=np.array(KEYPOINT_NAMES),
        )

    @staticmethod
    def load(path):
        d = np.load(path, allow_pickle=False)
        version = int(d["version"]) if "version" in d else 1
        if version != FORMAT_VERSION:
            raise ValueError(
                "%s usa el formato v%d y el actual es v%d. Regenera las "
                "referencias con: python rebuild_references.py"
                % (path, version, FORMAT_VERSION)
            )
        return PoseSequence(d["world"], d["xy"], d["t"], d["vis"],
                            str(d["camera_id"]), str(d["source"]))


def _contiguous_runs(indices):
    """[3,4,5,9,10] -> [(3,5), (9,10)]"""
    if len(indices) == 0:
        return []
    runs = []
    start = prev = indices[0]
    for i in indices[1:]:
        if i == prev + 1:
            prev = i
        else:
            runs.append((start, prev))
            start = prev = i
    runs.append((start, prev))
    return runs


def interpolate_gaps(seq, max_gap_seconds=0.5):
    """
    Rellena por interpolacion los huecos cortos sin deteccion. Los huecos
    largos se dejan como NaN: es mejor no puntuar que puntuar basura.
    """
    seq = seq.copy()
    n = len(seq)
    if n == 0:
        return seq

    detected = ~np.isnan(seq.world[:, :, 0]).all(axis=1)
    if detected.all() or not detected.any():
        return seq

    idx = np.arange(n)
    good = idx[detected]

    fillable = np.zeros(n, dtype=bool)
    for start, end in _contiguous_runs(idx[~detected]):
        prev_good = good[good < start]
        next_good = good[good > end]
        if len(prev_good) == 0 or len(next_good) == 0:
            continue  # hueco al principio o al final: no se extrapola
        if seq.t[next_good[0]] - seq.t[prev_good[-1]] <= max_gap_seconds:
            fillable[start:end + 1] = True

    if not fillable.any():
        return seq

    target = idx[fillable]
    for k in range(N_KEYPOINTS):
        for c in range(3):
            seq.world[target, k, c] = np.interp(
                seq.t[target], seq.t[good], seq.world[good, k, c])
        for c in range(2):
            seq.xy[target, k, c] = np.interp(
                seq.t[target], seq.t[good], seq.xy[good, k, c])
        seq.vis[target, k] = np.interp(seq.t[target], seq.t[good], seq.vis[good, k])

    return seq


def resample(seq, rate_hz=30.0):
    """
    Remuestrea a una rejilla temporal fija. Es lo que hace que los fps de la
    camara dejen de influir en la nota: las referencias son de 25 fps y la
    captura en vivo va a 12-15 fps, y eso costaba 13 puntos por si solo.
    """
    n = len(seq)
    if n < 2:
        return seq.copy()

    t0, t1 = seq.t[0], seq.t[-1]
    n_out = max(2, int(round((t1 - t0) * rate_hz)) + 1)
    t_new = np.linspace(t0, t1, n_out)

    detected = ~np.isnan(seq.world[:, :, 0]).all(axis=1)
    if not detected.any():
        raise ValueError("La secuencia no tiene ningun frame con deteccion.")
    good = np.arange(n)[detected]

    world = np.empty((n_out, N_KEYPOINTS, 3))
    xy = np.empty((n_out, N_KEYPOINTS, 2))
    vis = np.empty((n_out, N_KEYPOINTS))
    for k in range(N_KEYPOINTS):
        for c in range(3):
            world[:, k, c] = np.interp(t_new, seq.t[good], seq.world[good, k, c])
        for c in range(2):
            xy[:, k, c] = np.interp(t_new, seq.t[good], seq.xy[good, k, c])
        vis[:, k] = np.interp(t_new, seq.t[good], seq.vis[good, k])

    return PoseSequence(world, xy, t_new, vis, seq.camera_id, seq.source)


def _landmarks_to_arrays(result):
    """Convierte el resultado de MediaPipe a arrays; NaN si no hubo deteccion."""
    if not result.pose_world_landmarks or not result.pose_landmarks:
        return (np.full((N_KEYPOINTS, 3), np.nan),
                np.full((N_KEYPOINTS, 2), np.nan),
                np.zeros(N_KEYPOINTS))

    wl = result.pose_world_landmarks.landmark
    il = result.pose_landmarks.landmark
    world = np.array([[wl[_MP_INDEX[n]].x, wl[_MP_INDEX[n]].y, wl[_MP_INDEX[n]].z]
                      for n in KEYPOINT_NAMES])
    xy = np.array([[il[_MP_INDEX[n]].x, il[_MP_INDEX[n]].y] for n in KEYPOINT_NAMES])
    vis = np.array([wl[_MP_INDEX[n]].visibility for n in KEYPOINT_NAMES])
    return world, xy, vis


def extract_pose_sequence(video_path, camera_id="cam0", model_complexity=1,
                          desde=None, hasta=None):
    """
    Extrae la secuencia de pose de un video.

    A diferencia de la version anterior, NO descarta los frames sin deteccion:
    los marca como NaN conservando su timestamp, de modo que la linea de tiempo
    siempre es coherente con el video original.

    `desde` y `hasta` (en segundos) recortan el tramo util. Sirve para sacar un
    patron limpio de un video tutorial, que suele traer caratula, explicaciones
    y la tecnica repetida a los dos lados: un patron asi da medidas sin sentido
    porque la "pose clave" acaba cayendo en cualquier sitio.
    """
    if not _MEDIAPIPE_OK:
        raise RuntimeError(
            "mediapipe/opencv no estan instalados. Usa el entorno del proyecto "
            "(.venv/Scripts/python.exe) o instala con: pip install -r requirements.txt"
        )

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir el video: %s" % video_path)

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    worlds, xys, ts, viss = [], [], [], []
    mp_pose = mp.solutions.pose

    with silencio.sin_ruido_nativo(),             mp_pose.Pose(static_image_mode=False,
                         model_complexity=model_complexity) as pose:
        frame_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            t_frame = frame_idx / fps
            frame_idx += 1
            if desde is not None and t_frame < desde:
                continue
            if hasta is not None and t_frame > hasta:
                break

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            w, x, v = _landmarks_to_arrays(pose.process(rgb))

            worlds.append(w)
            xys.append(x)
            viss.append(v)
            ts.append(t_frame)

    cap.release()

    if not ts:
        raise SystemExit(
            "El tramo indicado no tiene ningun fotograma: %s" % video_path)

    seq = PoseSequence(np.array(worlds), np.array(xys), np.array(ts),
                       np.array(viss), camera_id, os.path.basename(video_path))
    return interpolate_gaps(seq)


# Articulaciones sin las cuales no se puede evaluar nada
_ESENCIALES = ["left_shoulder", "right_shoulder", "left_hip", "right_hip",
               "left_wrist", "right_wrist", "left_ankle", "right_ankle"]


def calidad_captura(seq, minimo_deteccion=0.6, minimo_visibilidad=0.35,
                    minimo_segundos=1.0):
    """
    Decide si la grabacion sirve para evaluar. Devuelve (sirve, motivo).

    Distinguir "lo has hecho mal" de "no te veo" es imprescindible. Sin esto,
    una camara mal encuadrada o con poca luz produce una nota bajisima, y en
    una sala parece que el sistema esta juzgando al practicante cuando lo que
    pasa es que no lo ha visto. Es un fallo mucho peor que equivocarse en la
    nota, porque destruye la confianza en todo lo demas.
    """
    if len(seq) == 0:
        return False, "No se ha grabado ningun fotograma."

    if seq.duration < minimo_segundos:
        return False, ("La grabacion dura solo %.1f s. Repite la tecnica "
                       "entera delante de la camara." % seq.duration)

    tasa = seq.detection_rate
    if tasa < minimo_deteccion:
        return False, ("Solo se ha detectado a una persona en el %.0f%% de los "
                       "fotogramas. Revisa la luz y que se te vea de cuerpo "
                       "entero." % (tasa * 100))

    detectados = ~np.isnan(seq.world[:, :, 0]).all(axis=1)
    vis = seq.vis[detectados]
    if len(vis) == 0:
        return False, "No se ha detectado a nadie en la grabacion."

    flojas = [n for n in _ESENCIALES
              if float(np.nanmean(vis[:, IDX[n]])) < minimo_visibilidad]
    if flojas:
        partes = "hombros" if any("shoulder" in n for n in flojas) else ""
        partes = partes or ("pies" if any("ankle" in n for n in flojas) else "brazos")
        return False, ("No se ven bien %s durante la tecnica. Alejate de la "
                       "camara para salir de cuerpo entero." % partes)

    return True, ""
