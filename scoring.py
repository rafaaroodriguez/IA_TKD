import numpy as np
JOINT_ANGLES = {
    "left_elbow": ("left_shoulder", "left_elbow", "left_wrist"),
    "right_elbow": ("right_shoulder", "right_elbow", "right_wrist"),
    "left_knee": ("left_hip", "left_knee", "left_ankle"),
    "right_knee": ("right_hip", "right_knee", "right_ankle")   
}

KEYPOINT_NAMES = [
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle"
]

_IDX = {name: i for i, name in enumerate(KEYPOINT_NAMES)}

def _smooth(arr, window=3):
    if window <= 1 or len(arr) <= window:
        return arr
    kernel = np.ones(window) / window
    if arr.ndim == 1:
        return np.convolve(arr, kernel, mode = "valid")
    return np.apply_along_axis(lambda col: np.convolve(col, kernel, mode = "valid"), axis=0, arr=arr)

def _angle(a, b, c):
    ba = a - b
    bc = c - b
    denom = (np.linalg.norm(ba) * np.linalg.norm(bc)) + 1e-8
    cos_angle = np.clip(np.dot(ba, bc) / denom, -1.0, 1.0)
    return np.degrees(np.arccos(cos_angle))

def sequence_to_angles(pose_sequence):
    """(n_frames, n_keypoints, 2) -> (n_frames, n_joints) de angulos en grados."""
    n_frames = pose_sequence.shape[0]
    joint_names = list(JOINT_ANGLES.keys())
    angles = np.zeros((n_frames, len(joint_names)))

    for f in range(n_frames):
        for j, joint in enumerate(joint_names):
            p1, p2, p3 = JOINT_ANGLES[joint]
            a = pose_sequence[f, _IDX[p1]]
            b = pose_sequence[f, _IDX[p2]]
            c = pose_sequence[f, _IDX[p3]]
            angles[f, j] = _angle(a, b, c)

    return angles


def dtw_align(seq_a, seq_b):
    """
    DTW simple (sin dependencias externas) entre dos secuencias
    multivariadas (n_frames, n_features). Devuelve (distancia_normalizada, camino).
    """
    n, m = len(seq_a), len(seq_b)
    cost = np.full((n + 1, m + 1), np.inf)
    cost[0, 0] = 0

    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d = np.linalg.norm(seq_a[i - 1] - seq_b[j - 1])
            cost[i, j] = d + min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])

    path = []
    i, j = n, m
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        options = [cost[i - 1, j - 1], cost[i - 1, j], cost[i, j - 1]]
        step = int(np.argmin(options))
        if step == 0:
            i, j = i - 1, j - 1
        elif step == 1:
            i, j = i - 1, j
        else:
            i, j = i, j - 1
    path.reverse()

    total_distance = cost[n, m] / max(len(path), 1)
    return total_distance, path


def _center_of_mass(pose_sequence):
    hips = pose_sequence[:, [_IDX["left_hip"], _IDX["right_hip"]], :]
    return hips.mean(axis=1)  # (n_frames, 2)


def _clip01_100(x):
    return float(max(0.0, min(100.0, x)))


def score_technique(student_seq, reference_seq, weights=None):
    """
    Compara la secuencia de poses del alumno contra la de referencia
    y devuelve un dict con la nota final (1-100) y el desglose.
    """
    weights = weights or {
        "precision": 0.40,
        "ritmo": 0.20,
        "equilibrio": 0.20,
        "potencia": 0.15,
        "presentacion": 0.05,
    }

    student_angles_raw = sequence_to_angles(student_seq)
    reference_angles_raw = sequence_to_angles(reference_seq)

    student_angles = _smooth(student_angles_raw, window=3)
    reference_angles = _smooth(reference_angles_raw, window=3)

    dtw_distance, path = dtw_align(student_angles, reference_angles)
    precision_score = _clip01_100(100.0 - (dtw_distance / 70.0) * 100.0)

    path_arr = np.array(path)
    ideal_diag = np.linspace(0, len(reference_angles) - 1, len(path_arr))
    ritmo_dev = np.mean(np.abs(path_arr[:, 1] - ideal_diag))
    ritmo_score = _clip01_100(100.0 - ritmo_dev * 4.0)

    com_student = _smooth(_center_of_mass(student_seq), window=3)
    com_reference = _smooth(_center_of_mass(reference_seq), window=3)
    student_jitter = np.mean(np.linalg.norm(np.diff(com_student, axis=0), axis=1))
    reference_jitter = max(
        np.mean(np.linalg.norm(np.diff(com_reference, axis=0), axis=1)), 0.01
    )
    ratio = student_jitter / reference_jitter
    equilibrio_score = _clip01_100(100.0 - abs(ratio - 1.0) * 60.0)

    student_speed = np.mean(
        np.percentile(np.abs(np.diff(student_angles, axis=0)), 90, axis=0)
    )
    reference_speed = max(
        np.mean(np.percentile(np.abs(np.diff(reference_angles, axis=0)), 90, axis=0)),
        1.0,
    )
    speed_ratio = student_speed / reference_speed
    potencia_score = _clip01_100(100.0 - abs(speed_ratio - 1.0) * 60.0)

    wrist_idx = [_IDX["left_wrist"], _IDX["right_wrist"]]
    wrist_seq = _smooth(student_seq[:, wrist_idx, :].reshape(len(student_seq), -1), window=3)
    wrist_seq = wrist_seq.reshape(-1, 2, 2)
    student_wrist_jitter = np.mean(np.linalg.norm(np.diff(wrist_seq, axis=0), axis=2))
    presentacion_score = _clip01_100(100.0 - student_wrist_jitter * 200.0)

    scores = {
        "precision": round(precision_score, 1),
        "ritmo": round(ritmo_score, 1),
        "equilibrio": round(equilibrio_score, 1),
        "potencia": round(potencia_score, 1),
        "presentacion": round(presentacion_score, 1),
    }

    nota_final = sum(scores[k] * weights[k] for k in weights)
    nota_final = max(1.0, min(100.0, nota_final))

    return {
        "nota_final": round(nota_final, 1),
        "desglose": scores,
        "pesos": weights,
    }


def feedback_from_scores(result):
    """Genera observaciones legibles a partir del desglose de notas."""
    labels = {
        "precision": "precision tecnica",
        "ritmo": "ritmo y tiempo",
        "equilibrio": "equilibrio",
        "potencia": "potencia aparente",
        "presentacion": "suavidad / presentacion",
    }
    desglose = result["desglose"]
    ordenado = sorted(desglose.items(), key=lambda kv: kv[1])

    comentarios = []
    for criterio, valor in ordenado[:2]:
        comentarios.append(f"Reforzar {labels[criterio]} (nota parcial: {valor}/100).")
    for criterio, valor in ordenado[-1:]:
        comentarios.append(f"Buen nivel en {labels[criterio]} (nota parcial: {valor}/100).")

    return comentarios
