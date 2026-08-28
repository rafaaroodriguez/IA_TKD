import numpy as np

try:
    import cv2
    import mediapipe as mp
    _MEDIAPIPE_OK = True
except ImportError:
    _MEDIAPIPE_OK = False

KEYPOINT_NAMES=[
    "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow",
    "left_wrist", "right_wrist",
    "left_hip", "right_hip",
    "left_knee", "right_knee",
    "left_ankle", "right_ankle"
]

_MP_INDEX = {
    "left_shoulder": 11, "right_shoulder": 12,
    "left_elbow": 13, "right_elbow": 14,
    "left_wrist": 15, "right_wrist": 16,
    "left_hip": 23, "right_hip": 24,
    "left_knee": 25, "right_knee": 26,
    "left_ankle": 27, "right_ankle": 28   
}

def extract_pose_sequence(video_path, sample_every_n_frames=1):
    if not _MEDIAPIPE_OK:
        raise RuntimeError(
            "mediapipe/opencv no estan instalados. "
            "Instalar con: pip install mediapipe opencv-python --break-system-packages"
        )

    mp_pose = mp.solutions.pose
    cap = cv2.VideoCapture(video_path)
    frames = []

    with mp_pose.Pose(static_image_mode=False, model_complexity=1) as pose:
        frame_idx = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_every_n_frames == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)
                if result.pose_landmarks:
                    lm = result.pose_landmarks.landmark
                    frame_kp = [
                        (lm[_MP_INDEX[name]].x, lm[_MP_INDEX[name]].y)
                        for name in KEYPOINT_NAMES
                    ]
                    frames.append(frame_kp)
            frame_idx += 1

    cap.release()
    return np.array(frames)

def generate_synthetic_sequence(n_frames=100, noise=0.0, seed=None, amplitude_scale=1.0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 4 * np.pi, n_frames)

    base = {
        "left_shoulder": (0.4, 0.3), "right_shoulder": (0.6, 0.3),
        "left_hip": (0.42, 0.55), "right_hip": (0.58, 0.55),
        "left_knee": (0.42, 0.75), "right_knee": (0.58, 0.75),
        "left_ankle": (0.42, 0.95), "right_ankle": (0.58, 0.95),
    }

    frames = []
    for i in range(n_frames):
        ti = t[i]
        pts = {}
        for name, coords in base.items():
            bx, by = coords
            pts[name] = (bx + noise * rng.standard_normal(), by + noise * rng.standard_normal())

        for side, sign in (("left", -1), ("right", 1)):
            sx, sy = pts[side + "_shoulder"]
            ex = sx + sign * 0.03
            ey = sy + 0.15
            pts[side + "_elbow"] = (
                ex + noise * rng.standard_normal(),
                ey + noise * rng.standard_normal(),
            )
            wx = ex + sign * (0.08 + 0.10 * amplitude_scale * np.sin(ti))
            wy = ey + 0.10 * amplitude_scale * np.cos(ti)
            pts[side + "_wrist"] = (
                wx + noise * rng.standard_normal(),
                wy + noise * rng.standard_normal(),
            )

        frame_kp = [pts[name] for name in KEYPOINT_NAMES]
        frames.append(frame_kp)

    return np.array(frames)
