#!/usr/bin/env python3
"""
live_capture.py
Graba en vivo desde la webcam, analiza la pose en tiempo real con MediaPipe
y al finalizar la grabacion (tecla 'q' o cerrando la ventana) muestra la
nota final (1-100) comparando contra un patron de referencia.

Requiere pantalla y camara conectadas (no funciona en un servidor sin
entorno grafico). Instalar dependencias:
    pip install -r requirements.txt

Uso tipico (usando el patron ya cacheado de Chon-Ji):
    python live_capture.py --reference "Videos/tul/Chon-Ji/reference_pose.npy" --alumno "Rafa" --tecnica "Chon-Ji"

Si todavia no existe el .npy, se genera automaticamente desde el video:
    python live_capture.py --reference-video "Videos/tul/Chon-Ji/Chon-Ji.mp4" --reference "Videos/tul/Chon-Ji/reference_pose.npy" --alumno "Rafa" --tecnica "Chon-Ji"

Convencion de nombres: cada carpeta de tul/tecnica guarda su patron cacheado
siempre como "reference_pose.npy", para que sea facil de ubicar sin tener
que recordar el nombre exacto en cada carpeta.

Controles durante la grabacion:
    q          -> finalizar y calificar
    cerrar la X de la ventana -> tambien finaliza y califica
"""

import argparse
import json
import os
import time
from datetime import datetime

import cv2
import numpy as np
import mediapipe as mp

from pose_utils import KEYPOINT_NAMES, _MP_INDEX, extract_pose_sequence
from scoring import score_technique, feedback_from_scores

WINDOW_NAME = "Entrenamiento Taekwondo IA - presiona 'q' para finalizar"


def load_reference(reference_path=None, reference_video=None):
    """
    Carga la secuencia de pose de referencia. Si existe el .npy cacheado lo
    usa directamente (rapido); si no, la genera a partir del video y la
    guarda para la proxima vez.
    """
    if reference_path and os.path.exists(reference_path):
        return np.load(reference_path)
    if reference_video:
        seq = extract_pose_sequence(reference_video)
        if reference_path:
            os.makedirs(os.path.dirname(reference_path) or ".", exist_ok=True)
            np.save(reference_path, seq)
        return seq
    raise SystemExit(
        "Falta el patron de referencia: usa --reference archivo.npy "
        "o --reference-video video_patron.mp4"
    )


def capture_live(camera_index=0, show_window=True, countdown=3, max_seconds=None):
    """
    Abre la camara (o un video, para pruebas), muestra una cuenta regresiva,
    graba hasta que el usuario presione 'q'/cierre la ventana o se acabe el
    video, y devuelve la secuencia de keypoints (n_frames, n_keypoints, 2).
    """
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = cv2.VideoCapture(camera_index)
    if not cap.isOpened():
        raise SystemExit(f"No se pudo abrir la camara/fuente: {camera_index}")

    frames_kp = []
    recording_started = countdown <= 0
    start = time.time()

    with mp_pose.Pose(static_image_mode=False, model_complexity=1) as pose, \
         mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                         model_complexity=1, min_detection_confidence=0.5,
                         min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            elapsed = time.time() - start

            if not recording_started:
                remaining = countdown - elapsed
                if remaining <= 0:
                    recording_started = True
                    start = time.time()
                else:
                    if show_window:
                        cv2.putText(frame, f"Preparate: {int(remaining) + 1}", (30, 60),
                                    cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 215, 255), 3)
                        cv2.imshow(WINDOW_NAME, frame)
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            rgb.flags.writeable = False
            result = pose.process(rgb)
            hands_result = hands.process(rgb) if show_window else None
            rgb.flags.writeable = True

            if result.pose_landmarks:
                lm = result.pose_landmarks.landmark
                frame_kp = [(lm[_MP_INDEX[name]].x, lm[_MP_INDEX[name]].y) for name in KEYPOINT_NAMES]
                frames_kp.append(frame_kp)
                if show_window:
                    mp_drawing.draw_landmarks(
                        frame, result.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                        landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style(),
                    )
                    # Marcador de puno: circulo fijo en cada muneca. El modelo
                    # de mano (abajo) solo detecta dedos con la mano abierta y
                    # desaparece con el puno cerrado, asi que este circulo
                    # sirve de referencia estable para la mano en todo momento.
                    h, w = frame.shape[:2]
                    for name in ("left_wrist", "right_wrist"):
                        wx, wy = lm[_MP_INDEX[name]].x, lm[_MP_INDEX[name]].y
                        cv2.circle(frame, (int(wx * w), int(wy * h)), 14, (0, 165, 255), 2)

            if show_window and hands_result and hands_result.multi_hand_landmarks:
                # Detalle de dedos: solo aparece cuando la mano esta abierta
                # (el modelo de mano no detecta bien punos cerrados).
                for hand_landmarks in hands_result.multi_hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                        mp_styles.get_default_hand_landmarks_style(),
                        mp_styles.get_default_hand_connections_style(),
                    )

            if show_window:
                cv2.putText(frame, "REC  (presiona 'q' para finalizar)", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                cv2.imshow(WINDOW_NAME, frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break
                if cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break

            if max_seconds and (time.time() - start) > max_seconds:
                break

    cap.release()
    if show_window:
        cv2.destroyAllWindows()

    return np.array(frames_kp)


def show_result_window(alumno, tecnica, result, feedback):
    """Ventana final con la nota y el desglose; se cierra con cualquier tecla."""
    canvas = np.zeros((480, 720, 3), dtype=np.uint8)
    canvas[:] = (30, 30, 30)

    y = 60
    cv2.putText(canvas, f"{alumno} - {tecnica}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    y += 60
    cv2.putText(canvas, f"NOTA FINAL: {result['nota_final']} / 100", (30, y),
                cv2.FONT_HERSHEY_SIMPLEX, 1.1, (0, 215, 255), 3)
    y += 50
    for criterio, valor in result["desglose"].items():
        cv2.putText(canvas, f"{criterio:14s}: {valor:5.1f}/100", (30, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)
        y += 35
    y += 15
    for c in feedback:
        cv2.putText(canvas, f"- {c}", (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (150, 220, 150), 1)
        y += 28

    cv2.putText(canvas, "Presiona cualquier tecla para cerrar", (30, 450),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (150, 150, 150), 1)

    cv2.imshow(WINDOW_NAME, canvas)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def save_session(alumno, tecnica, result, out_dir="Sesiones"):
    """Guarda cada sesion como JSON para poder armar despues el historial del alumno."""
    os.makedirs(out_dir, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = "".join(c if c.isalnum() else "_" for c in f"{alumno}_{tecnica}_{ts}")
    path = os.path.join(out_dir, safe_name + ".json")
    with open(path, "w") as f:
        json.dump({"alumno": alumno, "tecnica": tecnica, "fecha": ts, **result}, f, indent=2)
    return path


def main():
    parser = argparse.ArgumentParser(description="Graba con la webcam y califica un tul en vivo.")
    parser.add_argument("--reference", help="Archivo .npy con la pose de referencia (se crea si no existe)")
    parser.add_argument("--reference-video", help="Video de referencia para generar el .npy si falta")
    parser.add_argument("--alumno", default="Alumno")
    parser.add_argument("--tecnica", default="Tul")
    parser.add_argument("--camera", default=0, help="Indice de camara (0 = webcam por defecto)")
    parser.add_argument("--countdown", type=int, default=3, help="Segundos de cuenta regresiva antes de grabar")
    parser.add_argument("--no-window", action="store_true", help="Modo sin ventana (debug/pruebas)")
    args = parser.parse_args()

    # Permite pasar un indice de camara (0, 1...) o la ruta a un video/archivo
    try:
        camera = int(args.camera)
    except ValueError:
        camera = args.camera

    reference_seq = load_reference(args.reference, args.reference_video)

    print("Abriendo camara..." if not args.no_window else "Iniciando (modo sin ventana)...")
    student_seq = capture_live(
        camera_index=camera,
        show_window=not args.no_window,
        countdown=args.countdown,
    )

    if len(student_seq) < 10:
        print("No se detecto suficiente movimiento corporal. Revisa iluminacion/encuadre e intenta de nuevo.")
        return

    result = score_technique(student_seq, reference_seq)
    feedback = feedback_from_scores(result)

    print(f"\n=== Resultado - {args.alumno} - {args.tecnica} ===")
    print(f"Nota final: {result['nota_final']} / 100")
    for criterio, valor in result["desglose"].items():
        print(f"  - {criterio:14s}: {valor:5.1f}/100")
    print("Observaciones:")
    for c in feedback:
        print(f"  - {c}")

    saved_path = save_session(args.alumno, args.tecnica, result)
    print(f"\nSesion guardada en {saved_path}")

    if not args.no_window:
        show_result_window(args.alumno, args.tecnica, result, feedback)


if __name__ == "__main__":
    main()
