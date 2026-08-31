#!/usr/bin/env python3
"""
live_capture.py
Graba al alumno, evalua la tecnica y muestra el resultado.

    python live_capture.py --alumno "Rafa"
    python live_capture.py --alumno "Rafa" --tecnica "bakat palmok"
    python live_capture.py --camera "rtsp://usuario:clave@192.168.1.50:554/stream1"

Si no se indica --tecnica, se elige en pantalla de una lista que sale sola de
la carpeta Videos/.

Controles:
    durante la grabacion   q o cerrar la ventana -> terminar y calificar
    en el resultado        flechas / + -  -> ajustar la nota (sabum-nim)
                           ENTER          -> confirmar y guardar
                           ESC            -> guardar la nota automatica tal cual
"""

import argparse
import sys
import time

import cv2
import numpy as np

import catalog
import features as F
import session
import silencio
from pose_utils import (IDX, KEYPOINT_NAMES, PoseSequence, _landmarks_to_arrays,
                        calidad_captura, interpolate_gaps)
from scoring import feedback_from_scores, score_technique

VENTANA = "Taekwondo IA"

# Colores BGR
FONDO = (26, 26, 28)
BLANCO = (240, 240, 240)
GRIS = (150, 150, 150)
AMBAR = (0, 190, 255)
VERDE = (110, 210, 130)
ROJO = (70, 70, 235)


def _color_nota(nota_10):
    if nota_10 >= 7.5:
        return VERDE
    if nota_10 >= 5.0:
        return AMBAR
    return ROJO


# --------------------------------------------------------------------------
# Captura
# --------------------------------------------------------------------------

def abrir_fuente(camera):
    """
    Abre una webcam (indice) o una camara IP del dojang (URL rtsp://).

    En camaras IP se reduce el buffer: si no, OpenCV va sirviendo frames
    atrasados y la grabacion queda desincronizada del alumno.
    """
    cap = cv2.VideoCapture(camera)
    if isinstance(camera, str) and camera.lower().startswith("rtsp"):
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except cv2.error:
            pass
    if not cap.isOpened():
        raise SystemExit("No se pudo abrir la camara/fuente: %s" % camera)
    return cap


def capturar(camera=0, mostrar=True, cuenta_atras=3, max_segundos=120,
             dibujar_manos=False, altura_guardada=360, parar_sola=False):
    """
    Graba y extrae la pose. Devuelve (PoseSequence, frames guardados).

    El detalle de dedos (MediaPipe Hands) esta APAGADO por defecto: corria en
    cada frame solo para dibujar y practicamente reducia a la mitad los fps, que
    es justo lo que contamina las medidas de ritmo y potencia. Se puede activar
    con --manos para revisar, pero no durante una evaluacion.
    """
    import mediapipe as mp
    mp_pose = mp.solutions.pose
    mp_hands = mp.solutions.hands
    mp_drawing = mp.solutions.drawing_utils
    mp_styles = mp.solutions.drawing_styles

    cap = abrir_fuente(camera)
    worlds, xys, ts, viss, frames = [], [], [], [], []

    grabando = cuenta_atras <= 0
    inicio = time.time()
    t0 = None

    hands_ctx = (mp_hands.Hands(static_image_mode=False, max_num_hands=2,
                                model_complexity=0, min_detection_confidence=0.5,
                                min_tracking_confidence=0.5)
                 if (dibujar_manos and mostrar) else None)

    try:
        with silencio.sin_ruido_nativo(), mp_pose.Pose(
                static_image_mode=False, model_complexity=1) as pose:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break

                ahora = time.time()

                if not grabando:
                    restante = cuenta_atras - (ahora - inicio)
                    if restante <= 0:
                        grabando = True
                        t0 = time.time()
                    else:
                        if mostrar:
                            _pinta_cuenta_atras(frame, restante)
                            cv2.imshow(VENTANA, frame)
                            if cv2.waitKey(1) & 0xFF == ord("q"):
                                break
                        continue

                if t0 is None:  # primer frame grabado (tambien si no hay cuenta atras)
                    t0 = ahora

                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                resultado = pose.process(rgb)

                w, x, v = _landmarks_to_arrays(resultado)
                worlds.append(w)
                xys.append(x)
                viss.append(v)
                ts.append(ahora - t0)

                escala = altura_guardada / frame.shape[0]
                frames.append(cv2.resize(frame, None, fx=escala, fy=escala))

                if mostrar:
                    if resultado.pose_landmarks:
                        mp_drawing.draw_landmarks(
                            frame, resultado.pose_landmarks, mp_pose.POSE_CONNECTIONS,
                            landmark_drawing_spec=mp_styles.get_default_pose_landmarks_style())
                        _pinta_punos(frame, resultado.pose_landmarks.landmark)
                    if hands_ctx:
                        _pinta_manos(frame, hands_ctx.process(rgb), mp_hands,
                                     mp_drawing, mp_styles)

                    if parar_sola:
                        restante = max_segundos - (ahora - t0)
                        aviso = "REC  quedan %.0fs  (no toques el teclado)" % restante
                    else:
                        aviso = "REC  %.1fs   ('q' para terminar)" % (ahora - t0)
                    cv2.putText(frame, aviso, (12, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, ROJO, 2)
                    cv2.imshow(VENTANA, frame)

                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break
                    if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                        break

                # Tope de duracion: imprescindible sin ventana, porque entonces
                # no hay ninguna tecla con la que parar.
                if max_segundos and (ahora - t0) > max_segundos:
                    break
    finally:
        cap.release()
        if hands_ctx:
            hands_ctx.close()
        if mostrar:
            cv2.destroyAllWindows()

    if not ts:
        return None, []

    seq = PoseSequence(np.array(worlds), np.array(xys), np.array(ts),
                       np.array(viss), camera_id=str(camera), source="camara")
    return interpolate_gaps(seq), frames


def _pinta_cuenta_atras(frame, restante):
    texto = str(int(restante) + 1)
    (tw, th), _ = cv2.getTextSize(texto, cv2.FONT_HERSHEY_SIMPLEX, 4.0, 8)
    h, w = frame.shape[:2]
    cv2.putText(frame, texto, ((w - tw) // 2, (h + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX, 4.0, AMBAR, 8)
    cv2.putText(frame, "Preparate", (12, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, AMBAR, 2)


def _pinta_punos(frame, lm):
    """
    Circulo fijo en cada muneca. El modelo de manos solo detecta los dedos con
    la mano abierta y desaparece con el puno cerrado, asi que este marcador es
    la referencia estable de la mano durante toda la tecnica.
    """
    from pose_utils import _MP_INDEX
    h, w = frame.shape[:2]
    for nombre in ("left_wrist", "right_wrist"):
        p = lm[_MP_INDEX[nombre]]
        cv2.circle(frame, (int(p.x * w), int(p.y * h)), 14, (0, 165, 255), 2)


def _pinta_manos(frame, resultado, mp_hands, mp_drawing, mp_styles):
    if not resultado or not resultado.multi_hand_landmarks:
        return
    for mano in resultado.multi_hand_landmarks:
        mp_drawing.draw_landmarks(
            frame, mano, mp_hands.HAND_CONNECTIONS,
            mp_styles.get_default_hand_landmarks_style(),
            mp_styles.get_default_hand_connections_style())


# --------------------------------------------------------------------------
# Menu de seleccion
# --------------------------------------------------------------------------

def esperar_tecla(intervalo_ms=30):
    """
    Espera una tecla sin bloquear la ventana.

    `waitKeyEx(0)` deja de bombear los mensajes de Windows y el sistema marca
    la ventana como "No responde" aunque este funcionando. Sondeando se
    mantiene viva y ademas se detecta que la cierren con la X.
    """
    while True:
        k = cv2.waitKeyEx(intervalo_ms)
        if k != -1:
            return k if k > 255 else (k & 0xFF)
        try:
            if cv2.getWindowProperty(VENTANA, cv2.WND_PROP_VISIBLE) < 1:
                return 27   # se trata como ESC
        except cv2.error:
            return 27


def menu_tecnica(tecnicas, camera=0):
    """Menu en pantalla para que el alumno elija sin tocar el teclado del PC."""
    disponibles = [t for t in tecnicas if t.lista_para_evaluar]
    if not disponibles:
        raise SystemExit("No hay ninguna tecnica con patron. Ejecuta: "
                         "python rebuild_references.py")
    if len(disponibles) == 1:
        return disponibles[0]

    seleccion = 0
    while True:
        lienzo = np.full((520, 900, 3), FONDO, dtype=np.uint8)
        cv2.putText(lienzo, "Elige que vas a hacer", (40, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, BLANCO, 2)
        cv2.putText(lienzo, "flechas para moverte  |  ENTER para empezar  |  ESC para salir",
                    (40, 92), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1)

        y = 150
        for i, t in enumerate(disponibles[:10]):
            activa = (i == seleccion)
            if activa:
                cv2.rectangle(lienzo, (30, y - 26), (870, y + 12), (45, 45, 50), -1)
            cv2.putText(lienzo, ("> " if activa else "  ") + t.nombre[:52], (44, y),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                        AMBAR if activa else BLANCO, 2 if activa else 1)
            if not t.fiable:
                cv2.putText(lienzo, "patron poco fiable (%.0f%%)" % (t.calidad * 100),
                            (620, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, ROJO, 1)
            y += 44

        cv2.imshow(VENTANA, lienzo)
        # waitKeyEx y no waitKey & 0xFF: en Windows las flechas llegan como
        # codigos extendidos (2490368 / 2621440) y el enmascarado las pierde,
        # asi que solo respondian la w y la s.
        tecla = esperar_tecla()
        if tecla in (13, 10):
            cv2.destroyAllWindows()
            return disponibles[seleccion]
        if tecla == 27:
            cv2.destroyAllWindows()
            raise SystemExit("Cancelado.")
        if tecla in (2490368, 82, ord("w"), ord("W")):
            seleccion = (seleccion - 1) % min(len(disponibles), 10)
        if tecla in (2621440, 84, ord("s"), ord("S")):
            seleccion = (seleccion + 1) % min(len(disponibles), 10)


# --------------------------------------------------------------------------
# Pantalla de resultado
# --------------------------------------------------------------------------

def _pinta_esqueleto(img, xy, color):
    huesos = [("left_shoulder", "right_shoulder"), ("left_shoulder", "left_elbow"),
              ("left_elbow", "left_wrist"), ("right_shoulder", "right_elbow"),
              ("right_elbow", "right_wrist"), ("left_hip", "right_hip"),
              ("left_shoulder", "left_hip"), ("right_shoulder", "right_hip"),
              ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
              ("right_hip", "right_knee"), ("right_knee", "right_ankle")]
    h, w = img.shape[:2]

    def punto(nombre):
        x, y = xy[IDX[nombre]]
        if np.isnan(x):
            return None
        return int(x * w), int(y * h)

    for a, b in huesos:
        pa, pb = punto(a), punto(b)
        if pa and pb:
            cv2.line(img, pa, pb, color, 2)
    for nombre in KEYPOINT_NAMES:
        p = punto(nombre)
        if p:
            cv2.circle(img, p, 3, color, -1)


def _tira_frames(frames, indices, xys, titulo, color, ancho=380, alto=145):
    """
    Tres fotogramas del tramo evaluado: principio, pose clave y final.

    Un solo fotograma no basta para saber si la tecnica se ha capturado. Con
    tres se ve de un vistazo si el alumno la hizo o si el sistema se quedo
    mirando un rato en el que estaba de pie.
    """
    panel = np.full((alto, ancho, 3), (18, 18, 20), dtype=np.uint8)
    cv2.putText(panel, titulo, (10, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    hueco = ancho // max(len(indices), 1)
    for k, idx in enumerate(indices):
        if idx >= len(frames):
            continue
        img = frames[idx]
        escala = min((hueco - 6) / img.shape[1], (alto - 32) / img.shape[0])
        img = cv2.resize(img, None, fx=escala, fy=escala)
        if xys is not None:
            _pinta_esqueleto(img, xys[k], color)
        x0 = k * hueco + (hueco - img.shape[1]) // 2
        y0 = 26 + (alto - 32 - img.shape[0]) // 2
        panel[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return panel


def _recuadro_pose(frame, xy, titulo, color, ancho=380, alto=290):
    panel = np.full((alto, ancho, 3), (18, 18, 20), dtype=np.uint8)
    if frame is not None:
        escala = min(ancho / frame.shape[1], (alto - 30) / frame.shape[0])
        img = cv2.resize(frame, None, fx=escala, fy=escala)
        if xy is not None:
            _pinta_esqueleto(img, xy, color)
        y0 = 30 + (alto - 30 - img.shape[0]) // 2
        x0 = (ancho - img.shape[1]) // 2
        panel[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    cv2.putText(panel, titulo, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1)
    return panel


def _frame_referencia(tecnica, segundo):
    """
    Saca del video el fotograma del segundo indicado.

    Va por TIEMPO y no por indice a proposito: cuando el patron se ha generado
    recortando un tramo (--desde/--hasta), el indice dentro de la secuencia ya
    no coincide con el numero de fotograma del video. Buscando por indice se
    acababa mostrando el fotograma 49 del video, que es la caratula, en vez del
    segundo 45 que es donde esta la tecnica.
    """
    cap = cv2.VideoCapture(tecnica.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(segundo * fps)))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def pantalla_resultado(alumno, tecnica, resultado, frames_alumno, seq_alumno,
                       seq_ref, nota_maestro=None):
    """Lienzo con la nota, el desglose, las medidas y la comparacion visual."""
    lienzo = np.full((870, 1180, 3), FONDO, dtype=np.uint8)

    cv2.putText(lienzo, "%s  -  %s" % (alumno, tecnica.nombre), (36, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, BLANCO, 2)

    nota = resultado["nota_10"] if nota_maestro is None else nota_maestro
    color = _color_nota(nota)
    cv2.putText(lienzo, "%.1f" % nota, (36, 150), cv2.FONT_HERSHEY_SIMPLEX, 3.2, color, 6)
    cv2.putText(lienzo, "/ 10", (215, 150), cv2.FONT_HERSHEY_SIMPLEX, 1.0, GRIS, 2)
    if nota_maestro is not None:
        cv2.putText(lienzo, "nota del sabum-nim  (automatica: %.1f)" % resultado["nota_10"],
                    (36, 182), cv2.FONT_HERSHEY_SIMPLEX, 0.5, AMBAR, 1)

    # Desglose con barras
    y = 240
    for criterio, valor in resultado["desglose"].items():
        cv2.putText(lienzo, criterio, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1)
        cv2.rectangle(lienzo, (170, y - 12), (170 + 200, y + 2), (45, 45, 50), -1)
        cv2.rectangle(lienzo, (170, y - 12), (170 + int(2 * valor), y + 2),
                      _color_nota(valor / 10.0), -1)
        cv2.putText(lienzo, "%.0f" % valor, (382, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, BLANCO, 1)
        y += 30

    # Medidas comparadas
    m, r = resultado["metricas"], resultado["metricas_referencia"]
    y += 18
    cv2.putText(lienzo, "MEDIDAS", (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, AMBAR, 1)
    cv2.putText(lienzo, "alumno", (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRIS, 1)
    cv2.putText(lienzo, "patron", (350, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRIS, 1)
    y += 26
    filas = [
        ("brazo ejecutor", m["brazo_ejecutor"], r["brazo_ejecutor"]),
        ("altura tecnica", m["altura_tecnica"].split()[0], r["altura_tecnica"].split()[0]),
        ("apertura postura", "%.0f cm" % m["apertura_lateral_cm"],
         "%.0f cm" % r["apertura_lateral_cm"]),
        ("duracion", "%.1f s" % m["duracion_s"], "%.1f s" % r["duracion_s"]),
    ]
    for etiqueta, va, vb in filas:
        igual = str(va) == str(vb)
        cv2.putText(lienzo, etiqueta, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRIS, 1)
        cv2.putText(lienzo, str(va), (250, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                    BLANCO if igual else AMBAR, 1)
        cv2.putText(lienzo, str(vb), (350, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, GRIS, 1)
        y += 26

    # Que tramo de la grabacion se ha evaluado. Con la camara del dojang
    # grabando continuamente, saber esto es lo que permite entender la nota.
    seg = resultado["diagnostico"].get("segmento_evaluado")
    if seg:
        cv2.putText(lienzo, "de %.0f s grabados se evaluo %.1f - %.1f s"
                    % (resultado["diagnostico"]["grabacion_s"], seg[0], seg[1]),
                    (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.42, VERDE, 1)
        y += 24

    # Errores y observaciones
    y += 16
    for error in resultado["errores"][:3]:
        cv2.putText(lienzo, "! " + error[:78], (36, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ROJO, 1)
        y += 24
    for linea in feedback_from_scores(resultado)[len(resultado["errores"]):][:3]:
        cv2.putText(lienzo, "- " + linea[:78], (36, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, VERDE, 1)
        y += 24

    # Comparacion visual en la pose clave
    try:
        i_alumno = F.key_pose_index(seq_alumno)
        i_ref = F.key_pose_index(seq_ref)

        frame_alumno = (frames_alumno[min(i_alumno, len(frames_alumno) - 1)]
                        if frames_alumno else None)
        panel_a = _recuadro_pose(frame_alumno, seq_alumno.xy[i_alumno], "ALUMNO", AMBAR)
        panel_b = _recuadro_pose(_frame_referencia(tecnica, float(seq_ref.t[i_ref])),
                                 seq_ref.xy[i_ref], "PATRON", VERDE)
        lienzo[100:100 + panel_a.shape[0], 760:760 + panel_a.shape[1]] = panel_a
        lienzo[400:400 + panel_b.shape[0], 760:760 + panel_b.shape[1]] = panel_b

        if frames_alumno:
            n = len(seq_alumno)
            idx = [0, min(i_alumno, n - 1), n - 1]
            idx = [min(i, len(frames_alumno) - 1) for i in idx]
            tira = _tira_frames(frames_alumno, idx,
                                [seq_alumno.xy[min(i, n - 1)] for i in [0, i_alumno, n - 1]],
                                "TRAMO EVALUADO", AMBAR)
            lienzo[700:700 + tira.shape[0], 760:760 + tira.shape[1]] = tira
    except (IndexError, ValueError, cv2.error):
        cv2.putText(lienzo, "(sin comparacion visual)", (780, 300),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1)

    cv2.putText(lienzo,
                "SABUM-NIM:  flechas o + -  ajustar nota   |   ENTER confirmar   |   ESC dejar la automatica",
                (36, 845), cv2.FONT_HERSHEY_SIMPLEX, 0.48, GRIS, 1)
    return lienzo


def pantalla_no_evaluable(alumno, tecnica, motivo):
    """
    Pantalla de "no te he visto". Deliberadamente NO lleva nota: el problema es
    de la camara, no del practicante, y mezclarlo con un numero bajo confunde a
    quien mira y desacredita al sistema.
    """
    lienzo = np.full((420, 900, 3), FONDO, dtype=np.uint8)
    cv2.putText(lienzo, "%s  -  %s" % (alumno, tecnica.nombre), (36, 46),
                cv2.FONT_HERSHEY_SIMPLEX, 0.75, BLANCO, 2)
    cv2.putText(lienzo, "NO SE HA PODIDO EVALUAR", (36, 130),
                cv2.FONT_HERSHEY_SIMPLEX, 1.2, AMBAR, 3)
    cv2.putText(lienzo, "La camara no ha visto bien la tecnica.", (36, 175),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, BLANCO, 1)

    y = 225
    for linea in _partir(motivo, 74):
        cv2.putText(lienzo, linea, (36, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, GRIS, 1)
        y += 28

    cv2.putText(lienzo, "No se guarda ninguna nota. Repite la grabacion.", (36, y + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, VERDE, 1)
    cv2.putText(lienzo, "Cualquier tecla para cerrar", (36, 390),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, GRIS, 1)

    cv2.imshow(VENTANA, lienzo)
    esperar_tecla()
    cv2.destroyAllWindows()


def _partir(texto, ancho):
    """Parte un texto en lineas de como mucho `ancho` caracteres."""
    palabras, lineas, actual = texto.split(), [], ""
    for palabra in palabras:
        if len(actual) + len(palabra) + 1 > ancho:
            lineas.append(actual)
            actual = palabra
        else:
            actual = (actual + " " + palabra).strip()
    if actual:
        lineas.append(actual)
    return lineas


def revisar_con_sabum(alumno, tecnica, resultado, frames, seq_alumno, seq_ref):
    """
    Deja al maestro ajustar la nota antes de guardar. El sistema propone, el
    sabum-nim decide: es lo que mantiene la autoridad donde debe estar y lo que
    genera los datos para calibrar despues.
    """
    nota = None
    while True:
        lienzo = pantalla_resultado(alumno, tecnica, resultado, frames,
                                    seq_alumno, seq_ref, nota)
        cv2.imshow(VENTANA, lienzo)
        tecla = esperar_tecla()

        if tecla == 27:
            cv2.destroyAllWindows()
            return None
        if tecla in (13, 10):
            cv2.destroyAllWindows()
            return nota
        if tecla in (2490368, 82, ord("+"), ord("=")):
            nota = min(10.0, round((resultado["nota_10"] if nota is None else nota) + 0.5, 1))
        if tecla in (2621440, 84, ord("-"), ord("_")):
            nota = max(0.0, round((resultado["nota_10"] if nota is None else nota) - 0.5, 1))


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description="Graba al alumno y califica la tecnica.")
    ap.add_argument("--alumno", default="Alumno")
    ap.add_argument("--tecnica", help="Nombre (o parte) de la tecnica; si falta, se elige en pantalla")
    ap.add_argument("--camera", default="0", help="Indice de webcam o URL rtsp:// del dojang")
    ap.add_argument("--countdown", type=int, default=3)
    ap.add_argument("--max-segundos", type=int, default=120)
    ap.add_argument("--segundos", type=int,
                    help="Graba exactamente N segundos y para sola. Evita tener "
                         "que ir al teclado a pulsar 'q', que mete un primer "
                         "plano de la cara al final de cada grabacion")
    ap.add_argument("--manos", action="store_true",
                    help="Dibuja los dedos (baja los fps: no usar al evaluar)")
    ap.add_argument("--no-window", action="store_true", help="Sin ventana (pruebas)")
    args = ap.parse_args()

    try:
        camera = int(args.camera)
    except ValueError:
        camera = args.camera

    tecnicas = catalog.cargar_catalogo()
    if args.tecnica:
        tecnica = catalog.buscar(args.tecnica)
    elif args.no_window:
        raise SystemExit("Sin ventana hay que indicar --tecnica.")
    else:
        tecnica = menu_tecnica(tecnicas, camera)

    print("Tecnica: %s" % tecnica.etiqueta)
    if not tecnica.fiable:
        print("AVISO: el patron de esta tecnica solo tiene deteccion en el %.0f%% "
              "de los fotogramas. Las medidas pueden salir incoherentes. "
                "Regeneralo recortando el tramo bueno: python "
                        "rebuild_references.py --force --solo \"%s\" --desde S --hasta S"
                % (tecnica.calidad * 100, tecnica.nombre[:30])
            )
    seq_ref = tecnica.cargar_referencia()

    print("Abriendo camara...")
    seq_alumno, frames = capturar(
        camera=camera, mostrar=not args.no_window, cuenta_atras=args.countdown,
        max_segundos=args.segundos or args.max_segundos,
        dibujar_manos=args.manos, parar_sola=args.segundos is not None)

    # Antes de puntuar nada: comprobar que la camara ha visto al alumno.
    # Poner una nota bajisima cuando en realidad no se le ha visto es peor que
    # no dar nota, porque parece que el sistema le esta juzgando a el.
    if seq_alumno is None:
        sirve, motivo = False, "No se ha grabado ningun fotograma."
    else:
        sirve, motivo = calidad_captura(seq_alumno)

    if not sirve:
        print("\nNO SE HA PODIDO EVALUAR: %s" % motivo)
        if not args.no_window:
            pantalla_no_evaluable(args.alumno, tecnica, motivo)
        return 1

    resultado = score_technique(seq_alumno, seq_ref)

    print("\n=== %s - %s ===" % (args.alumno, tecnica.nombre))
    print("NOTA: %.1f / 10  (%.1f / 100)" % (resultado["nota_10"], resultado["nota_final"]))
    for criterio, valor in resultado["desglose"].items():
        print("  - %-14s %5.1f/100" % (criterio, valor))
    for error in resultado["errores"]:
        print("  ! %s" % error)

    nota_maestro = None
    if not args.no_window:
        nota_maestro = revisar_con_sabum(args.alumno, tecnica, resultado,
                                         frames, seq_alumno, seq_ref)

    ruta = session.guardar(args.alumno, tecnica.nombre, resultado,
                           etiqueta=tecnica.etiqueta, secuencia=seq_alumno)
    if nota_maestro is not None:
        session.corregir(ruta, nota_maestro, sabum="sabum-nim")
        print("Nota corregida por el sabum-nim: %.1f" % nota_maestro)
    print("Sesion guardada en %s" % ruta)
    return 0


if __name__ == "__main__":
    sys.exit(main())
