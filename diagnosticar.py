#!/usr/bin/env python3
"""
diagnosticar.py
Analiza una captura guardada y explica por que salio la nota que salio.

    python diagnosticar.py Sesiones/Rafa_..._20260828_120000.npz --tecnica "an palmok"

Existe porque diagnosticar desde una captura de pantalla es adivinar. Con la
captura de pose se puede ver el perfil de movimiento segundo a segundo, si el
practicante sale suficientemente grande en el encuadre, donde encaja mejor la
tecnica y si hubo momentos sin deteccion.
"""

import argparse
import glob
import os
import sys

import numpy as np

import catalog
import features as F
from pose_utils import PoseSequence
from scoring import (dtw_subsequence, estimate_tolerance, localizar_ejecucion,
                     prepare, score_technique)

# Por debajo de esta altura en el encuadre MediaPipe empieza a fallar
ALTURA_MINIMA_ENCUADRE = 0.35


def perfil_movimiento(seq, pasos=40):
    """Cuanto se mueve el practicante a lo largo de la grabacion."""
    feats = F.feature_matrix(seq)
    vel = np.linalg.norm(np.diff(feats, axis=0), axis=1)
    if len(vel) < pasos:
        return seq.t[:-1], vel
    bordes = np.linspace(0, len(vel), pasos + 1).astype(int)
    t = np.array([seq.t[bordes[i]] for i in range(pasos)])
    v = np.array([np.nanmean(vel[bordes[i]:bordes[i + 1]]) for i in range(pasos)])
    return t, v


def altura_en_encuadre(seq):
    """
    Fraccion de la altura de la imagen que ocupa el practicante.

    Es determinante: MediaPipe se degrada mucho con personas pequenas, y en un
    dojang con la camara al fondo es facil quedarse por debajo del limite util.
    """
    cabeza = seq.xy[:, F.IDX["nose"], 1]
    pies = np.nanmax(np.stack([seq.xy[:, F.IDX["left_ankle"], 1],
                               seq.xy[:, F.IDX["right_ankle"], 1]]), axis=0)
    alturas = pies - cabeza
    alturas = alturas[np.isfinite(alturas)]
    return float(np.nanmedian(alturas)) if len(alturas) else 0.0


def barra(valor, maximo, ancho=44):
    n = int(round(ancho * valor / max(maximo, 1e-9)))
    return "#" * n


def main():
    ap = argparse.ArgumentParser(description="Analiza una captura guardada.")
    ap.add_argument("captura", nargs="?",
                    help="Archivo .npz de la sesion (por defecto, el mas reciente)")
    ap.add_argument("--tecnica", help="Tecnica contra la que comparar")
    args = ap.parse_args()

    if not args.captura:
        capturas = sorted(glob.glob(os.path.join("Sesiones", "*.npz")),
                          key=os.path.getmtime, reverse=True)
        if not capturas:
            raise SystemExit("No hay ninguna captura en Sesiones/. Graba una "
                             "sesion con live_capture.py.")
        args.captura = capturas[0]
        print("Analizando la captura mas reciente: %s" % args.captura)

    if not os.path.exists(args.captura):
        raise SystemExit("No existe: %s" % args.captura)

    seq = PoseSequence.load(args.captura)

    print("\n=== CAPTURA ===")
    print("  duracion            %.1f s  (%d fotogramas)" % (seq.duration, len(seq)))
    print("  deteccion           %.0f%%" % (seq.detection_rate * 100))

    altura = altura_en_encuadre(seq)
    aviso = "" if altura >= ALTURA_MINIMA_ENCUADRE else "  <-- DEMASIADO PEQUENO"
    print("  altura en encuadre  %.0f%% de la imagen%s" % (altura * 100, aviso))
    if altura < ALTURA_MINIMA_ENCUADRE:
        print("      Acercate a la camara o acercala a ti. Por debajo del %.0f%% "
              "MediaPipe" % (ALTURA_MINIMA_ENCUADRE * 100))
        print("      pierde precision y las medidas dejan de ser fiables.")

    canon, _ = F.canonical_frame(seq.world)
    print("  fiabilidad profund. %.2f" % F.depth_reliability(canon))

    print("\n=== MOVIMIENTO SEGUNDO A SEGUNDO ===")
    print("  (para ver DONDE hiciste la tecnica y donde estabas quieto)\n")
    t, v = perfil_movimiento(seq)
    vmax = float(np.nanmax(v)) if len(v) else 1.0
    for ti, vi in zip(t, v):
        print("   %5.1fs |%s" % (ti, barra(vi, vmax)))

    if not args.tecnica:
        print("\n  (usa --tecnica NOMBRE para comparar contra un patron)\n")
        return 0

    tecnica = catalog.buscar(args.tecnica)
    ref = tecnica.cargar_referencia()
    print("\n=== COMPARACION CON %s ===" % tecnica.nombre)

    preparada = prepare(seq)
    fr = F.feature_matrix(prepare(ref))
    _, i0, i1 = dtw_subsequence(F.feature_matrix(preparada), fr)
    print("  tramo que mejor encaja:  %.1f - %.1f s  (%.1f s)"
          % (preparada.t[i0], preparada.t[i1], preparada.t[i1] - preparada.t[i0]))
    print("  el patron dura           %.1f s" % prepare(ref).duration)

    resultado = score_technique(seq, ref, tolerance=estimate_tolerance(ref))
    print("\n  nota %.1f / 10" % resultado["nota_10"])
    for criterio, valor in resultado["desglose"].items():
        print("    %-14s %5.1f" % (criterio, valor))

    m, r = resultado["metricas"], resultado["metricas_referencia"]
    print("\n  %-22s %-16s %s" % ("", "alumno", "patron"))
    for clave in ("brazo_ejecutor", "altura_tecnica", "apertura_lateral_cm",
                  "separacion_pies_cm", "duracion_s"):
        print("    %-20s %-16s %s" % (clave, m[clave], r[clave]))

    # Comparacion de la postura a lo largo del tiempo. Es la que resolvio el
    # primer caso real: el alumno hacia el movimiento de brazos pero nunca
    # llegaba a separar los pies, y con solo las medias no se veia. Mirando el
    # MAXIMO de toda la ejecucion se distingue "nunca llego a la postura" de
    # "la hizo un momento y la deshizo".
    print("\n  POSTURA A LO LARGO DE LA EJECUCION (anchos de hombro)")
    ref_prep = prepare(ref)
    for nombre, sec in (("tu", preparada), ("patron", ref_prep)):
        canon_s, _ = F.canonical_frame(sec.world)
        sep = np.linalg.norm(canon_s[:, F.IDX["right_ankle"]]
                             - canon_s[:, F.IDX["left_ankle"]], axis=1)
        print("    %-8s min %.2f   mediana %.2f   MAXIMO %.2f"
              % (nombre, np.nanmin(sep), np.nanmedian(sep), np.nanmax(sep)))

    canon_a, _ = F.canonical_frame(preparada.world)
    canon_r, _ = F.canonical_frame(ref_prep.world)
    max_a = np.nanmax(np.linalg.norm(canon_a[:, F.IDX["right_ankle"]]
                                     - canon_a[:, F.IDX["left_ankle"]], axis=1))
    max_r = np.nanmax(np.linalg.norm(canon_r[:, F.IDX["right_ankle"]]
                                     - canon_r[:, F.IDX["left_ankle"]], axis=1))
    if max_a < 0.6 * max_r:
        print("\n    -> NO LLEGAS A LA POSTURA en ningun momento de la ejecucion.")
        print("       Ni siquiera en tu mejor fotograma separas los pies lo que")
        print("       marca el patron. No es un problema de medida: es que la")
        print("       tecnica se esta haciendo solo con los brazos.")

    # Sobre el MISMO tramo que ha evaluado el motor, llamando a la misma
    # funcion en vez de replicar el recorte. Mirando la grabacion entera el
    # rato que el alumno esta de pie pesa mas que la tecnica y sale otro brazo:
    # el informe llego a decir "derecho" en la tabla e "izquierdo" tres lineas
    # mas abajo, siendo la misma ejecucion. Y recortando a mano tampoco
    # coincidia, porque localizar_ejecucion anade margen y vuelve a recortar.
    tramo = preparada
    if preparada.duration > 1.5 * ref_prep.duration:
        tramo = localizar_ejecucion(preparada, ref_prep)[0]
    lado, detalle = F.executing_arm(tramo)
    print("\n  brazo ejecutor: %s (confianza %.2f)" % (lado, detalle["confianza"]))
    if detalle["confianza"] < 0.25:
        print("      Confianza baja: los dos brazos se mueven parecido. Suele")
        print("      pasar cuando la tecnica no se llego a ejecutar del todo.")

    if resultado["errores"]:
        print("\n  errores detectados:")
        for e in resultado["errores"]:
            print("    ! %s" % e)

    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
