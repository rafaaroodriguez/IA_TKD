#!/usr/bin/env python3
"""
rebuild_references.py
Regenera el patron de pose de cada video de Videos/ en el formato nuevo
(reference_pose.npz: world 3D + timestamps + confianza).

Informa de la tasa de deteccion de cada video. Es un dato importante: las
referencias antiguas descartaban en silencio los frames sin deteccion y solo
conservaban el 40-50% del video, lo que destrozaba la linea de tiempo.

    python rebuild_references.py [--force] [--solo TEXTO]
"""

import argparse
import json
import os
import sys
import time

from pose_utils import extract_pose_sequence

VIDEOS_DIR = "Videos"
REFERENCE_NAME = "reference_pose.npz"
RECORTE_NAME = "recorte.json"


def find_videos(root=VIDEOS_DIR):
    for dirpath, _dirnames, filenames in os.walk(root):
        for fn in sorted(filenames):
            if fn.lower().endswith((".mp4", ".mov", ".avi", ".mkv")):
                yield os.path.join(dirpath, fn)


def leer_recorte(carpeta):
    """
    Lee el tramo util guardado junto al video, si lo hay.

    Los recortes se guardan en el repositorio a proposito. Los videos tutorial
    traen caratula, explicaciones y la tecnica repetida a los dos lados, y hay
    que quedarse con un trozo concreto; si ese trozo solo vive en la cabeza de
    quien lo genero, al regenerar las referencias en otro ordenador salen
    patrones peores sin que nadie se entere.
    """
    ruta = os.path.join(carpeta, RECORTE_NAME)
    if not os.path.exists(ruta):
        return None, None
    with open(ruta, encoding="utf-8") as f:
        d = json.load(f)
    return d.get("desde"), d.get("hasta")


def main():
    ap = argparse.ArgumentParser(description="Regenera las referencias de pose.")
    ap.add_argument("--force", action="store_true",
                    help="Regenera aunque el .npz ya exista")
    ap.add_argument("--solo", help="Solo los videos cuya ruta contenga este texto")
    ap.add_argument("--desde", type=float,
                    help="Segundo inicial del tramo util (para recortar tutoriales)")
    ap.add_argument("--hasta", type=float, help="Segundo final del tramo util")
    args = ap.parse_args()

    videos = list(find_videos())
    if args.solo:
        videos = [v for v in videos if args.solo.lower() in v.lower()]
    if not videos:
        print("No se encontro ningun video en %s/" % VIDEOS_DIR)
        return 1

    print("Regenerando %d referencia(s)\n" % len(videos))
    problemas = []

    for video in videos:
        carpeta = os.path.dirname(video)
        # los videos que estan en una subcarpeta refs/ son ejecuciones extra de
        # la misma tecnica: cada uno guarda su propio .npz al lado
        if os.path.basename(carpeta).lower() == "refs":
            out = os.path.splitext(video)[0] + ".npz"
        else:
            out = os.path.join(carpeta, REFERENCE_NAME)
        nombre = os.path.relpath(video, VIDEOS_DIR)

        if os.path.exists(out) and not args.force:
            print("  = %-62s (ya existe, usa --force)" % nombre[:62])
            continue

        desde, hasta = leer_recorte(carpeta)
        if args.desde is not None or args.hasta is not None:
            desde, hasta = args.desde, args.hasta   # la linea de comandos manda
        recorte = ("  [%.1f-%.1f s]" % (desde or 0, hasta or 0)) if desde or hasta else ""

        t0 = time.time()
        seq = extract_pose_sequence(video, desde=desde, hasta=hasta)
        seq.save(out)
        rate = seq.detection_rate

        marca = "OK" if rate >= 0.9 else ("!!" if rate < 0.6 else " *")
        print("  %s %-52s %4d frames  %5.1fs  deteccion %5.1f%%%s"
              % (marca, nombre[:52], len(seq), seq.duration, rate * 100, recorte))
        if rate < 0.9:
            problemas.append((nombre, rate))

    if problemas:
        print("\nAtencion: deteccion baja en %d video(s). Suele ser encuadre "
              "lejano, poca luz o que la persona sale parcialmente." % len(problemas))
        for nombre, rate in problemas:
            print("  - %s (%.1f%%)" % (nombre, rate * 100))

    return 0


if __name__ == "__main__":
    sys.exit(main())
