#!/usr/bin/env python3
"""
analyze_tul.py
Analiza una ejecucion ya grabada y calcula la nota, sin necesidad de camara.

    python analyze_tul.py --student alumno.mp4 --reference "Videos/tul/Chon-Ji/Chon-Ji.mp4"

Acepta indistintamente videos (.mp4) o patrones ya extraidos (.npz), lo que
permite reprocesar en segundos sin volver a pasar MediaPipe:

    python analyze_tul.py --student sesion.npz --reference "Videos/tul/Chon-Ji/reference_pose.npz"
"""

import argparse
import json
import sys

from pose_utils import PoseSequence, extract_pose_sequence
from scoring import feedback_from_scores, score_technique


def cargar(ruta):
    """Carga un .npz ya extraido o extrae la pose de un video."""
    if ruta.lower().endswith(".npz"):
        return PoseSequence.load(ruta)
    print("Procesando video: %s" % ruta)
    return extract_pose_sequence(ruta)


def imprimir(result, alumno="Alumno", tecnica="Tecnica"):
    print("\n=== Resultado - %s - %s ===" % (alumno, tecnica))
    print("NOTA: %.1f / 10   (%.1f / 100)\n" % (result["nota_10"], result["nota_final"]))

    print("Desglose por criterio:")
    for criterio, valor in result["desglose"].items():
        peso = result["pesos"][criterio]
        print("  - %-14s: %5.1f/100  (peso %d%%)" % (criterio, valor, int(peso * 100)))

    m, r = result["metricas"], result["metricas_referencia"]
    print("\nMedidas en la pose clave        alumno      referencia")
    print("  - brazo ejecutor      : %10s  %10s" % (m["brazo_ejecutor"], r["brazo_ejecutor"]))
    print("  - separacion de pies  : %7.1f cm  %7.1f cm" % (m["separacion_pies_cm"], r["separacion_pies_cm"]))
    print("  - apertura de postura : %7.1f cm  %7.1f cm" % (m["apertura_lateral_cm"], r["apertura_lateral_cm"]))
    print("  - altura de la tecnica: %10s  %10s" % (m["altura_tecnica"], r["altura_tecnica"]))
    print("  - duracion            : %8.2f s  %8.2f s" % (m["duracion_s"], r["duracion_s"]))

    if result["errores"]:
        print("\nErrores detectados:")
        for e in result["errores"]:
            print("  ! %s" % e)

    print("\nObservaciones:")
    for c in feedback_from_scores(result):
        print("  - %s" % c)
    print()


def main():
    ap = argparse.ArgumentParser(description="Analiza una ejecucion y calcula la nota.")
    ap.add_argument("--student", required=True, help="Video o .npz del alumno")
    ap.add_argument("--reference", required=True, help="Video o .npz de referencia")
    ap.add_argument("--alumno", default="Alumno")
    ap.add_argument("--tecnica", default="Tecnica")
    ap.add_argument("--json-out", help="Guardar el resultado en un archivo JSON")
    args = ap.parse_args()

    result = score_technique(cargar(args.student), cargar(args.reference))
    imprimir(result, args.alumno, args.tecnica)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("Resultado guardado en %s" % args.json_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
