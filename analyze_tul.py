#!/usr/bin/env python3
"""
analyze_tul.py
Evalua una ejecucion ya grabada, sin necesidad de camara.

Es la via para el dojang: se graba con el movil y se procesa despues, en vez de
tener que poner al alumno delante del portatil.

    python analyze_tul.py --student Saul.mp4 --tecnica "an palmok" --alumno "Saul"

La tecnica se busca en el catalogo (Videos/), asi que aprovecha todas las
ejecuciones de referencia que haya. Tambien admite una ruta concreta:

    python analyze_tul.py --student Saul.mp4 --reference ruta/al/patron.npz

Acepta indistintamente videos (.mp4) o poses ya extraidas (.npz), lo que
permite reprocesar en segundos sin volver a pasar MediaPipe.
"""

import argparse
import json
import sys

import catalog
import session
from pose_utils import PoseSequence, calidad_captura, extract_pose_sequence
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
        peso = result["pesos"].get(criterio, 0.0)
        print("  - %-14s: %5.1f/100  (peso %d%%)" % (criterio, valor, round(peso * 100)))

    m, r = result["metricas"], result["metricas_referencia"]
    print("\nMedidas en la pose clave        alumno      referencia")
    print("  - brazo ejecutor      : %10s  %10s" % (m["brazo_ejecutor"], r["brazo_ejecutor"]))
    print("  - separacion de pies  : %7.1f cm  %7.1f cm"
          % (m["separacion_pies_cm"], r["separacion_pies_cm"]))
    print("  - apertura de postura : %7.1f cm  %7.1f cm"
          % (m["apertura_lateral_cm"], r["apertura_lateral_cm"]))
    print("  - altura de la tecnica: %10s  %10s" % (m["altura_tecnica"], r["altura_tecnica"]))
    print("  - duracion            : %8.2f s  %8.2f s" % (m["duracion_s"], r["duracion_s"]))

    seg = result["diagnostico"].get("segmento_evaluado")
    if seg:
        print("  - de %.0f s grabados se evaluo %.1f - %.1f s"
              % (result["diagnostico"]["grabacion_s"], seg[0], seg[1]))

    if result["errores"]:
        print("\nErrores detectados:")
        for e in result["errores"]:
            print("  ! %s" % e)

    print("\nObservaciones:")
    for c in feedback_from_scores(result):
        print("  - %s" % c)
    print()


def main():
    ap = argparse.ArgumentParser(description="Evalua una ejecucion ya grabada.")
    ap.add_argument("--student", required=True, help="Video o .npz del alumno")
    ap.add_argument("--tecnica", help="Nombre (o parte) de la tecnica del catalogo")
    ap.add_argument("--reference", help="Ruta concreta al patron, si no se usa --tecnica")
    ap.add_argument("--alumno", default="Alumno")
    ap.add_argument("--json-out", help="Guardar el resultado en un archivo JSON")
    ap.add_argument("--no-guardar", action="store_true",
                    help="No registrar la sesion (por defecto si se registra, "
                         "para que aparezca en el panel de clase)")
    args = ap.parse_args()

    if not args.tecnica and not args.reference:
        raise SystemExit("Indica --tecnica NOMBRE o --reference ruta.npz")

    # El nombre con el que se registra la sesion sale SIEMPRE del catalogo si
    # la tecnica existe ahi, aunque se haya pasado --reference a mano. Si no,
    # la misma tecnica queda guardada con dos nombres distintos segun el flag
    # que se usara ("an palmok" o "Gunnun so an palmok kaunde yop makgi"), y el
    # historial del alumno se parte en dos en el panel de clase.
    tecnica = None
    if args.tecnica:
        try:
            tecnica = catalog.buscar(args.tecnica)
        except LookupError:
            tecnica = None  # etiqueta libre, no esta en el catalogo

    if tecnica is not None:
        nombre_tecnica, etiqueta = tecnica.nombre, tecnica.etiqueta
        if not tecnica.fiable:
            print("AVISO: el patron de %s solo tiene deteccion en el %.0f%% de "
                  "los fotogramas." % (tecnica.nombre, tecnica.calidad * 100))
    else:
        nombre_tecnica = etiqueta = args.tecnica or "Tecnica"

    if args.reference:
        referencias = [cargar(args.reference)]
    elif tecnica is not None:
        # Todas las ejecuciones de referencia disponibles, no solo una
        referencias = tecnica.cargar_referencias()
    else:
        raise SystemExit(
            "'%s' no esta en el catalogo. Indica --reference ruta.npz o usa uno "
            "de estos nombres:\n  %s"
            % (args.tecnica, "\n  ".join(t.nombre for t in catalog.cargar_catalogo())))

    alumno_seq = cargar(args.student)

    sirve, motivo = calidad_captura(alumno_seq)
    if not sirve:
        print("\nNO SE HA PODIDO EVALUAR: %s" % motivo)
        return 1

    result = score_technique(alumno_seq, referencias)
    imprimir(result, args.alumno, nombre_tecnica)

    # Registrar la sesion es lo que alimenta el panel de clase. Sin esto, todo
    # lo que se evalue desde video quedaba fuera del historial del alumno, que
    # es justo el flujo del dojang: grabar con el movil y procesar despues.
    if not args.no_guardar:
        ruta = session.guardar(args.alumno, nombre_tecnica, result,
                               etiqueta=etiqueta, secuencia=alumno_seq)
        print("Sesion guardada en %s" % ruta)

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("Resultado guardado en %s" % args.json_out)

    return 0


if __name__ == "__main__":
    sys.exit(main())
