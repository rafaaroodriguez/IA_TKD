import argparse
import json

from pose_utils import extract_pose_sequence, generate_synthetic_sequence
from scoring import score_technique, feedback_from_scores

def run(student_seq, reference_seq, alumno="Alumno", tecnica="Tul"):
    result = score_technique(student_seq, reference_seq)
    feedback = feedback_from_scores(result)

    print(f"\n=== Resultado — {alumno} — {tecnica} ===")
    print(f"Nota final: {result['nota_final']} / 100\n")
    print("Desglose por criterio:")
    for criterio, valor in result["desglose"].items():
        peso = result["pesos"][criterio]
        print(f"  - {criterio:14s}: {valor:5.1f}/100  (peso {int(peso*100)}%)")
    print("\nObservaciones:")
    for c in feedback:
        print(f"  - {c}")
    print()
    return result

def main():
    parser = argparse.ArgumentParser(description="Analiza un tul y calcula una nota 1-100.")
    parser.add_argument("--student", help="Video del alumno")
    parser.add_argument("--reference", help="Video de referencia (patron oficial)")
    parser.add_argument("--alumno", default="Alumno", help="Nombre del alumno")
    parser.add_argument("--tecnica", default="Tul", help="Nombre de la tecnica/tul")
    parser.add_argument("--demo", action="store_true", help="Ejecutar con datos sinteticos de prueba")
    parser.add_argument("--json-out", help="Guardar resultado en un archivo JSON")
    args = parser.parse_args()

    if args.demo or not (args.student and args.reference):
        print("Modo demo: generando secuencias sinteticas (no se requieren videos).")
        reference_seq = generate_synthetic_sequence(n_frames=90, noise=0.0, seed=1)
        student_seq = generate_synthetic_sequence(
            n_frames=92, noise=0.02, seed=4, amplitude_scale=0.9
        )
        result = run(student_seq, reference_seq, args.alumno, args.tecnica + " (demo)")
    else:
        print(f"Procesando video del alumno: {args.student}")
        student_seq = extract_pose_sequence(args.student)
        print(f"Procesando video de referencia: {args.reference}")
        reference_seq = extract_pose_sequence(args.reference)
        result = run(student_seq, reference_seq, args.alumno, args.tecnica)

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(result, f, indent=2)
        print(f"Resultado guardado en {args.json_out}")

if __name__ == "__main__":
    main()