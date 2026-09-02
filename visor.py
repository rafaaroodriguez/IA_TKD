#!/usr/bin/env python3
"""
visor.py
Convierte una ficha anonima en una pagina que el alumno puede ver.

    python visor.py Sesiones/Rafa_..._20260828_120000.ficha.json
    python visor.py                       (coge la mas reciente)

Sale un HTML autonomo, sin dependencias, que se abre en el movil: la tecnica
animada sobre un muneco estandar, con la nota y lo que hay que corregir.

La figura NO es el cuerpo del alumno. Se dibuja con longitudes de hueso iguales
para todos; lo unico suyo es el movimiento. Eso es justo lo que se guarda.
"""

import argparse
import glob
import json
import os
import sys
import webbrowser

import numpy as np

import ficha as F_ficha

# Huesos a trazar y de que lado son, para poder colorear izquierda y derecha
TRAZOS = [
    ("hip_c", "shoulder_c", "centro"), ("shoulder_c", "nose", "centro"),
    ("left_shoulder", "right_shoulder", "centro"),
    ("left_hip", "right_hip", "centro"),
    ("shoulder_c", "left_shoulder", "izq"), ("left_shoulder", "left_elbow", "izq"),
    ("left_elbow", "left_wrist", "izq"),
    ("hip_c", "left_hip", "izq"), ("left_hip", "left_knee", "izq"),
    ("left_knee", "left_ankle", "izq"), ("left_ankle", "left_foot_index", "izq"),
    ("shoulder_c", "right_shoulder", "der"), ("right_shoulder", "right_elbow", "der"),
    ("right_elbow", "right_wrist", "der"),
    ("hip_c", "right_hip", "der"), ("right_hip", "right_knee", "der"),
    ("right_knee", "right_ankle", "der"),
    ("right_ankle", "right_foot_index", "der"),
]


def _proyectar(puntos, orden, vista="frente"):
    """
    3D del marco del cuerpo -> 2D de pantalla.

    De frente se usan (derecha, arriba); de lado, (adelante, arriba). La y se
    invierte porque en pantalla crece hacia abajo.
    """
    eje = 0 if vista == "frente" else 2
    xy = np.stack([puntos[:, :, eje], -puntos[:, :, 1]], axis=2)

    # Encuadre comun a toda la animacion: si se recalcula por fotograma, la
    # figura "nada" dentro del lienzo en vez de moverse.
    minimo = np.nanmin(xy.reshape(-1, 2), axis=0)
    maximo = np.nanmax(xy.reshape(-1, 2), axis=0)
    centro = (minimo + maximo) / 2.0
    escala = 260.0 / max(float(np.max(maximo - minimo)), 1e-6)
    xy = (xy - centro) * escala + np.array([170.0, 180.0])

    return {n: np.round(xy[:, i, :], 1).tolist() for i, n in enumerate(orden)}


def construir_html(datos, titulo="Tu tecnica"):
    puntos, orden = F_ficha.reconstruir(datos)
    frente = _proyectar(puntos, orden, "frente")
    lado = _proyectar(puntos, orden, "lado")

    nota = datos.get("nota_10")
    medidas = datos.get("medidas", {})
    errores = datos.get("errores", [])
    desglose = datos.get("desglose", {})

    color = "#4cc47c" if (nota or 0) >= 7.5 else ("#e8ab2e" if (nota or 0) >= 5 else "#e8635a")

    filas_desglose = "".join(
        '<div class="crit"><span>%s</span><div class="barra">'
        '<i style="width:%.0f%%;background:%s"></i></div><b>%.0f</b></div>'
        % (k, v, "#4cc47c" if v >= 75 else ("#e8ab2e" if v >= 50 else "#e8635a"), v)
        for k, v in desglose.items())

    lista_errores = "".join("<li>%s</li>" % e for e in errores)
    bloque_errores = ('<section class="tarjeta"><h2>A corregir</h2><ul class="errores">%s</ul></section>'
                      % lista_errores) if errores else ""

    filas_medidas = "".join(
        '<div class="medida"><span>%s</span><b>%s</b></div>'
        % (k.replace("_", " "), v) for k, v in medidas.items())

    return """<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>%(titulo)s</title>
<style>
 :root{--fondo:#0e0e10;--tarjeta:#17171b;--linea:#26262d;--tinta:#f2efea;
       --suave:#9c9793;--izq:#e8ab2e;--der:#5aa9e8;--centro:#8b8680;--nota:%(color)s}
 *{box-sizing:border-box}
 body{margin:0;padding:20px;background:var(--fondo);color:var(--tinta);
      font:16px/1.55 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif}
 .hoja{max-width:640px;margin:0 auto;display:flex;flex-direction:column;gap:16px}
 h1{font-size:22px;margin:0;letter-spacing:-.01em}
 .sub{color:var(--suave);font-size:14px;margin:0}
 .tarjeta{background:var(--tarjeta);border:1px solid var(--linea);border-radius:12px;padding:18px}
 h2{font-size:12px;text-transform:uppercase;letter-spacing:.08em;color:var(--suave);margin:0 0 14px}
 .nota{display:flex;align-items:baseline;gap:10px}
 .nota b{font-size:52px;line-height:1;color:var(--nota);font-variant-numeric:tabular-nums}
 .nota span{color:var(--suave);font-size:15px}
 .escena{display:flex;gap:10px;flex-wrap:wrap;justify-content:center}
 svg{background:#121216;border-radius:10px;touch-action:none}
 .mandos{display:flex;align-items:center;gap:12px;margin-top:12px}
 button{background:#22222a;color:var(--tinta);border:1px solid var(--linea);
        border-radius:8px;padding:9px 16px;font:inherit;font-size:14px;cursor:pointer}
 button:hover{border-color:var(--suave)}
 input[type=range]{flex:1;accent-color:var(--der)}
 .crit{display:grid;grid-template-columns:120px 1fr 34px;gap:10px;align-items:center;
       margin-bottom:9px;font-size:14px}
 .crit span{color:var(--suave)}
 .crit b{text-align:right;font-variant-numeric:tabular-nums;font-size:13px}
 .barra{background:#24242b;border-radius:3px;height:7px;overflow:hidden}
 .barra i{display:block;height:100%%;border-radius:3px}
 .errores{margin:0;padding-left:18px}
 .errores li{margin-bottom:7px;font-size:15px}
 .medida{display:flex;justify-content:space-between;gap:12px;padding:7px 0;
         border-top:1px solid var(--linea);font-size:14px}
 .medida:first-child{border-top:none}
 .medida span{color:var(--suave);text-transform:capitalize}
 .leyenda{display:flex;gap:16px;font-size:12px;color:var(--suave);justify-content:center;margin-top:10px}
 .leyenda i{display:inline-block;width:14px;height:2px;vertical-align:middle;margin-right:5px}
 .pie{color:var(--suave);font-size:12.5px;text-align:center;padding:6px 0 20px}
</style></head><body><div class="hoja">

<div>
  <h1>%(titulo)s</h1>
  <p class="sub">Tu movimiento sobre una figura estandar. El muneco no es tu
  cuerpo: solo se ha guardado como te mueves, no como eres.</p>
</div>

<section class="tarjeta">
  <div class="nota"><b>%(nota)s</b><span>/ 10</span></div>
  %(desglose)s
</section>

<section class="tarjeta">
  <h2>Tu tecnica</h2>
  <div class="escena">
    <svg id="frente" width="340" height="330" viewBox="0 0 340 330" aria-label="Vista de frente"></svg>
    <svg id="lado" width="340" height="330" viewBox="0 0 340 330" aria-label="Vista de lado"></svg>
  </div>
  <div class="mandos">
    <button id="play">Pausa</button>
    <input id="tiempo" type="range" min="0" max="%(ultimo)d" value="0" aria-label="Fotograma">
  </div>
  <div class="leyenda">
    <span><i style="background:var(--izq)"></i>Izquierda</span>
    <span><i style="background:var(--der)"></i>Derecha</span>
    <span>De frente y de lado</span>
  </div>
</section>

%(errores)s

<section class="tarjeta">
  <h2>Medidas</h2>
  %(medidas)s
</section>

<p class="pie">No se ha guardado ningun video ni ninguna imagen tuya.</p>
</div>

<script>
const FRENTE = %(frente)s, LADO = %(lado)s;
const TRAZOS = %(trazos)s;
const FPS = %(fps)s, N = %(n)d;
const COLOR = {izq:"#e8ab2e", der:"#5aa9e8", centro:"#8b8680"};

function pintar(svg, datos, f) {
  svg.innerHTML = TRAZOS.map(([a, b, lado]) => {
    const p = datos[a][f], q = datos[b][f];
    return `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}"
            stroke="${COLOR[lado]}" stroke-width="4" stroke-linecap="round"/>`;
  }).join("") + TRAZOS.map(([, b]) => {
    const q = datos[b][f];
    return `<circle cx="${q[0]}" cy="${q[1]}" r="3" fill="#f2efea" opacity=".85"/>`;
  }).join("");
}

const svgF = document.getElementById("frente"), svgL = document.getElementById("lado");
const barra = document.getElementById("tiempo"), boton = document.getElementById("play");
let f = 0, corriendo = true, ultimo = 0;

function dibujar(i) { pintar(svgF, FRENTE, i); pintar(svgL, LADO, i); }

function bucle(t) {
  if (corriendo && t - ultimo > 1000 / FPS) {
    f = (f + 1) %% N; barra.value = f; dibujar(f); ultimo = t;
  }
  requestAnimationFrame(bucle);
}

barra.addEventListener("input", () => {
  corriendo = false; boton.textContent = "Reproducir";
  f = +barra.value; dibujar(f);
});
boton.addEventListener("click", () => {
  corriendo = !corriendo; boton.textContent = corriendo ? "Pausa" : "Reproducir";
});

// Si el usuario prefiere sin animacion, se queda quieto en la pose clave
if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  corriendo = false; boton.textContent = "Reproducir";
  f = Math.floor(N / 2); barra.value = f;
}
dibujar(f);
requestAnimationFrame(bucle);
</script>
</body></html>""" % {
        "titulo": titulo,
        "color": color,
        "nota": ("%.1f" % nota) if nota is not None else "--",
        "desglose": filas_desglose,
        "errores": bloque_errores,
        "medidas": filas_medidas or '<p class="sub">Sin medidas guardadas.</p>',
        "frente": json.dumps(frente),
        "lado": json.dumps(lado),
        "trazos": json.dumps(TRAZOS),
        "fps": datos.get("fps", 25),
        "n": len(datos["direcciones"]),
        "ultimo": len(datos["direcciones"]) - 1,
    }


def main():
    ap = argparse.ArgumentParser(description="Genera la vista de una ficha.")
    ap.add_argument("ficha", nargs="?", help="Archivo .ficha.json (por defecto, el mas reciente)")
    ap.add_argument("--salida", help="HTML de salida")
    ap.add_argument("--abrir", action="store_true")
    args = ap.parse_args()

    if not args.ficha:
        fichas = sorted(glob.glob(os.path.join("Sesiones", "*.ficha.json")),
                        key=os.path.getmtime, reverse=True)
        if not fichas:
            raise SystemExit("No hay ninguna ficha en Sesiones/. Evalua una tecnica primero.")
        args.ficha = fichas[0]
        print("Ficha mas reciente: %s" % args.ficha)

    datos = F_ficha.cargar(args.ficha)
    nombre = os.path.basename(args.ficha).replace(".ficha.json", "")
    salida = args.salida or os.path.join("Informes", nombre + ".html")

    os.makedirs(os.path.dirname(salida) or ".", exist_ok=True)
    with open(salida, "w", encoding="utf-8") as f:
        f.write(construir_html(datos, titulo=nombre.replace("_", " ")))

    d = F_ficha.dimensiones(datos)
    print("Vista generada: %s" % salida)
    print("  %d fotogramas, %d huesos, %s KB de ficha" % (d["frames"], d["huesos"], d["kb"]))

    if args.abrir:
        webbrowser.open("file://" + os.path.abspath(salida))
    return 0


if __name__ == "__main__":
    sys.exit(main())
