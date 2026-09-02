"""
esqueleto.py
Dibujo del muneco a partir de una ficha anonima.

Lo usan el visor de una sesion y el panel de clase, asi que vive aparte: el
mismo movimiento tiene que verse igual en los dos sitios.

La proyeccion se hace en Python y el dibujo en JavaScript. Las paginas que
salen son autonomas -- se abren desde el disco o se mandan por mensaje sin
servidor de por medio -- y esa misma funcion de dibujo se lleva tal cual a
React cuando exista el area de clientes, porque la ficha ya es JSON.
"""

import json

import numpy as np

import ficha as modulo_ficha

# Huesos a trazar y de que lado son, para colorear izquierda y derecha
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

COLORES = {"izq": "#e8ab2e", "der": "#5aa9e8", "centro": "#8b8680"}


def proyectar(datos, vista="frente", ancho=340, alto=330, margen=0.78):
    """
    Ficha -> coordenadas 2D listas para dibujar.

    De frente se usan (derecha, arriba); de lado, (adelante, arriba). La y se
    invierte porque en pantalla crece hacia abajo.

    El encuadre se calcula una vez para TODA la animacion. Si se recalculara
    por fotograma la figura nadaria dentro del lienzo en vez de moverse, que es
    justo lo contrario de lo que se quiere ver.
    """
    puntos, orden = modulo_ficha.reconstruir(datos)
    eje = 0 if vista == "frente" else 2
    xy = np.stack([puntos[:, :, eje], -puntos[:, :, 1]], axis=2)

    minimo = np.nanmin(xy.reshape(-1, 2), axis=0)
    maximo = np.nanmax(xy.reshape(-1, 2), axis=0)
    centro = (minimo + maximo) / 2.0
    escala = (min(ancho, alto) * margen) / max(float(np.max(maximo - minimo)), 1e-6)
    xy = (xy - centro) * escala + np.array([ancho / 2.0, alto / 2.0])

    return {n: np.round(xy[:, i, :], 1).tolist() for i, n in enumerate(orden)}


def datos_para_dibujar(datos, ancho=340, alto=330):
    """Las dos vistas y los metadatos que necesita el JavaScript."""
    return {
        "frente": proyectar(datos, "frente", ancho, alto),
        "lado": proyectar(datos, "lado", ancho, alto),
        "n": len(datos["direcciones"]),
        "fps": datos.get("fps", 25),
    }


# JavaScript compartido. Se inserta tal cual en las paginas generadas.
JS_DIBUJO = """
const TRAZOS = %s;
const COLORES = %s;

/** Pinta un fotograma del muneco dentro de un <svg>. */
function pintarEsqueleto(svg, vista, f, grosor) {
  grosor = grosor || 4;
  const lineas = TRAZOS.map(([a, b, lado]) => {
    const p = vista[a][f], q = vista[b][f];
    return `<line x1="${p[0]}" y1="${p[1]}" x2="${q[0]}" y2="${q[1]}"
            stroke="${COLORES[lado]}" stroke-width="${grosor}" stroke-linecap="round"/>`;
  }).join("");
  const nudos = TRAZOS.map(([, b]) => {
    const q = vista[b][f];
    return `<circle cx="${q[0]}" cy="${q[1]}" r="${grosor * .75}" fill="#f2efea" opacity=".85"/>`;
  }).join("");
  svg.innerHTML = lineas + nudos;
}

/**
 * Reproduce una o varias figuras a la vez, todas al mismo ritmo.
 * Sincronizarlas es lo que permite comparar dos ejecuciones de un vistazo.
 */
function reproductor(figuras, alCambiar) {
  const total = Math.max(...figuras.map(f => f.datos.n));
  const fps = figuras[0] ? figuras[0].datos.fps : 25;
  let f = 0, corriendo = true, ultimo = 0;

  function dibujar(i) {
    figuras.forEach(fig => {
      const j = Math.min(i, fig.datos.n - 1);
      pintarEsqueleto(fig.svg, fig.datos[fig.vista || "frente"], j, fig.grosor);
    });
    if (alCambiar) alCambiar(i, total);
  }
  function bucle(t) {
    if (corriendo && t - ultimo > 1000 / fps) {
      f = (f + 1) %% total; dibujar(f); ultimo = t;
    }
    requestAnimationFrame(bucle);
  }
  dibujar(0);
  requestAnimationFrame(bucle);

  return {
    total,
    ir(i) { corriendo = false; f = i; dibujar(f); },
    alternar() { corriendo = !corriendo; return corriendo; },
    get corriendo() { return corriendo; },
  };
}
""" % (json.dumps(TRAZOS), json.dumps(COLORES))
