#!/usr/bin/env python3
"""Contrasta por fuerza bruta las respuestas del infinito y del fractal.

En píxeles al azar, fuera de las figuras sueltas, el rótulo y el testigo, reparte S×S puntos y sigue cada uno por todas
las copias que lo tapan, con la geometría de generar.py y las fórmulas de composición de referencia.py, pero sin
texturas: el color del píxel es la media de los de sus puntos. Imprime cuánto se aparta de ella cada dibujo (media por
canal, de 0 a 255) y, como control, cuánto se apartan entre sí dos tandas de puntos.

    python3 medir/contrastar.py SEMILLA infinito_p982335 [--pixeles 4000] [--puntos 64] [--azar 1] DIBUJO.ppm...
"""
import argparse
import os
import re

import numpy as np

import referencia as R

g, figuras = R.g, R.figuras
FINA = 8192                                            # puntos por lado con los que se guarda la forma de la hoja


def hoja(prm):
    """La hoja en un punto de su cuadro: dos capas (color, si pinta ahí, si es trazo)."""
    A, B, C = [float(v) for v in re.findall(r'(-?\d*\.\d+|\d+) mul (?:sin|cos)', prm['ps'])][:3]
    q = R._bezier_polilinea(g.rosette(300, petals=prm['petalos'], wob=prm['ondas'])) * (FINA / 1000)
    dentro = R._dentro_rejilla(q, np.arange(FINA) + 0.5, np.arange(FINA) + 0.5)
    borde, r = np.zeros_like(dentro), 0.4 * FINA / 1000
    for a, b in zip(q, np.roll(q, -1, axis=0)):        # los puntos a menos de medio grosor de cada tramo
        (x0, y0), (x1, y1) = np.floor(np.minimum(a, b) - r).astype(int), np.ceil(np.maximum(a, b) + r).astype(int)
        x, y = np.meshgrid(np.arange(x0, x1) + 0.5 - a[0], np.arange(y0, y1) + 0.5 - a[1])
        d = b - a
        t = np.clip((x * d[0] + y * d[1]) / max(d @ d, 1e-12), 0, 1)
        borde[y0:y1, x0:x1] |= (x - t * d[0]) ** 2 + (y - t * d[1]) ** 2 <= r * r

    def capas(x, y):
        i, j = (np.minimum((v * (FINA / 1000)).astype(int), FINA - 1) for v in (y, x))
        rojo = (np.sin(np.radians(A * x * y)) + 1) / 2
        verde = (np.sin(np.radians(B * y)) + np.cos(np.radians(C * x)) + 2) / 4
        return ((np.stack([rojo, verde, 1 - verde], -1), dentro[i, j] * 1.0, 0),
                (np.broadcast_to([0.12, 0.05, 0.25], (len(x), 3)), borde[i, j] * 1.0, 1))
    return capas


def forma(nivel, x, y, prm, capas):
    """El grupo de `nivel` en los puntos (x, y) de su cuadro: color sin premultiplicar y alfa."""
    col, alfa = np.zeros((len(x), 3)), np.zeros(len(x))
    for gs, esc, grados, cx, cy in prm['colocacion']:
        *opacidad, modo, mascara = R.FRACTAL_GS[gs]
        c, s, tx, ty = g.mat_valores(esc, grados, cx, cy)
        u, v = (c * (x - tx) + s * (y - ty)) / (c * c + s * s), (c * (y - ty) - s * (x - tx)) / (c * c + s * s)
        k = np.nonzero((u >= 0) & (u <= 1000) & (v >= 0) & (v <= 1000))[0]
        if not len(k):
            continue
        m = np.clip(1 - (np.hypot(x[k] - 500, y[k] - 500) / 520) ** 1.5, 0, 1) if mascara else 1
        for cs, a, trazo in capas(u[k], v[k]) if nivel == 1 else [(*forma(nivel - 1, u[k], v[k], prm, capas), 0)]:
            col[k], alfa[k] = R._componer(col[k], alfa[k], cs, a * opacidad[trazo] * m, modo)
    return col, alfa


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('semilla', type=int)
    ap.add_argument('pagina')
    ap.add_argument('dibujos', nargs='+')
    ap.add_argument('--pixeles', type=int, default=4000)
    ap.add_argument('--puntos', type=int, default=64)
    ap.add_argument('--azar', type=int, default=1)
    a = ap.parse_args()
    mon, pag = a.pagina.split('_p')
    n = R.N = g.lado_de(a.semilla)
    prm, azar = g.fractal_params(a.semilla), np.random.default_rng(a.azar)
    dibujos = [leer(d) for d in a.dibujos]
    alto, ancho = dibujos[0].shape[:2]
    libre = np.ones((alto, ancho), bool)
    base = R.base_infinito(a.semilla, int(pag)) if mon == 'infinito' else None
    for fig in figuras.todas(a.semilla, mon, 1, base, max(alto, ancho), 1000.0):
        x0, y0, lado = fig.caja()
        libre[max(0, y0):max(0, y0 + lado), max(0, x0):max(0, x0 + lado)] = False
    if mon == 'infinito':
        p = R.infinito_pagina(a.semilla, int(pag))
        k = max(alto, ancho) / max(p['w'], p['h'])
        aa, b, c, d, e, f = p['mat']
        x0, y0 = p['origen']
        esquinas = [R._de_pagina(x0 + i * p['cuerpo'], y0 + j * p['cuerpo'], p['w'], p['h'], p['giro'], k)
                    for i in (-1.6, 16) for j in (-0.5, 1.2)]
        (x0, x1), (y0, y1) = (sorted((min(v), max(v))) for v in zip(*esquinas))
        libre[max(0, int(y0)):max(0, int(y1) + 1), max(0, int(x0)):max(0, int(x1) + 1)] = False

        def a_forma(X, Y):
            x, y = R._a_pagina(X, Y, p['w'], p['h'], p['giro'], k)
            return (d * (x - e) - c * (y - f)) / (aa * d - b * c), (aa * (y - f) - b * (x - e)) / (aa * d - b * c)
    else:
        (x0, y0, x1, y1), _ = R.ref_fractal_testigo(a.semilla, 300, n)
        libre[y0:y1, x0:x1] = False

        def a_forma(X, Y):
            return X * 1000 / n, 1000 - Y * 1000 / n
    fila, columna = np.nonzero(libre)
    q = azar.choice(len(fila), min(a.pixeles, len(fila)), replace=False)
    capas, S = hoja(prm), a.puntos
    res = [np.zeros((len(q), 3)) for _ in range(2)]
    j, i = np.meshgrid(np.arange(S), np.arange(S))
    trozo = max(1, 2_000_000 // S ** 2)
    for tanda in range(2):
        for t in range(0, len(q), trozo):
            h = q[t:t + trozo]
            X = columna[h][:, None] + (j.ravel() + azar.random((len(h), S * S))) / S
            Y = fila[h][:, None] + (i.ravel() + azar.random((len(h), S * S))) / S
            u, v = a_forma(X.ravel(), Y.ravel())
            col, alfa = np.zeros((len(u), 3)), np.zeros(len(u))
            k_ = np.nonzero((u >= 0) & (u <= 1000) & (v >= 0) & (v <= 1000))[0]
            if len(k_):
                col[k_], alfa[k_] = forma(5 if mon == 'infinito' else 11, u[k_], v[k_], prm, capas)
            res[tanda][t:t + trozo] = (col * alfa[:, None] + 1 - alfa[:, None]).reshape(len(h), S * S, 3).mean(1)
    byte = lambda v: np.floor(np.clip(v, 0, 1) * 255 + 0.5)
    bien = byte((res[0] + res[1]) / 2)
    print(f'{a.pagina}, semilla {a.semilla}, {len(q)} píxeles de {len(fila)}, 2 × {S}×{S} puntos; entre las dos tandas, '
          f'{np.abs(byte(res[0]) - byte(res[1])).mean():.3f}')
    for nombre, img in zip(a.dibujos, dibujos):
        dif = np.abs(img[fila[q], columna[q]] - bien).mean(1)
        print(f'  {dif.mean():.3f} ± {dif.std() / len(q) ** 0.5:.3f}  {nombre}')
    if len(dibujos) > 1:
        for nombre, img in zip(a.dibujos[1:], dibujos[1:]):
            print(f'  entre {os.path.basename(a.dibujos[0])} y {os.path.basename(nombre)}, en los mismos píxeles: '
                  f'{np.abs(img[fila[q], columna[q]] - dibujos[0][fila[q], columna[q]]).mean():.3f}')


def leer(ruta):
    with open(ruta, 'rb') as f:
        assert f.readline().strip() == b'P6'
        w, h = map(int, f.readline().split())
        f.readline()
        return np.frombuffer(f.read(), np.uint8).reshape(h, w, 3).astype(float)


if __name__ == '__main__':
    main()
