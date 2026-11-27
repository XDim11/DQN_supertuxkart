"""Evaluación de modelos: carreras sin exploración en un conjunto fijo de pistas.

La recompensa de entrenamiento no sirve para comparar modelos: incluye acciones al
azar (épsilon), pistas al azar y depende de la recompensa de cada perfil. Este
script hace siempre las MISMAS carreras (mismas pistas y semillas, así que misma
posición de salida) con cada modelo y mide lo que importa:

  - % de carreras terminadas y posición media
  - progreso medio (qué parte de la pista recorre)
  - tiempo medio de las carreras terminadas
  - plátanos pisados, nitros y cajas recogidos

Uso:
    python evaluar.py                                    # el agente de stk_actor/
    python evaluar.py runs/supertuxkart4.pt runs/supertuxkart5.pt   # comparar modelos
    python evaluar.py --pistas lighthouse zengarden --carreras 5
    python evaluar.py --dificultad 2 --karts 5           # rivales más difíciles

Sirve cualquier archivo de pesos del proyecto (.pt de runs/, checkpoints o
stk_actor/pystk_actor.pth): la arquitectura se deduce de los pesos.
Los resultados se guardan en runs/evaluaciones/.
"""

import argparse
import json
import os
import time
from datetime import datetime

import numpy as np
import torch

from agent import ERRORES_JUEGO, RUNS_DIR, cerrar_seguro, device, make_env
from stk_actor import pystk_actor
from stk_actor.dqn import cargar_red

# Pistas por defecto: variadas y comprobadas en el entrenamiento
PISTAS_POR_DEFECTO = [
    "lighthouse",
    "zengarden",
    "hacienda",
    "cornfield_crossing",
    "snowtuxpeak",
    "scotland",
]
SEGUNDOS_POR_PASO = 0.1  # paso de simulación por defecto de pystk2


def crear_entorno(args, render):
    return make_env(
        pystk_actor.env_name,
        render,
        {
            "track": None,
            "num_kart": args.karts,
            "difficulty": args.dificultad,
            "laps": args.vueltas,
            "max_episode_steps": args.max_pasos,
        },
        {"max_steps_sin_progreso": 0},  # en evaluación no se corta por atasco
        {"contar_objetos": True},  # recompensa da igual; solo para contar objetos
        args.pistas,
        "rotar",  # carrera i -> pista i % número de pistas
    )


def longitud_pista(env):
    try:
        return float(env.unwrapped.track.length)
    except Exception:
        return None


def una_carrera(env, red, semilla, vueltas):
    obs, info = env.reset(seed=semilla)
    pista = info.get("pista")
    terminada = truncada = False
    pasos = 0
    recompensa_repo = 0.0
    while not (terminada or truncada):
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(dim=0)
            accion = int(red(x).argmax(dim=1).item())
        obs, _, terminada, truncada, info = env.step(accion)
        recompensa_repo += float(info.get("recompensa_original", 0.0))
        pasos += 1

    longitud = longitud_pista(env)
    distancia = float(info.get("distance", 0.0))
    progreso = min(1.0, distancia / (longitud * vueltas)) if longitud else None
    objetos = info.get("objetos", {})
    return {
        "pista": pista,
        "semilla": semilla,
        "terminada": bool(terminada),
        "posicion": info.get("position"),
        "pasos": pasos,
        "tiempo_s": round(pasos * SEGUNDOS_POR_PASO, 1),
        "progreso": None if progreso is None else round(progreso, 3),
        "platanos": objetos.get("platanos", 0),
        "nitros": objetos.get("nitros", 0),
        "cajas": objetos.get("cajas", 0),
        "recompensa_repo": round(recompensa_repo, 1),
    }


def resumir(carreras):
    validas = [c for c in carreras if not c.get("error")]
    if not validas:
        return {"carreras": 0, "errores": len(carreras)}

    def media(clave, filas):
        valores = [f[clave] for f in filas if f.get(clave) is not None]
        return round(float(np.mean(valores)), 2) if valores else None

    terminadas = [c for c in validas if c["terminada"]]
    return {
        "carreras": len(validas),
        "errores": len(carreras) - len(validas),
        "terminadas_pct": round(100 * len(terminadas) / len(validas), 1),
        "posicion_media": media("posicion", validas),
        "progreso_medio_pct": None
        if media("progreso", validas) is None
        else round(100 * media("progreso", validas), 1),
        "tiempo_medio_terminadas_s": media("tiempo_s", terminadas),
        "platanos_medios": media("platanos", validas),
        "nitros_medios": media("nitros", validas),
        "cajas_medias": media("cajas", validas),
    }


def fmt(valor, sufijo=""):
    return "—" if valor is None else f"{valor}{sufijo}"


def imprimir_tabla(titulo, filas):
    """filas: lista de (nombre, resumen)."""
    print(f"\n{titulo}")
    cab = f"{'':26s} {'carr.':>5s} {'term.':>7s} {'pos.':>5s} {'progr.':>7s} {'tiempo':>8s} {'plát.':>6s} {'nitro':>6s} {'cajas':>6s}"
    print(cab)
    print("-" * len(cab))
    for nombre, r in filas:
        print(
            f"{nombre[:26]:26s} {r.get('carreras', 0):5d} {fmt(r.get('terminadas_pct'), '%'):>7s} "
            f"{fmt(r.get('posicion_media')):>5s} {fmt(r.get('progreso_medio_pct'), '%'):>7s} "
            f"{fmt(r.get('tiempo_medio_terminadas_s'), 's'):>8s} {fmt(r.get('platanos_medios')):>6s} "
            f"{fmt(r.get('nitros_medios')):>6s} {fmt(r.get('cajas_medias')):>6s}"
        )


def evaluar_modelo(ruta, args):
    red = cargar_red(ruta, device)
    env = crear_entorno(args, args.render)
    try:
        tam_estado = int(env.observation_space.shape[0])
        if (red.state_dim, red.action_dim) != (tam_estado, int(env.action_space.n)):
            raise RuntimeError(
                f"{ruta} espera {red.state_dim} entradas y {red.action_dim} acciones; el "
                f"entorno da {tam_estado} y {env.action_space.n}"
            )
        carreras = []
        total = len(args.pistas) * args.carreras
        for i in range(total):
            semilla = args.semilla + i
            try:
                resultado = una_carrera(env, red, semilla, args.vueltas)
            except ERRORES_JUEGO as error:
                pista = args.pistas[i % len(args.pistas)]
                print(f"  El juego se ha cerrado en {pista} ({type(error).__name__}); se sigue")
                carreras.append({"pista": pista, "semilla": semilla, "error": True})
                cerrar_seguro(env)
                time.sleep(3)
                env = crear_entorno(args, args.render)
                continue
            carreras.append(resultado)
            estado = "terminada" if resultado["terminada"] else "sin terminar"
            print(
                f"  [{i + 1}/{total}] {resultado['pista']:20s} {estado:12s} "
                f"posición {resultado['posicion']} | {resultado['tiempo_s']} s | "
                f"plátanos {resultado['platanos']}"
            )
        return carreras
    finally:
        cerrar_seguro(env)


def main():
    parser = argparse.ArgumentParser(description="Evalúa uno o varios modelos en carreras fijas.")
    parser.add_argument(
        "modelos",
        nargs="*",
        default=[os.path.join("stk_actor", pystk_actor.PESOS)],
        help="Archivos de pesos (por defecto stk_actor/pystk_actor.pth)",
    )
    parser.add_argument("--pistas", nargs="+", default=PISTAS_POR_DEFECTO)
    parser.add_argument("--carreras", type=int, default=3, help="Carreras por pista")
    parser.add_argument("--karts", type=int, default=3)
    parser.add_argument("--dificultad", type=int, default=0, help="Bots: 0, 1 o 2")
    parser.add_argument("--vueltas", type=int, default=1)
    parser.add_argument("--max-pasos", type=int, default=3000, help="1 paso = 0,1 s")
    parser.add_argument("--semilla", type=int, default=1000)
    parser.add_argument("--render", action="store_true", help="Ver las carreras (más lento)")
    args = parser.parse_args()

    for ruta in args.modelos:
        if not os.path.isfile(ruta):
            parser.error(f"No existe el archivo {ruta}")

    resultados = {}
    for ruta in args.modelos:
        print(f"\nEvaluando {ruta} ({len(args.pistas)} pistas x {args.carreras} carreras)...")
        carreras = evaluar_modelo(ruta, args)
        por_pista = {
            p: resumir([c for c in carreras if c["pista"] == p]) for p in args.pistas
        }
        resultados[ruta] = {"total": resumir(carreras), "por_pista": por_pista, "carreras": carreras}
        imprimir_tabla(f"Resultados de {ruta} por pista", list(por_pista.items()))

    imprimir_tabla(
        "RESUMEN" + (" (comparación)" if len(args.modelos) > 1 else ""),
        [(os.path.basename(r), datos["total"]) for r, datos in resultados.items()],
    )

    carpeta = os.path.join(RUNS_DIR, "evaluaciones")
    os.makedirs(carpeta, exist_ok=True)
    salida = os.path.join(carpeta, f"evaluacion_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    with open(salida, "w", encoding="utf-8") as f:
        json.dump({"configuracion": vars(args), "resultados": resultados}, f, indent=2, ensure_ascii=False)
    print(f"\nGuardado en {salida}")


if __name__ == "__main__":
    # Obligatorio con pystk2: el juego se lanza en un subproceso
    main()
