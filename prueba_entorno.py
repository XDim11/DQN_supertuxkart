"""Bucle básico del juego con acciones aleatorias (vídeos 1-3, fase 3).

Abre SuperTuxKart con ventana, conduce al azar y muestra estado, recompensa y fin
de partida, igual que la prueba de Flappy Bird con acciones 0/1.

    python prueba_entorno.py                 # con el adaptador para la DQN
    python prueba_entorno.py --sin-wrapper   # observaciones originales del entorno
    python prueba_entorno.py --recompensa    # recompensa de supertuxkart4 y avisos de objetos
    python prueba_entorno.py --recompensa supertuxkart2   # recompensa de otro perfil
"""

import argparse

import gymnasium as gym
import pystk2_gymnasium  # noqa: F401  (registra los entornos supertuxkart/*)
from pystk2_gymnasium import AgentSpec

import yaml

from stk_actor.wrappers import ACCIONES, KartDQNWrapper, RecompensaMejorada


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sin-wrapper", action="store_true")
    parser.add_argument("--track", default="lighthouse")
    parser.add_argument("--pasos", type=int, default=300)
    parser.add_argument(
        "--recompensa",
        nargs="?",
        const="supertuxkart4",
        default=None,
        metavar="PERFIL",
        help="Aplica la recompensa de un perfil (por defecto supertuxkart4) y muestra "
        "los avisos: fuera de pista, contrario, nitro, caja y plátano",
    )
    args = parser.parse_args()

    env = gym.make(
        "supertuxkart/flattened_multidiscrete-v0",
        render_mode="human",
        agent=AgentSpec(use_ai=False, name="Aleatorio"),
        track=args.track,
        num_kart=3,
    )
    print("Espacio de observación original:", env.observation_space)
    print("Espacio de acción original:", env.action_space)

    if args.recompensa:
        with open("hyperparameters.yml", encoding="utf-8") as f:
            params = yaml.safe_load(f)[args.recompensa]["recompensa_params"]
        print(f"Recompensa del perfil {args.recompensa}")
        env = RecompensaMejorada(env, **params)

    if not args.sin_wrapper:
        env = KartDQNWrapper(env)
        print("\nTamaño del estado para la DQN:", env.observation_space.shape[0])
        print("Acciones:", [f"{i}={a['nombre']}" for i, a in enumerate(ACCIONES)])

    try:
        state, _ = env.reset()
        total = 0.0
        for paso in range(args.pasos):
            # Acción aleatoria (en Flappy Bird: 0 = no aletear, 1 = aletear)
            action = env.action_space.sample()
            state, reward, terminated, truncated, info = env.step(action)
            total += reward
            avisos = []
            if info.get("fuera_pista"):
                avisos.append("FUERA DE PISTA")
            if info.get("contrario"):
                avisos.append("CONTRARIO")
            if info.get("nitro"):
                avisos.append("NITRO")
            if info.get("caja"):
                avisos.append("CAJA")
            if info.get("platano"):
                avisos.append("PLÁTANO")
            if paso % 20 == 0 or avisos:
                print(
                    f"paso {paso:4d} | acción {action} | recompensa {reward:7.3f} | "
                    f"posición {info.get('position')} | avance {info.get('distance', 0):7.1f} m "
                    f"{' '.join(avisos)}"
                )
            if terminated or truncated:
                print("Fin del episodio:", "terminado" if terminated else "cortado")
                break
        print(f"Recompensa total: {total:0.1f}")
        if info.get("objetos"):
            print("Objetos en el episodio:", info["objetos"])
    finally:
        env.close()


if __name__ == "__main__":
    # Obligatorio con pystk2: el juego se lanza en un subproceso
    main()
