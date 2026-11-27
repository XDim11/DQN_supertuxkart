"""Muestra los nombres de las pistas que se pueden poner en `pistas` (hyperparameters.yml).

    python listar_pistas.py
"""

import gymnasium as gym
import pystk2_gymnasium  # noqa: F401  (registra los entornos supertuxkart/*)
from pystk2_gymnasium import AgentSpec

if __name__ == "__main__":
    # Obligatorio con pystk2: el juego se lanza en un subproceso
    env = gym.make(
        "supertuxkart/flattened_multidiscrete-v0", agent=AgentSpec(use_ai=False)
    )
    try:
        pistas = sorted(env.unwrapped.TRACKS)
        print(f"{len(pistas)} pistas disponibles:")
        for pista in pistas:
            print(" -", pista)
    finally:
        env.close()
