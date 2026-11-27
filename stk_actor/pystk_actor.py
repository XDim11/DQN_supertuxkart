"""Agente DQN con la interfaz de agentes de pystk2-gymnasium.

Sigue el formato de examples/heuristic_agent/pystk_actor.py del repositorio, así
que se puede usar con el comando del juego:

    pystk2 race stk_actor
    pystk2 race stk_actor ruta/a/pystk2-gymnasium-main/examples/heuristic_agent

Los pesos se leen de pystk_actor.pth en esta carpeta (agent.py los guarda ahí
cada vez que encuentra un modelo mejor entrenando en SuperTuxKart).
"""

from pathlib import Path

import torch

from .dqn import DQN, cargar_archivo
from .wrappers import KartDQNWrapper

# Entorno registrado en pystk2-gymnasium sobre el que se aplican los wrappers
env_name = "supertuxkart/flattened_multidiscrete-v0"
player_name = "DQN"

PESOS = "pystk_actor.pth"



def get_wrappers():
    """Wrappers extra que pystk2 aplica después de los del entorno registrado."""
    return [lambda env: KartDQNWrapper(env)]


def create_state():
    return None


def cargar_red(module_dir, device="cpu"):
    ruta = Path(module_dir) / PESOS
    if not ruta.is_file():
        raise FileNotFoundError(
            f"No existe {ruta}. Entrena antes con: python agent.py supertuxkart1 --train"
        )
    checkpoint = cargar_archivo(ruta, device)
    red = DQN(
        int(checkpoint["state_dim"]),
        int(checkpoint["action_dim"]),
        int(checkpoint["hidden_dim"]),
    )
    red.load_state_dict(checkpoint["state_dict"])
    red.to(device).eval()
    return red


def get_actor(module_dir, observation_space, action_space):
    red = cargar_red(module_dir)

    assert observation_space.shape[0] == red.fc1.in_features, (
        "El tamaño del estado no coincide con el de la red entrenada"
    )
    assert action_space.n == red.output.out_features, (
        "El número de acciones no coincide con el de la red entrenada"
    )

    def actor(state, obs):
        # Sin exploración: siempre la acción con mayor Q (como el modo prueba)
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(dim=0)
            return int(red(x).squeeze().argmax().item())

    return actor
