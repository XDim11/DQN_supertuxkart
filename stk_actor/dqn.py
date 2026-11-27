"""Red de política (Deep Q-Network).

Vídeos 1-3, fases 5-7 del PDF: la red recibe el estado del juego y devuelve un
valor Q por cada acción posible. En Flappy Bird eran 12 valores de entrada y
2 acciones; en SuperTuxKart la entrada es el vector que construye
stk_actor/wrappers.py (KartDQNWrapper) y la salida, una Q por cada acción de
ACCIONES.

Está dentro de stk_actor/ para que el agente sea autónomo al competir con
`pystk2 race`. Prueba rápida: python -m stk_actor.dqn
"""

import pickle

import torch
from torch import nn
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256):
        super().__init__()
        # Capa oculta (fase 6)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        # Capa de salida: un valor Q por acción
        self.output = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        # Fase 7: entrada -> ReLU(capa oculta) -> salida
        x = F.relu(self.fc1(x))
        return self.output(x)


def cargar_archivo(ruta, device="cpu"):
    """torch.load seguro, con compatibilidad para archivos de versiones anteriores.

    Las primeras versiones de agent.py guardaban algunos tamaños como enteros de
    numpy, que torch.load(weights_only=True) rechaza. Esos archivos los ha generado
    tu propio entrenamiento, así que se cargan sin la restricción.
    """
    try:
        return torch.load(str(ruta), map_location=device, weights_only=True)
    except pickle.UnpicklingError:
        return torch.load(str(ruta), map_location=device, weights_only=False)


if __name__ == "__main__":
    # Prueba rápida de la fase 7: entradas aleatorias, también en lote
    state_dim = 12
    action_dim = 2
    net = DQN(state_dim, action_dim)
    state = torch.randn(10, state_dim)  # lote de 10 estados
    output = net(state)
    print(output.shape)  # torch.Size([10, 2])
    print(output)
