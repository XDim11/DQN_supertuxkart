"""Red de política (Deep Q-Network).

Vídeos 1-3, fases 5-7 del PDF: la red recibe el estado del juego y devuelve un
valor Q por cada acción posible. En Flappy Bird eran 12 valores de entrada y
2 acciones; en SuperTuxKart la entrada es el vector que construye
stk_actor/wrappers.py (KartDQNWrapper) y la salida, una Q por cada acción de
ACCIONES.

Opciones (perfil supertuxkart5):
  - capas_ocultas=2: dos capas ocultas en vez de una (más capacidad).
  - dueling=True: Dueling DQN; separa el valor de la situación V(s) de la
    ventaja de cada acción A(s, a): Q = V + A - media(A).

Con capas_ocultas=1 y dueling=False es exactamente la red del tutorial, con los
mismos nombres de pesos (fc1, output), así que los modelos antiguos se siguen
cargando.

Está dentro de stk_actor/ para que el agente sea autónomo al competir con
`pystk2 race`. Prueba rápida: python -m stk_actor.dqn
"""

import pickle

import torch
from torch import nn
import torch.nn.functional as F


class DQN(nn.Module):
    def __init__(self, state_dim, action_dim, hidden_dim=256, capas_ocultas=1, dueling=False):
        super().__init__()
        if capas_ocultas not in (1, 2):
            raise ValueError("capas_ocultas debe ser 1 o 2")
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.capas_ocultas = capas_ocultas
        self.dueling = dueling

        # Capas ocultas (fase 6)
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        if capas_ocultas == 2:
            self.fc2 = nn.Linear(hidden_dim, hidden_dim)

        if dueling:
            self.valor = nn.Linear(hidden_dim, 1)  # V(s)
            self.ventaja = nn.Linear(hidden_dim, action_dim)  # A(s, a)
        else:
            # Capa de salida: un valor Q por acción
            self.output = nn.Linear(hidden_dim, action_dim)

    def forward(self, x):
        # Fase 7: entrada -> ReLU(capas ocultas) -> salida
        x = F.relu(self.fc1(x))
        if self.capas_ocultas == 2:
            x = F.relu(self.fc2(x))
        if self.dueling:
            valor = self.valor(x)
            ventaja = self.ventaja(x)
            return valor + ventaja - ventaja.mean(dim=-1, keepdim=True)
        return self.output(x)

    def arquitectura(self):
        """Datos para reconstruir la red (se guardan junto a los pesos)."""
        return {
            "state_dim": int(self.state_dim),
            "action_dim": int(self.action_dim),
            "hidden_dim": int(self.hidden_dim),
            "capas_ocultas": int(self.capas_ocultas),
            "dueling": bool(self.dueling),
        }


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


def pesos_de(datos):
    """Saca los pesos de la red de cualquiera de los formatos guardados:
    checkpoint completo ("policy"), agente de carreras ("state_dict") o solo pesos."""
    if isinstance(datos, dict) and "policy" in datos:
        return datos["policy"]
    if isinstance(datos, dict) and "state_dict" in datos:
        return datos["state_dict"]
    return datos


def red_desde_pesos(pesos):
    """Reconstruye la red mirando los nombres y tamaños de los pesos guardados,
    así sirve para cualquier modelo (1 o 2 capas, normal o dueling)."""
    entrada, oculta = pesos["fc1.weight"].shape[1], pesos["fc1.weight"].shape[0]
    capas = 2 if "fc2.weight" in pesos else 1
    dueling = "ventaja.weight" in pesos
    acciones = pesos["ventaja.weight" if dueling else "output.weight"].shape[0]
    red = DQN(int(entrada), int(acciones), int(oculta), capas, dueling)
    red.load_state_dict(pesos)
    return red


def cargar_red(ruta, device="cpu"):
    """Carga una red entrenada desde cualquier archivo .pt / .pth del proyecto."""
    red = red_desde_pesos(pesos_de(cargar_archivo(ruta, device)))
    return red.to(device).eval()


if __name__ == "__main__":
    # Prueba rápida de la fase 7: entradas aleatorias, también en lote
    state_dim = 12
    action_dim = 2
    for capas, dueling in ((1, False), (2, False), (2, True)):
        net = DQN(state_dim, action_dim, 64, capas, dueling)
        state = torch.randn(10, state_dim)  # lote de 10 estados
        output = net(state)
        print(f"capas={capas} dueling={dueling}:", tuple(output.shape))  # (10, 2)
