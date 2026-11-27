"""Memoria de repetición de experiencias (vídeos 1-3, fase 9).

Guarda transiciones (estado, acción, nuevo estado, recompensa, terminado) en una
cola de tamaño máximo que descarta las más antiguas y permite sacar lotes al azar.
"""

import random
from collections import deque


class ReplayMemory:
    def __init__(self, maxlen, seed=None):
        self.memory = deque([], maxlen=maxlen)
        if seed is not None:
            random.seed(seed)

    def append(self, transition):
        self.memory.append(transition)

    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)

    def __len__(self):
        return len(self.memory)
