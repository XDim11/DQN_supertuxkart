"""Adaptador entre pystk2-gymnasium y la DQN del tutorial.

Equivale a la fase 1 de los vídeos 1-3 ("elegir el entorno adecuado"): en Flappy
Bird se descartaban las imágenes y se usaban 12 números; aquí se usa el entorno
`supertuxkart/flattened_multidiscrete-v0`, que ya da observaciones numéricas
(pystk2 no ofrece imágenes), y se convierten en UN vector de floats que una red
estándar pueda procesar. Además se reducen las acciones a una lista corta, como
las 2 acciones de Flappy Bird (no aletear / aletear).

Entrada (lo que da el entorno registrado en pystk2-gymnasium):
  observación = {"continuous": Box, "discrete": MultiDiscrete, "kart_type": Text}
  acción      = MultiDiscrete con un valor por mando, en orden alfabético:
                acceleration, brake, drift, fire, nitro, rescue, steer

Salida (lo que ve la DQN):
  observación = Box(float32)  -> continuo transformado + one-hot de lo discreto
  acción      = Discrete(len(ACCIONES))

KartDQNWrapper hereda de ActionObservationWrapper (la clase base de los wrappers
del repositorio) e implementa observation() y action(). Así sirve igual para
entrenar con gym.make y para competir con `pystk2 race`, que solo llama a esos
dos métodos.
"""

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from pystk2_gymnasium import ActionObservationWrapper, FlattenerWrapper


# Acciones que puede elegir la DQN (sustituye a 0 = no aletear, 1 = aletear).
# acceleration va de 0 a 1 y steer de -1 a 1. Los mandos que no aparecen valen 0.
# Puedes quitar o añadir filas: la red se adapta sola al número de acciones
# (pero un modelo ya entrenado solo sirve con la misma lista).
ACCIONES = [
    dict(nombre="recto", acceleration=1.0, steer=0.0),
    dict(nombre="giro suave -", acceleration=1.0, steer=-1 / 3),
    dict(nombre="giro suave +", acceleration=1.0, steer=1 / 3),
    dict(nombre="giro fuerte -", acceleration=1.0, steer=-1.0),
    dict(nombre="giro fuerte +", acceleration=1.0, steer=1.0),
    dict(nombre="frenar", acceleration=0.0, steer=0.0, brake=1),
    dict(nombre="derrape -", acceleration=1.0, steer=-1.0, drift=1),
    dict(nombre="derrape +", acceleration=1.0, steer=1.0, drift=1),
    dict(nombre="nitro", acceleration=1.0, steer=0.0, nitro=1),
    dict(nombre="disparar", acceleration=1.0, steer=0.0, fire=1),
]

# Rango continuo original de los mandos que DiscreteActionsWrapper discretiza
# (ver kart_action_space() en pystk2_gymnasium/envs.py)
RANGOS_CONTINUOS = {"acceleration": (0.0, 1.0), "steer": (-1.0, 1.0)}


def codificar_observacion(obs, nvec_discreto):
    """Convierte la observación del entorno en un único vector float32.

    - Parte continua: distancias, velocidades, ángulos... Algunas son muy
      grandes (p. ej. distance_down_track), así que se comprimen con symlog:
      signo(x) * log(1 + |x|). La red recibe valores de escala parecida.
    - Parte discreta: tipo de power-up, adjunto, fase de la carrera, tipos de
      objetos cercanos... Son categorías, así que se codifican en one-hot.
    - kart_type (texto) se descarta.
    """
    continuo = np.asarray(obs["continuous"], dtype=np.float32)
    continuo = np.nan_to_num(continuo, nan=0.0, posinf=1e6, neginf=-1e6)
    continuo = np.sign(continuo) * np.log1p(np.abs(continuo))

    discreto = np.asarray(obs["discrete"], dtype=np.int64)
    nvec = np.asarray(nvec_discreto, dtype=np.int64)
    one_hot = np.zeros(int(nvec.sum()), dtype=np.float32)
    desplazamientos = np.concatenate([[0], np.cumsum(nvec)[:-1]])
    one_hot[desplazamientos + np.clip(discreto, 0, nvec - 1)] = 1.0

    return np.concatenate([continuo, one_hot]).astype(np.float32)


def accion_a_multidiscreto(accion, claves, nvec):
    """Traduce una fila de ACCIONES al vector MultiDiscrete del entorno.

    Usa la misma fórmula que Discretizer.discretize (pystk2_gymnasium/utils.py).
    """
    vector = np.zeros(len(claves), dtype=np.int64)
    for i, (clave, n) in enumerate(zip(claves, nvec)):
        valor = accion.get(clave, 0)
        if clave in RANGOS_CONTINUOS:
            bajo, alto = RANGOS_CONTINUOS[clave]
            indice = int(round((valor - bajo) / (alto - bajo) * (n - 1)))
        else:
            indice = int(valor)
        vector[i] = int(np.clip(indice, 0, n - 1))
    return vector


def _buscar_flattener(env):
    """Busca el FlattenerWrapper del repositorio en la cadena de wrappers."""
    actual = env
    while actual is not None:
        if isinstance(actual, FlattenerWrapper):
            return actual
        actual = getattr(actual, "env", None)
    raise RuntimeError(
        "No se encontró FlattenerWrapper: usa el entorno "
        "'supertuxkart/flattened_multidiscrete-v0'"
    )


def _claves_de_accion(env):
    """Orden de los mandos del vector de acción."""
    return list(_buscar_flattener(env).action_flattener.discrete_keys)


class KartDQNWrapper(ActionObservationWrapper):
    def __init__(self, env: gym.Env):
        super().__init__(env)

        self.nvec_obs = np.asarray(
            env.observation_space["discrete"].nvec, dtype=np.int64
        )
        tam_continuo = env.observation_space["continuous"].shape[0]
        tam_estado = tam_continuo + int(self.nvec_obs.sum())
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(tam_estado,), dtype=np.float32
        )

        self.claves_accion = _claves_de_accion(env)
        nvec_accion = np.asarray(env.action_space.nvec, dtype=np.int64)
        self.tabla_acciones = [
            accion_a_multidiscreto(a, self.claves_accion, nvec_accion)
            for a in ACCIONES
        ]
        self.action_space = spaces.Discrete(len(ACCIONES))

    def observation(self, observation):
        return codificar_observacion(observation, self.nvec_obs)

    def action(self, action):
        return self.tabla_acciones[int(action)]


class DetectorAtasco(gym.Wrapper):
    """Solo para entrenar: corta el episodio (truncated) si el kart no avanza.

    Es el equivalente a "morir" en Flappy Bird: evita pasar 1500 pasos atascado
    contra un muro. Usa info["distance"], que da el propio entorno de pystk2.

    :param castigo: se resta de la recompensa del paso en que se corta el episodio
        (0 = sin castigo, como en el perfil supertuxkart1).
    """

    def __init__(self, env, max_steps_sin_progreso=100, progreso_minimo=1.0, castigo=0.0):
        super().__init__(env)
        self.max_steps_sin_progreso = max_steps_sin_progreso
        self.progreso_minimo = progreso_minimo
        self.castigo = castigo

    def reset(self, **kwargs):
        self._mejor_distancia = None
        self._pasos_sin_progreso = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.max_steps_sin_progreso and "distance" in info:
            distancia = float(info["distance"])
            if (
                self._mejor_distancia is None
                or distancia > self._mejor_distancia + self.progreso_minimo
            ):
                self._mejor_distancia = distancia
                self._pasos_sin_progreso = 0
            else:
                self._pasos_sin_progreso += 1
                if self._pasos_sin_progreso >= self.max_steps_sin_progreso:
                    truncated = True
                    reward = reward - self.castigo
                    info = {**info, "atascado": True}

        return obs, reward, terminated, truncated, info


class RecompensaMejorada(gym.Wrapper):
    """Solo para entrenar: sustituye la recompensa del repositorio por otra que
    premia la conducción en lugar de la posición en cada paso.

    Recompensa del repositorio (envs.py, get_state), en cada paso:
        avance/10 + (1 - posición/N) * 3 - 0,1   (+ premios al terminar)
    El término de posición es unas 10 veces mayor que el de avance y depende
    mucho de la posición de salida (aleatoria).

    Recompensa nueva, en cada paso:
        + peso_avance * metros avanzados / 10        (negativo si va hacia atrás)
        + premio_adelantar * (posición anterior - posición actual)
              -> +1 por adelantar, -1 por ser adelantado (reward shaping basado en
                 potencial: guía sin cambiar cuál es la mejor estrategia)
        - castigo_tiempo
        - castigo_fuera_pista si la distancia al centro supera medio ancho de pista
        - castigo_contrario si va en dirección contraria: retrocede más de
              umbral_contrario metros en el sentido de la pista durante
              pasos_contrario pasos seguidos (marcha atrás o dar la vuelta)
        + al cruzar la meta: premio_meta + premio_posicion_final * (N - pos) / (N - 1)
    y todo multiplicado por `escala`.

    Usa solo datos que ya da el entorno: info["distance"] (avance acumulado),
    info["position"] y, de la observación, center_path_distance y paths_width.
    La recompensa original queda en info["recompensa_original"].

    Va ANTES de KartDQNWrapper (necesita la observación del entorno sin codificar).
    """

    def __init__(
        self,
        env,
        peso_avance=1.0,
        premio_adelantar=1.0,
        castigo_tiempo=0.01,
        castigo_fuera_pista=0.2,
        margen_pista=0.0,
        premio_meta=10.0,
        premio_posicion_final=10.0,
        castigo_contrario=0.5,
        umbral_contrario=0.1,
        pasos_contrario=3,
        escala=1.0,
    ):
        super().__init__(env)
        self.peso_avance = peso_avance
        self.premio_adelantar = premio_adelantar
        self.castigo_tiempo = castigo_tiempo
        self.castigo_fuera_pista = castigo_fuera_pista
        self.margen_pista = margen_pista
        self.premio_meta = premio_meta
        self.premio_posicion_final = premio_posicion_final
        self.castigo_contrario = castigo_contrario
        self.umbral_contrario = umbral_contrario
        self.pasos_contrario = max(1, int(pasos_contrario))
        self.escala = escala

        self.num_kart = getattr(env.unwrapped, "num_kart", None)

        # Posición de center_path_distance y paths_width en el vector "continuous"
        flattener = _buscar_flattener(env).observation_flattener
        claves = flattener.continuous_keys
        if "center_path_distance" in claves and "paths_width" in claves:
            self._i_centro = flattener.indices[claves.index("center_path_distance")]
            self._i_ancho = flattener.indices[claves.index("paths_width")]
        else:
            self._i_centro = self._i_ancho = None
            print("Aviso: no se encontraron center_path_distance/paths_width; "
                  "se desactiva el castigo por salirse de la pista")

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._distancia_anterior = 0.0  # el entorno pone el avance a 0 al empezar
        self._posicion_anterior = None
        self._pasos_retrocediendo = 0
        return obs, info

    def fuera_de_pista(self, obs):
        if self._i_centro is None:
            return False
        continuo = obs["continuous"]
        distancia_centro = abs(float(continuo[self._i_centro]))
        ancho = float(continuo[self._i_ancho])  # ancho del tramo actual
        if ancho <= 0:
            return False
        return distancia_centro > ancho / 2 * (1 + self.margen_pista)

    def step(self, action):
        obs, recompensa_original, terminated, truncated, info = self.env.step(action)

        distancia = float(info.get("distance", self._distancia_anterior))
        posicion = info.get("position")

        avance = distancia - self._distancia_anterior
        r = self.peso_avance * avance / 10.0
        if posicion is not None and self._posicion_anterior is not None:
            r += self.premio_adelantar * (self._posicion_anterior - posicion)
        r -= self.castigo_tiempo

        fuera = self.fuera_de_pista(obs)
        if fuera:
            r -= self.castigo_fuera_pista

        # Dirección contraria: el avance por la pista es negativo varios pasos seguidos.
        # (info["distance"] lo calcula el repo teniendo en cuenta el cruce de meta,
        # así que no da saltos falsos al empezar una vuelta)
        if avance < -self.umbral_contrario:
            self._pasos_retrocediendo += 1
        else:
            self._pasos_retrocediendo = 0
        contrario = self._pasos_retrocediendo >= self.pasos_contrario
        if contrario:
            r -= self.castigo_contrario

        if terminated:  # ha cruzado la meta
            r += self.premio_meta
            if posicion is not None and self.num_kart and self.num_kart > 1:
                r += self.premio_posicion_final * (self.num_kart - posicion) / (self.num_kart - 1)

        self._distancia_anterior = distancia
        if posicion is not None:
            self._posicion_anterior = posicion

        info = {
            **info,
            "recompensa_original": float(recompensa_original),
            "fuera_pista": fuera,
            "contrario": contrario,
        }
        return obs, r * self.escala, terminated, truncated, info


class SelectorPistas(gym.Wrapper):
    """Elige la pista de cada episodio de una lista (para entrenar en varios mapas).

    El entorno del repo ya admite track=None (pista aleatoria entre TODAS las del
    juego). Este wrapper permite limitarlo a una lista concreta y elegir el modo:
      - "aleatorio": una pista al azar de la lista en cada episodio
      - "rotar": las pistas de la lista por orden, una por episodio

    Cambia `default_track` del entorno base antes de cada reset (es el atributo que
    usa el propio repo en reset_race) y añade info["pista"] con la pista actual.

    Con pistas=None no elige nada (decide el propio juego según `track`) y solo
    añade info["pista"] para saber qué pista ha tocado.
    """

    def __init__(self, env, pistas, modo="aleatorio", semilla=None):
        super().__init__(env)
        import random

        self.pistas = list(pistas) if pistas else None
        if modo not in ("aleatorio", "rotar"):
            raise ValueError("modo_pistas debe ser 'aleatorio' o 'rotar'")
        self.modo = modo
        self._azar = random.Random(semilla)
        self._siguiente = 0

        disponibles = list(getattr(env.unwrapped, "TRACKS", []) or [])
        if self.pistas and disponibles:
            desconocidas = [p for p in self.pistas if p not in disponibles]
            if desconocidas:
                raise ValueError(
                    f"Pistas que no existen: {desconocidas}.\n"
                    f"Pistas disponibles: {sorted(disponibles)}"
                )

    def reset(self, **kwargs):
        if self.pistas:
            if self.modo == "rotar":
                pista = self.pistas[self._siguiente % len(self.pistas)]
                self._siguiente += 1
            else:
                pista = self._azar.choice(self.pistas)
            self.env.unwrapped.default_track = pista
        obs, info = self.env.reset(**kwargs)
        pista = getattr(self.env.unwrapped, "current_track", None)
        return obs, {**info, "pista": pista}

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        pista = getattr(self.env.unwrapped, "current_track", None)
        return obs, reward, terminated, truncated, {**info, "pista": pista}
