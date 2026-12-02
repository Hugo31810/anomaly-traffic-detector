"""
Clase base común a todos los modelos (autoencoders y redes siamesas).
Define lo métodos fit / transform / score / predict y mide los tiempos.
"""

import time
from abc import ABC, abstractmethod

import numpy as np
import torch


def get_device() -> torch.device:
    """Devuelve la GPU disponible o, si no hay, la CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


class BaseDetector(ABC):
    """
    Interfaz común de los detectores de ataques.

    Las subclases implementan _fit, _transform y _score. Esta clase se encarga
    de medir los tiempos de entrenamiento y transformación y de convertir la
    puntuación de anomalía en una predicción binaria usando un umbral.
    """

    def __init__(self, name: str):
        """
        :param name: nombre del modelo.
        """
        self.name = name
        self.device = get_device()
        self.threshold = None        # Umbral -> ataque
        self.fit_time = None         # Segundos empleados en fit
        self.transform_time = None   # Segundos empleados en el último transform
        self.loss_history = []       # Pérdida media por época

    # Métodos que implementa cada modelo
    @abstractmethod
    def _fit(self, X: np.ndarray, y: np.ndarray, labels: np.ndarray = None) -> None:
        """Entrena el modelo y fija self.threshold."""

    @abstractmethod
    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Devuelve el embedding de cada patrón."""

    @abstractmethod
    def _score(self, X: np.ndarray) -> np.ndarray:
        """Devuelve una puntuación de anomalía por patrón, cuanto mayor más sospecha."""

    # Interfaz pública
    def fit(self, X: np.ndarray, y: np.ndarray, labels: np.ndarray = None) -> "BaseDetector":
        """
        Entrena el detector y guarda el tiempo empleado.

        :param X: patrones de entrenamiento (N, D).
        :param y: etiqueta binaria (0 = normal, 1 = ataque).
        :param labels: tipo de conexión de cada patrón (solo lo usan las siamesas).
        :return: self.
        """
        start = time.perf_counter()
        self._fit(X, y, labels)
        self.fit_time = time.perf_counter() - start
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Calcula los embeddings y guarda el tiempo empleado.

        :param X: patrones (N, D).
        :return: embeddings (N, d).
        """
        start = time.perf_counter()
        Z = self._transform(X)
        self.transform_time = time.perf_counter() - start
        return Z

    def score(self, X: np.ndarray) -> np.ndarray:
        """Puntuación de anomalía de cada patrón."""
        return self._score(X)

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Clasifica cada patrón como normal (0) o ataque (1).

        :param X: patrones (N, D).
        :return: vector de predicciones (N,).
        """
        return (self.score(X) > self.threshold).astype(int)