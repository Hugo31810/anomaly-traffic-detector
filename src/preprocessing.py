"""
Preprocesado de los atributos: one-hot de las categóricas, compresión
logarítmica de las variables con colas largas y escalado a [0, 1].
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler

from src.data import FEATURE_NAMES, CATEGORICAL

# Variables de bytes con distribución muy sesgada
LOG_FEATURES = [
    "duration", "src_bytes", "dst_bytes", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "num_compromised", "num_root", "num_file_creations",
    "num_shells", "num_access_files", "count", "srv_count", "dst_host_count",
    "dst_host_srv_count",
]


class Preprocessor:
    """Transforma un DataFrame de conexiones en una matriz numérica X."""

    def __init__(self):
        self.encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        self.scaler = MinMaxScaler()
        self.numeric = None          # columnas numéricas usadas
        self.feature_names = None    # nombres finales tras el one-hot

    def _numeric_part(self, df: pd.DataFrame) -> np.ndarray:
        """
        Extrae las columnas numéricas y aplica log1p a las de cola larga.

        :param df: DataFrame de conexiones.
        :return: matriz numérica sin escalar.
        """
        num = df[self.numeric].astype(float).copy()
        cols = [c for c in LOG_FEATURES if c in self.numeric]
        num[cols] = np.log1p(num[cols])
        return num.values

    def fit(self, df: pd.DataFrame) -> "Preprocessor":
        """
        Ajusta codificador y escalador con los datos de entrenamiento.

        :param df: DataFrame de train.
        :return: self.
        """
        numeric = [c for c in FEATURE_NAMES if c not in CATEGORICAL]
        # Se descartan columnas constantes en train
        self.numeric = [c for c in numeric if df[c].nunique() > 1]
        self.encoder.fit(df[CATEGORICAL])
        self.scaler.fit(self._numeric_part(df))
        self.feature_names = self.numeric + list(self.encoder.get_feature_names_out(CATEGORICAL))
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """
        Aplica la transformación ajustada.

        :param df: DataFrame de train o test.
        :return: matriz float32 de forma (N, n_features).
        """
        num = self.scaler.transform(self._numeric_part(df))
        cat = self.encoder.transform(df[CATEGORICAL])
        return np.hstack([num, cat]).astype(np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        """Equivale a fit(df) seguido de transform(df)."""
        return self.fit(df).transform(df)