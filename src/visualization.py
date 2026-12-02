"""
Gráficos del sistema: curvas de entrenamiento, distribución de la puntuación
de anomalía, curvas ROC y proyecciones 2D (PCA, t-SNE, UMAP).
"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import roc_curve, auc


class Visualizer:
    """Genera y guarda las figuras de los experimentos."""

    FAMILY_COLORS = {"normal": "#4C72B0", "DoS": "#DD8452", "Probe": "#55A868",
                     "R2L": "#C44E52", "U2R": "#8172B3"}

    def __init__(self, out_dir: str = "figures", show: bool = True):
        """
        :param out_dir: carpeta donde se guardan las figuras (se crea si no existe).
        :param show: si True, además de guardarlas las muestra por pantalla.
        """
        self.out_dir = out_dir
        self.show = show
        os.makedirs(out_dir, exist_ok=True)

    def _finish(self, filename: str) -> None:
        """Ajusta márgenes y guarda la figura actual"""
        plt.tight_layout()
        plt.savefig(os.path.join(self.out_dir, filename), dpi=150)
        if not self.show:
            plt.close()

    def show_all(self) -> None:
        """Muestra todas las figuras abiertas al final."""
        if self.show:
            plt.show()

    def plot_loss(self, history: dict, model_name: str) -> None:
        """
        Curva de pérdida por época en entrenamiento y validación.

        :param history: diccionario con listas 'train_loss' y 'val_loss'.
        :param model_name: nombre del modelo (título y nombre del fichero).
        """
        epochs = range(1, len(history["train_loss"]) + 1)
        plt.figure(figsize=(6, 4))
        plt.plot(epochs, history["train_loss"], label="Entrenamiento")
        plt.plot(epochs, history["val_loss"], label="Validación")
        plt.xlabel("Época")
        plt.ylabel("Pérdida")
        plt.yscale("log")
        plt.title(f"Curva de aprendizaje - {model_name}")
        plt.legend()
        plt.grid(True, alpha=0.3)
        self._finish(f"loss_{model_name.replace(' ', '_')}.png")

    def plot_score_hist(self, scores: np.ndarray, test: pd.DataFrame,
                        threshold: float, model_name: str) -> None:
        """
        Histograma de la puntuación de anomalía en test: normales, ataques
        conocidos y ataques nuevos, con el umbral de decisión.

        :param scores: puntuación de cada conexión de test.
        :param test: DataFrame de test con 'is_attack' e 'is_new_attack'.
        :param threshold: umbral del detector.
        :param model_name: nombre del modelo.
        """
        normal = test["is_attack"].values == 0
        new = test["is_new_attack"].values == 1
        known = ~normal & ~new
        # Escala logarítmica en el eje x: las puntuaciones abarcan varios órdenes de magnitud
        bins = np.logspace(np.log10(scores.min() + 1e-8), np.log10(scores.max()), 60)

        plt.figure(figsize=(7, 4))
        plt.hist(scores[normal], bins=bins, alpha=0.6, label="Normal", color="#4C72B0")
        plt.hist(scores[known], bins=bins, alpha=0.6, label="Ataque conocido", color="#DD8452")
        plt.hist(scores[new], bins=bins, alpha=0.6, label="Ataque nuevo", color="#C44E52")
        plt.axvline(threshold, color="black", linestyle="--", label=f"Umbral = {threshold:.4f}")
        plt.xscale("log")
        plt.xlabel("Puntuación de anomalía")
        plt.ylabel("Nº de conexiones")
        plt.title(f"Distribución de la puntuación en test - {model_name}")
        plt.legend()
        self._finish(f"hist_{model_name.replace(' ', '_')}.png")

    def plot_roc(self, results: dict, y_true: np.ndarray, filename: str = "roc.png") -> None:
        """
        Curvas ROC de varios modelos en la misma figura.

        :param results: {nombre_modelo: puntuaciones de test}.
        :param y_true: etiqueta binaria real (1 = ataque).
        :param filename: nombre del fichero de salida.
        """
        plt.figure(figsize=(6, 5))
        for name, scores in results.items():
            fpr, tpr, _ = roc_curve(y_true, scores)
            plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")
        plt.plot([0, 1], [0, 1], color="red", linestyle="--")
        plt.xlabel("Tasa de Falsos Positivos (FPR)")
        plt.ylabel("Tasa de Verdaderos Positivos (TPR)")
        plt.title("Curvas ROC en test")
        plt.legend()
        self._finish(filename)

    @staticmethod
    def project_2d(X: np.ndarray, method: str = "tsne", seed: int = 0) -> tuple:
        """
        Proyecta los patrones a 2D y mide la calidad de la proyección.

        :param X: patrones o embeddings (N, D).
        :param method: "pca", "tsne" o "umap".
        :param seed: semilla.
        :return: (proyección (N, 2), trustworthiness, segundos empleados).
        """
        start = time.perf_counter()
        if method == "pca":
            Z = PCA(n_components=2, random_state=seed).fit_transform(X)
        elif method == "tsne":
            Z = TSNE(n_components=2, perplexity=30, init="pca", random_state=seed).fit_transform(X)
        elif method == "umap":
            import umap  # opcional: pip install umap-learn
            Z = umap.UMAP(n_components=2, n_neighbors=15, random_state=seed).fit_transform(X)
        else:
            raise ValueError(f"Método 2D desconocido: {method}")
        elapsed = time.perf_counter() - start
        tw = trustworthiness(X, Z, n_neighbors=5)
        return Z, tw, elapsed

    def plot_2d(self, Z: np.ndarray, df: pd.DataFrame, title: str, filename: str) -> None:
        """
        Dibuja una proyección 2D coloreada por familia. Si df tiene la columna
        'is_new_attack', los ataques nuevos se marcan con una cruz negra.

        :param Z: proyección 2D (N, 2).
        :param df: DataFrame con 'family' (y opcionalmente 'is_new_attack') de esos patrones.
        :param title: título de la figura.
        :param filename: nombre del fichero de salida.
        """
        plt.figure(figsize=(7, 6))
        fam = df["family"].values
        for name, color in self.FAMILY_COLORS.items():
            mask = fam == name
            if mask.any():
                plt.scatter(Z[mask, 0], Z[mask, 1], s=4, c=color, alpha=0.6,
                            label=f"{name} ({mask.sum()})")
        if "is_new_attack" in df:
            new = df["is_new_attack"].values == 1
            if new.any():
                plt.scatter(Z[new, 0], Z[new, 1], s=12, c="black", marker="x",
                            linewidths=0.6, label=f"ataque nuevo ({new.sum()})")
        plt.title(title)
        plt.xlabel("Componente 1")
        plt.ylabel("Componente 2")
        plt.legend(markerscale=3, fontsize=8)
        self._finish(filename)