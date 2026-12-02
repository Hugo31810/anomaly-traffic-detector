"""
Cálculo de métricas de detección: globales (accuracy, TPR, FPR, AUC) y
desglosadas por familia de ataque y por ataques conocidos frente a nuevos.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score


class Evaluator:
    """Evalúa las predicciones de un detector sobre el conjunto de test."""

    @staticmethod
    def metrics(y_true: np.ndarray, y_pred: np.ndarray, scores: np.ndarray) -> dict:
        """
        Métricas binarias (1 = ataque es la clase positiva).

        :param y_true: etiquetas reales (0/1).
        :param y_pred: predicciones (0/1).
        :param scores: puntuación de anomalía, para calcular el AUC.
        :return: diccionario con accuracy, TPR, FPR, precision, F1 y AUC.
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        tpr = tp / (tp + fn)                         # ataques detectados
        fpr = fp / (fp + tn)                         # normales marcados como ataque
        precision = tp / (tp + fp) if tp + fp else 0.0
        f1 = 2 * precision * tpr / (precision + tpr) if precision + tpr else 0.0
        return {
            "accuracy": (tp + tn) / len(y_true),
            "TPR": tpr,
            "FPR": fpr,
            "precision": precision,
            "F1": f1,
            "AUC": roc_auc_score(y_true, scores),
        }

    @staticmethod
    def detection_by_group(test: pd.DataFrame, y_pred: np.ndarray, column: str) -> pd.Series:
        """
        Porcentaje de conexiones de cada grupo clasificadas como ataque.
        Para 'normal' es el FPR; para los ataques es su tasa de detección.

        :param test: DataFrame de test (con la columna de agrupación).
        :param y_pred: predicciones (0/1).
        :param column: columna por la que agrupar ('family', 'class'...).
        :return: Series con la tasa de detección de cada grupo.
        """
        return pd.Series(y_pred, index=test.index).groupby(test[column]).mean()

    def report(self, test: pd.DataFrame, y_pred: np.ndarray, scores: np.ndarray) -> dict:
        """
        Imprime y devuelve el informe completo de un modelo.

        :param test: DataFrame de test con 'is_attack', 'family' e 'is_new_attack'.
        :param y_pred: predicciones (0/1).
        :param scores: puntuaciones de anomalía.
        :return: diccionario de métricas, incluyendo TPR de ataques conocidos y nuevos.
        """
        m = self.metrics(test["is_attack"].values, y_pred, scores)
        attacks = test["is_attack"] == 1
        new = attacks & (test["is_new_attack"] == 1)
        m["TPR_known"] = y_pred[(attacks & ~new).values].mean()
        m["TPR_new"] = y_pred[new.values].mean()

        print("  " + " | ".join(f"{k}: {v:.3f}" for k, v in m.items()))
        print("  Detección por familia:",
              self.detection_by_group(test, y_pred, "family").round(3).to_dict())
        return m