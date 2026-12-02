"""
Redes siamesas para distinguir conexiones normales de ataques.

La red aprende un espacio de embeddings donde las conexiones de la misma
clase quedan cerca y las de clases distintas, lejos. Después, una conexión
se clasifica según su distancia.
"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader
from sklearn.neighbors import KNeighborsClassifier, NearestNeighbors

from src.models.base import BaseDetector



# Dataset de tripletas
class TripletDataset(Dataset):
    """
    Genera tripletas aleatorias. El positivo es de la misma clase que
    el ancla y el negativo de otra (normal u otro tipo de ataque).
    """

    def __init__(self, X: np.ndarray, labels: np.ndarray, n_samples: int = 50_000):
        """
        :param X: patrones (N, D).
        :param labels: tipo de conexión de cada patrón ('normal', 'neptune'...).
        :param n_samples: nº de tripletas generadas por época.
        """
        self.X = torch.tensor(X, dtype=torch.float32)
        self.labels = labels
        self.n_samples = n_samples
        # Índices de cada clase, para muestrear rápido
        self.idx_by_class = {c: np.where(labels == c)[0] for c in np.unique(labels)}
        self.attack_classes = [c for c in self.idx_by_class if c != "normal"]
        self.normal_idx = self.idx_by_class["normal"]
        self.attack_idx = np.where(labels != "normal")[0]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        # Ancla: conexión aleatoria
        a = np.random.randint(len(self.labels))
        cls = self.labels[a]
        # Positivo: misma clase
        p = np.random.choice(self.idx_by_class[cls])
        # Negativo: clase distinta
        if cls == "normal":
            n = np.random.choice(self.attack_idx)
        elif np.random.rand() < 0.5 or len(self.attack_classes) == 1:
            n = np.random.choice(self.normal_idx)
        else:
            other = np.random.choice([c for c in self.attack_classes if c != cls])
            n = np.random.choice(self.idx_by_class[other])
        return self.X[a], self.X[p], self.X[n]



# Red y funciones de pérdida
class SiameseNetwork(nn.Module):
    """Red que proyecta cada conexión en un embedding de dimensión emb_dim."""

    def __init__(self, input_dim: int, emb_dim: int = 8):
        """
        :param input_dim: número de atributos de entrada.
        :param emb_dim: dimensión del embedding.
        """
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.PReLU(),
            nn.Linear(64, 32),
            nn.PReLU(),
            nn.Linear(32, emb_dim),
        )

    def forward_once(self, x):
        """Embedding de un lote de conexiones, las dos ramas comparten pesos."""
        return self.fc(x)

    def forward(self, x1, x2):
        """Embeddings de las dos entradas de un par."""
        return self.forward_once(x1), self.forward_once(x2)


class ContrastiveLoss(nn.Module):
    """
    Constractive loss: si son similares se penaliza que estén lejos,
    si son disimilares se penaliza que estén más cerca que un margen
    label = 1 (par similar): acerca los embeddings.
    label = 0 (par distinto): los aleja hasta al menos 'margin'.
    """

    def __init__(self, margin: float = 2.0):
        """:param margin: distancia mínima deseada entre pares distintos."""
        super().__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        """
        :param output1: embeddings de la primera rama.
        :param output2: embeddings de la segunda rama.
        :param label: 1 si el par es de la misma clase, 0 si no.
        :return: pérdida media del lote.
        """
        euclidean_distance = nn.functional.pairwise_distance(output1, output2)
        return torch.mean(label * torch.pow(euclidean_distance, 2) +
                          (1 - label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))


class TripletLoss(nn.Module):
    """
    Triplet loss: Usando tripletas, se exige que el positivo esté más cerca del anlca que el negativo,
    con al menos un margen de diferencia.
    """

    def __init__(self, margin: float = 1.0):
        """:param margin: separación mínima entre d(a, p) y d(a, n)."""
        super().__init__()
        self.margin = margin

    @staticmethod
    def calc_euclidean(x1, x2):
        """Distancia euclídea al cuadrado entre filas."""
        return (x1 - x2).pow(2).sum(1)

    def forward(self, anchor, positive, negative):
        """
        :param anchor: embeddings de las anclas.
        :param positive: embeddings de los positivos.
        :param negative: embeddings de los negativos.
        :return: pérdida media del lote.
        """
        distance_positive = self.calc_euclidean(anchor, positive)
        distance_negative = self.calc_euclidean(anchor, negative)
        return torch.relu(distance_positive - distance_negative + self.margin).mean()



# Detectores

class SiameseDetector(BaseDetector):
    """
    Detector basado en red siamesa. La puntuación es la distancia
    al normal más cercano ("normal_distance") o la proporción de vecinos
    que son ataque ("knn").
    """

    def __init__(self, name: str, emb_dim: int = 8, num_epochs: int = 10,
                 batch_size: int = 256, lr: float = 0.001, n_samples: int = 50_000,
                 scoring: str = "normal_distance", percentile: float = 95,
                 k: int = 5, n_reference: int = 20_000, seed: int = 0):
        """
        :param name: nombre del modelo.
        :param emb_dim: dimensión del embedding.
        :param num_epochs: número de épocas.
        :param batch_size: tamaño de lote.
        :param lr: tasa de aprendizaje de Adam.
        :param n_samples: tripletas generadas por época.
        :param scoring: "normal_distance" o "knn".
        :param percentile: percentil para el umbral con "normal_distance".
        :param k: número de vecinos del clasificador k-NN.
        :param n_reference: nº de patrones de train usados como referencia del k-NN.
        :param seed: semilla para resultados reproducibles.
        """
        super().__init__(name)
        self.emb_dim = emb_dim
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.n_samples = n_samples
        self.scoring = scoring
        self.percentile = percentile
        self.k = k
        self.n_reference = n_reference
        self.seed = seed
        self.model = None
        self.criterion = None
        self.knn = KNeighborsClassifier(n_neighbors=k)
        self.nn_normal = NearestNeighbors(n_neighbors=1)
        self.history = {"train_loss": [], "val_loss": []}

    def _batch_loss(self, anchor, positive, negative) -> torch.Tensor:
        """Pérdida de un lote de tripletas la debe de implementar cada subclase."""
        raise NotImplementedError

    def train_epoch(self, dataloader, optimizer) -> float:
        """
        Una época de entrenamiento.

        :param dataloader: lotes de tripletas.
        :param optimizer: optimizador de la red.
        :return: pérdida media de la época.
        """
        self.model.train()
        running_loss = []
        for anchor, positive, negative in dataloader:
            anchor, positive, negative = (t.to(self.device) for t in (anchor, positive, negative))
            loss = self._batch_loss(anchor, positive, negative)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running_loss.append(loss.item())
        return float(np.mean(running_loss))

    @torch.no_grad()
    def test_epoch(self, dataloader) -> float:
        """Pérdida media sobre las tripletas de validación."""
        self.model.eval()
        losses = [self._batch_loss(*(t.to(self.device) for t in batch)).item()
                  for batch in dataloader]
        return float(np.mean(losses))

    def _fit(self, X: np.ndarray, y: np.ndarray, labels: np.ndarray = None) -> None:
        """
        Entrena la red con tripletas y prepara la puntuación.

        :param X: patrones de entrenamiento.
        :param y: etiqueta binaria (0 normal, 1 ataque).
        :param labels: tipo de conexión; si no se da, se usa normal/ataque.
        """
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        if labels is None:
            labels = np.where(y == 0, "normal", "attack")
        labels = np.asarray(labels)

        # 80% train / 20% validación
        perm = np.random.permutation(len(X))
        cut = int(len(X) * 0.8)
        tr, va = perm[:cut], perm[cut:]
        train_loader = DataLoader(TripletDataset(X[tr], labels[tr], self.n_samples),
                                  batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(TripletDataset(X[va], labels[va], self.n_samples // 5),
                                  batch_size=self.batch_size)

        # Red y optimizador
        self.model = SiameseNetwork(X.shape[1], self.emb_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)

        # Bucle de épocas
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(train_loader, optimizer)
            val_loss = self.test_epoch(valid_loader)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            print(f" EPOCH {epoch + 1}/{self.num_epochs} \t train loss {train_loss:.4f} \t val loss {val_loss:.4f}")

        if self.scoring == "knn":
            # k-NN sobre los embeddings de una muestra de train (referencia)
            ref = np.random.choice(tr, min(self.n_reference, len(tr)), replace=False)
            self.knn.fit(self._transform(X[ref]), y[ref])
            self.threshold = 0.5      # mayoría de vecinos ataque -> ataque
        else:
            # Referencia: normales de train; umbral con normales de validación
            ref = tr[y[tr] == 0]
            ref = np.random.choice(ref, min(self.n_reference, len(ref)), replace=False)
            self.nn_normal.fit(self._transform(X[ref]))
            val_scores = self._score(X[va[y[va] == 0]])
            self.threshold = np.percentile(val_scores, self.percentile)
        print(f" Umbral ({self.scoring}): {self.threshold:.4f}")

    @torch.no_grad()
    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Embeddings de la red."""
        self.model.eval()
        return self.model.forward_once(torch.tensor(X, dtype=torch.float32).to(self.device)).cpu().numpy()

    def _score(self, X: np.ndarray) -> np.ndarray:
        """Distancia al normal más cercano, o proporción de vecinos que son ataque."""
        Z = self._transform(X)
        if self.scoring == "knn":
            return self.knn.predict_proba(Z)[:, 1]
        return self.nn_normal.kneighbors(Z)[0][:, 0]


class ContrastiveSiameseDetector(SiameseDetector):
    """Red siamesa entrenada con pérdida contrastiva sobre pares."""

    def __init__(self, margin: float = 2.0, **kwargs):
        """
        :param margin: margen de la pérdida contrastiva.
        :param kwargs: resto de parámetros de SiameseDetector.
        """
        super().__init__(name="Siamesa Contrastive", **kwargs)
        self.criterion = ContrastiveLoss(margin)

    def _batch_loss(self, anchor, positive, negative):
        """
        De cada tripleta salen dos pares:
        (ancla, positivo) con label 1 y (ancla, negativo) con label 0.
        """
        out_a, out_p = self.model(anchor, positive)
        out_a2, out_n = self.model(anchor, negative)
        ones = torch.ones(len(anchor), device=self.device)
        zeros = torch.zeros(len(anchor), device=self.device)
        return self.criterion(out_a, out_p, ones) + self.criterion(out_a2, out_n, zeros)


class TripletSiameseDetector(SiameseDetector):
    """Red siamesa entrenada con triplet loss."""

    def __init__(self, margin: float = 1.0, **kwargs):
        """
        :param margin: margen de la triplet loss.
        :param kwargs: resto de parámetros de SiameseDetector.
        """
        super().__init__(name="Siamesa Triplet", **kwargs)
        self.criterion = TripletLoss(margin)

    def _batch_loss(self, anchor, positive, negative):
        """Triplet loss sobre los embeddings de ancla, positivo y negativo."""
        return self.criterion(self.model.forward_once(anchor),
                              self.model.forward_once(positive),
                              self.model.forward_once(negative))