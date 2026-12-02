"""
Autoencoders para detección de ataques por error de reconstrucción.

Idea: se entrenan SOLO con conexiones normales. Una conexión que el
autoencoder no sabe reconstruir (error alto) se considera un ataque.

"""

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split

from src.models.base import BaseDetector



# Redes

class Encoder(nn.Module):
    """Codificador: comprime un patrón de dimensión input_dim a encoded_space_dim."""

    def __init__(self, input_dim: int, encoded_space_dim: int):
        """
        :param input_dim: número de atributos de entrada, en este caso 121 tras el preprocesado.
        :param encoded_space_dim: dimensión del espacio latente.
        """
        super().__init__()
        self.encoder_lin = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(True),
            nn.Linear(64, 32),
            nn.ReLU(True),
            nn.Linear(32, encoded_space_dim),
        )

    def forward(self, x):
        """Devuelve el código latente h = f(x)."""
        return self.encoder_lin(x)


class Decoder(nn.Module):
    """Decodificador simétrico: reconstruye el patrón a partir del código latente."""

    def __init__(self, input_dim: int, encoded_space_dim: int):
        """
        :param input_dim: número de atributos a reconstruir.
        :param encoded_space_dim: dimensión del espacio latente.
        """
        super().__init__()
        self.decoder_lin = nn.Sequential(
            nn.Linear(encoded_space_dim, 32),
            nn.ReLU(True),
            nn.Linear(32, 64),
            nn.ReLU(True),
            nn.Linear(64, input_dim),
        )

    def forward(self, x):
        """Devuelve la reconstrucción r = g(h); sigmoid porque los datos están en [0, 1]."""
        return torch.sigmoid(self.decoder_lin(x))


def add_noise(inputs: torch.Tensor, noise_factor: float = 0.1) -> torch.Tensor:
    """
    Añade ruido gaussiano y recorta a [0, 1]

    :param inputs: lote de patrones.
    :param noise_factor: desviación típica del ruido.
    :return: lote corrupto.
    """
    noisy = inputs + torch.randn_like(inputs) * noise_factor
    return torch.clip(noisy, 0., 1.)



# Detector
class AutoencoderDetector(BaseDetector):
    """Autoencoder básico (undercomplete)."""

    def __init__(self, name: str = "Autoencoder", encoded_space_dim: int = 8,
                 num_epochs: int = 20, batch_size: int = 256, lr: float = 0.001,
                 percentile: float = 95, seed: int = 0):
        """
        :param name: nombre del modelo.
        :param encoded_space_dim: dimensión del espacio latente.
        :param num_epochs: número de épocas de entrenamiento.
        :param batch_size: tamaño de lote.
        :param lr: tasa de aprendizaje de Adam.
        :param percentile: percentil del error en validación (normal) usado como umbral.
        :param seed: semilla para resultados reproducibles.
        """
        super().__init__(name)
        self.encoded_space_dim = encoded_space_dim
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.percentile = percentile
        self.seed = seed
        self.encoder = None
        self.decoder = None
        self.history = {"train_loss": [], "val_loss": []}

    #  Puntos de extensión para las variantes
    def _corrupt(self, x: torch.Tensor) -> torch.Tensor:
        """Entrada que ve el encoder durante el entrenamiento (sin cambios en el AE básico)."""
        return x

    def _regularization(self, encoded: torch.Tensor) -> torch.Tensor:
        """Término que se suma a la pérdida de reconstrucción (ninguno en el AE básico)."""
        return torch.tensor(0., device=encoded.device)

    #  Entrenamiento
    def train_epoch(self, dataloader, loss_fn, optimizer) -> float:
        """
        Una época de entrenamiento.

        :param dataloader: lotes de patrones normales.
        :param loss_fn: función de pérdida de reconstrucción (MSE).
        :param optimizer: optimizador de encoder y decoder.
        :return: pérdida media de la época.
        """
        self.encoder.train()
        self.decoder.train()
        train_loss = []
        for (batch,) in dataloader:
            batch = batch.to(self.device)

            encoded_data = self.encoder(self._corrupt(batch)) # Fordward
            decoded_data = self.decoder(encoded_data)

            loss = loss_fn(decoded_data, batch) + self._regularization(encoded_data) # Pérdida

            optimizer.zero_grad() # Borrar gradientes
            loss.backward() # Backward
            optimizer.step() # Actualizar
            train_loss.append(loss.item())
        return float(np.mean(train_loss))

    @torch.no_grad()
    def test_epoch(self, dataloader, loss_fn) -> float:
        """
        Pérdida de reconstrucción sobre validación.

        :param dataloader: lotes de validación.
        :param loss_fn: función de pérdida (MSE).
        :return: pérdida media.
        """
        self.encoder.eval()
        self.decoder.eval()
        val_loss = []
        for (batch,) in dataloader:
            batch = batch.to(self.device)
            val_loss.append(loss_fn(self.decoder(self.encoder(batch)), batch).item())
        return float(np.mean(val_loss))

    def _fit(self, X: np.ndarray, y: np.ndarray, labels: np.ndarray = None) -> None:
        """
        Entrena con los patrones normales (y == 0) y fija el umbral.

        :param X: patrones de entrenamiento.
        :param y: etiqueta binaria; solo se usan los de y == 0.
        """
        # Preparar los datos
        torch.manual_seed(self.seed)
        X_normal = torch.tensor(X[y == 0], dtype=torch.float32)

        # Dividir en entrenamiento y validación - 80% train / 20% validación
        m = len(X_normal)
        train_data, val_data = random_split(TensorDataset(X_normal), [m - int(m * 0.2), int(m * 0.2)])
        train_loader = DataLoader(train_data, batch_size=self.batch_size, shuffle=True)
        valid_loader = DataLoader(val_data, batch_size=self.batch_size)

        # Crear las redes, el optimizador (Adam) y la pérdida
        input_dim = X.shape[1]
        self.encoder = Encoder(input_dim, self.encoded_space_dim).to(self.device)
        self.decoder = Decoder(input_dim, self.encoded_space_dim).to(self.device)
        params_to_optimize = [{"params": self.encoder.parameters()},
                              {"params": self.decoder.parameters()}]
        optim = torch.optim.Adam(params_to_optimize, lr=self.lr, weight_decay=1e-05)
        loss_fn = nn.MSELoss()

        # Bucle de épocas
        for epoch in range(self.num_epochs):
            train_loss = self.train_epoch(train_loader, loss_fn, optim)
            val_loss = self.test_epoch(valid_loader, loss_fn)
            self.history["train_loss"].append(train_loss)
            self.history["val_loss"].append(val_loss)
            print(f" EPOCH {epoch + 1}/{self.num_epochs} \t train loss {train_loss:.5f} \t val loss {val_loss:.5f}")

        # Umbral: percentil del error en las normales de validación
        X_val = X_normal[val_data.indices].numpy()
        self.threshold = np.percentile(self._score(X_val), self.percentile)
        print(f" Umbral (percentil {self.percentile} del error en validación): {self.threshold:.5f}")

    # Uso del modelo entrenado
    @torch.no_grad()
    def _transform(self, X: np.ndarray) -> np.ndarray:
        """Embeddings: salida del encoder."""
        self.encoder.eval()
        return self.encoder(torch.tensor(X, dtype=torch.float32).to(self.device)).cpu().numpy()

    @torch.no_grad()
    def _score(self, X: np.ndarray) -> np.ndarray:
        """Error de reconstrucción (MSE) de cada patrón."""
        self.encoder.eval()
        self.decoder.eval()
        x = torch.tensor(X, dtype=torch.float32).to(self.device)
        rec = self.decoder(self.encoder(x))
        return ((rec - x) ** 2).mean(dim=1).cpu().numpy()


class DenoisingAutoencoderDetector(AutoencoderDetector):
    """Denoising AE: aprende a reconstruir el patrón limpio a partir de uno con ruido."""

    def __init__(self, noise_factor: float = 0.1, **kwargs):
        """
        :param noise_factor: desviación típica del ruido gaussiano.
        :param kwargs: resto de parámetros de AutoencoderDetector.
        """
        super().__init__(name="Denoising AE", **kwargs)
        self.noise_factor = noise_factor

    def _corrupt(self, x: torch.Tensor) -> torch.Tensor:
        """Añade ruido gaussiano a la entrada."""
        return add_noise(x, self.noise_factor)


class SparseAutoencoderDetector(AutoencoderDetector):
    """Sparse AE: penaliza con L1 la activación del código latente."""

    def __init__(self, l1_lambda: float = 1e-3, **kwargs):
        """
        :param l1_lambda: peso de la penalización L1.
        :param kwargs: resto de parámetros de AutoencoderDetector.
        """
        super().__init__(name="Sparse AE", **kwargs)
        self.l1_lambda = l1_lambda

    def _regularization(self, encoded: torch.Tensor) -> torch.Tensor:
        """L1: fuerza a que la mayoría de unidades latentes valgan ~0."""
        return self.l1_lambda * encoded.abs().mean()