"""
Carga de los ficheros de conexiones.

Cada línea del TXT contiene 41 atributos, la etiqueta 'class' y una última
columna de dificultad  que se descarta.
"""

import pandas as pd

# Nombres de las 41 columnas
FEATURE_NAMES = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL = ["protocol_type", "service", "flag"]
LABEL = "class"
NORMAL = "normal"

# Agrupamos los ataques de NSL-KDD en 4 familias
# Se usa para colorear los gráficos 2D y que sean más claros porque con 40 familias no se distinguría nada
ATTACK_FAMILY = {
    **dict.fromkeys(["back", "land", "neptune", "pod", "smurf", "teardrop",
                     "apache2", "mailbomb", "processtable", "udpstorm"], "DoS"),
    **dict.fromkeys(["ipsweep", "nmap", "portsweep", "satan", "mscan",
                     "saint"], "Probe"),
    **dict.fromkeys(["ftp_write", "guess_passwd", "imap", "multihop", "phf",
                     "spy", "warezclient", "warezmaster", "named", "sendmail",
                     "snmpgetattack", "snmpguess", "xlock", "xsnoop", "worm",
                     "httptunnel"], "R2L"),
    **dict.fromkeys(["buffer_overflow", "loadmodule", "perl", "rootkit", "ps",
                     "sqlattack", "xterm"], "U2R"),
}


class DataReader:
    """Lee los ficheros de train y test y añade columnas  de etiqueta."""

    def __init__(self, train_path: str, test_path: str):
        """
        :param train_path: ruta al fichero TXT de entrenamiento.
        :param test_path: ruta al fichero TXT de test.
        """
        self.train_path = train_path
        self.test_path = test_path
        self.train = None
        self.test = None

    @staticmethod
    def read(path: str) -> pd.DataFrame:
        """
        Lee un TXT separado por comas y devuelve un DataFrame con nombres de columna.

        :param path: ruta al fichero.
        :return: DataFrame con los 41 atributos, 'class', 'is_attack' y 'family'.
        """
        df = pd.read_csv(path, header=None)
        df = df.iloc[:, :42]                      # descarta la columna de dificultad
        df.columns = FEATURE_NAMES + [LABEL]
        df["is_attack"] = (df[LABEL] != NORMAL).astype(int)
        df["family"] = df[LABEL].map(ATTACK_FAMILY).fillna("normal")
        return df

    def load(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        Carga ambos ficheros y marca en test qué ataques no aparecen en train.

        :return: (train, test). Test incluye la columna 'is_new_attack'.
        """
        self.train = self.read(self.train_path)
        self.test = self.read(self.test_path)
        known = set(self.train[LABEL])
        self.test["is_new_attack"] = (~self.test[LABEL].isin(known)).astype(int)
        return self.train, self.test