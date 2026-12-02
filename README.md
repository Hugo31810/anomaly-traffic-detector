# 🛡️ Anomaly Traffic Detector — Network Intrusion Detection with Autoencoders & Siamese Networks

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge\&logo=python\&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=for-the-badge\&logo=PyTorch\&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge\&logo=scikit-learn\&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge\&logo=pandas\&logoColor=white)
![NumPy](https://img.shields.io/badge/numpy-%23013243.svg?style=for-the-badge\&logo=numpy\&logoColor=white)
![Matplotlib](https://img.shields.io/badge/Matplotlib-%23ffffff.svg?style=for-the-badge\&logo=Matplotlib\&logoColor=black)
![Jupyter](https://img.shields.io/badge/Jupyter-%23F37626.svg?style=for-the-badge\&logo=Jupyter\&logoColor=white)
![uv](https://img.shields.io/badge/Package%20Manager-uv-6C3FC5?style=for-the-badge)

> **Detecting known and never-seen-before network attacks with autoencoders and Siamese networks trained on the NSL-KDD dataset.**

This project builds an intrusion detection system that classifies network connections as **normal traffic or attack**, with a special focus on **robustness against new attack types** that never appear during training. Five deep learning models are implemented and compared: three **autoencoders** (anomaly detection by reconstruction error) and two **Siamese networks** (metric learning with contrastive and triplet loss). Learned embeddings are visualised in 2D with **PCA and t-SNE**, and projection quality is measured with **trustworthiness**.

The best model, a **Siamese network with contrastive loss**, reaches **88.8 % accuracy** and detects **85.8 % of attacks of types never seen in training**, losing only 4 points with respect to known attacks.

---

## 💡 Project Overview

Signature-based intrusion detection only recognises attacks it already knows. In a real network, new attack types keep appearing, so a useful detector must flag **anything that deviates from normal behaviour**, not only what resembles past attacks.

This project tackles that problem with two complementary approaches and evaluates them explicitly on attacks that are **absent from the training set**.

**Key Technical Capabilities:**

* **🔍 Anomaly Detection with Autoencoders:** Basic (undercomplete), denoising and sparse autoencoders trained **only on normal traffic**; a high reconstruction error flags an attack.
* **👯 Metric Learning with Siamese Networks:** Contrastive and triplet loss networks that learn an embedding space where connections of the same class are close and different classes are far apart.
* **📏 Distance-to-Normal Scoring:** Siamese embeddings are scored by the distance to the nearest normal connection, which generalises to unseen attacks far better than a k-NN classifier.
* **🆕 Unseen Attack Evaluation:** Separate detection rates for known attacks and for 17 attack types that only appear in the test set.
* **🗺️ 2D Embedding Visualisation:** PCA and t-SNE projections of raw patterns and learned embeddings, coloured by attack family, with trustworthiness scores.
* **🧱 Modular, Extensible Design:** A common `BaseDetector` interface (`fit` / `transform` / `score` / `predict`) so that new models plug into the pipeline with a single line.

---

## 📊 Dataset

The project uses the **NSL-KDD** dataset ([Tavallaee et al., 2009](https://www.unb.ca/cic/datasets/nsl.html)), a cleaned version of KDD Cup 99 without duplicate records. Each connection is described by **41 features** (duration, protocol, service, bytes, login attempts, traffic statistics over 2-second windows…) plus its label.

| Split     | Connections | Normal          | Attacks         | Attack types not seen in train |
| --------- | ----------- | --------------- | --------------- | ------------------------------ |
| **Train** | 125,973     | 67,343 (53.5 %) | 58,630 (46.5 %) | —                              |
| **Test**  | 22,544      | 9,711 (43.1 %)  | 12,833 (56.9 %) | **3,750 (16.6 %)**             |

Attacks are grouped into the four standard NSL-KDD families:

| Family    | Goal                                      | Examples                                         |
| --------- | ----------------------------------------- | ------------------------------------------------ |
| **DoS**   | Make a service unavailable                | `neptune`, `smurf`, `apache2`, `processtable`    |
| **Probe** | Scan machines and ports                   | `satan`, `ipsweep`, `nmap`, `mscan`              |
| **R2L**   | Gain remote access to a machine           | `guess_passwd`, `warezmaster`, `snmpguess`       |
| **U2R**   | Escalate privileges to root               | `buffer_overflow`, `rootkit`, `ps`               |

### Exploratory Data Analysis

The EDA highlighted three main challenges:

* **Unseen attacks:** the test set contains **17 attack types** that never appear in train — the core of the evaluation.
* **Distribution shift:** R2L attacks are **0.8 %** of train but **12.8 %** of test.
* **Heavy-tailed features:** `src_bytes` has a median of 44 bytes but reaches 1.4 · 10⁹, which required a logarithmic transformation before scaling.

### Preprocessing

* **One-hot encoding** of `protocol_type`, `service` and `flag` (unknown test categories are ignored).
* **`log1p` transform** on 16 heavy-tailed byte/count features.
* **Min-max scaling** to [0, 1], matching the sigmoid output of the decoders.
* Removal of constant columns and of the NSL-KDD *difficulty* column (labelling metadata, not a connection feature).
* All parameters are **fitted on train only** to avoid data leakage → **121 features** per connection.

---

## 🏗️ System Architecture

```mermaid
graph LR
    A[Train.txt / Test.txt] --> B[DataReader]
    B --> C[Preprocessor<br/>one-hot · log1p · MinMax]
    C --> D{Detector}

    D -->|normal traffic only| E[Autoencoders<br/>Basic · Denoising · Sparse]
    D -->|labelled triplets| F[Siamese Networks<br/>Contrastive · Triplet]

    E -->|reconstruction error| G[Anomaly Score]
    F -->|distance to nearest normal| G

    G --> H[Threshold<br/>95th percentile on normal validation]
    H --> I[Evaluator<br/>Accuracy · TPR · FPR · AUC]

    E -->|embeddings| J[Visualizer<br/>PCA · t-SNE · Trustworthiness]
    F -->|embeddings| J
```

All detectors share the same interface defined in `BaseDetector`, which also times `fit` and `transform`. Variants only override small hooks: autoencoders differ in `_corrupt` (input noise) and `_regularization` (L1 penalty), and Siamese networks in `_batch_loss`.

---

## 🧪 Experiments & Results

### Common protocol

* **Validation split:** 20 % of each model's training data, used to monitor overfitting and to set the decision threshold.
* **Threshold:** 95th percentile of the anomaly score on **normal validation connections** (≈ 5 % false-alarm budget). The test set is never used to tune anything.
* **2D projections:** 3,000 random connections per split (t-SNE is O(n²)); trustworthiness with *k* = 5.

### 1. Autoencoders

Symmetric fully connected architecture `121 → 64 → 32 → 8 → 32 → 64 → 121` (ReLU, sigmoid output), trained with MSE and Adam for 20 epochs **on normal traffic only**.

| Model                   | Variant                                 | Accuracy  | AUC       | TPR (new attacks) |
| ----------------------- | --------------------------------------- | --------- | --------- | ----------------- |
| **Basic Autoencoder**   | Undercomplete                           | 0.861     | **0.957** | 0.767             |
| **Denoising AE**        | Gaussian input noise (σ = 0.1)          | **0.867** | 0.944     | **0.781**         |
| **Sparse AE**           | L1 penalty on the latent code (λ = 1e-3) | 0.859     | 0.956     | 0.769             |

The three variants behave similarly: since they never see an attack during training, "known" and "new" attacks are equally unfamiliar to them.

---

### 2. Siamese Networks

A shared network `121 → 64 → 32 → 8` (PReLU) is trained on random triplets built from the connection type: the positive is a connection of the same type as the anchor, the negative is an attack (if the anchor is normal) or normal traffic / another attack type (if the anchor is an attack).

| Model                    | Loss                                    | Accuracy  | F1        | TPR (known) | TPR (new) |
| ------------------------ | --------------------------------------- | --------- | --------- | ----------- | --------- |
| **Contrastive Siamese**  | $y\,d^2 + (1-y)\max(0, m-d)^2$, *m* = 2 | **0.888** | 0.900     | 0.899       | **0.858** |
| **Triplet Siamese**      | $\max(0, d_{ap}^2 - d_{an}^2 + m)$, *m* = 1 | **0.888** | **0.901** | **0.948**   | 0.775     |

---

### 3. Scoring strategy: k-NN vs distance to normal

Two ways of turning Siamese embeddings into a decision were compared:

| Siamese     | Scoring                       | Accuracy  | FPR       | TPR (new) |
| ----------- | ----------------------------- | --------- | --------- | --------- |
| Contrastive | k-NN (*k* = 5, majority vote) | 0.782     | **0.030** | 0.293     |
| Contrastive | **Distance to nearest normal** | **0.888** | 0.111     | **0.858** |

A k-NN classifier can only answer *"does this look like an attack I know?"*, so unseen attacks end up next to normal traffic. Scoring by **distance to normal** asks *"does this look like anything normal?"*, which does not depend on having seen the attack.

---

### 4. 2D Visualisation

| Projection  | Trustworthiness (raw patterns) | Trustworthiness (embeddings) |
| ----------- | ------------------------------ | ---------------------------- |
| **PCA**     | 0.952                          | 0.97 – 0.99                  |
| **t-SNE**   | 0.998                          | ≈ 0.999                      |

t-SNE preserves local neighbourhoods much better than PCA, and learned 8-dimensional embeddings are easier to project than the original 121 features. In the contrastive embedding space, normal traffic forms a single compact region and unseen attacks fall on its borders or in separate clusters — which explains their high detection rate.

---

## 🏆 Final Results

| Model                   | Accuracy  | TPR       | FPR       | F1        | AUC       | TPR known | TPR new   | Fit time |
| ----------------------- | --------- | --------- | --------- | --------- | --------- | --------- | --------- | -------- |
| Autoencoder             | 0.861     | 0.824     | **0.089** | 0.871     | **0.957** | 0.847     | 0.767     | 9.3 s    |
| Denoising AE            | 0.867     | 0.835     | 0.091     | 0.878     | 0.944     | 0.858     | 0.781     | 7.7 s    |
| Sparse AE               | 0.859     | 0.821     | 0.091     | 0.869     | 0.956     | 0.843     | 0.769     | **7.2 s** |
| **Contrastive Siamese** | **0.888** | 0.887     | 0.111     | 0.900     | 0.951     | 0.899     | **0.858** | 10.6 s   |
| Triplet Siamese         | **0.888** | **0.898** | 0.124     | **0.901** | 0.943     | **0.948** | 0.775     | 10.0 s   |

*Test set: 22,544 connections. Times measured on an Apple Silicon MacBook Air (MPS).*

**Detection rate by attack family:**

| Model               | DoS       | Probe     | R2L       | U2R       |
| ------------------- | --------- | --------- | --------- | --------- |
| Autoencoder         | 0.915     | 0.981     | 0.461     | 0.597     |
| Contrastive Siamese | **0.957** | 0.996     | 0.618     | 0.761     |
| Triplet Siamese     | 0.954     | **0.997** | **0.669** | **0.881** |

---

## 🛠️ Tech Stack

* **Language:** Python 3.12
* **Package Manager:** uv
* **Deep Learning:** PyTorch (CUDA / Apple MPS / CPU)
* **Machine Learning:** scikit-learn (preprocessing, PCA, t-SNE, k-NN, metrics)
* **Data Processing:** Pandas, NumPy
* **Visualization:** Matplotlib
* **Experimentation:** Jupyter Notebooks

---

## 📁 Project Structure

```text
.
├── atack_analysis.py          # Command-line entry point
├── src/
│   ├── data.py                # DataReader: loads TXT files, labels, attack families, unseen-attack flag
│   ├── preprocessing.py       # Preprocessor: one-hot, log1p, min-max scaling
│   ├── evaluation.py          # Evaluator: accuracy, TPR, FPR, F1, AUC, per-family detection
│   ├── visualization.py       # Visualizer: loss curves, score histograms, ROC, 2D projections
│   └── models/
│       ├── base.py            # BaseDetector: common fit / transform / score / predict interface
│       ├── autoencoders.py    # Encoder, Decoder, basic / denoising / sparse autoencoders
│       └── siamese.py         # TripletDataset, SiameseNetwork, contrastive & triplet losses
│
├── eda.ipynb                  # Exploratory data analysis
├── data/                      # Train.txt / Test.txt (not included)
├── figures/                   # Generated plots
├── requirements.txt
├── pyproject.toml
└── uv.lock
```

---

## 🚀 Installation & Usage

### 1. Clone the repository

```bash
git clone https://github.com/Hugo31810/anomaly-traffic-detector.git
cd anomaly-traffic-detector
```

### 2. Install dependencies with uv

```bash
uv sync
```

Alternatively, install dependencies manually:

```bash
pip install numpy pandas scikit-learn torch matplotlib
```

### 3. Get the data

Download **KDDTrain+** and **KDDTest+** from the [NSL-KDD website](https://www.unb.ca/cic/datasets/nsl.html) and save them as `data/Train.txt` and `data/Test.txt`.

### 4. Run the analysis

```bash
python atack_analysis.py -h                              # list available models
python atack_analysis.py 1 data/Train.txt data/Test.txt  # run a single model
python atack_analysis.py 0 data/Train.txt data/Test.txt  # run all models + summary table
```

| Code | Model                                                     |
| ---- | --------------------------------------------------------- |
| `1`  | Basic autoencoder (undercomplete)                         |
| `2`  | Denoising autoencoder                                     |
| `3`  | Sparse autoencoder (L1)                                   |
| `4`  | Siamese network with contrastive loss                     |
| `5`  | Siamese network with triplet loss                         |
| `0`  | All models + 2D projection of raw patterns + summary table |

Each run prints the training loss per epoch, the decision threshold, test metrics and fit/transform times. Figures are saved in `figures/` and the summary table in `results.csv`.

---

## 🔬 Key Learnings

* **Deciding by "distance to normal" is what makes a detector robust to new attacks:** the same Siamese embeddings detect 85.8 % of unseen attacks with nearest-normal scoring, but only 29.3 % with a k-NN classifier.
* Autoencoders trained only on normal traffic reach the **best AUC (0.957) and lowest false-positive rate** without using a single attack label.
* **Contrastive loss** compacts normal traffic tightly in absolute terms, which generalises better to unseen attacks than **triplet loss**, whose relative constraint specialises the space on known attack types.
* **R2L attacks** are the main weakness of every model: at connection level, a remote login attempt looks very much like legitimate traffic.
* A threshold set for 5 % false alarms on validation yields 9–12 % on test, showing that **normal traffic itself drifts** and thresholds should be recalibrated periodically.

---

## 🔮 Future Work

* Implement **contractive** and **variational autoencoders** and compare them with the current variants.
* Add **hard negative mining** to the Siamese triplet generation.
* Choose the decision threshold from a target false-positive rate passed at runtime.
* Validate the models on **modern traffic datasets** (e.g. CIC-IDS2017), since NSL-KDD comes from simulated 1998 traffic.
* Explore **UMAP** and additional projection-quality metrics such as continuity.

---

## 👨‍💻 Author

**Hugo Salvador Aizpún**

*Machine Learning · Anomaly Detection · Network Security*

---

## 📚 References

This project is based on concepts from:

* Tavallaee et al. — *A Detailed Analysis of the KDD CUP 99 Data Set*
* Hadsell, Chopra & LeCun — *Dimensionality Reduction by Learning an Invariant Mapping*
* Schroff, Kalenichenko & Philbin — *FaceNet: A Unified Embedding for Face Recognition and Clustering*
* Vincent et al. — *Extracting and Composing Robust Features with Denoising Autoencoders*
* van der Maaten & Hinton — *Visualizing Data using t-SNE*
* Venna & Kaski — *Neighborhood Preservation in Nonlinear Projection Methods: An Experimental Study*
