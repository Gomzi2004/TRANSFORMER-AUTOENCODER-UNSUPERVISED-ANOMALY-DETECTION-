# Transformer Autoencoder — Unsupervised Anomaly Detection

**Author:** Gomzi Kaushal

An end-to-end **unsupervised anomaly detection** system for highly imbalanced energy-meter data using a **Transformer Autoencoder**.

The model learns the underlying patterns of tabular data and identifies unusual samples based on their **reconstruction error**. Samples that are difficult for the autoencoder to reconstruct receive higher anomaly scores and are more likely to be anomalies.

---

## 📌 Project Overview

Traditional classification approaches require labeled anomaly data. This project instead uses an **autoencoder-based unsupervised approach**, where the model learns to reconstruct its input without using anomaly labels during training.

The pipeline:

```text
Energy Meter Dataset
        │
        ▼
Data Cleaning & Preprocessing
        │
        ▼
Robust Scaling
        │
        ▼
Feature Embedding
        │
        ▼
Transformer Encoder × 3
        │
        ▼
Latent Bottleneck
        │
        ▼
MLP Decoder
        │
        ▼
Data Reconstruction
        │
        ▼
Reconstruction Error
        │
        ▼
F-β2 Optimised Threshold
        │
        ▼
Normal / Anomaly
```

The approach is designed for datasets with a very low anomaly rate, approximately **1% anomalies and 99% normal samples**.

---

## 🧠 Model Architecture

Each numerical feature is treated as a **token**, allowing the Transformer to learn relationships between different features.

```text
Input
46 Numerical Features
      │
      ▼
Reshape
(B, 46, 1)
      │
      ▼
Feature Embedding
(B, 46, 64)
      │
      +
      │
Learnable Positional Encoding
      │
      ▼
┌───────────────────────────┐
│ Transformer Block 1       │
│ Multi-Head Attention      │
│ Feed-Forward Network      │
└───────────────────────────┘
      │
      ▼
┌───────────────────────────┐
│ Transformer Block 2       │
│ Multi-Head Attention      │
│ Feed-Forward Network      │
└───────────────────────────┘
      │
      ▼
┌───────────────────────────┐
│ Transformer Block 3       │
│ Multi-Head Attention      │
│ Feed-Forward Network      │
└───────────────────────────┘
      │
      ▼
Global Average Pooling
      │
      ▼
Latent Bottleneck
24 Dimensions
      │
      ▼
Decoder MLP
      │
      ▼
Reconstructed Features
      │
      ▼
Mean Squared Reconstruction Error
      │
      ▼
Anomaly Score
```

### Architecture Configuration

| Component              | Configuration   |
| ---------------------- | --------------- |
| Input features         | 46              |
| Embedding dimension    | 64              |
| Attention heads        | 4               |
| Feed-forward dimension | 256             |
| Transformer blocks     | 3               |
| Latent dimension       | 24              |
| Dropout                | 0.10            |
| Encoder                | Transformer     |
| Decoder                | Multi-layer MLP |

---

## 🔍 How Anomaly Detection Works

The model is trained as an autoencoder:

```text
Input → Encoder → Latent Representation → Decoder → Reconstruction
```

The reconstruction error is calculated for every sample:

```python
reconstruction_error = mean((X - X_reconstructed)²)
```

A higher reconstruction error indicates that the sample does not fit the patterns learned by the autoencoder.

Therefore:

```text
Low Reconstruction Error → Normal
High Reconstruction Error → Potential Anomaly
```

The reconstruction error is used as the **anomaly score**.

---

## 🎯 Unsupervised Training

A key feature of this project is that **anomaly labels are not used during model training**.

The autoencoder is trained using:

```python
model.fit(
    X_train,
    X_train,
    ...
)
```

The input and target are identical because the objective is to reconstruct the original data.

The anomaly labels are used **only after training** for threshold optimisation and evaluation.

This makes the approach suitable for situations where labeled anomaly data is limited or unavailable during model development.

---

## 📊 Dataset

The project is designed for an energy-meter dataset containing approximately:

* **99% normal samples**
* **1% anomalous samples**
* Numerical feature columns
* An `anomaly` target column

The dataset is loaded from CSV.

You can specify your own dataset using:

```bash
python transformer_anomaly_detection.py --data=path/to/file.csv
```

---

## 🧹 Data Preprocessing

The preprocessing pipeline performs several operations.

### 1. Remove categorical/string columns

String and categorical columns are automatically removed.

```python
str_cols = [
    c for c in df.columns
    if str(df[c].dtype) in ("object", "str", "string")
]
```

### 2. Convert remaining columns to numeric

Unexpected string values are converted to `NaN`:

```python
df[col] = pd.to_numeric(df[col], errors="coerce")
```

### 3. Remove invalid labels

Rows without a valid anomaly label are removed.

### 4. Median Imputation

Missing numerical values are replaced with their column median.

```python
col_meds = np.nanmedian(X_raw, axis=0)
```

### 5. Robust Scaling

The project uses `RobustScaler` instead of standard normalization.

This is particularly useful for anomaly detection because anomalous samples can contain extreme values.

```python
from sklearn.preprocessing import RobustScaler

scaler = RobustScaler()
X_scaled = scaler.fit_transform(X_raw)
```

---

## ⚙️ Training Configuration

Default hyperparameters:

| Parameter               |   Value |
| ----------------------- | ------: |
| Training samples        | 150,000 |
| Batch size              |   4,096 |
| Maximum epochs          |      30 |
| Learning rate           |   0.001 |
| Weight decay            |  0.0001 |
| Optimizer               |   AdamW |
| Dropout                 |    0.10 |
| Random seed             |      42 |
| Early stopping patience |       5 |

Training uses:

* **AdamW optimizer**
* **Early Stopping**
* **ReduceLROnPlateau**
* Validation split of **10%**

---

## 🧮 Hybrid Reconstruction Loss

Instead of relying only on Mean Squared Error, the project uses a hybrid loss:

```text
Loss = 0.6 × MSE + 0.4 × MAE
```

### MSE

Mean Squared Error strongly penalizes large reconstruction errors.

This helps anomalies stand out.

### MAE

Mean Absolute Error is more robust to extreme values and helps prevent the model from becoming overly sensitive to outliers during training.

The combination provides a balance between **sensitivity** and **robustness**.

---

## 🎚️ Threshold Optimisation

After calculating reconstruction errors, the system needs to determine the threshold separating normal samples from anomalies.

Instead of simply choosing an arbitrary percentile, the project optimises the threshold using the **F-beta score with β = 2**.

```text
β = 2
```

This gives more importance to **recall** than precision.

This is useful for anomaly detection because missing a real anomaly can be more costly than generating a false alarm.

The final prediction rule is:

```python
y_pred = (reconstruction_error > threshold).astype(int)
```

Where:

```text
0 → Normal
1 → Anomaly
```

---

## 📈 Evaluation Metrics

The model evaluates several metrics:

### Accuracy

Overall percentage of correct predictions.

However, accuracy can be misleading for highly imbalanced datasets.

### Precision

Percentage of samples classified as anomalies that are actually anomalous.

### Recall

Percentage of actual anomalies successfully detected.

Recall is particularly important for this project.

### F1 Score

Harmonic mean of precision and recall.

### ROC-AUC

Measures how well the anomaly score separates normal and anomalous samples across different thresholds.

### PR-AUC

The **Precision-Recall Area Under Curve** is especially useful for highly imbalanced anomaly detection problems.

The project therefore reports both:

```text
ROC-AUC
PR-AUC
```

---

## 📊 Visualisations

The pipeline generates:

### 1. Training & Validation Loss

Shows how the autoencoder learns over time.

### 2. Reconstruction Error Distribution

Compares the reconstruction errors of:

```text
Normal Samples
vs.
Anomalous Samples
```

and displays the selected anomaly threshold.

### 3. Precision-Recall Curve

Shows the precision-recall trade-off and marks the selected operating point.

All three visualisations are saved together as:

```text
anomaly_detection_results.png
```

---

## 📁 Output Files

After successful execution, the pipeline generates:

```text
anomaly_predictions.csv
anomaly_detection_results.png
```

### `anomaly_predictions.csv`

Contains:

| Column          | Description             |
| --------------- | ----------------------- |
| `y_actual`      | Actual anomaly label    |
| `y_pred`        | Predicted anomaly label |
| `anomaly_score` | Reconstruction error    |

Example:

```text
y_actual,y_pred,anomaly_score
0,0,0.2145
0,0,0.1832
1,1,2.7319
0,0,0.1964
1,1,3.4821
```

Higher `anomaly_score` values indicate greater deviation from the learned normal patterns.

---

## 🖥️ CPU Mode

GPU execution is recommended because Transformer-based models can be computationally expensive.

For systems without a GPU, use:

```bash
python transformer_anomaly_detection.py --cpu_mode
```

CPU mode automatically reduces the computational requirements:

```text
Training samples : 30,000
Batch size       : 1,024
Epochs           : 10
Transformer blocks: 2
Embedding size   : 32
```

This allows experimentation on machines with limited hardware.

---

## 🚀 Installation

Clone the repository:

```bash
git clone https://github.com/YOUR_USERNAME/transformer-anomaly-detection.git
cd transformer-anomaly-detection
```

Install the required dependencies:

```bash
pip install numpy pandas tensorflow scikit-learn matplotlib
```

Alternatively, create a `requirements.txt`:

```text
numpy
pandas
tensorflow
scikit-learn
matplotlib
```

Then install:

```bash
pip install -r requirements.txt
```

---

## ▶️ Usage

### Standard GPU/Full Mode

```bash
python transformer_anomaly_detection.py
```

### CPU Mode

```bash
python transformer_anomaly_detection.py --cpu_mode
```

### Custom Dataset

```bash
python transformer_anomaly_detection.py --data=path/to/your_dataset.csv
```

### Custom Dataset + CPU Mode

```bash
python transformer_anomaly_detection.py --data=path/to/your_dataset.csv --cpu_mode
```

---

## 📂 Recommended Repository Structure

```text
transformer-anomaly-detection/
│
├── transformer_anomaly_detection.py
├── TRANSFORMER_AUTOENCODER_—_UNSUPERVISED_ANOMALY_DETECTION.ipynb
├── requirements.txt
├── README.md
│
├── anomaly_predictions.csv
└── anomaly_detection_results.png
```

The raw dataset can be kept outside the repository if it is too large or contains sensitive information.

---

## 🔬 Key Technical Features

This project combines several techniques:

* Transformer architecture for tabular data
* Feature-level tokenisation
* Learnable positional embeddings
* Multi-head self-attention
* Pre-LayerNorm Transformer blocks
* GELU feed-forward networks
* Bottleneck latent representation
* Autoencoder reconstruction
* Hybrid MSE + MAE loss
* RobustScaler preprocessing
* AdamW optimisation
* Early stopping
* Learning-rate reduction
* Reconstruction-error anomaly scoring
* F-beta2 threshold optimisation
* ROC-AUC evaluation
* PR-AUC evaluation

---

## 💡 Why a Transformer?

Transformers are traditionally associated with natural language processing, but self-attention can also be useful for **tabular data**.

In this project, each numerical feature is treated as a token.

Self-attention allows the model to learn relationships such as:

```text
Feature A ↔ Feature B
Feature A ↔ Feature C
Feature B ↔ Feature D
...
```

This can help the model capture complex cross-feature dependencies that may indicate unusual operating conditions.

---

## 🏗️ Model Components

### Feature Embedding

Each scalar feature is projected into a higher-dimensional representation:

```text
(B, 46, 1)
      ↓
(B, 46, 64)
```

### Positional Embedding

Learnable positional embeddings provide information about which feature each token represents.

### Transformer Encoder

Three Pre-LayerNorm Transformer blocks process the feature tokens.

Each block contains:

```text
LayerNorm
   ↓
Multi-Head Self-Attention
   ↓
Residual Connection
   ↓
LayerNorm
   ↓
Feed-Forward Network
   ↓
Residual Connection
```

### Latent Bottleneck

The encoded representation is compressed into a 24-dimensional latent vector.

```text
64 dimensions → 48 dimensions → 24 dimensions
```

This forces the model to learn a compact representation of the input.

### Decoder

The decoder gradually expands the latent representation and reconstructs the original features.

```text
24
 ↓
48
 ↓
256
 ↓
512
 ↓
46
```

---

## ⚠️ Important Considerations

### Unsupervised Training ≠ Fully Label-Free Evaluation

The model itself does not use anomaly labels during training.

However, the current pipeline uses the available labels afterward to:

1. Optimise the F-beta2 threshold.
2. Calculate evaluation metrics.
3. Generate the confusion matrix.
4. Measure ROC-AUC and PR-AUC.

Therefore, the architecture is **unsupervised for representation learning**, while the evaluation stage is supervised.

For a completely label-free deployment scenario, the threshold could instead be determined using methods such as:

* Percentile-based thresholds
* Median + MAD
* Validation reconstruction-error distributions
* Extreme-value modelling
* Statistical control limits

---

## 🔮 Future Improvements

Potential extensions include:

* Training exclusively on verified normal samples
* Fully unsupervised threshold selection
* Automated hyperparameter tuning
* Feature importance analysis
* Attention visualisation
* Time-series-aware Transformer architecture
* Temporal positional encoding
* Variational Autoencoder comparison
* Isolation Forest comparison
* One-Class SVM comparison
* CNN/LSTM autoencoder comparison
* Real-time anomaly monitoring
* REST API deployment
* Streamlit dashboard
* Docker deployment
* Experiment tracking with MLflow

---

## 📌 Use Cases

The approach can be adapted to several anomaly detection scenarios:

* Energy consumption monitoring
* Smart-meter anomaly detection
* Industrial equipment monitoring
* IoT sensor monitoring
* Manufacturing fault detection
* Building energy management
* Financial transaction anomaly detection
* Network traffic monitoring
* Predictive maintenance

---

## 👨‍💻 Author

**Gomzi Kaushal**

Machine Learning / Deep Learning Project

---

## ⭐ Acknowledgements

Built using the Python machine learning ecosystem, including:

* TensorFlow / Keras
* NumPy
* Pandas
* Scikit-learn
* Matplotlib

---

## 📜 License

This project is intended for educational, research, and experimental purposes. Add an appropriate open-source license such as **MIT**, **Apache-2.0**, or your preferred license before publishing the repository.
