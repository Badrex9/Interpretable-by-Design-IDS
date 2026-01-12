# Interpretable-by-Design Intrusion Detection for Industrial Control Systems

This repository provides the reference implementation and experimental scripts associated with the paper:

> **Interpretable-by-Design Intrusion Detection for Industrial Control Systems**  
> *Enzo Zamaï, David Espès, Eric Martin, Laurent Nana, Salwa Alem*  
> Submitted to **ESORICS 2026**.

The proposed approach introduces an **unsupervised intrusion detection system (IDS)** for industrial control systems (ICS) that integrates **interpretability by construction**, through the explicit learning of latent relational structures between system components.

---

## Overview

Most data-driven IDS for ICS achieve high detection performance but remain largely opaque, relying on post-hoc interpretation techniques. This work adopts a different perspective by designing a detection model whose **internal mechanisms are directly interpretable**.

The model:
- Learns **spatio-temporal representations** of multivariate industrial time series.
- Explicitly infers **latent interaction graphs** (attention leaves) between system components.
- Uses these relational structures both for **prediction-based anomaly detection** and for **direct interpretation** of detected anomalies.

Beyond detection, the learned relational deviations enable the identification of components and interactions impacted by attacks, without relying on external attribution methods.

The approach is evaluated on three widely used ICS benchmarks:
- **SWaT** (Secure Water Treatment)
- **WADI** (Water Distribution)
- **BATADAL** (Battle of the Attack Detection Algorithms)

---

## Repository Structure

The repository is organized as follows:

```
.
├── ampn_spatiotemporal.py      # Core spatio-temporal relational model
├── preprocessing.ipynb        # Dataset-specific preprocessing (SWaT, WADI, BATADAL)
├── training.ipynb             # Unsupervised training and anomaly detection
├── prediction_results.ipynb   # Detection results and performance evaluation
├── visualisation.ipynb        # Relational analysis and interpretability figures
├── README.md
```

All scripts and notebooks are designed to be used with **SWaT**, **WADI**, and **BATADAL**, following the same processing and training pipeline.

---

## Model Description

The proposed model represents an industrial system as a **dynamic graph**:
- Nodes correspond to sensors, actuators, or control variables.
- Edges represent latent interactions learned directly from data.

Key components of the model include:
- A **temporal module** capturing system dynamics over sliding windows.
- A **spatial module** modeling instantaneous pairwise interactions.
- Multiple **attention leaves**, each corresponding to a distinct latent interaction mode.
- A **message propagation mechanism** operating independently on each learned interaction graph.
- An unsupervised **next-step prediction head**, used for anomaly detection via prediction error.

To ensure interpretability, an explicit **inter-leaf diversity regularization** encourages each attention leaf to capture a distinct relational structure.

---

## Notebooks Description

### `preprocessing.ipynb`

- Dataset loading and formatting for SWaT, WADI, and BATADAL.
- Signal normalization and window construction.
- Generation of training and testing splits using nominal data only for training.

### `training.ipynb`

- Model initialization and configuration.
- Unsupervised training using next-step prediction.
- Computation of anomaly scores from prediction errors.

### `prediction_results.ipynb`

- Evaluation of detection performance.
- Precision, Recall, and F1-score computation using the **Point-Adjust (PA)** protocol.
- Comparison with state-of-the-art unsupervised IDS results reported in the literature.

### `visualisation.ipynb`

- Analysis of learned attention leaves.
- Construction of nominal relational references.
- Visualization of relational deviations during attack scenarios.
- Component-level impact scores used for interpretation.

This notebook contains pre-generated figures used for qualitative analysis and interpretation.

---

## Datasets

Due to GitHub file size limitations, datasets are **not included** in this repository.

Please download the datasets from their official sources:
- **SWaT**: https://itrust.sutd.edu.sg/itrust-labs_datasets/
- **WADI**: https://itrust.sutd.edu.sg/itrust-labs_datasets/
- **BATADAL**: https://www.batadal.net/

After downloading, place the raw data locally and run `preprocessing.ipynb` to generate the processed inputs required by the model.

---

## Experimental Setting

Unless otherwise specified, the same configuration is used across all datasets:
- Sliding window length: `T = 10`
- Number of attention leaves: `M = 10`
- Top-k sparsification: `k = 5`
- Message propagation depth: `L = 2`

Training is performed **exclusively on nominal data**, in a fully unsupervised manner.

---

## License

This repository is provided for **research and academic purposes** only.

---

## Contact

For questions or issues related to the code or the experiments, please contact:

- **Enzo Zamaï** – Université de Brest - [enzo.zamai@univ-brest.fr](mailto:enzo.zamai@univ-brest.fr)


