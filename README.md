# Vehicle Network Anomaly Detection Using RoBERTa, TCN, and TabLLM

## Project Overview

This project focuses on detecting anomalies and cyberattacks in vehicular networks using a multi-feature fusion architecture based on three complementary models:

- **RoBERTa:** Extracts textual representations.
- **TCN (Temporal Convolutional Network):** Learns temporal patterns from sequential data.
- **TabLLM:** Processes tabular features and generates tabular representations.

The project aims to reproduce the A-CIDS architecture proposed by Frimpong et al. (2025) and extend it by introducing TabLLM as a third feature-extraction branch.

## Reference Paper

Frimpong et al., "An adaptive collaborative intrusion detection system for vehicular fog computing networks," *Engineering Applications of Artificial Intelligence*, Volume 158, 2025, Article 111563.

DOI: https://doi.org/10.1016/j.engappai.2025.111563

## Objectives

1. Reimplement the original RoBERTa + TCN architecture.
2. Integrate TabLLM as an additional feature-extraction branch.
3. Combine representations from different models.
4. Compare different feature-fusion configurations.
5. Evaluate anomaly detection performance using standard classification metrics.

## Datasets

The project uses the following datasets:

- **VeReMi Extension**
- **ToN-IoT**

Dataset preprocessing includes:
- Missing-value handling
- Feature-type identification
- Numerical and categorical feature processing
- Textual feature preparation
- Temporal ordering and window generation
- Prevention of data leakage

Dataset files are not stored in this repository due to their size.

## Model Configurations

Four experimental configurations will be evaluated:

| Experiment | Models |
|---|---|
| M1 | RoBERTa + TCN |
| M2 | RoBERTa + TabLLM |
| M3 | TCN + TabLLM |
| M4 | RoBERTa + TCN + TabLLM |

The main objective is to investigate whether adding TabLLM improves anomaly detection performance.

## Project Structure

```text
Arac_Aglari_Anomali_Tespiti/
│
├── configs/
├── data/
├── experiments/
├── notebooks/
├── results/
├── src/
│   ├── preprocessing/
│   └── models/
│       ├── roberta/
│       ├── tcn/
│       └── tabllm/
│
├── .gitignore
└── README.md
```

## Team Responsibilities

### Member 1 – RoBERTa and TabLLM

- Prepare textual features for RoBERTa.
- Implement the RoBERTa model.
- Extract textual embeddings.
- Research and implement TabLLM.
- Extract intermediate TabLLM embeddings.
- Prepare model training and evaluation scripts.

### Member 2 – Data Preprocessing and TCN

- Examine VeReMi Extension and ToN-IoT datasets.
- Perform data cleaning and preprocessing.
- Identify numerical, categorical, textual, and temporal features.
- Implement temporal windowing.
- Develop the TCN model.
- Prepare training and evaluation scripts.
- Extract TCN embeddings.

### Joint Responsibilities

- Integrate the model representations.
- Implement the four experimental configurations.
- Conduct experiments and compare results.
- Prepare evaluation tables and visualizations.
- Write the final IEEE-format research paper.

## Evaluation Metrics

The models will be evaluated using:

- Precision
- Recall
- F1-score
- Macro-F1
- False Positive Rate (FPR)
- Inference Time

Confusion matrices and dimensionality-reduction visualizations will also be used where appropriate.

## Technologies

- Python 3.12
- PyTorch
- Hugging Face Transformers
- Hugging Face Datasets
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn
- UMAP

## Installation

Clone the repository:

```bash
git clone https://github.com/glsnsml372/Arac_Aglari_Anomali_Tespiti.git
cd Arac_Aglari_Anomali_Tespiti
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the required packages:

```bash
pip install pandas scikit-learn matplotlib seaborn transformers datasets accelerate tqdm scipy umap-learn
```

Install the appropriate PyTorch version for your hardware by following the official instructions:

https://pytorch.org/get-started/locally/

## Development Workflow

The project uses Git and GitHub for collaborative development.

- `main`: Stable project version.
- `dev`: Integration and development branch.
- `feature/*`: Individual development branches.

All contributions should be submitted through Pull Requests to the `dev` branch.

## Project Status

**Status:** Initial setup completed. Model development and dataset preparation are in progress.

## License

This project is developed for academic and educational purposes.
