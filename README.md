# Agricultural Machine Learning From Scratch (`ml_implementation_project`)

This repository contains a modular, from-scratch Python machine learning library (`my_package`) paired with unit tests.  To explain the models implemented, we provide Jupyter notebooks demonstrating them on real agricultural datasets. These notebooks show how ML can be applied to real-life agricultural problems, provide usage examples and syntax, and present some interesting findings and model comparisons.

## Scientific and Practical Goals

The main goals of this project are as follows:
- Implement 10 classical machine learning algorithms from scratch in python
- Test and compare these algorithms on real datasets
- Teach and compare how these algorithms work through real agriculture problems
- Maintain best-practice software engineering principles (regular testing, good commit history, branching, CI tests, etc.)

---

## Installation and Environment Setup

### Prerequisites
- Python `3.10+` `[Confirm: exact version from pyproject.toml]`
- `git`

### 1. Clone the repository
```bash
git clone [https://github.com/coltadams/ml_implementation_project.git](https://github.com/coltadams/ml_implementation_project.git)
cd ml_implementation_project
```

### 2. Create and activate a virtual environment
```bash
# macOS / Linux
python -m venv .venv
source .venv/bin/activate

# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies and the package in editable mode
`[Confirm: keep whichever command matches your repo's packaging files]`

```bash
# If using pyproject.toml / setup.py (recommended for importing my_package anywhere)
pip install -e .

# If using a requirements file
pip install -r requirements.txt

# If using uv
uv sync
```

Core runtime and notebook dependencies typically include `numpy`, `pandas`, `matplotlib`, `jupyter` / `ipykernel`, and `scikit-learn` (used for parity checks in tests).

---

## How to Run Tests

Run the full unit test suite from the repository root:

```bash
python -m unittest discover -s tests -p "*_test.py" -v
```

*(If your test files follow `test_*.py` or you use `pytest`, run `pytest -v` instead.)* `[Confirm: test file naming and runner]`

Run a single algorithm's test module:

```bash
python -m unittest tests/pca_test.py -v
python -m unittest tests/dbscan_test.py -v
```

---

## How to Open and Execute Examples

1. Ensure your virtual environment is active and `my_package` is installed in editable mode (`pip install -e .`) so notebooks can import `my_package.*` directly.
2. Confirm the CSV datasets are present in `data/` (see **Data Sources, Licenses, and Download Instructions** below).
3. Launch Jupyter from the repository root:
   ```bash
   jupyter lab
   # or: jupyter notebook
   ```
4. Open any notebook inside `examples/` (all notebooks expect relative paths of the form `../data/<filename>.csv`), select the `.venv` kernel, and choose **Kernel -> Restart Kernel and Run All Cells**.

To execute a notebook non-interactively from the command line:

```bash
jupyter nbconvert --to notebook --execute examples/10_dbscan.ipynb --inplace
```

---

## Package Organization

`[Confirm: update subpackage folder names and filenames to match your repo tree]`

```text
ml_implementation_project/
├── data/                               # Benchmark agricultural & food-science CSVs
│   ├── README.md                       # Dataset summaries and original sources
│   ├── apple_quality.csv
│   ├── date_fruit.csv
│   ├── endive_footrot.csv
│   ├── lasrosas_corn_yields.csv
│   ├── uci_wilt_testing.csv
│   ├── uci_wilt_training.csv
│   ├── wine.data
│   └── wine_quality_white.csv
├── examples/                           # End-to-end demonstration notebooks (01–10)
│   ├── 01_linear_regression.ipynb      # [Confirm exact filenames]
│   ├── ...
│   ├── 08_pca.ipynb
│   ├── 09_k_means.ipynb
│   └── 10_dbscan.ipynb
├── my_package/                         # Core from-scratch ML library
│   ├── __init__.py
│   ├── clustering/                     # Unsupervised clustering algorithms
│   │   ├── README.md
│   │   ├── dbscan.py                   # Density-based clustering (DBSCAN)
│   │   └── k_means.py                  # Centroid-based clustering (KMeans)
│   ├── data_processing/                # Shared preprocessing utilities
│   │   ├── README.md
│   │   └── normalization.py            # Feature standardization (normalize_data)
│   ├── decomposition/                  # Dimensionality reduction
│   │   ├── README.md
│   │   └── pca.py                      # Principal Component Analysis (PCA)
│   ├── supervised/                     # Linear, distance, tree, & neural models [Confirm folder name]
│   │   ├── README.md
│   │   └── ...
│   └── ensemble/                       # Bagging & boosting ensembles [Confirm folder name]
│       ├── README.md
│       └── ...
├── tests/                              # Unit and parity tests (*_test.py)
│   ├── dbscan_test.py
│   ├── pca_test.py
│   └── ...
├── pyproject.toml                      # Build configuration & dependencies [Confirm]
└── README.md
```

---

## Notebook-to-Algorithm Mapping

`[Confirm: fill in exact notebook filenames, module paths, and dataset pairings for notebooks 01–07 and 09]`

| # | Notebook (`examples/`) | Algorithm | Package Module (`my_package`) | Task Type | Primary Dataset(s) |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | `01_linear_regression.ipynb` | Linear Regression | `my_package.<subpkg>.linear_regression` | Regression | `lasrosas_corn_yields` / `wine_quality_white` |
| 2 | `02_logistic_regression.ipynb` | Logistic Regression | `my_package.<subpkg>.logistic_regression` | Classification | `apple_quality` / `uci_wilt` |
| 3 | `03_neural_network.ipynb` | Neural Network (MLP) | `my_package.<subpkg>.neural_network` | Supervised | `[Confirm dataset]` |
| 4 | `04_knn.ipynb` | K-Nearest Neighbors | `my_package.<subpkg>.knn` | Classification / Regression | `[Confirm dataset]` |
| 5 | `05_decision_tree.ipynb` | Classification & Regression Trees (CART) | `my_package.<subpkg>.decision_tree` | Classification / Regression | `[Confirm dataset]` |
| 6 | `06_random_forest.ipynb` | Random Forests | `my_package.<subpkg>.random_forest` | Ensemble | `[Confirm dataset]` |
| 7 | `07_ensemble.ipynb` | Additional Ensemble `[Confirm: e.g., Gradient Boosting / AdaBoost]` | `my_package.<subpkg>.<ensemble>` | Ensemble | `[Confirm dataset]` |
| 8 | `08_pca.ipynb` | Principal Component Analysis (`PCA`) | `my_package.decomposition.pca` | Dimensionality Reduction | `date_fruit.csv` |
| 9 | `09_k_means.ipynb` | K-Means Clustering (`KMeans`) | `my_package.clustering.k_means` | Clustering | `wine.data` / `date_fruit.csv` |
| 10 | `10_dbscan.ipynb` | DBSCAN (`DBSCAN`) | `my_package.clustering.dbscan` | Clustering | `endive_footrot.csv` |

---

## Data Sources, Licenses, and Download Instructions

All datasets are stored in `data/` (see `data/README.md` for additional notes). If you need to re-download any file from its upstream source, place it in `data/` using the local filename listed below:

| Local File (`data/`) | Records & Summary | Source & Citation | License | Download Link |
| :--- | :--- | :--- | :--- | :--- |
| `lasrosas_corn_yields.csv` | 3,443 strip yield observations across nitrogen rates in 1999 & 2001 | R `agridat` (`lasrosas.corn`); Bongiovanni & Lowenberg-DeBoer (2000) | MIT (`agridat` package) | [Rdatasets (`agridat/lasrosas.corn.csv`)](https://vincentarelbundock.github.io/Rdatasets/csv/agridat/lasrosas.corn.csv) |
| `uci_wilt_training.csv` & `uci_wilt_testing.csv` | 4,339 train / 500 test QuickBird satellite image patches for diseased tree detection | UCI ML Repository (ID 285); Johnson et al. (2013) | CC BY 4.0 | [UCI Wilt Dataset](https://archive.ics.uci.edu/dataset/285/wilt) |
| `apple_quality.csv` | 4,000 apples with 7 numeric metrics and binary `good`/`bad` quality label | Kaggle Apple Quality via public GitHub mirror | Public Kaggle/GitHub `[Confirm exact license]` | [GitHub Mirror (`apple_quality.csv`)](https://github.com/faris771/Apple_Quality_Classifier/blob/master/dataset/apple_quality.csv) |
| `date_fruit.csv` | 898 date fruits, 34 morphological/shape/color features across 7 genetic varieties | Köklü et al. (2021), *Mathematical Problems in Engineering*, DOI: `10.1155/2021/4793293` | Public academic dataset `[Confirm reuse terms]` | [Murat Köklü Datasets](https://www.muratkoklu.com/datasets/) |
| `wine_quality_white.csv` | 4,898 Portuguese "Vinho Verde" white wine samples with 11 chemical features and sensory quality | UCI ML Repository (ID 186); Cortez et al. (2009) | CC BY 4.0 | [UCI Wine Quality](https://archive.ics.uci.edu/dataset/186/wine+quality) |
| `wine.data` | 178 Italian wine samples with 13 chemical features across 3 grape cultivars | UCI ML Repository (ID 109); Aeberhard et al. (1991) | CC BY 4.0 | [UCI Wine Dataset](https://archive.ics.uci.edu/dataset/109/wine) |
| `endive_footrot.csv` | 2,506 endive plants on a 14 × 179 field grid with binary footrot disease indicator | R `agridat` (`besag.endive`); Julian Besag (1977) | MIT (`agridat` package) | [Rdatasets (`agridat/besag.endive.csv`)](https://vincentarelbundock.github.io/Rdatasets/csv/agridat/besag.endive.csv) |


---

## Known Limitations

- **Model Implementations are Educational:** Models in `my_package` are designed to be conceptually clear and show how models work. They are not optimized for runtime. Pairwise distance routines (e.g., `DBSCAN` and `KNN`) scale quadratically (`O(n²)` memory/time) and are intended for small to medium datasets.
- Educational notebooks do not fully explain the mathematics behind models. They are used as educational tools to show the core concepts behind different ML techniques.
- **Dataset-specific limitations:**
  - `uci_wilt_training.csv` has severe class imbalance (~1.7% diseased trees) and differs in class prior from `uci_wilt_testing.csv`.
  - `lasrosas_corn_yields.csv` exhibits spatial autocorrelation along harvest strips and covers only two growing seasons on a single farm.
  - `apple_quality.csv` uses pre-scaled features in undocumented units and includes a trailing metadata/NaN row that must be dropped during cleaning.
  - `wine_quality_white.csv` contains exact duplicate rows that can inflate naive random-split evaluation if not deduplicated.
- **Not production decision automation:** Notebooks and models are intended for analysis and decision support only, never for unattended chemical treatment, automated commercial grading, or biological diagnosis without domain-expert review.