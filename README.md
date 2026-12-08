# Predictive Modeling Using Machine Learning

A Jupyter Notebook classification workflow comparing Logistic Regression, Decision Tree, and Random Forest models for predicting Titanic passenger survival using scikit-learn pipelines.

## Overview

The notebook [`survival_prediction.ipynb`](survival_prediction.ipynb) loads passenger records from [`data/titanic_raw.csv`](data/titanic_raw.csv) (891 rows, 15 columns; 549 non-survivors, 342 survivors), builds a leakage-free preprocessing pipeline, evaluates three binary classifiers using 5-fold cross-validation and a stratified 80/20 test split, and exports evaluation metrics and diagnostic plots.

## Implemented Features

- **Leakage-free preprocessing pipeline**: Uses `ColumnTransformer` (`make_column_transformer`) and `Pipeline` (`make_pipeline`) fit exclusively inside cross-validation folds and on the training split:
  - Numeric features (`age`, `sibsp`, `parch`, `fare`): median imputation (`SimpleImputer(strategy='median')`) followed by `StandardScaler`.
  - Categorical features (`pclass`, `sex`, `embarked`): most-frequent imputation (`SimpleImputer(strategy='most_frequent')`) followed by `OneHotEncoder(handle_unknown='ignore')`.
  - Excludes `alive` (direct leak of `survived`) as well as derived/sparse columns (`class`, `who`, `adult_male`, `deck`, `embark_town`, `alone`).
- **Stratified train/test split**: Splits the dataset into 712 training rows and 179 test rows (`test_size=0.2`, `stratify=y`, `random_state=42`).
- **Model training and comparison**: Evaluates `LogisticRegression(max_iter=1000)`, `DecisionTreeClassifier(max_depth=4, random_state=42)`, and `RandomForestClassifier(n_estimators=300, max_depth=6, random_state=42)` using 5-fold cross-validation accuracy (`cross_val_score`) and holdout test accuracy, F1 score, and ROC AUC.
- **Model selection and reporting**: Selects the highest-scoring model by training CV accuracy (`Random Forest`) and prints its test `classification_report`.
- **Artifact export**: Writes rounded metrics to [`results.csv`](results.csv), side-by-side confusion matrices to [`images/confusion_matrices.png`](images/confusion_matrices.png), and combined ROC curves to [`images/roc_curves.png`](images/roc_curves.png).

## Results

| Model | CV Accuracy (5-fold) | Test Accuracy | F1 Score | ROC AUC |
| --- | ---: | ---: | ---: | ---: |
| Logistic Regression | 0.798 | 0.804 | 0.724 | 0.843 |
| Decision Tree | 0.816 | 0.788 | 0.667 | 0.821 |
| Random Forest | 0.819 | 0.799 | 0.690 | 0.842 |

**Selected model:** `Random Forest` (highest 5-fold training CV accuracy at `0.819`). On the 179-sample test split, it achieves `0.80` overall accuracy (Died: precision `0.78`, recall `0.94`, F1 `0.85`, support `110`; Survived: precision `0.85`, recall `0.58`, F1 `0.69`, support `69`).

## Visualizations

![Confusion matrices](images/confusion_matrices.png)

![ROC curves](images/roc_curves.png)

## Tech Stack

- **Language:** Python 3 (notebook created with Python 3.12)
- **Data & Modeling:** `pandas`, `scikit-learn`
- **Visualization:** `matplotlib`
- **Notebook Runtime:** `notebook` (Jupyter Notebook)

## Prerequisites

- Python 3 and `pip`

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/mspandiyan/Predictive-Modelling-using-Machine-Learning.git
   cd Predictive-Modelling-using-Machine-Learning
   ```

2. Install the Python dependencies listed in [`requirements.txt`](requirements.txt):

   ```bash
   pip install -r requirements.txt
   ```

## Configuration

No environment variables, external credentials, or configuration files are required. All dataset and output paths are defined relative to the repository root inside [`survival_prediction.ipynb`](survival_prediction.ipynb).

## Usage

Launch Jupyter Notebook from the repository root so relative paths (`data/titanic_raw.csv`, `results.csv`, `images/`) resolve properly:

```bash
jupyter notebook survival_prediction.ipynb
```

Execute all cells sequentially to train the pipelines and regenerate [`results.csv`](results.csv), [`images/confusion_matrices.png`](images/confusion_matrices.png), and [`images/roc_curves.png`](images/roc_curves.png).

## Project Structure

```text
.
├── data/
│   └── titanic_raw.csv           # Input Titanic passenger dataset (891 rows, 15 columns)
├── images/
│   ├── confusion_matrices.png    # Test-set confusion matrices for all three models
│   └── roc_curves.png            # Test-set ROC curves with AUC scores
├── .gitignore
├── LICENSE                       # MIT License
├── README.md
├── requirements.txt              # Python package requirements
├── results.csv                   # Rounded model comparison table
└── survival_prediction.ipynb     # Main training, evaluation, and plotting notebook
```

## Testing & Build

This repository is an exploratory machine learning notebook project and does not include an automated test suite or application build target. Verify reproducibility by executing all cells of [`survival_prediction.ipynb`](survival_prediction.ipynb) against [`data/titanic_raw.csv`](data/titanic_raw.csv) and comparing the output with [`results.csv`](results.csv).

## Limitations

- **Small sample size:** The dataset contains 891 rows (712 training, 179 test, with 177 missing `age` values and 2 missing `embarked` values), so minor metric differences between models may reflect sampling variance.
- **Duplicate records across splits:** [`data/titanic_raw.csv`](data/titanic_raw.csv) contains 107 duplicate rows across all columns (111 duplicates across the 7 selected features and `survived`). Splitting without prior deduplication allows identical rows to appear in both training and test sets, which can make accuracy slightly optimistic.
- **Minimal hyperparameter tuning:** Models use fixed baseline settings (`max_iter=1000`, `max_depth=4`, `n_estimators=300` with `max_depth=6`) without cross-validated hyperparameter search.

## Contributing

Issues and pull requests are welcome. Please run [`survival_prediction.ipynb`](survival_prediction.ipynb) from top to bottom before submitting changes so notebook outputs, [`results.csv`](results.csv), and plots remain consistent.

## License

This project is licensed under the [MIT License](LICENSE).
