# House Prices Prediction

> 🇪🇸 [Versión en español](README.es.md)

Project for exploratory analysis and prediction of house sale prices using the Kaggle dataset [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

The goal is to explore the dataset, understand which variables have the most influence on price, and prepare the data to train a regression model.

---

## Structure

```
house-prices-prediction/
├── src/
│   └── eda.py          # EDA and preprocessing
├── .gitignore
├── LICENSE
├── README.es.md
├── README.md
└── requirements.txt
```

> `data/` is not included in the repository. See instructions below to download the dataset.

## Dataset

Download from Kaggle:

- https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
- Required file: `train.csv` → place it inside a `data/` folder in the project root

## What this project does

### EDA and preprocessing (`src/eda.py`)

- Initial exploration of the dataset (1,460 houses, 81 variables)
- Descriptive statistics for numerical variables
- Visualizations: histograms, boxplots and scatter plots to analyze `SalePrice` and its relationship with other variables
- Correlation matrix to identify the variables with the most influence on price
- Missing value analysis and variable type identification
- Preprocessing pipeline: null imputation + One-Hot Encoding for categorical variables

### Key findings

- `SalePrice` has a right-skewed distribution — a small number of very high-priced houses can affect model performance
- Variables like `GrLivArea`, `TotalBsmtSF` and `GarageArea` show a clear correlation with price
- Non-linear relationships and a mix of variable types suggest that a model like Random Forest should outperform a simple linear regression

## Technologies

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

## How to run

```bash
pip install -r requirements.txt
python src/eda.py
```