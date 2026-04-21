from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "train.csv"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"


def save_current_figure(filename: str) -> None:
    plt.tight_layout()
    plt.savefig(OUTPUTS_DIR / filename, dpi=150, bbox_inches="tight")
    plt.close()


# Cargamos el dataset
df = pd.read_csv(DATA_PATH)

print("Tamano del dataset:", df.shape)
print(df.head())
print(df.dtypes.value_counts())

target = "SalePrice"

# Analisis exploratorio
print(df.describe())
print(df[target].describe())

# Histograma de SalePrice
plt.figure(figsize=(8, 4))
plt.hist(df[target], bins=40)
plt.title("Distribucion de SalePrice")
plt.xlabel("SalePrice")
plt.ylabel("Frecuencia")
save_current_figure("saleprice_histograma.png")

# Boxplot para ver outliers
plt.figure(figsize=(4, 6))
plt.boxplot(df[target])
plt.title("Boxplot de SalePrice")
plt.ylabel("SalePrice")
save_current_figure("saleprice_boxplot.png")

# Scatter plots con variables que suelen tener relacion con el precio
vars_scatter = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt"]
vars_scatter = [v for v in vars_scatter if v in df.columns]

for v in vars_scatter:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[v], df[target], alpha=0.5)
    plt.title(f"{v} vs SalePrice")
    plt.xlabel(v)
    plt.ylabel("SalePrice")
    save_current_figure(f"scatter_{v.lower()}.png")

# Correlacion entre variables numericas
df_num = df.select_dtypes(include=[np.number])
corr = df_num.corr()
corr_sale = corr[target].sort_values(ascending=False)

print("Variables mas correlacionadas con SalePrice:")
print(corr_sale.head(10))

# Heatmap de las variables con mas correlacion
top_vars = corr_sale.head(12).index
plt.figure(figsize=(10, 8))
sns.heatmap(df_num[top_vars].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de correlacion (top variables numericas)")
save_current_figure("correlacion_top_variables.png")

# Skewness de la variable objetivo
skew_sale = df[target].skew()
print(f"Skewness de SalePrice: {skew_sale:.2f}")

# Analisis de variables
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print("Columnas con valores faltantes:")
print(missing.head(20))

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

print(f"Variables numericas: {len(num_cols)}")
print(f"Variables categoricas: {len(cat_cols)}")

# El analisis muestra relaciones no lineales, outliers y mezcla de tipos de variables,
# asi que Random Forest deberia funcionar mejor que una regresion lineal simple.

# Filtrado y preprocesado
df2 = df.copy()
if "Id" in df2.columns:
    df2 = df2.drop(columns=["Id"])

X = df2.drop(columns=[target])
y = df2[target]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocess = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, num_cols),
        ("cat", categorical_transformer, cat_cols),
    ]
)

X_prepared = preprocess.fit_transform(X)

print("Shape final tras preprocesado:", X_prepared.shape)
print(f"Graficas guardadas en: {OUTPUTS_DIR.resolve()}")
