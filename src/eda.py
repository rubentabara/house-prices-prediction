import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# Cargamos el dataset
df = pd.read_csv("data/train.csv")

print("Tamaño del dataset:", df.shape)
print(df.head())
print(df.dtypes.value_counts())

target = "SalePrice"

# ANÁLISIS EXPLORATORIO

# Estadística descriptiva
print(df.describe())
print(df[target].describe())

# Histograma de SalePrice
plt.figure(figsize=(8, 4))
plt.hist(df[target], bins=40)
plt.title("Distribución de SalePrice")
plt.xlabel("SalePrice")
plt.ylabel("Frecuencia")
plt.show()

# Boxplot para ver outliers
plt.figure(figsize=(4, 6))
plt.boxplot(df[target])
plt.title("Boxplot de SalePrice")
plt.ylabel("SalePrice")
plt.show()

# Scatter plots con variables que suelen tener relación con el precio
vars_scatter = ["GrLivArea", "TotalBsmtSF", "GarageArea", "YearBuilt"]
vars_scatter = [v for v in vars_scatter if v in df.columns]

for v in vars_scatter:
    plt.figure(figsize=(6, 4))
    plt.scatter(df[v], df[target], alpha=0.5)
    plt.title(f"{v} vs SalePrice")
    plt.xlabel(v)
    plt.ylabel("SalePrice")
    plt.show()

# Correlación entre variables numéricas
df_num = df.select_dtypes(include=[np.number])
corr = df_num.corr()
corr_sale = corr[target].sort_values(ascending=False)

print("Variables más correlacionadas con SalePrice:")
print(corr_sale.head(10))

# Heatmap de las variables con más correlación
top_vars = corr_sale.head(12).index
plt.figure(figsize=(10, 8))
sns.heatmap(df_num[top_vars].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Matriz de correlación (Top variables numéricas)")
plt.show()

# Skewness de la variable objetivo
skew_sale = df[target].skew()
print(f"Skewness de SalePrice: {skew_sale:.2f}")

# ANÁLISIS DE VARIABLES

# Valores faltantes
missing = df.isnull().sum().sort_values(ascending=False)
missing = missing[missing > 0]
print("Columnas con valores faltantes:")
print(missing.head(20))

num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()

print(f"Variables numéricas: {len(num_cols)}")
print(f"Variables categóricas: {len(cat_cols)}")

# ELECCIÓN DEL MODELO
# El análisis muestra relaciones no lineales, outliers y mezcla de tipos de variables,
# así que Random Forest debería funcionar mejor que una regresión lineal simple.

# FILTRADO Y PREPROCESADO

df2 = df.copy()
if "Id" in df2.columns:
    df2 = df2.drop(columns=["Id"])  # no aporta nada para la predicción

X = df2.drop(columns=[target])
y = df2[target]

num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

# Imputación de nulos y encoding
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
