# House Prices Prediction

> 🇬🇧 [English version](README.md)

Proyecto de análisis y predicción del precio de venta de viviendas usando el dataset de Kaggle [House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques).

El objetivo es explorar el dataset, entender qué variables influyen más en el precio, y preparar los datos para entrenar un modelo de regresión.

---

## Estructura

```
house-prices-prediction/
├── src/
│   └── eda.py          # EDA y preprocesado
├── .gitignore
├── LICENSE
├── README.es.md
├── README.md
└── requirements.txt
```

> `data/` no está incluida en el repositorio. Ver instrucciones abajo para descargar el dataset.

## Dataset

Descargable desde Kaggle:

- https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data
- Archivo necesario: `train.csv` → colocarlo en una carpeta `data/` en la raíz del proyecto

## Qué se hace

### EDA y preprocesado (`src/eda.py`)

- Exploración inicial del dataset (1460 viviendas, 81 variables)
- Estadística descriptiva de las variables numéricas
- Visualizaciones: histogramas, boxplots y scatter plots para analizar `SalePrice` y su relación con otras variables
- Matriz de correlación para identificar las variables con más peso en el precio
- Análisis de valores faltantes y tipos de variables
- Pipeline de preprocesado: imputación de nulos + One-Hot Encoding para variables categóricas

### Conclusiones del análisis

- `SalePrice` tiene una distribución sesgada a la derecha — viviendas con precios muy elevados que pueden afectar al modelo
- Variables como `GrLivArea`, `TotalBsmtSF` o `GarageArea` tienen correlación clara con el precio
- Hay relaciones no lineales y mezcla de tipos de variables, por lo que un modelo como Random Forest debería funcionar mejor que una regresión lineal simple

## Tecnologías

- Python
- pandas, numpy
- matplotlib, seaborn
- scikit-learn

## Cómo ejecutar

```bash
pip install -r requirements.txt
python src/eda.py
```