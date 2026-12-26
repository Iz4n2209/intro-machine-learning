# Introducción al Machine Learning y Deep Learning

<p align="center">
  <img src="assets/cabecera.gif" width="720" alt="Resultados del proyecto: clientes agrupados, dígitos antes y después de eliminar el ruido, y predicción de la resistencia del hormigón">
</p>

Colección de notebooks que cubren los problemas clásicos del aprendizaje automático, cada uno con su análisis exploratorio, preprocesado, comparación de modelos y discusión de resultados.

## Contenido

| Notebook | Tipo | Problema | Técnicas |
|---|---|---|---|
| [`01_supervisado_clasificacion_regresion.ipynb`](01_supervisado_clasificacion_regresion.ipynb) | Supervisado | Rango de precio de móviles (clasificación) y resistencia del hormigón (regresión) | Regresión logística, SVM, KNN, árboles, Random Forest, Gradient Boosting, `SelectKBest`, validación cruzada |
| [`02_no_supervisado_clustering_y_reglas_asociacion.ipynb`](02_no_supervisado_clustering_y_reglas_asociacion.ipynb) | No supervisado | Segmentación de clientes y cesta de la compra | K-Means, DBSCAN, Apriori, H-Mine |
| [`03_deep_learning_imdb_y_autoencoder.ipynb`](03_deep_learning_imdb_y_autoencoder.ipynb) | Deep learning | Sentimiento de reseñas de IMDB y eliminación de ruido en MNIST | MLP, `EarlyStopping`, autoencoder convolucional |

## Resultados principales

**Clasificación (precio de móviles, 4 clases)**
- `SelectKBest` deja 4 variables: `ram`, `battery_power`, `px_height` y `px_width`.
- La regresión logística fue el mejor modelo en validación cruzada (≈95 %) y alcanzó un **96 % de accuracy en test**. Las gamas 1 y 2 son las más difíciles de separar.

**Regresión (resistencia del hormigón)**
- Los modelos lineales y SVR quedan en R² ≈ 0.6; **Gradient Boosting alcanza R² = 0.90** en test (MAE ≈ 3.6 MPa), porque captura la relación no lineal entre ingredientes.
- El error crece en resistencias altas, donde hay menos datos.

<img src="assets/hormigon_real_vs_predicho.png" width="450" alt="Resistencia real frente a predicha con Gradient Boosting">

**Clustering (clientes de un centro comercial)**
- El método del codo da **k = 5** y K-Means separa los perfiles de ingresos/gasto de forma clara (por ejemplo, clientes de ingresos altos y gasto bajo, la mayor oportunidad de negocio).
- DBSCAN (`eps = 0.35`, `min_samples = 5`, elegido por coeficiente de silueta) da una segmentación similar y marca los clientes atípicos como ruido, pero es mucho más sensible a sus hiperparámetros.

<img src="assets/clientes_kmeans.png" width="560" alt="Los cinco grupos de clientes encontrados con K-Means">

**Reglas de asociación (supermercado)**
- Con `min_support = 0.02` se obtienen 122 itemsets frecuentes entre 169 productos; Apriori y H-Mine devuelven lo mismo, pero H-Mine es unas 3 veces más rápido (≈0.01 s frente a ≈0.03 s).
- Las reglas de mayor *lift* giran en torno a verduras y fruta (p. ej. `root vegetables → whole milk, other vegetables`).

**Sentimiento en IMDB (MLP)**
- Un MLP de 3 capas (16-16-1) sobre vectores multi-hot de 10.000 palabras. Entrenado 20 épocas sobreajusta: la pérdida de validación sube a partir de la época ~5 y en test da **85.8 %** de accuracy con una pérdida de 0.64.
- Con `EarlyStopping` sobre `val_loss` (paciencia 2, restaurando los mejores pesos) el entrenamiento se detiene en la época 7 y mejora a **88.4 %** de accuracy en test con una pérdida de 0.29.

**Eliminación de ruido (autoencoder convolucional en MNIST)**
- Autoencoder de 12.193 parámetros (encoder `Conv2D`+`MaxPooling2D`, decoder `Conv2D`+`UpSampling2D`) entrenado 10 épocas con `binary_crossentropy`; la pérdida de validación baja de 0.159 a 0.110 y las reconstrucciones recuperan dígitos claros a partir de imágenes muy ruidosas.
- Contraste entre ambos: en el MLP la etiqueta de clase es la señal de supervisión; en el autoencoder lo es la propia imagen limpia, y su evaluación es más visual que numérica.

<img src="assets/autoencoder_mnist.png" width="640" alt="Dígitos originales, con ruido y reconstruidos por el autoencoder">

## Datos

Los notebooks 01 y 02 usan datasets públicos que **no se incluyen en el repositorio**. Descárgalos y colócalos en una carpeta `data/` con estos nombres (el notebook 03 descarga IMDB y MNIST automáticamente con Keras):

| Archivo | Dataset |
|---|---|
| `data/mobile_price.csv` | *Mobile Price Classification* (Kaggle), fichero `train.csv` |
| `data/concrete.csv` | *Concrete Compressive Strength* (UCI / Kaggle) |
| `data/mall_customers.csv` | *Mall Customers* (Kaggle) |
| `data/groceries.csv` | *Groceries* (transacciones de supermercado, 9.835 filas, una por línea y con los productos separados por comas) |

## Cómo ejecutarlo

```bash
python -m venv .venv && source .venv/bin/activate
pip install numpy pandas matplotlib scikit-learn mlxtend tensorflow jupyter
jupyter notebook
```

`mlxtend` debe ser una versión reciente que incluya `hmine`.

## Notas

- En los notebooks 01 y 02 las semillas aleatorias están fijadas. En el 03 solo se fija la de la partición de validación, así que los resultados pueden variar ligeramente entre ejecuciones.
- El notebook 03 se entrenó en GPU (Colab); el autoencoder tarda varios minutos por época en CPU.
- Las salidas guardadas en los notebooks corresponden a la ejecución original.
