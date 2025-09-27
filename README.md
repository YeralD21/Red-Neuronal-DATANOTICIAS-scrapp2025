# Red Neuronal para Predicción de Impacto de Noticias

Este proyecto implementa una red neuronal usando TensorFlow/Keras para predecir si una noticia tiene alto impacto nacional/internacional basándose en su contenido.

## Descripción

El modelo analiza el contenido textual de noticias y determina si tienen alto impacto basándose en la presencia de palabras clave específicas como 'presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia'.

## Características del Modelo

- **Arquitectura**: Red neuronal densa con 3 capas
  - Capa de entrada: 128 neuronas con activación ReLU
  - Capa oculta: 64 neuronas con activación ReLU
  - Capa de salida: 1 neurona con activación sigmoide
- **Regularización**: Dropout (0.3) en cada capa oculta
- **Optimizador**: Adam
- **Función de pérdida**: Binary crossentropy
- **Vectorización**: TF-IDF con 5000 características

## Resultados del Entrenamiento

- **Accuracy**: 98.15%
- **F1-Score**: 97.47%
- **Precisión**: 99% (Sin Impacto), 97% (Con Impacto)
- **Recall**: 98% (Sin Impacto), 98% (Con Impacto)

## Archivos del Proyecto

- `red_neuronal_noticias.py`: Script principal de entrenamiento
- `data_limpia.csv`: Dataset de noticias (3780 registros)
- `requirements.txt`: Dependencias del proyecto
- `README.md`: Documentación del proyecto

## Instalación y Uso

1. **Instalar dependencias**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Ejecutar el entrenamiento**:
   ```bash
   python red_neuronal_noticias.py
   ```

## Estructura del Dataset

El dataset contiene 27 columnas incluyendo:
- `titulo`: Título de la noticia
- `contenido`: Contenido textual de la noticia
- `categoria`: Categoría de la noticia (Deportes, Economía, Mundo, etc.)
- `impacto`: Columna binaria creada (1 = Alto Impacto, 0 = Bajo Impacto)

## Distribución de Datos

- **Total de noticias**: 3,780
- **Noticias con alto impacto**: 1,375 (36.38%)
- **Noticias sin alto impacto**: 2,405 (63.62%)
- **División entrenamiento/prueba**: 80%/20%

## Palabras Clave para Alto Impacto

El modelo identifica alto impacto cuando el contenido contiene:
- presidente
- crisis
- corrupción
- reforma
- ministro
- emergencia

## Métricas de Evaluación

El modelo fue evaluado en un conjunto de prueba de 756 noticias:

```
              precision    recall  f1-score   support

 Sin Impacto       0.99      0.98      0.99       481
 Con Impacto       0.97      0.98      0.97       275

    accuracy                           0.98       756
   macro avg       0.98      0.98      0.98       756
weighted avg       0.98      0.98      0.98       756
```

## Tecnologías Utilizadas

- **Python 3.13**
- **TensorFlow 2.20.0**
- **Keras 3.11.3**
- **scikit-learn 1.6.1**
- **pandas 2.2.3**
- **numpy 2.2.4**

## Autor

Proyecto desarrollado para el curso de Data Mining - Unidad 2, Clase 1 Clustering.
