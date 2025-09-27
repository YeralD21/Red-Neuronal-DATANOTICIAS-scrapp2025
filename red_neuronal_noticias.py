#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Red Neuronal para Predicción de Impacto de Noticias
Entrena una red neuronal para predecir si una noticia tiene alto impacto nacional/internacional
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import re

def main():
    print("=" * 60)
    print("RED NEURONAL PARA PREDICCIÓN DE IMPACTO DE NOTICIAS")
    print("=" * 60)
    
    # Paso 1: Cargar el archivo
    print("\n1. Cargando archivo 'data_limpia.csv'...")
    try:
        df = pd.read_csv('data_limpia.csv')
        print(f"✓ Archivo cargado exitosamente")
        print(f"✓ Dimensiones del dataset: {df.shape}")
    except FileNotFoundError:
        print("❌ Error: No se encontró el archivo 'data_limpia.csv'")
        return
    except Exception as e:
        print(f"❌ Error al cargar el archivo: {e}")
        return
    
    # Paso 2: Mostrar columnas y primeras filas
    print("\n2. Información del dataset:")
    print(f"✓ Columnas disponibles: {list(df.columns)}")
    print(f"✓ Primeras 3 filas:")
    print(df[['titulo', 'contenido', 'categoria']].head(3).to_string())
    
    # Paso 3: Crear columna binaria de impacto
    print("\n3. Creando columna binaria 'impacto'...")
    
    # Palabras clave para alto impacto
    palabras_clave = ['presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia']
    
    def tiene_impacto(texto):
        """Verifica si el texto contiene palabras clave de alto impacto"""
        if pd.isna(texto):
            return 0
        
        texto_lower = str(texto).lower()
        for palabra in palabras_clave:
            if palabra in texto_lower:
                return 1
        return 0
    
    # Aplicar función a la columna 'contenido'
    df['impacto'] = df['contenido'].apply(tiene_impacto)
    
    # Mostrar estadísticas de la nueva columna
    print(f"✓ Columna 'impacto' creada")
    print(f"✓ Noticias con alto impacto: {df['impacto'].sum()}")
    print(f"✓ Noticias sin alto impacto: {(df['impacto'] == 0).sum()}")
    print(f"✓ Porcentaje de alto impacto: {df['impacto'].mean()*100:.2f}%")
    
    # Paso 4: Vectorizar texto usando TF-IDF
    print("\n4. Vectorizando texto con TF-IDF...")
    
    # Limpiar y preparar textos
    def limpiar_texto(texto):
        if pd.isna(texto):
            return ""
        # Convertir a string y limpiar
        texto = str(texto).lower()
        # Remover caracteres especiales pero mantener espacios
        texto = re.sub(r'[^a-záéíóúñü\s]', ' ', texto)
        # Remover espacios múltiples
        texto = re.sub(r'\s+', ' ', texto).strip()
        return texto
    
    # Aplicar limpieza
    df['contenido_limpio'] = df['contenido'].apply(limpiar_texto)
    
    # Crear vectorizador TF-IDF
    vectorizer = TfidfVectorizer(
        max_features=5000,  # Máximo 5000 características
        stop_words=None,   # No usar stop words en español por defecto
        ngram_range=(1, 2), # Unigramas y bigramas
        min_df=2,          # Término debe aparecer en al menos 2 documentos
        max_df=0.95        # Término debe aparecer en máximo 95% de documentos
    )
    
    # Vectorizar textos
    X = vectorizer.fit_transform(df['contenido_limpio'])
    y = df['impacto'].values
    
    print(f"✓ Textos vectorizados con TF-IDF")
    print(f"✓ Dimensiones de la matriz: {X.shape}")
    print(f"✓ Número de características: {X.shape[1]}")
    
    # Paso 5: Dividir dataset en entrenamiento y prueba
    print("\n5. Dividiendo dataset (80% entrenamiento, 20% prueba)...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=0.2, 
        random_state=42, 
        stratify=y  # Mantener proporción de clases
    )
    
    print(f"✓ Datos de entrenamiento: {X_train.shape[0]} muestras")
    print(f"✓ Datos de prueba: {X_test.shape[0]} muestras")
    print(f"✓ Distribución de clases en entrenamiento: {np.bincount(y_train)}")
    print(f"✓ Distribución de clases en prueba: {np.bincount(y_test)}")
    
    # Paso 6: Definir arquitectura de red neuronal
    print("\n6. Definiendo arquitectura de red neuronal...")
    
    # Convertir matrices sparse a densas para Keras
    X_train_dense = X_train.toarray()
    X_test_dense = X_test.toarray()
    
    # Crear modelo
    model = keras.Sequential([
        layers.Dense(128, activation='relu', input_shape=(X_train_dense.shape[1],)),
        layers.Dropout(0.3),  # Regularización
        layers.Dense(64, activation='relu'),
        layers.Dropout(0.3),  # Regularización
        layers.Dense(1, activation='sigmoid')
    ])
    
    print("✓ Arquitectura definida:")
    print("  - Capa de entrada: 128 neuronas con ReLU")
    print("  - Capa oculta: 64 neuronas con ReLU")
    print("  - Capa de salida: 1 neurona con sigmoide")
    print("  - Dropout: 0.3 para regularización")
    
    # Paso 7: Compilar modelo
    print("\n7. Compilando modelo...")
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    print("✓ Modelo compilado con:")
    print("  - Optimizador: Adam")
    print("  - Función de pérdida: binary_crossentropy")
    print("  - Métrica: accuracy")
    
    # Paso 8: Entrenar modelo
    print("\n8. Entrenando modelo (10 épocas)...")
    
    # Callback para mostrar progreso
    class ProgressCallback(keras.callbacks.Callback):
        def on_epoch_end(self, epoch, logs=None):
            print(f"  Época {epoch+1}/10 - Loss: {logs['loss']:.4f} - Accuracy: {logs['accuracy']:.4f}")
    
    # Entrenar
    history = model.fit(
        X_train_dense, y_train,
        epochs=10,
        batch_size=32,
        validation_data=(X_test_dense, y_test),
        callbacks=[ProgressCallback()],
        verbose=0
    )
    
    print("✓ Entrenamiento completado")
    
    # Paso 9: Evaluar modelo
    print("\n9. Evaluando modelo...")
    
    # Predicciones
    y_pred_proba = model.predict(X_test_dense, verbose=0)
    y_pred = (y_pred_proba > 0.5).astype(int).flatten()
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    print(f"✓ Accuracy: {accuracy:.4f}")
    print(f"✓ F1-Score: {f1:.4f}")
    
    # Reporte de clasificación
    print("\n✓ Reporte de clasificación:")
    print(classification_report(y_test, y_pred, target_names=['Sin Impacto', 'Con Impacto']))
    
    # Paso 10: Mostrar 5 predicciones de ejemplo
    print("\n10. Predicciones de ejemplo:")
    print("-" * 80)
    
    # Seleccionar 5 muestras aleatorias del conjunto de prueba
    indices_ejemplo = np.random.choice(X_test.shape[0], 5, replace=False)
    
    for i, idx in enumerate(indices_ejemplo):
        # Obtener texto original del dataset completo
        # Necesitamos encontrar el índice original en el dataset completo
        # Para esto, usamos los índices del train_test_split
        _, _, _, indices_test = train_test_split(
            range(len(df)), df['impacto'].values,
            test_size=0.2, random_state=42, stratify=df['impacto'].values
        )
        
        idx_original = indices_test[idx]
        
        # Obtener texto original
        titulo = df.iloc[idx_original]['titulo'] if 'titulo' in df.columns else "Sin título"
        contenido = df.iloc[idx_original]['contenido']
        if len(str(contenido)) > 100:
            contenido = str(contenido)[:100] + "..."
        
        # Predicción
        proba = y_pred_proba[idx][0]
        pred_class = "Alto Impacto" if y_pred[idx] == 1 else "Bajo Impacto"
        real_class = "Alto Impacto" if y_test[idx] == 1 else "Bajo Impacto"
        
        print(f"\nEjemplo {i+1}:")
        print(f"  Título: {titulo}")
        print(f"  Contenido: {contenido}")
        print(f"  Probabilidad: {proba:.4f}")
        print(f"  Predicción: {pred_class}")
        print(f"  Real: {real_class}")
        print(f"  {'✓ Correcto' if y_pred[idx] == y_test[idx] else '✗ Incorrecto'}")
    
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO COMPLETADO EXITOSAMENTE")
    print("=" * 60)
    
    # Resumen final
    print(f"\nRESUMEN FINAL:")
    print(f"• Total de noticias procesadas: {len(df)}")
    print(f"• Noticias con alto impacto: {df['impacto'].sum()}")
    print(f"• Precisión del modelo: {accuracy:.4f}")
    print(f"• F1-Score: {f1:.4f}")
    print(f"• Características TF-IDF: {X.shape[1]}")

if __name__ == "__main__":
    main()
