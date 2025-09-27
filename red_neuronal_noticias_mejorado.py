#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Red Neuronal Mejorada para Predicción de Impacto de Noticias
Versión mejorada con múltiples optimizaciones y funcionalidades adicionales
"""

import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, callbacks
import re
import pickle
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

class RedNeuronalNoticias:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.scaler = None
        self.history = None
        self.palabras_clave = [
            'presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia',
            'gobierno', 'congreso', 'parlamento', 'elecciones', 'votación', 'democracia',
            'economía', 'inflación', 'recesión', 'desempleo', 'pobreza', 'desarrollo',
            'seguridad', 'terrorismo', 'violencia', 'crimen', 'justicia', 'tribunal',
            'salud', 'pandemia', 'epidemia', 'vacuna', 'hospital', 'médico',
            'educación', 'universidad', 'estudiante', 'profesor', 'escuela',
            'medio ambiente', 'cambio climático', 'contaminación', 'energía',
            'tecnología', 'digital', 'internet', 'redes sociales', 'inteligencia artificial',
            'internacional', 'global', 'mundo', 'país', 'nación', 'estado'
        ]
        
    def cargar_datos(self, archivo='data_limpia.csv'):
        """Carga y examina el dataset"""
        print("=" * 60)
        print("RED NEURONAL MEJORADA PARA PREDICCIÓN DE IMPACTO DE NOTICIAS")
        print("=" * 60)
        
        print(f"\n1. Cargando archivo '{archivo}'...")
        try:
            self.df = pd.read_csv(archivo)
            print(f"✓ Archivo cargado exitosamente")
            print(f"✓ Dimensiones del dataset: {self.df.shape}")
            print(f"✓ Columnas disponibles: {list(self.df.columns)}")
            return True
        except FileNotFoundError:
            print(f"❌ Error: No se encontró el archivo '{archivo}'")
            return False
        except Exception as e:
            print(f"❌ Error al cargar el archivo: {e}")
            return False
    
    def crear_columna_impacto_mejorada(self):
        """Crea columna de impacto con detección mejorada de palabras clave"""
        print("\n2. Creando columna binaria 'impacto' mejorada...")
        
        def tiene_impacto_avanzado(texto):
            """Detección avanzada de alto impacto con scoring"""
            if pd.isna(texto):
                return 0
            
            texto_lower = str(texto).lower()
            score = 0
            
            # Palabras de alto impacto (peso 2)
            palabras_alto_impacto = ['presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia']
            for palabra in palabras_alto_impacto:
                if palabra in texto_lower:
                    score += 2
            
            # Palabras de impacto medio (peso 1)
            palabras_medio_impacto = ['gobierno', 'congreso', 'economía', 'seguridad', 'salud', 'educación']
            for palabra in palabras_medio_impacto:
                if palabra in texto_lower:
                    score += 1
            
            # Palabras de contexto político/económico (peso 1)
            palabras_contexto = ['nacional', 'internacional', 'país', 'estado', 'público', 'social']
            for palabra in palabras_contexto:
                if palabra in texto_lower:
                    score += 0.5
            
            # Umbral para considerar alto impacto
            return 1 if score >= 2 else 0
        
        # Aplicar función mejorada
        self.df['impacto'] = self.df['contenido'].apply(tiene_impacto_avanzado)
        
        # Estadísticas mejoradas
        print(f"✓ Columna 'impacto' creada con detección avanzada")
        print(f"✓ Noticias con alto impacto: {self.df['impacto'].sum()}")
        print(f"✓ Noticias sin alto impacto: {(self.df['impacto'] == 0).sum()}")
        print(f"✓ Porcentaje de alto impacto: {self.df['impacto'].mean()*100:.2f}%")
        
        # Análisis por categoría
        print(f"\n✓ Distribución por categoría:")
        impacto_por_categoria = self.df.groupby('categoria')['impacto'].agg(['count', 'sum', 'mean']).round(3)
        impacto_por_categoria.columns = ['Total', 'Con_Impacto', 'Porcentaje_Impacto']
        print(impacto_por_categoria)
    
    def preprocesar_texto_avanzado(self):
        """Preprocesamiento avanzado de texto"""
        print("\n3. Preprocesamiento avanzado de texto...")
        
        def limpiar_texto_avanzado(texto):
            if pd.isna(texto):
                return ""
            
            # Convertir a string y limpiar
            texto = str(texto).lower()
            
            # Remover URLs
            texto = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', texto)
            
            # Remover emails
            texto = re.sub(r'\S+@\S+', '', texto)
            
            # Remover números de teléfono
            texto = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', texto)
            
            # Remover caracteres especiales pero mantener acentos
            texto = re.sub(r'[^a-záéíóúñü\s]', ' ', texto)
            
            # Remover espacios múltiples
            texto = re.sub(r'\s+', ' ', texto).strip()
            
            return texto
        
        # Aplicar limpieza avanzada
        self.df['contenido_limpio'] = self.df['contenido'].apply(limpiar_texto_avanzado)
        
        # Estadísticas de limpieza
        longitudes = self.df['contenido_limpio'].str.len()
        print(f"✓ Textos preprocesados")
        print(f"✓ Longitud promedio: {longitudes.mean():.0f} caracteres")
        print(f"✓ Longitud mínima: {longitudes.min()} caracteres")
        print(f"✓ Longitud máxima: {longitudes.max()} caracteres")
    
    def vectorizar_texto_optimizado(self):
        """Vectorización optimizada con TF-IDF"""
        print("\n4. Vectorización optimizada con TF-IDF...")
        
        # Configuración optimizada del vectorizador
        self.vectorizer = TfidfVectorizer(
            max_features=8000,  # Aumentado para capturar más características
            stop_words=None,   # No usar stop words por defecto
            ngram_range=(1, 3), # Unigramas, bigramas y trigramas
            min_df=3,          # Término debe aparecer en al menos 3 documentos
            max_df=0.9,        # Término debe aparecer en máximo 90% de documentos
            sublinear_tf=True, # Aplicar escala logarítmica
            use_idf=True,      # Usar IDF
            smooth_idf=True    # Suavizado IDF
        )
        
        # Vectorizar textos
        X = self.vectorizer.fit_transform(self.df['contenido_limpio'])
        y = self.df['impacto'].values
        
        print(f"✓ Textos vectorizados con TF-IDF optimizado")
        print(f"✓ Dimensiones de la matriz: {X.shape}")
        print(f"✓ Número de características: {X.shape[1]}")
        
        return X, y
    
    def dividir_datos_estratificados(self, X, y):
        """División estratificada de datos"""
        print("\n5. División estratificada de datos...")
        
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
        
        return X_train, X_test, y_train, y_test
    
    def crear_modelo_optimizado(self, input_shape):
        """Crea modelo de red neuronal optimizado"""
        print("\n6. Creando modelo optimizado...")
        
        # Normalización de entrada
        self.scaler = StandardScaler()
        
        # Arquitectura mejorada
        self.model = keras.Sequential([
            layers.Dense(256, activation='relu', input_shape=(input_shape,)),
            layers.BatchNormalization(),
            layers.Dropout(0.4),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.3),
            
            layers.Dense(64, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(0.2),
            
            layers.Dense(32, activation='relu'),
            layers.Dropout(0.1),
            
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compilación optimizada
        self.model.compile(
            optimizer=keras.optimizers.Adam(learning_rate=0.001),
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        print("✓ Arquitectura optimizada:")
        print("  - 5 capas densas con BatchNormalization")
        print("  - Dropout progresivo (0.4 → 0.1)")
        print("  - Optimizador Adam con learning_rate=0.001")
        print("  - Métricas: accuracy, precision, recall")
        
        return self.model
    
    def entrenar_con_early_stopping(self, X_train, y_train, X_test, y_test):
        """Entrenamiento con early stopping y callbacks"""
        print("\n7. Entrenamiento con early stopping...")
        
        # Convertir matrices sparse a densas
        X_train_dense = X_train.toarray()
        X_test_dense = X_test.toarray()
        
        # Normalizar datos
        X_train_scaled = self.scaler.fit_transform(X_train_dense)
        X_test_scaled = self.scaler.transform(X_test_dense)
        
        # Callbacks
        early_stopping = callbacks.EarlyStopping(
            monitor='val_loss',
            patience=5,
            restore_best_weights=True,
            verbose=1
        )
        
        reduce_lr = callbacks.ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=3,
            min_lr=0.0001,
            verbose=1
        )
        
        # Callback personalizado para mostrar progreso
        class ProgressCallback(keras.callbacks.Callback):
            def on_epoch_end(self, epoch, logs=None):
                if epoch % 2 == 0:  # Mostrar cada 2 épocas
                    print(f"  Época {epoch+1} - Loss: {logs['loss']:.4f} - Val_Loss: {logs['val_loss']:.4f} - Acc: {logs['accuracy']:.4f}")
        
        # Entrenamiento
        self.history = self.model.fit(
            X_train_scaled, y_train,
            epochs=50,  # Más épocas con early stopping
            batch_size=32,
            validation_data=(X_test_scaled, y_test),
            callbacks=[early_stopping, reduce_lr, ProgressCallback()],
            verbose=0
        )
        
        print(f"✓ Entrenamiento completado en {len(self.history.history['loss'])} épocas")
        return X_test_scaled, y_test
    
    def evaluar_modelo_completo(self, X_test_scaled, y_test):
        """Evaluación completa del modelo"""
        print("\n8. Evaluación completa del modelo...")
        
        # Predicciones
        y_pred_proba = self.model.predict(X_test_scaled, verbose=0)
        y_pred = (y_pred_proba > 0.5).astype(int).flatten()
        
        # Métricas básicas
        accuracy = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        print(f"✓ Accuracy: {accuracy:.4f}")
        print(f"✓ F1-Score: {f1:.4f}")
        print(f"✓ AUC-ROC: {auc:.4f}")
        
        # Matriz de confusión
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n✓ Matriz de confusión:")
        print(f"  Verdaderos Negativos: {cm[0,0]}")
        print(f"  Falsos Positivos: {cm[0,1]}")
        print(f"  Falsos Negativos: {cm[1,0]}")
        print(f"  Verdaderos Positivos: {cm[1,1]}")
        
        # Reporte detallado
        print(f"\n✓ Reporte de clasificación:")
        print(classification_report(y_test, y_pred, target_names=['Sin Impacto', 'Con Impacto']))
        
        return y_pred_proba, y_pred
    
    def validacion_cruzada(self, X, y):
        """Validación cruzada para evaluación robusta"""
        print("\n9. Validación cruzada (5-fold)...")
        
        # Convertir a denso para validación cruzada
        X_dense = X.toarray()
        X_scaled = self.scaler.fit_transform(X_dense)
        
        # K-Fold estratificado
        kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        
        scores = []
        for fold, (train_idx, val_idx) in enumerate(kfold.split(X_scaled, y)):
            print(f"  Fold {fold+1}/5...")
            
            # Dividir datos
            X_train_fold = X_scaled[train_idx]
            X_val_fold = X_scaled[val_idx]
            y_train_fold = y[train_idx]
            y_val_fold = y[val_idx]
            
            # Crear y entrenar modelo para este fold
            model_fold = keras.Sequential([
                layers.Dense(256, activation='relu', input_shape=(X_scaled.shape[1],)),
                layers.BatchNormalization(),
                layers.Dropout(0.4),
                layers.Dense(128, activation='relu'),
                layers.BatchNormalization(),
                layers.Dropout(0.3),
                layers.Dense(64, activation='relu'),
                layers.Dropout(0.2),
                layers.Dense(1, activation='sigmoid')
            ])
            
            model_fold.compile(
                optimizer=keras.optimizers.Adam(learning_rate=0.001),
                loss='binary_crossentropy',
                metrics=['accuracy']
            )
            
            # Entrenar con early stopping
            early_stopping = callbacks.EarlyStopping(patience=3, restore_best_weights=True)
            model_fold.fit(
                X_train_fold, y_train_fold,
                epochs=20,
                batch_size=32,
                validation_data=(X_val_fold, y_val_fold),
                callbacks=[early_stopping],
                verbose=0
            )
            
            # Evaluar
            y_pred_fold = model_fold.predict(X_val_fold, verbose=0)
            y_pred_binary = (y_pred_fold > 0.5).astype(int).flatten()
            score = accuracy_score(y_val_fold, y_pred_binary)
            scores.append(score)
        
        print(f"✓ Validación cruzada completada")
        print(f"✓ Accuracy promedio: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
        print(f"✓ Scores por fold: {[f'{s:.4f}' for s in scores]}")
    
    def analizar_importancia_caracteristicas(self, X_test_scaled, y_test):
        """Análisis de importancia de características"""
        print("\n10. Análisis de importancia de características...")
        
        # Obtener pesos de la primera capa
        weights = self.model.layers[0].get_weights()[0]
        feature_importance = np.abs(weights).mean(axis=1)
        
        # Obtener nombres de características
        feature_names = self.vectorizer.get_feature_names_out()
        
        # Top 20 características más importantes
        top_indices = np.argsort(feature_importance)[-20:][::-1]
        
        print("✓ Top 20 características más importantes:")
        for i, idx in enumerate(top_indices):
            print(f"  {i+1:2d}. {feature_names[idx]:<20} (importancia: {feature_importance[idx]:.4f})")
    
    def guardar_modelo(self, nombre_archivo='modelo_noticias'):
        """Guarda el modelo entrenado"""
        print(f"\n11. Guardando modelo como '{nombre_archivo}'...")
        
        # Guardar modelo Keras
        self.model.save(f'{nombre_archivo}.h5')
        
        # Guardar vectorizador
        with open(f'{nombre_archivo}_vectorizer.pkl', 'wb') as f:
            pickle.dump(self.vectorizer, f)
        
        # Guardar scaler
        with open(f'{nombre_archivo}_scaler.pkl', 'wb') as f:
            pickle.dump(self.scaler, f)
        
        # Guardar metadatos
        metadata = {
            'fecha_entrenamiento': datetime.now().isoformat(),
            'palabras_clave': self.palabras_clave,
            'arquitectura': 'Red neuronal densa con 5 capas',
            'optimizador': 'Adam',
            'funcion_perdida': 'binary_crossentropy'
        }
        
        with open(f'{nombre_archivo}_metadata.json', 'w', encoding='utf-8') as f:
            json.dump(metadata, f, indent=2, ensure_ascii=False)
        
        print("✓ Modelo guardado exitosamente")
        print("✓ Archivos creados:")
        print(f"  - {nombre_archivo}.h5 (modelo)")
        print(f"  - {nombre_archivo}_vectorizer.pkl (vectorizador)")
        print(f"  - {nombre_archivo}_scaler.pkl (normalizador)")
        print(f"  - {nombre_archivo}_metadata.json (metadatos)")
    
    def predecir_nuevo_texto(self, texto):
        """Predice el impacto de un nuevo texto"""
        if self.model is None or self.vectorizer is None or self.scaler is None:
            print("❌ Error: Modelo no entrenado. Ejecuta el entrenamiento primero.")
            return None
        
        # Preprocesar texto
        texto_limpio = self.limpiar_texto_avanzado(texto)
        
        # Vectorizar
        X_nuevo = self.vectorizer.transform([texto_limpio])
        X_nuevo_dense = X_nuevo.toarray()
        X_nuevo_scaled = self.scaler.transform(X_nuevo_dense)
        
        # Predecir
        probabilidad = self.model.predict(X_nuevo_scaled, verbose=0)[0][0]
        prediccion = "Alto Impacto" if probabilidad > 0.5 else "Bajo Impacto"
        
        return {
            'texto': texto,
            'probabilidad': probabilidad,
            'prediccion': prediccion,
            'confianza': max(probabilidad, 1-probabilidad)
        }
    
    def limpiar_texto_avanzado(self, texto):
        """Función auxiliar para limpiar texto"""
        if pd.isna(texto):
            return ""
        
        texto = str(texto).lower()
        texto = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', texto)
        texto = re.sub(r'\S+@\S+', '', texto)
        texto = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', texto)
        texto = re.sub(r'[^a-záéíóúñü\s]', ' ', texto)
        texto = re.sub(r'\s+', ' ', texto).strip()
        return texto
    
    def mostrar_predicciones_ejemplo(self, X_test_scaled, y_test, n_ejemplos=5):
        """Muestra predicciones de ejemplo"""
        print(f"\n12. Predicciones de ejemplo ({n_ejemplos} muestras):")
        print("-" * 80)
        
        # Seleccionar ejemplos aleatorios
        indices_ejemplo = np.random.choice(len(y_test), n_ejemplos, replace=False)
        
        for i, idx in enumerate(indices_ejemplo):
            # Obtener índice original
            _, _, _, indices_test = train_test_split(
                range(len(self.df)), self.df['impacto'].values,
                test_size=0.2, random_state=42, stratify=self.df['impacto'].values
            )
            
            idx_original = indices_test[idx]
            
            # Obtener información original
            titulo = self.df.iloc[idx_original]['titulo'] if 'titulo' in self.df.columns else "Sin título"
            contenido = self.df.iloc[idx_original]['contenido']
            if len(str(contenido)) > 150:
                contenido = str(contenido)[:150] + "..."
            
            # Predicción
            proba = self.model.predict(X_test_scaled[idx:idx+1], verbose=0)[0][0]
            pred_class = "Alto Impacto" if proba > 0.5 else "Bajo Impacto"
            real_class = "Alto Impacto" if y_test[idx] == 1 else "Bajo Impacto"
            
            print(f"\nEjemplo {i+1}:")
            print(f"  Título: {titulo}")
            print(f"  Contenido: {contenido}")
            print(f"  Probabilidad: {proba:.4f}")
            print(f"  Predicción: {pred_class}")
            print(f"  Real: {real_class}")
            print(f"  {'✓ Correcto' if (proba > 0.5) == (y_test[idx] == 1) else '✗ Incorrecto'}")
    
    def ejecutar_pipeline_completo(self):
        """Ejecuta el pipeline completo de entrenamiento"""
        # Cargar datos
        if not self.cargar_datos():
            return
        
        # Crear columna de impacto
        self.crear_columna_impacto_mejorada()
        
        # Preprocesar texto
        self.preprocesar_texto_avanzado()
        
        # Vectorizar
        X, y = self.vectorizar_texto_optimizado()
        
        # Dividir datos
        X_train, X_test, y_train, y_test = self.dividir_datos_estratificados(X, y)
        
        # Crear modelo
        self.crear_modelo_optimizado(X_train.shape[1])
        
        # Entrenar
        X_test_scaled, y_test = self.entrenar_con_early_stopping(X_train, y_train, X_test, y_test)
        
        # Evaluar
        y_pred_proba, y_pred = self.evaluar_modelo_completo(X_test_scaled, y_test)
        
        # Validación cruzada
        self.validacion_cruzada(X, y)
        
        # Análisis de características
        self.analizar_importancia_caracteristicas(X_test_scaled, y_test)
        
        # Predicciones de ejemplo
        self.mostrar_predicciones_ejemplo(X_test_scaled, y_test)
        
        # Guardar modelo
        self.guardar_modelo()
        
        print("\n" + "=" * 60)
        print("ENTRENAMIENTO MEJORADO COMPLETADO EXITOSAMENTE")
        print("=" * 60)
        
        # Resumen final
        print(f"\nRESUMEN FINAL MEJORADO:")
        print(f"• Total de noticias procesadas: {len(self.df)}")
        print(f"• Noticias con alto impacto: {self.df['impacto'].sum()}")
        print(f"• Características TF-IDF: {X.shape[1]}")
        print(f"• Arquitectura: 5 capas con BatchNormalization")
        print(f"• Regularización: Dropout progresivo")
        print(f"• Optimización: Early stopping + ReduceLROnPlateau")

def main():
    # Crear instancia del modelo mejorado
    modelo = RedNeuronalNoticias()
    
    # Ejecutar pipeline completo
    modelo.ejecutar_pipeline_completo()
    
    # Ejemplo de predicción de nuevo texto
    print("\n" + "=" * 60)
    print("EJEMPLO DE PREDICCIÓN DE NUEVO TEXTO")
    print("=" * 60)
    
    texto_ejemplo = """
    El presidente anunció una nueva reforma económica para enfrentar la crisis 
    financiera que afecta al país. El ministro de economía presentó medidas 
    de emergencia para estabilizar la economía nacional.
    """
    
    resultado = modelo.predecir_nuevo_texto(texto_ejemplo)
    if resultado:
        print(f"Texto: {resultado['texto'][:100]}...")
        print(f"Predicción: {resultado['prediccion']}")
        print(f"Probabilidad: {resultado['probabilidad']:.4f}")
        print(f"Confianza: {resultado['confianza']:.4f}")

if __name__ == "__main__":
    main()
