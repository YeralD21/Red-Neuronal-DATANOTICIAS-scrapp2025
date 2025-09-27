#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilidades y Funciones Auxiliares para el Modelo de Red Neuronal
Script con funciones de utilidad para el manejo del modelo
"""

import pandas as pd
import numpy as np
import pickle
import json
import re
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
import tensorflow as tf
from tensorflow import keras
import warnings
warnings.filterwarnings('ignore')

class UtilidadesModelo:
    def __init__(self):
        self.model = None
        self.vectorizer = None
        self.scaler = None
        self.metadata = None
    
    def cargar_modelo_entrenado(self, nombre_archivo='modelo_noticias'):
        """Carga un modelo previamente entrenado"""
        try:
            # Cargar modelo Keras
            self.model = keras.models.load_model(f'{nombre_archivo}.h5')
            
            # Cargar vectorizador
            with open(f'{nombre_archivo}_vectorizer.pkl', 'rb') as f:
                self.vectorizer = pickle.load(f)
            
            # Cargar scaler
            with open(f'{nombre_archivo}_scaler.pkl', 'rb') as f:
                self.scaler = pickle.load(f)
            
            # Cargar metadatos
            with open(f'{nombre_archivo}_metadata.json', 'r', encoding='utf-8') as f:
                self.metadata = json.load(f)
            
            print("✓ Modelo cargado exitosamente")
            print(f"✓ Fecha de entrenamiento: {self.metadata.get('fecha_entrenamiento', 'N/A')}")
            print(f"✓ Arquitectura: {self.metadata.get('arquitectura', 'N/A')}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error al cargar el modelo: {e}")
            return False
    
    def predecir_lote_textos(self, textos):
        """Predice el impacto para una lista de textos"""
        if self.model is None:
            print("❌ Error: Modelo no cargado")
            return None
        
        resultados = []
        
        for i, texto in enumerate(textos):
            resultado = self._predecir_texto_individual(texto)
            resultado['indice'] = i
            resultados.append(resultado)
        
        return resultados
    
    def _predecir_texto_individual(self, texto):
        """Predice el impacto de un texto individual"""
        # Limpiar texto
        texto_limpio = self._limpiar_texto(texto)
        
        # Vectorizar
        X_nuevo = self.vectorizer.transform([texto_limpio])
        X_nuevo_dense = X_nuevo.toarray()
        X_nuevo_scaled = self.scaler.transform(X_nuevo_dense)
        
        # Predecir
        probabilidad = self.model.predict(X_nuevo_scaled, verbose=0)[0][0]
        prediccion = "Alto Impacto" if probabilidad > 0.5 else "Bajo Impacto"
        confianza = max(probabilidad, 1-probabilidad)
        
        return {
            'texto': texto,
            'texto_limpio': texto_limpio,
            'probabilidad': probabilidad,
            'prediccion': prediccion,
            'confianza': confianza,
            'timestamp': datetime.now().isoformat()
        }
    
    def _limpiar_texto(self, texto):
        """Limpia un texto individual"""
        if pd.isna(texto):
            return ""
        
        texto = str(texto).lower()
        texto = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', texto)
        texto = re.sub(r'\S+@\S+', '', texto)
        texto = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', texto)
        texto = re.sub(r'[^a-záéíóúñü\s]', ' ', texto)
        texto = re.sub(r'\s+', ' ', texto).strip()
        return texto
    
    def analizar_texto_detallado(self, texto):
        """Análisis detallado de un texto"""
        resultado = self._predecir_texto_individual(texto)
        
        # Análisis de palabras clave
        palabras_clave = [
            'presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia',
            'gobierno', 'congreso', 'economía', 'seguridad', 'salud', 'educación'
        ]
        
        texto_lower = texto.lower()
        palabras_encontradas = []
        
        for palabra in palabras_clave:
            if palabra in texto_lower:
                palabras_encontradas.append(palabra)
        
        resultado['palabras_clave_encontradas'] = palabras_encontradas
        resultado['numero_palabras_clave'] = len(palabras_encontradas)
        
        # Análisis de longitud
        resultado['longitud_original'] = len(texto)
        resultado['longitud_limpia'] = len(resultado['texto_limpio'])
        
        # Análisis de sentimiento básico
        palabras_positivas = ['bueno', 'excelente', 'positivo', 'mejora', 'crecimiento', 'desarrollo']
        palabras_negativas = ['malo', 'terrible', 'negativo', 'crisis', 'problema', 'conflicto']
        
        sentimiento_positivo = sum(1 for palabra in palabras_positivas if palabra in texto_lower)
        sentimiento_negativo = sum(1 for palabra in palabras_negativas if palabra in texto_lower)
        
        if sentimiento_positivo > sentimiento_negativo:
            sentimiento = "Positivo"
        elif sentimiento_negativo > sentimiento_positivo:
            sentimiento = "Negativo"
        else:
            sentimiento = "Neutral"
        
        resultado['sentimiento_basico'] = sentimiento
        resultado['puntuacion_sentimiento'] = sentimiento_positivo - sentimiento_negativo
        
        return resultado
    
    def exportar_resultados_csv(self, resultados, nombre_archivo='resultados_predicciones.csv'):
        """Exporta resultados a CSV"""
        df_resultados = pd.DataFrame(resultados)
        df_resultados.to_csv(nombre_archivo, index=False, encoding='utf-8')
        print(f"✓ Resultados exportados a {nombre_archivo}")
    
    def exportar_resultados_json(self, resultados, nombre_archivo='resultados_predicciones.json'):
        """Exporta resultados a JSON"""
        with open(nombre_archivo, 'w', encoding='utf-8') as f:
            json.dump(resultados, f, indent=2, ensure_ascii=False)
        print(f"✓ Resultados exportados a {nombre_archivo}")
    
    def generar_reporte_predicciones(self, resultados):
        """Genera un reporte de predicciones"""
        print("\n" + "=" * 60)
        print("REPORTE DE PREDICCIONES")
        print("=" * 60)
        
        total_textos = len(resultados)
        alto_impacto = sum(1 for r in resultados if r['prediccion'] == 'Alto Impacto')
        bajo_impacto = total_textos - alto_impacto
        
        print(f"\nResumen:")
        print(f"  • Total de textos analizados: {total_textos}")
        print(f"  • Predicciones de Alto Impacto: {alto_impacto} ({alto_impacto/total_textos*100:.1f}%)")
        print(f"  • Predicciones de Bajo Impacto: {bajo_impacto} ({bajo_impacto/total_textos*100:.1f}%)")
        
        # Análisis de confianza
        confianzas = [r['confianza'] for r in resultados]
        print(f"\nAnálisis de Confianza:")
        print(f"  • Confianza promedio: {np.mean(confianzas):.4f}")
        print(f"  • Confianza mínima: {np.min(confianzas):.4f}")
        print(f"  • Confianza máxima: {np.max(confianzas):.4f}")
        
        # Top predicciones más confiables
        resultados_ordenados = sorted(resultados, key=lambda x: x['confianza'], reverse=True)
        print(f"\nTop 3 predicciones más confiables:")
        for i, resultado in enumerate(resultados_ordenados[:3]):
            print(f"  {i+1}. {resultado['prediccion']} (confianza: {resultado['confianza']:.4f})")
            print(f"     Texto: {resultado['texto'][:100]}...")
    
    def comparar_modelos(self, resultados_modelo1, resultados_modelo2):
        """Compara resultados de dos modelos"""
        print("\n" + "=" * 60)
        print("COMPARACIÓN DE MODELOS")
        print("=" * 60)
        
        if len(resultados_modelo1) != len(resultados_modelo2):
            print("❌ Error: Los resultados deben tener la misma longitud")
            return
        
        # Calcular coincidencias
        coincidencias = sum(1 for r1, r2 in zip(resultados_modelo1, resultados_modelo2) 
                           if r1['prediccion'] == r2['prediccion'])
        total = len(resultados_modelo1)
        porcentaje_coincidencia = (coincidencias / total) * 100
        
        print(f"Coincidencias: {coincidencias}/{total} ({porcentaje_coincidencia:.1f}%)")
        
        # Análisis de diferencias
        diferencias = []
        for i, (r1, r2) in enumerate(zip(resultados_modelo1, resultados_modelo2)):
            if r1['prediccion'] != r2['prediccion']:
                diferencias.append({
                    'indice': i,
                    'texto': r1['texto'][:100] + "...",
                    'modelo1': r1['prediccion'],
                    'modelo2': r2['prediccion'],
                    'confianza1': r1['confianza'],
                    'confianza2': r2['confianza']
                })
        
        if diferencias:
            print(f"\nDiferencias encontradas ({len(diferencias)}):")
            for diff in diferencias[:5]:  # Mostrar solo las primeras 5
                print(f"  Índice {diff['indice']}: {diff['modelo1']} vs {diff['modelo2']}")
                print(f"    Confianza: {diff['confianza1']:.4f} vs {diff['confianza2']:.4f}")
                print(f"    Texto: {diff['texto']}")
    
    def validar_calidad_datos(self, df):
        """Valida la calidad de los datos"""
        print("\n" + "=" * 60)
        print("VALIDACIÓN DE CALIDAD DE DATOS")
        print("=" * 60)
        
        # Verificar valores nulos
        nulos_por_columna = df.isnull().sum()
        print(f"\nValores nulos por columna:")
        for columna, nulos in nulos_por_columna.items():
            if nulos > 0:
                print(f"  {columna}: {nulos} ({nulos/len(df)*100:.1f}%)")
        
        # Verificar duplicados
        duplicados = df.duplicated().sum()
        print(f"\nRegistros duplicados: {duplicados} ({duplicados/len(df)*100:.1f}%)")
        
        # Verificar distribución de clases
        if 'impacto' in df.columns:
            distribucion = df['impacto'].value_counts()
            print(f"\nDistribución de clases:")
            for clase, cantidad in distribucion.items():
                print(f"  Clase {clase}: {cantidad} ({cantidad/len(df)*100:.1f}%)")
        
        # Verificar longitudes de texto
        if 'contenido' in df.columns:
            longitudes = df['contenido'].str.len()
            print(f"\nEstadísticas de longitud de contenido:")
            print(f"  Media: {longitudes.mean():.0f} caracteres")
            print(f"  Mediana: {longitudes.median():.0f} caracteres")
            print(f"  Mínimo: {longitudes.min()} caracteres")
            print(f"  Máximo: {longitudes.max()} caracteres")
            
            # Textos muy cortos o muy largos
            textos_cortos = (longitudes < 50).sum()
            textos_largos = (longitudes > 5000).sum()
            print(f"  Textos muy cortos (<50 chars): {textos_cortos}")
            print(f"  Textos muy largos (>5000 chars): {textos_largos}")
    
    def optimizar_hiperparametros(self, X_train, y_train, X_val, y_val):
        """Sugiere optimizaciones de hiperparámetros"""
        print("\n" + "=" * 60)
        print("SUGERENCIAS DE OPTIMIZACIÓN")
        print("=" * 60)
        
        # Análisis de balance de clases
        balance = np.bincount(y_train)
        ratio_clases = balance[1] / balance[0] if len(balance) > 1 else 1
        
        print(f"\nAnálisis de balance de clases:")
        print(f"  Ratio de clases: {ratio_clases:.3f}")
        if ratio_clases < 0.5 or ratio_clases > 2:
            print("  ⚠️  Clases desbalanceadas - considerar técnicas de balanceo")
        else:
            print("  ✓ Clases relativamente balanceadas")
        
        # Análisis de dimensionalidad
        n_features = X_train.shape[1]
        n_samples = X_train.shape[0]
        ratio_features = n_features / n_samples
        
        print(f"\nAnálisis de dimensionalidad:")
        print(f"  Características: {n_features}")
        print(f"  Muestras: {n_samples}")
        print(f"  Ratio características/muestras: {ratio_features:.3f}")
        
        if ratio_features > 0.1:
            print("  ⚠️  Alta dimensionalidad - considerar reducción de características")
        else:
            print("  ✓ Dimensionalidad apropiada")
        
        # Sugerencias específicas
        print(f"\nSugerencias de optimización:")
        
        if ratio_clases < 0.3:
            print("  • Usar class_weight='balanced' en el modelo")
            print("  • Considerar SMOTE para balanceo de clases")
        
        if ratio_features > 0.05:
            print("  • Reducir max_features en TF-IDF")
            print("  • Usar SelectKBest para selección de características")
        
        if n_samples < 1000:
            print("  • Reducir complejidad del modelo")
            print("  • Usar más regularización (Dropout)")
        
        print("  • Experimentar con diferentes arquitecturas")
        print("  • Usar validación cruzada para evaluación robusta")

def main():
    """Función principal para demostrar las utilidades"""
    print("=" * 60)
    print("UTILIDADES DEL MODELO DE RED NEURONAL")
    print("=" * 60)
    
    # Crear instancia de utilidades
    utilidades = UtilidadesModelo()
    
    # Intentar cargar modelo entrenado
    if utilidades.cargar_modelo_entrenado():
        print("\n✓ Modelo cargado exitosamente")
        
        # Ejemplo de predicción
        texto_ejemplo = """
        El presidente anunció una nueva reforma económica para enfrentar la crisis 
        financiera que afecta al país. El ministro de economía presentó medidas 
        de emergencia para estabilizar la economía nacional.
        """
        
        print("\nEjemplo de predicción:")
        resultado = utilidades.analizar_texto_detallado(texto_ejemplo)
        print(f"  Texto: {resultado['texto'][:100]}...")
        print(f"  Predicción: {resultado['prediccion']}")
        print(f"  Probabilidad: {resultado['probabilidad']:.4f}")
        print(f"  Confianza: {resultado['confianza']:.4f}")
        print(f"  Palabras clave encontradas: {resultado['palabras_clave_encontradas']}")
        print(f"  Sentimiento: {resultado['sentimiento_basico']}")
    else:
        print("\n⚠️  No se encontró modelo entrenado")
        print("   Ejecuta primero 'red_neuronal_noticias_mejorado.py' para entrenar el modelo")
    
    # Validar calidad de datos si existe el archivo
    try:
        df = pd.read_csv('data_limpia.csv')
        print("\nValidando calidad de datos...")
        utilidades.validar_calidad_datos(df)
    except FileNotFoundError:
        print("\n⚠️  No se encontró el archivo 'data_limpia.csv'")

if __name__ == "__main__":
    main()
