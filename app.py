#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Aplicación Web Flask para el Modelo de Red Neuronal de Noticias
Interfaz web para visualizar resultados y hacer predicciones
"""

from flask import Flask, render_template, request, jsonify
import pandas as pd
import numpy as np
import pickle
import json
import re
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Configurar Flask
app = Flask(__name__)

# Variables globales para el modelo
model = None
vectorizer = None
scaler = None
metadata = None
df = None

def cargar_modelo():
    """Carga el modelo entrenado"""
    global model, vectorizer, scaler, metadata
    
    try:
        # Cargar modelo Keras
        from tensorflow import keras
        model = keras.models.load_model('modelo_noticias.h5')
        
        # Cargar vectorizador
        with open('modelo_noticias_vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        
        # Cargar scaler
        with open('modelo_noticias_scaler.pkl', 'rb') as f:
            scaler = pickle.load(f)
        
        # Cargar metadatos
        with open('modelo_noticias_metadata.json', 'r', encoding='utf-8') as f:
            metadata = json.load(f)
        
        return True
    except Exception as e:
        print(f"Error al cargar el modelo: {e}")
        return False

def cargar_datos():
    """Carga los datos del dataset"""
    global df
    try:
        df = pd.read_csv('data_limpia.csv')
        return True
    except Exception as e:
        print(f"Error al cargar los datos: {e}")
        return False

def limpiar_texto(texto):
    """Limpia un texto para predicción"""
    if pd.isna(texto):
        return ""
    
    texto = str(texto).lower()
    texto = re.sub(r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|[!*\\(\\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+', '', texto)
    texto = re.sub(r'\S+@\S+', '', texto)
    texto = re.sub(r'\b\d{3}[-.]?\d{3}[-.]?\d{4}\b', '', texto)
    texto = re.sub(r'[^a-záéíóúñü\s]', ' ', texto)
    texto = re.sub(r'\s+', ' ', texto).strip()
    return texto

def predecir_texto(texto):
    """Predice el impacto de un texto"""
    if model is None:
        return None
    
    # Limpiar texto
    texto_limpio = limpiar_texto(texto)
    
    # Vectorizar
    X_nuevo = vectorizer.transform([texto_limpio])
    X_nuevo_dense = X_nuevo.toarray()
    X_nuevo_scaled = scaler.transform(X_nuevo_dense)
    
    # Predecir
    probabilidad = model.predict(X_nuevo_scaled, verbose=0)[0][0]
    prediccion = "Alto Impacto" if probabilidad > 0.5 else "Bajo Impacto"
    confianza = max(probabilidad, 1-probabilidad)
    
    # Análisis de palabras clave
    palabras_clave = [
        'presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia',
        'gobierno', 'congreso', 'economía', 'seguridad', 'salud', 'educación'
    ]
    
    palabras_encontradas = []
    texto_lower = texto.lower()
    for palabra in palabras_clave:
        if palabra in texto_lower:
            palabras_encontradas.append(palabra)
    
    return {
        'texto': texto,
        'texto_limpio': texto_limpio,
        'probabilidad': float(probabilidad),
        'prediccion': prediccion,
        'confianza': float(confianza),
        'palabras_clave_encontradas': palabras_encontradas,
        'numero_palabras_clave': len(palabras_encontradas),
        'timestamp': datetime.now().isoformat()
    }

def obtener_estadisticas_dataset():
    """Obtiene estadísticas del dataset"""
    if df is None:
        return None
    
    # Crear columna de impacto si no existe
    if 'impacto' not in df.columns:
        palabras_clave = ['presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia']
        
        def tiene_impacto(texto):
            if pd.isna(texto):
                return 0
            texto_lower = str(texto).lower()
            for palabra in palabras_clave:
                if palabra in texto_lower:
                    return 1
            return 0
        
        df['impacto'] = df['contenido'].apply(tiene_impacto)
    
    # Estadísticas básicas
    total_noticias = len(df)
    noticias_alto_impacto = df['impacto'].sum()
    noticias_bajo_impacto = total_noticias - noticias_alto_impacto
    porcentaje_alto_impacto = (noticias_alto_impacto / total_noticias) * 100
    
    # Distribución por categoría
    distribucion_categoria = df.groupby('categoria')['impacto'].agg(['count', 'sum', 'mean']).round(3)
    distribucion_categoria.columns = ['Total', 'Con_Impacto', 'Porcentaje_Impacto']
    
    # Estadísticas de longitud
    longitudes = df['contenido'].str.len()
    
    return {
        'total_noticias': total_noticias,
        'noticias_alto_impacto': noticias_alto_impacto,
        'noticias_bajo_impacto': noticias_bajo_impacto,
        'porcentaje_alto_impacto': porcentaje_alto_impacto,
        'distribucion_categoria': distribucion_categoria.to_dict('index'),
        'longitud_promedio': float(longitudes.mean()),
        'longitud_mediana': float(longitudes.median()),
        'longitud_minima': int(longitudes.min()),
        'longitud_maxima': int(longitudes.max())
    }

@app.route('/')
def index():
    """Página principal"""
    return render_template('index.html')

@app.route('/api/estadisticas')
def api_estadisticas():
    """API para obtener estadísticas del dataset"""
    estadisticas = obtener_estadisticas_dataset()
    if estadisticas is None:
        return jsonify({'error': 'No se pudieron cargar los datos'}), 500
    return jsonify(estadisticas)

@app.route('/api/modelo/info')
def api_modelo_info():
    """API para obtener información del modelo"""
    if metadata is None:
        return jsonify({'error': 'Modelo no cargado'}), 500
    
    return jsonify({
        'fecha_entrenamiento': metadata.get('fecha_entrenamiento', 'N/A'),
        'arquitectura': metadata.get('arquitectura', 'N/A'),
        'optimizador': metadata.get('optimizador', 'N/A'),
        'funcion_perdida': metadata.get('funcion_perdida', 'N/A'),
        'palabras_clave': metadata.get('palabras_clave', [])
    })

@app.route('/api/prediccion', methods=['POST'])
def api_prediccion():
    """API para hacer predicciones"""
    if model is None:
        return jsonify({'error': 'Modelo no cargado'}), 500
    
    data = request.get_json()
    if not data or 'texto' not in data:
        return jsonify({'error': 'Texto requerido'}), 400
    
    texto = data['texto']
    if not texto.strip():
        return jsonify({'error': 'Texto no puede estar vacío'}), 400
    
    try:
        resultado = predecir_texto(texto)
        return jsonify(resultado)
    except Exception as e:
        return jsonify({'error': f'Error en predicción: {str(e)}'}), 500

@app.route('/api/ejemplos')
def api_ejemplos():
    """API para obtener ejemplos del dataset"""
    if df is None:
        return jsonify({'error': 'Datos no cargados'}), 500
    
    # Obtener ejemplos aleatorios
    ejemplos = df.sample(n=min(5, len(df)))[['titulo', 'contenido', 'categoria']].to_dict('records')
    
    # Agregar predicciones
    for ejemplo in ejemplos:
        resultado = predecir_texto(ejemplo['contenido'])
        ejemplo['prediccion'] = resultado['prediccion']
        ejemplo['probabilidad'] = resultado['probabilidad']
        ejemplo['confianza'] = resultado['confianza']
        ejemplo['palabras_clave'] = resultado['palabras_clave_encontradas']
    
    return jsonify(ejemplos)

@app.route('/api/dataset/muestra')
def api_dataset_muestra():
    """API para obtener una muestra del dataset"""
    if df is None:
        return jsonify({'error': 'Datos no cargados'}), 500
    
    # Obtener muestra aleatoria
    muestra = df.sample(n=min(10, len(df)))[['titulo', 'contenido', 'categoria']].to_dict('records')
    
    return jsonify(muestra)

if __name__ == '__main__':
    print("=" * 60)
    print("CARGANDO APLICACIÓN WEB DE RED NEURONAL")
    print("=" * 60)
    
    # Cargar modelo
    print("\n1. Cargando modelo entrenado...")
    if cargar_modelo():
        print("✓ Modelo cargado exitosamente")
    else:
        print("❌ Error al cargar el modelo")
        exit(1)
    
    # Cargar datos
    print("\n2. Cargando dataset...")
    if cargar_datos():
        print("✓ Dataset cargado exitosamente")
    else:
        print("❌ Error al cargar el dataset")
        exit(1)
    
    print("\n3. Iniciando servidor web...")
    print("✓ Aplicación disponible en: http://localhost:5000")
    print("✓ Presiona Ctrl+C para detener")
    
    app.run(debug=True, host='0.0.0.0', port=5000)
