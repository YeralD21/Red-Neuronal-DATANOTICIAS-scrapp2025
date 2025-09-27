#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Análisis y Visualizaciones para el Modelo de Red Neuronal
Script complementario para generar gráficos y análisis adicionales
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve
from sklearn.feature_extraction.text import TfidfVectorizer
import warnings
warnings.filterwarnings('ignore')

# Configurar estilo de gráficos
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")

class AnalizadorVisualizaciones:
    def __init__(self, df):
        self.df = df
        self.fig_size = (12, 8)
        
    def grafico_distribucion_impacto(self):
        """Gráfico de distribución de impacto por categoría"""
        plt.figure(figsize=self.fig_size)
        
        # Crear tabla de contingencia
        impacto_categoria = pd.crosstab(self.df['categoria'], self.df['impacto'])
        impacto_categoria_pct = impacto_categoria.div(impacto_categoria.sum(axis=1), axis=0) * 100
        
        # Gráfico de barras apiladas
        ax = impacto_categoria_pct.plot(kind='bar', stacked=True, figsize=self.fig_size)
        plt.title('Distribución de Impacto por Categoría de Noticia', fontsize=16, fontweight='bold')
        plt.xlabel('Categoría', fontsize=12)
        plt.ylabel('Porcentaje (%)', fontsize=12)
        plt.legend(['Sin Impacto', 'Con Impacto'], title='Tipo de Impacto')
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        plt.savefig('distribucion_impacto_por_categoria.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return impacto_categoria_pct
    
    def grafico_palabras_clave_frecuencia(self):
        """Gráfico de frecuencia de palabras clave"""
        plt.figure(figsize=self.fig_size)
        
        # Palabras clave utilizadas
        palabras_clave = [
            'presidente', 'crisis', 'corrupción', 'reforma', 'ministro', 'emergencia',
            'gobierno', 'congreso', 'economía', 'seguridad', 'salud', 'educación'
        ]
        
        # Contar frecuencia en noticias con impacto
        noticias_impacto = self.df[self.df['impacto'] == 1]['contenido'].str.lower()
        frecuencias = []
        
        for palabra in palabras_clave:
            frecuencia = noticias_impacto.str.contains(palabra, na=False).sum()
            frecuencias.append(frecuencia)
        
        # Gráfico de barras
        plt.barh(palabras_clave, frecuencias, color='skyblue', edgecolor='navy')
        plt.title('Frecuencia de Palabras Clave en Noticias de Alto Impacto', fontsize=16, fontweight='bold')
        plt.xlabel('Número de Apariciones', fontsize=12)
        plt.ylabel('Palabras Clave', fontsize=12)
        
        # Agregar valores en las barras
        for i, v in enumerate(frecuencias):
            plt.text(v + 1, i, str(v), va='center', fontweight='bold')
        
        plt.tight_layout()
        plt.savefig('frecuencia_palabras_clave.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return dict(zip(palabras_clave, frecuencias))
    
    def grafico_evolucion_entrenamiento(self, history):
        """Gráfico de evolución del entrenamiento"""
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Loss
        axes[0, 0].plot(history.history['loss'], label='Training Loss', color='blue')
        axes[0, 0].plot(history.history['val_loss'], label='Validation Loss', color='red')
        axes[0, 0].set_title('Evolución de la Pérdida', fontweight='bold')
        axes[0, 0].set_xlabel('Época')
        axes[0, 0].set_ylabel('Pérdida')
        axes[0, 0].legend()
        axes[0, 0].grid(True, alpha=0.3)
        
        # Accuracy
        axes[0, 1].plot(history.history['accuracy'], label='Training Accuracy', color='blue')
        axes[0, 1].plot(history.history['val_accuracy'], label='Validation Accuracy', color='red')
        axes[0, 1].set_title('Evolución de la Precisión', fontweight='bold')
        axes[0, 1].set_xlabel('Época')
        axes[0, 1].set_ylabel('Precisión')
        axes[0, 1].legend()
        axes[0, 1].grid(True, alpha=0.3)
        
        # Precision
        if 'precision' in history.history:
            axes[1, 0].plot(history.history['precision'], label='Training Precision', color='blue')
            axes[1, 0].plot(history.history['val_precision'], label='Validation Precision', color='red')
            axes[1, 0].set_title('Evolución de la Precisión (Métrica)', fontweight='bold')
            axes[1, 0].set_xlabel('Época')
            axes[1, 0].set_ylabel('Precisión')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Recall
        if 'recall' in history.history:
            axes[1, 1].plot(history.history['recall'], label='Training Recall', color='blue')
            axes[1, 1].plot(history.history['val_recall'], label='Validation Recall', color='red')
            axes[1, 1].set_title('Evolución del Recall', fontweight='bold')
            axes[1, 1].set_xlabel('Época')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('evolucion_entrenamiento.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def grafico_matriz_confusion(self, y_true, y_pred):
        """Gráfico de matriz de confusión"""
        plt.figure(figsize=(8, 6))
        
        cm = confusion_matrix(y_true, y_pred)
        
        # Crear heatmap
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Sin Impacto', 'Con Impacto'],
                   yticklabels=['Sin Impacto', 'Con Impacto'])
        
        plt.title('Matriz de Confusión', fontsize=16, fontweight='bold')
        plt.xlabel('Predicción', fontsize=12)
        plt.ylabel('Valor Real', fontsize=12)
        
        # Calcular métricas
        tn, fp, fn, tp = cm.ravel()
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0
        
        # Agregar métricas al gráfico
        plt.text(0.5, -0.15, f'Accuracy: {accuracy:.3f}', transform=plt.gca().transAxes, ha='center')
        plt.text(0.5, -0.2, f'Precision: {precision:.3f} | Recall: {recall:.3f} | F1: {f1:.3f}', 
                transform=plt.gca().transAxes, ha='center')
        
        plt.tight_layout()
        plt.savefig('matriz_confusion.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return cm
    
    def grafico_curva_roc(self, y_true, y_pred_proba):
        """Gráfico de curva ROC"""
        plt.figure(figsize=(8, 6))
        
        fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
        auc_score = np.trapz(tpr, fpr)
        
        plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Curva ROC (AUC = {auc_score:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', label='Línea de Referencia')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Tasa de Falsos Positivos', fontsize=12)
        plt.ylabel('Tasa de Verdaderos Positivos', fontsize=12)
        plt.title('Curva ROC - Características Operativas del Receptor', fontsize=16, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('curva_roc.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return auc_score
    
    def grafico_curva_precision_recall(self, y_true, y_pred_proba):
        """Gráfico de curva Precision-Recall"""
        plt.figure(figsize=(8, 6))
        
        precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
        avg_precision = np.trapz(precision, recall)
        
        plt.plot(recall, precision, color='darkorange', lw=2, 
                label=f'Curva PR (AP = {avg_precision:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall', fontsize=12)
        plt.ylabel('Precision', fontsize=12)
        plt.title('Curva Precision-Recall', fontsize=16, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('curva_precision_recall.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return avg_precision
    
    def grafico_importancia_caracteristicas(self, vectorizer, model, top_n=20):
        """Gráfico de importancia de características"""
        plt.figure(figsize=(12, 8))
        
        # Obtener pesos de la primera capa
        weights = model.layers[0].get_weights()[0]
        feature_importance = np.abs(weights).mean(axis=1)
        
        # Obtener nombres de características
        feature_names = vectorizer.get_feature_names_out()
        
        # Top características
        top_indices = np.argsort(feature_importance)[-top_n:][::-1]
        top_features = [feature_names[i] for i in top_indices]
        top_importance = feature_importance[top_indices]
        
        # Gráfico de barras horizontales
        plt.barh(range(len(top_features)), top_importance, color='lightcoral', edgecolor='darkred')
        plt.yticks(range(len(top_features)), top_features)
        plt.xlabel('Importancia', fontsize=12)
        plt.ylabel('Características', fontsize=12)
        plt.title(f'Top {top_n} Características Más Importantes', fontsize=16, fontweight='bold')
        plt.gca().invert_yaxis()
        
        # Agregar valores en las barras
        for i, v in enumerate(top_importance):
            plt.text(v + 0.001, i, f'{v:.4f}', va='center', fontsize=9)
        
        plt.tight_layout()
        plt.savefig('importancia_caracteristicas.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        return dict(zip(top_features, top_importance))
    
    def grafico_distribucion_longitud_texto(self):
        """Gráfico de distribución de longitud de texto"""
        plt.figure(figsize=(12, 6))
        
        # Calcular longitudes
        longitudes = self.df['contenido'].str.len()
        
        # Subplot 1: Histograma
        plt.subplot(1, 2, 1)
        plt.hist(longitudes, bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        plt.title('Distribución de Longitud de Texto', fontweight='bold')
        plt.xlabel('Longitud (caracteres)')
        plt.ylabel('Frecuencia')
        plt.grid(True, alpha=0.3)
        
        # Subplot 2: Box plot por impacto
        plt.subplot(1, 2, 2)
        data_impacto = [longitudes[self.df['impacto'] == 0], longitudes[self.df['impacto'] == 1]]
        plt.boxplot(data_impacto, labels=['Sin Impacto', 'Con Impacto'])
        plt.title('Longitud de Texto por Tipo de Impacto', fontweight='bold')
        plt.ylabel('Longitud (caracteres)')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('distribucion_longitud_texto.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Estadísticas
        print(f"Estadísticas de longitud de texto:")
        print(f"  Media: {longitudes.mean():.0f} caracteres")
        print(f"  Mediana: {longitudes.median():.0f} caracteres")
        print(f"  Desviación estándar: {longitudes.std():.0f} caracteres")
        print(f"  Mínimo: {longitudes.min()} caracteres")
        print(f"  Máximo: {longitudes.max()} caracteres")
    
    def generar_reporte_completo(self, y_true, y_pred, y_pred_proba, history, vectorizer, model):
        """Genera un reporte completo con todas las visualizaciones"""
        print("=" * 60)
        print("GENERANDO REPORTE COMPLETO DE ANÁLISIS Y VISUALIZACIONES")
        print("=" * 60)
        
        # 1. Distribución de impacto
        print("\n1. Generando gráfico de distribución de impacto...")
        self.grafico_distribucion_impacto()
        
        # 2. Frecuencia de palabras clave
        print("\n2. Generando gráfico de frecuencia de palabras clave...")
        self.grafico_palabras_clave_frecuencia()
        
        # 3. Evolución del entrenamiento
        print("\n3. Generando gráfico de evolución del entrenamiento...")
        self.grafico_evolucion_entrenamiento(history)
        
        # 4. Matriz de confusión
        print("\n4. Generando matriz de confusión...")
        self.grafico_matriz_confusion(y_true, y_pred)
        
        # 5. Curva ROC
        print("\n5. Generando curva ROC...")
        auc_score = self.grafico_curva_roc(y_true, y_pred_proba)
        
        # 6. Curva Precision-Recall
        print("\n6. Generando curva Precision-Recall...")
        avg_precision = self.grafico_curva_precision_recall(y_true, y_pred_proba)
        
        # 7. Importancia de características
        print("\n7. Generando gráfico de importancia de características...")
        self.grafico_importancia_caracteristicas(vectorizer, model)
        
        # 8. Distribución de longitud de texto
        print("\n8. Generando gráfico de distribución de longitud de texto...")
        self.grafico_distribucion_longitud_texto()
        
        print("\n" + "=" * 60)
        print("REPORTE COMPLETO GENERADO EXITOSAMENTE")
        print("=" * 60)
        print(f"✓ Archivos de gráficos guardados en el directorio actual")
        print(f"✓ AUC Score: {auc_score:.4f}")
        print(f"✓ Average Precision: {avg_precision:.4f}")

def main():
    """Función principal para ejecutar análisis de visualizaciones"""
    # Cargar datos
    try:
        df = pd.read_csv('data_limpia.csv')
        print("✓ Dataset cargado exitosamente")
    except FileNotFoundError:
        print("❌ Error: No se encontró el archivo 'data_limpia.csv'")
        return
    
    # Crear analizador
    analizador = AnalizadorVisualizaciones(df)
    
    # Generar visualizaciones básicas
    print("\nGenerando visualizaciones básicas...")
    analizador.grafico_distribucion_impacto()
    analizador.grafico_palabras_clave_frecuencia()
    analizador.grafico_distribucion_longitud_texto()
    
    print("\n✓ Visualizaciones básicas generadas exitosamente")
    print("✓ Para generar el reporte completo, ejecuta el modelo mejorado primero")

if __name__ == "__main__":
    main()
