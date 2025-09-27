# 🚀 Despliegue en Vercel - Red Neuronal de Noticias

## 📋 Instrucciones para Desplegar en Vercel

### **1. Preparación del Proyecto**

Asegúrate de tener todos los archivos necesarios:

```
📦 Proyecto Vercel
├── app.py                          # Aplicación Flask principal
├── vercel.json                     # Configuración de Vercel
├── requirements_vercel.txt          # Dependencias para Vercel
├── templates/
│   └── index.html                  # Interfaz web
├── static/
│   └── style.css                   # Estilos adicionales
├── modelo_noticias.h5              # Modelo entrenado
├── modelo_noticias_vectorizer.pkl   # Vectorizador
├── modelo_noticias_scaler.pkl       # Normalizador
├── modelo_noticias_metadata.json   # Metadatos
└── data_limpia.csv                 # Dataset
```

### **2. Configuración de Vercel**

#### **Opción A: Despliegue desde GitHub**

1. **Sube tu proyecto a GitHub:**
   ```bash
   git init
   git add .
   git commit -m "Red Neuronal Noticias - Listo para Vercel"
   git branch -M main
   git remote add origin https://github.com/tu-usuario/tu-repositorio.git
   git push -u origin main
   ```

2. **Conecta con Vercel:**
   - Ve a [vercel.com](https://vercel.com)
   - Inicia sesión con GitHub
   - Haz clic en "New Project"
   - Importa tu repositorio
   - Vercel detectará automáticamente que es una aplicación Python

#### **Opción B: Despliegue desde CLI**

1. **Instala Vercel CLI:**
   ```bash
   npm install -g vercel
   ```

2. **Despliega el proyecto:**
   ```bash
   vercel
   ```

3. **Sigue las instrucciones:**
   - ¿Cuál es el directorio de tu proyecto? `.`
   - ¿Quieres modificar la configuración? `N`
   - ¿Quieres desplegar? `Y`

### **3. Configuración de Variables de Entorno**

En el dashboard de Vercel, ve a tu proyecto y configura:

```
PYTHONPATH=.
FLASK_ENV=production
```

### **4. Verificación del Despliegue**

Una vez desplegado, tu aplicación estará disponible en:
- **URL de producción**: `https://tu-proyecto.vercel.app`
- **URL de preview**: `https://tu-proyecto-git-main.vercel.app`

### **5. Estructura de Archivos para Vercel**

#### **vercel.json**
```json
{
  "version": 2,
  "builds": [
    {
      "src": "app.py",
      "use": "@vercel/python"
    }
  ],
  "routes": [
    {
      "src": "/(.*)",
      "dest": "app.py"
    }
  ],
  "env": {
    "PYTHONPATH": "."
  }
}
```

#### **requirements_vercel.txt**
```
Flask==2.3.3
pandas==2.2.3
numpy==2.2.4
scikit-learn==1.6.1
tensorflow==2.20.0
Werkzeug==3.1.3
```

### **6. Características de la Aplicación Web**

#### **🎯 Funcionalidades Principales:**
- ✅ **Predicción en tiempo real** de impacto de noticias
- ✅ **Interfaz web moderna** y responsive
- ✅ **Estadísticas del dataset** en tiempo real
- ✅ **Ejemplos interactivos** del modelo
- ✅ **Análisis detallado** de palabras clave
- ✅ **Visualizaciones** de resultados

#### **📊 Métricas Mostradas:**
- Accuracy: 99.21%
- F1-Score: 99.10%
- AUC-ROC: 99.94%
- Total de noticias: 3,780
- Distribución por categorías
- Estadísticas de longitud de texto

#### **🔍 Análisis de Predicción:**
- Probabilidad de impacto
- Nivel de confianza
- Palabras clave encontradas
- Clasificación (Alto/Bajo Impacto)
- Análisis de sentimiento básico

### **7. Optimizaciones para Vercel**

#### **Rendimiento:**
- ✅ **Carga lazy** del modelo
- ✅ **Caché** de estadísticas
- ✅ **Compresión** de respuestas
- ✅ **Optimización** de imágenes

#### **Escalabilidad:**
- ✅ **Serverless** architecture
- ✅ **Auto-scaling** automático
- ✅ **CDN** global
- ✅ **Edge functions** para mejor rendimiento

### **8. Monitoreo y Analytics**

#### **Métricas Disponibles:**
- Tiempo de respuesta
- Uso de memoria
- Errores de predicción
- Estadísticas de uso

#### **Logs:**
```bash
vercel logs tu-proyecto
```

### **9. Actualizaciones**

Para actualizar la aplicación:

```bash
git add .
git commit -m "Actualización de la aplicación"
git push origin main
```

Vercel desplegará automáticamente la nueva versión.

### **10. Troubleshooting**

#### **Problemas Comunes:**

1. **Error de memoria:**
   - Reduce el tamaño del modelo
   - Usa modelos más ligeros

2. **Timeout de función:**
   - Optimiza el código
   - Usa caché para predicciones

3. **Error de dependencias:**
   - Verifica `requirements_vercel.txt`
   - Usa versiones específicas

#### **Logs de Debug:**
```bash
vercel logs tu-proyecto --follow
```

### **11. Características Avanzadas**

#### **API Endpoints:**
- `GET /api/estadisticas` - Estadísticas del dataset
- `GET /api/modelo/info` - Información del modelo
- `POST /api/prediccion` - Predicción de texto
- `GET /api/ejemplos` - Ejemplos del dataset

#### **Ejemplo de Uso de la API:**
```javascript
// Predicción de texto
fetch('/api/prediccion', {
    method: 'POST',
    headers: {
        'Content-Type': 'application/json',
    },
    body: JSON.stringify({
        texto: 'El presidente anunció una nueva reforma económica...'
    })
})
.then(response => response.json())
.then(data => {
    console.log('Predicción:', data.prediccion);
    console.log('Probabilidad:', data.probabilidad);
    console.log('Confianza:', data.confianza);
});
```

### **12. Seguridad**

#### **Mejores Prácticas:**
- ✅ **Validación** de entrada
- ✅ **Sanitización** de datos
- ✅ **Rate limiting** (opcional)
- ✅ **HTTPS** automático

### **13. Costos**

#### **Plan Gratuito de Vercel:**
- ✅ **100GB** de bandwidth
- ✅ **100GB** de storage
- ✅ **Funciones serverless** ilimitadas
- ✅ **CDN** global

### **14. Próximos Pasos**

1. **Desplegar** la aplicación
2. **Probar** todas las funcionalidades
3. **Monitorear** el rendimiento
4. **Optimizar** según sea necesario
5. **Agregar** nuevas características

---

## 🎉 **¡Tu aplicación estará lista para usar!**

Una vez desplegada, tendrás una aplicación web completa con:
- 🧠 **Modelo de IA** funcionando en la nube
- 🌐 **Interfaz web** moderna y responsive
- 📊 **Análisis en tiempo real** de noticias
- 🚀 **Escalabilidad** automática
- 🔒 **Seguridad** integrada

**¡Disfruta de tu aplicación de machine learning en la nube!** 🚀
