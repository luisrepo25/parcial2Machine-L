"""
Módulo para realizar predicciones con el modelo entrenado
"""
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from django.core.cache import cache
import os

from .ml_model import VentasPredictor
from .models import Producto


class PrediccionVentas:
    """
    Clase para realizar predicciones de ventas
    """
    
    def __init__(self):
        self.predictor = VentasPredictor()
        self._cargar_modelo_si_existe()
    
    def _cargar_modelo_si_existe(self):
        """
        Intenta cargar el modelo si existe
        """
        try:
            self.predictor.cargar_modelo()
            self.modelo_cargado = True
        except FileNotFoundError:
            self.modelo_cargado = False
            print("⚠️ Modelo no encontrado. Necesitas entrenar el modelo primero.")
    
    def predecir_ventas_producto(self, producto_id, mes=None, anio=None, dias_futuro=30):
        """
        Predice las ventas de un producto específico
        
        Args:
            producto_id: ID del producto
            mes: Mes para la predicción (1-12). Si es None, usa el mes actual
            anio: Año para la predicción. Si es None, usa el año actual
            dias_futuro: Días hacia el futuro para predicción
        
        Returns:
            dict con la predicción y metadatos
        """
        if not self.modelo_cargado:
            raise ValueError("El modelo no está cargado. Entrena el modelo primero.")
        
        # Obtener información del producto
        try:
            producto = Producto.objects.select_related('categoria', 'marca').get(id=producto_id)
        except Producto.DoesNotExist:
            raise ValueError(f"Producto con ID {producto_id} no existe")
        
        # Calcular fecha de predicción
        fecha_actual = datetime.now()
        if mes is None:
            mes = fecha_actual.month
        if anio is None:
            anio = fecha_actual.year
        
        fecha_prediccion = datetime(anio, mes, 1)
        
        # Preparar features
        features = self._preparar_features_prediccion(
            producto=producto,
            mes=mes,
            anio=anio,
            fecha_prediccion=fecha_prediccion
        )
        
        # Realizar predicción
        X = pd.DataFrame([features])[self.predictor.feature_names]
        X_scaled = self.predictor.scaler.transform(X)
        
        # Predicción puntual
        prediccion = self.predictor.model.predict(X_scaled)[0]
        
        # Calcular intervalo de confianza usando predicciones de árboles individuales
        predicciones_arboles = np.array([
            arbol.predict(X_scaled)[0] 
            for arbol in self.predictor.model.estimators_
        ])
        
        intervalo_confianza = {
            'inferior': float(np.percentile(predicciones_arboles, 5)),
            'superior': float(np.percentile(predicciones_arboles, 95)),
            'std': float(np.std(predicciones_arboles))
        }
        
        resultado = {
            'prediccion': float(max(0, prediccion)),  # No puede ser negativo
            'intervalo_confianza': intervalo_confianza,
            'features_utilizados': features,
            'fecha_prediccion': fecha_prediccion,
            'producto': {
                'id': producto.id,
                'nombre': producto.nombre,
                'precio': float(producto.precio),
                'categoria': producto.categoria.nombre if producto.categoria else None,
                'marca': producto.marca.nombre if producto.marca else None
            },
            'dias_futuro': dias_futuro
        }
        
        return resultado
    
    def predecir_multiples_productos(self, productos_ids, mes=None, anio=None):
        """
        Predice ventas para múltiples productos
        """
        predicciones = []
        
        for producto_id in productos_ids:
            try:
                pred = self.predecir_ventas_producto(producto_id, mes, anio)
                predicciones.append(pred)
            except Exception as e:
                print(f"Error prediciendo producto {producto_id}: {str(e)}")
                continue
        
        return predicciones
    
    def predecir_tendencia_producto(self, producto_id, meses_futuro=6):
        """
        Predice la tendencia de ventas para los próximos N meses
        """
        fecha_actual = datetime.now()
        predicciones_tendencia = []
        
        for i in range(meses_futuro):
            fecha_pred = fecha_actual + timedelta(days=30*i)
            try:
                pred = self.predecir_ventas_producto(
                    producto_id=producto_id,
                    mes=fecha_pred.month,
                    anio=fecha_pred.year
                )
                predicciones_tendencia.append({
                    'mes': fecha_pred.month,
                    'anio': fecha_pred.year,
                    'prediccion': pred['prediccion'],
                    'intervalo_confianza': pred['intervalo_confianza']
                })
            except Exception as e:
                print(f"Error en tendencia mes {i}: {str(e)}")
                continue
        
        return {
            'producto_id': producto_id,
            'tendencia': predicciones_tendencia,
            'fecha_inicio': fecha_actual,
            'meses_proyectados': meses_futuro
        }
    
    def _preparar_features_prediccion(self, producto, mes, anio, fecha_prediccion):
        """
        Prepara los features para predicción
        """
        trimestre = (mes - 1) // 3 + 1
        dia_semana = fecha_prediccion.weekday()
        
        features = {
            'producto_id': producto.id,
            'mes': mes,
            'anio': anio,
            'trimestre': trimestre,
            'producto__precio': float(producto.precio),
            'producto__categoria_id': producto.categoria_id if producto.categoria_id else 0,
            'producto__marca_id': producto.marca_id if producto.marca_id else 0,
            'dia_semana': dia_semana
        }
        
        return features
    
    def obtener_productos_top_prediccion(self, top_n=10, mes=None, anio=None):
        """
        Obtiene los productos con mayor predicción de ventas
        """
        # Obtener todos los productos activos
        productos = Producto.objects.filter(stock__gt=0).values_list('id', flat=True)
        
        predicciones = []
        for producto_id in productos:
            try:
                pred = self.predecir_ventas_producto(producto_id, mes, anio)
                predicciones.append({
                    'producto_id': producto_id,
                    'producto_nombre': pred['producto']['nombre'],
                    'prediccion': pred['prediccion'],
                    'precio': pred['producto']['precio']
                })
            except Exception as e:
                continue
        
        # Ordenar por predicción
        predicciones_ordenadas = sorted(
            predicciones, 
            key=lambda x: x['prediccion'], 
            reverse=True
        )
        
        return predicciones_ordenadas[:top_n]


# Instancia global para reutilizar
_prediccion_instance = None

def obtener_predictor():
    """
    Obtiene la instancia singleton del predictor
    """
    global _prediccion_instance
    if _prediccion_instance is None:
        _prediccion_instance = PrediccionVentas()
    return _prediccion_instance
