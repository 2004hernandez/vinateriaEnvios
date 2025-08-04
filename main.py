from fastapi import FastAPI, Query
import joblib
import pandas as pd
import os
import uvicorn  # Necesario para ejecutar localmente

# Rutas
BASE_DIR = os.path.dirname(__file__)
modelo_path = os.path.join(BASE_DIR, "modelo_envio_rf.pkl")
scaler_path = os.path.join(BASE_DIR, "scaler_envio.pkl")

# Cargar modelo y scaler
modelo = joblib.load(modelo_path)
scaler = joblib.load(scaler_path)

# Columnas originales usadas para entrenar el modelo y el scaler
COLUMNAS = ["num_productos", "num_items_total", "precio_unitario_prom", "tamano_total_ml"]

# Inicializar FastAPI
app = FastAPI(title="API Predicción Costo de Envío")

# Función de predicción
def predecir_envio(num_productos: int, num_items_total: int, tamano_total_ml: float, precio_unitario_prom: float) -> float:
    entrada = pd.DataFrame([[  # ← Asegura el orden correcto de columnas
        num_productos,
        num_items_total,
        precio_unitario_prom,
        tamano_total_ml
    ]], columns=COLUMNAS)

    entrada_escalada = scaler.transform(entrada)
    prediccion = modelo.predict(entrada_escalada)[0]
    return round(float(prediccion), 2)

# Endpoint HTTP GET
@app.get("/predecir-envio")
def obtener_prediccion_envio(
    num_productos: int = Query(..., ge=1),
    num_items_total: int = Query(..., ge=1),
    tamano_total_ml: float = Query(..., gt=0),
    precio_unitario_prom: float = Query(..., gt=0)
):
    costo = predecir_envio(num_productos, num_items_total, tamano_total_ml, precio_unitario_prom)
    return {
        "entrada": {
            "num_productos": num_productos,
            "num_items_total": num_items_total,
            "tamano_total_ml": tamano_total_ml,
            "precio_unitario_prom": precio_unitario_prom
        },
        "costo_envio_estimado": costo
    }

# Ejecutar localmente o en Easypanel (usando PORT dinámico)
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))  # ← Hostinger inyectará el PORT
    uvicorn.run("main:app", host="0.0.0.0", port=port)
