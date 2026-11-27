# =====================================================
# EJEMPLO 05: Predicción de NIVEL DE GLUCOSA a partir de CALORÍAS CONSUMIDAS
# Alumno: Jesus Arriaga | Matrícula: 0019
# Aprendizaje Supervisado - Regresión Lineal
# =====================================================

# 1️⃣ IMPORTAR LIBRERÍAS
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# 2️⃣ CREAR LOS DATOS (simulamos 20 personas)
# Calorías consumidas (entre 1200 y 3500 kcal)
np.random.seed(5)  # Mantiene exactamente los mismos 20 datos
calorias = np.random.uniform(1200, 3500, 20)

# Nivel de glucosa generado con una fórmula + ruido realista
# Fórmula base: glucosa (mg/dL) ≈ 75 + 0.025*(calorías - 1200)
glucosa = 75 + 0.025 * (calorias - 1200) + np.random.normal(0, 4, 20)

# Crear tabla (DataFrame)
datos = pd.DataFrame({
    'Calorias_kcal': calorias,
    'Glucosa_mg_dL': glucosa
})

print("📊 Primeros 5 datos:")
print(datos.head())

print("\n📋 Tabla completa (20 datos):")
print(datos.to_string())

# 3️⃣ SEPARAR EN "ENTRENAMIENTO" Y "PRUEBA"
# X = entrada (calorías consumidas), y = salida (nivel de glucosa)
X = datos[['Calorias_kcal']]   # debe ser matriz (con doble corchete)
y = datos['Glucosa_mg_dL']     # vector

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=5
)
# test_size=0.2 → 80% para entrenar, 20% para probar

# 4️⃣ ENTRENAR EL MODELO
modelo = LinearRegression()
modelo.fit(X_train, y_train)   # ¡Aquí el modelo "aprende"!

# 5️⃣ HACER PREDICCIONES
predicciones = modelo.predict(X_test)

# 6️⃣ EVALUAR EL MODELO
mse = mean_squared_error(y_test, predicciones)
r2 = r2_score(y_test, predicciones)

print(f"\n🎯 Error cuadrático medio (MSE): {mse:.2f}")
print(f"📈 R² (qué tan bien ajusta, 1 es perfecto): {r2:.3f}")
print(f"📐 Fórmula aprendida: Glucosa = {modelo.intercept_:.2f} + {modelo.coef_[0]:.4f} * Calorías")

# 7️⃣ PREDECIR UN CASO NUEVO
nuevas_calorias = np.array([[2500]])  # persona que consume 2500 kcal
glucosa_predicha = modelo.predict(nuevas_calorias)
print(f"\n👤 Para una persona que consume 2500 kcal, la glucosa predicha es: {glucosa_predicha[0]:.2f} mg/dL")

# 8️⃣ VISUALIZAR RESULTADOS
plt.figure(figsize=(10, 6))
sns.set_theme(style="whitegrid")

# Puntos de entrenamiento (azul) y prueba (rojo)
sns.scatterplot(x=X_train['Calorias_kcal'], y=y_train,
                color='blue', s=80, label='Entrenamiento')
sns.scatterplot(x=X_test['Calorias_kcal'], y=y_test,
                color='red', s=80, label='Prueba', marker='X')

# Línea de regresión
x_linea = np.linspace(1200, 3500, 100).reshape(-1, 1)
y_linea = modelo.predict(x_linea)
plt.plot(x_linea, y_linea, color='green', linewidth=2, label='Línea del modelo')

# Punto de la predicción nueva
plt.scatter(2500, glucosa_predicha, color='orange',
            s=150, marker='*', zorder=5, label='Nueva predicción')

plt.title('🩸 Predicción de Nivel de Glucosa a partir de Calorías | Jesus Arriaga (0019)', fontsize=13, fontweight='bold')
plt.xlabel('Calorías consumidas (kcal)')
plt.ylabel('Nivel de glucosa (mg/dL)')
plt.legend()
plt.tight_layout()
plt.show()
print('Jesus Arriaga 0019')