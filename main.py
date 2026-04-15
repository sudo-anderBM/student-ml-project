from src.load_data import load_data
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error

# 1. Cargar datos
df = load_data()

# 🔍 Verificación (puedes quitarlo después)
print(df.head())
print(df.columns)

# 2. Selección de variables
y = df["G3"]
X = df.drop(columns=["G3", "G1", "G2"])  # evitar fuga de información

# 3. Convertir categóricos a numéricos
X = pd.get_dummies(X, drop_first=True)

# 4. División de datos
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Modelos
lr = LinearRegression()
rf = RandomForestRegressor(n_estimators=200, max_depth=10, random_state=42)

# Entrenar
lr.fit(X_train, y_train)
rf.fit(X_train, y_train)

# 6. Evaluación
y_pred_lr = lr.predict(X_test)
y_pred_rf = rf.predict(X_test)

mse_lr = mean_squared_error(y_test, y_pred_lr)
mse_rf = mean_squared_error(y_test, y_pred_rf)

print("\nResultados:")
print(f"MSE Regresión Lineal: {mse_lr}")
print(f"MSE Random Forest: {mse_rf}")

# 7. Validación cruzada
scores_lr = cross_val_score(lr, X, y, cv=5, scoring='neg_mean_squared_error')
scores_rf = cross_val_score(rf, X, y, cv=5, scoring='neg_mean_squared_error')

print("\nValidación cruzada:")
print(f"LR CV MSE: {-scores_lr.mean()}")
print(f"RF CV MSE: {-scores_rf.mean()}")

# 8. Scatterplot
plt.scatter(y_test, y_pred_lr, alpha=0.6, label="Linear Regression")
plt.scatter(y_test, y_pred_rf, alpha=0.6, label="Random Forest")

plt.xlabel("Valores reales (G3)")
plt.ylabel("Predicciones")
plt.title("Comparación de modelos")
plt.legend()

plt.show()
