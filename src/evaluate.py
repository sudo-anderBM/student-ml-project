from sklearn.metrics import mean_squared_error

def evaluate_model(model, X_test, y_test):
    
    # 1. Hacer predicciones con el modelo entrenado
    y_pred = model.predict(X_test)
    
    # 2. Calcular el error entre valores reales y predichos
    mse = mean_squared_error(y_test, y_pred)
    
    # 3. Regresar el error
    return mse