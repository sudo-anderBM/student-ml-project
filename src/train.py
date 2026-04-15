from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

def train_models(X_train, y_train):
    # Crear modelos
    lr = LinearRegression()
    rf = RandomForestRegressor()

    # Entrenar modelos
    lr.fit(X_train, y_train)
    rf.fit(X_train, y_train)

    return lr, rf