import pandas as pd

def preprocess(df):
    y = df["math score"]
    X = df.drop(columns=["math score"])

    # Convertir variables categóricas a numéricas
    X = pd.get_dummies(X, drop_first=True)

    return X, y