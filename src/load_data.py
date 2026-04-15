import pandas as pd

def load_data():
    df = pd.read_csv("data/student-mat.csv", sep=';')
    print(f" Datos cargados: {df.shape[0]} filas, {df.shape[1]} columnas")
    return df
