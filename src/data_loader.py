import pandas as pd
import os

DATA_DIR = "data/"

def load_all():
    datasets = {}
    for file in os.listdir(DATA_DIR):
        if file.endswith(".csv"):
            name = file.replace(".csv", "")
            datasets[name] = pd.read_csv(os.path.join(DATA_DIR, file))
    return datasets

if __name__ == "__main__":
    data = load_all()
    for name, df in data.items():
        print(f"{name}: {df.shape}")
