import pandas as pd
from joblib import load
import argparse
import os

def main():
    parser = argparse.ArgumentParser(description = "Predict clusters for new customers")
    parser.add_argument("--data_path", type = str, required = True, help = "Path to new customer CSV")
    parser.add_argument("--out_csv", type = str, default = "reports/predicted_clusters.csv", help = "Path to save predictions")
    args = parser.parse_args()

    scaler = load("models/scaler.joblib")
    model = load("models/kmeans_k10.joblib")  

    df = pd.read_csv(args.data_path)

    df = df.drop(columns = ["CustomerID"], errors = "ignore")

    if "Gender" in df.columns and df["Gender"].dtype == object:
        df["Gender"] = df["Gender"].map({"Male": 0, "Female": 1}).astype(int)
    
    X_scaled = scaler.transform(df)

    df["cluster"] = model.predict(X_scaled)

    os.makedirs(os.path.dirname(args.out_csv), exist_ok = True)
    df.to_csv(args.out_csv, index = False)
    print(f"Predictions saved -> {args.out_csv}")

if __name__ == "__main__":
    main()
