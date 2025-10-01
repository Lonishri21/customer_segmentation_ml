# Customer Segmentation ML Project

## Overview
This project segments mall customers into groups using KMeans clustering based on their Age, Annual Income, and Spending Score.  
It includes preprocessing, model selection, training, profiling, visualization, and prediction on new customer data.

---

## Project Structure
- `data/` → input data (Mall_Customers.csv, new_customers.csv)
- `reports/` → outputs (clustered customers, metrics, plots, profiles)
- `models/` → trained scaler + clustering model
- `notebooks/` → EDA and model exploration
- `src/` → main source code
  - `utils.py` → preprocessing, evaluation, profiling, plotting helpers
  - `train.py` → end-to-end training
  - `predict.py` → inference on new customers
- `requirements.txt` → dependencies

---

## How to Run

### 1. Setup environment
```bash
pip install -r requirements.txt

### 2. Explore the data 
Open the notebook:
jupyter notebook notebooks/eda.ipynb


### 3. Train the model
python -m src.train

This will:

1. Scale features

2. Run KMeans clustering

3. Save scaler + model in models/

4. Save metrics + segmented customers + cluster profile in reports/


### 4. Predict on new customers

Put a CSV into data/new_customers.csv with columns:

CustomerID,Gender,Age,Annual Income (k$),Spending Score (1-100)
201,Male,28,62,77
202,Female,35,45,40

then run:

python -m src.predict --data_path data/new_customers.csv --model_file kmeans_k5.joblib


Predictions will be saved to:

reports.predicted_clusters.csv