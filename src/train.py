import json
import os
import pandas as pd
from src.utils import scale_features, evaluate_kmeans, save_artifacts, train_kmeans, cluster_profile, save_profile, plot_cluster_scatter, plot_pca2
from sklearn.metrics import silhouette_score

# Load dataset
df = pd.read_csv("data/Mall_Customers.csv")

# Scale features
X_scaled_df, scaler = scale_features(df)

results = evaluate_kmeans(X_scaled_df.values, k_range = range(2, 11), random_state = 42)
print(results)

best_k = int(results.sort_values('Silhouettes', ascending = False).iloc[0]['k'])

model, labels = train_kmeans(X_scaled_df, best_k, random_state = 42)

metrics = {
    'n_clusters': model.n_clusters,
    'inertia': float(model.inertia_),
    'silhouette': None
}

if model.n_clusters > 1:
    metrics['silhouette'] = float(silhouette_score(X_scaled_df.values, labels))

os.makedirs('reports', exist_ok = True)
metrics_path = f'reports/metrics_k{model.n_clusters}.json'

with open(metrics_path, 'w') as f:
    json.dump(metrics, f, indent = 2)
    
print(f'Metrics saved -> {metrics_path}')

out_csv = save_artifacts(scaler, model, labels, df.drop(columns = ['CustomerID'], errors = 'ignore'))
print(f'Saved segmented data -> {out_csv}')

df_no_id = df.drop(columns = ['CustomerID'], errors = 'ignore').copy()
if 'Gender' in df_no_id.columns and df_no_id['Gender'].dtype == object:
    df_no_id['Gender'] = df_no_id['Gender'].map({'Male': 0, 'Female': 1}).astype(int)

    
df_with_labels = df_no_id.copy()
df_with_labels['clusters'] = labels

profile_df = cluster_profile(df_with_labels)
path = save_profile(profile_df, out_dir = 'reports')
print(f'Cluster profile saved -> {path}')

plot_cluster_scatter(
    df_with_labels,
    x_col = 'Annual Income (k$)',
    y_col = 'Spending Score (1-100)',
    out_path = 'reports/clusters_income_vs_spending.png'
)

plot_cluster_scatter(
    df_with_labels,
    x_col='Age',
    y_col='Spending Score (1-100)',
    out_path='reports/clusters_age_vs_spending.png'
)

plot_pca2(
    X_scaled_df.values,
    labels,
    out_path = 'reports/clusters_pca2.png'
)