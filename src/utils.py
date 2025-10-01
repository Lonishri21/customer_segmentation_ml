import os 
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from joblib import dump


def scale_features(df, drop_cols = ['CustomerID']):
   
    df = df.copy()

    if df['Gender'].dtype == object:
        df['Gender'] = df['Gender'].map({'Male': 0, 'Female': 1}).astype(int)

    # Drop unnecessary columns if still present
    X = df.drop(columns = drop_cols, errors = "ignore")

    # Scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return pd.DataFrame(X_scaled, columns = X.columns), scaler

def evaluate_kmeans(X_scaled, k_range = range(2, 11), random_state = 42):
    inertias, silhouettes = [], []    
    
    for k in k_range:
        km = KMeans(n_clusters = k, n_init = 10, random_state = random_state)
        labels = km.fit_predict(X_scaled)        
        inertias.append(km.inertia_)
        silhouettes.append(silhouette_score(X_scaled, labels))
    
    return pd.DataFrame({'k': list(k_range), 'Inertia': inertias, 'Silhouettes': silhouettes})        

def train_kmeans(X_scaled, k, random_state = 42):
    km = KMeans(n_clusters = k, n_init = 10, random_state = 42)
    labels = km.fit_predict(X_scaled)    
    return km, labels

def save_artifacts(scaler, model, labels, original_df, out_dir_models = 'models', out_dir_reports = 'reports'):
    os.makedirs(out_dir_models, exist_ok = True)    
    os.makedirs(out_dir_reports, exist_ok = True)    
    
    dump(scaler, os.path.join(out_dir_models, 'scaler.joblib'))
    dump(model, os.path.join(out_dir_models, f'kmeans_k{model.n_clusters}.joblib'))

    out_df = original_df.copy()    
    out_df['clusters'] = labels
    out_csv = os.path.join(out_dir_reports, f'segmented_customers_k{model.n_clusters}.csv')
    out_df.to_csv(out_csv, index = False)    
    return out_csv

def cluster_profile(original_df_with_labels):
    if 'clusters' not in original_df_with_labels.columns:
        raise ValueError('DataFrame must contain a cluster column.')
    
    feature_cols = ['Gender', 'Age', 'Annual Income (k$)', 'Spending Score (1-100)']
    feature_cols = [c for c in feature_cols if c in original_df_with_labels.columns]
    
    grp = original_df_with_labels.groupby('clusters')    
    prof = grp[feature_cols].agg(['count', 'mean', 'median', 'std'])
    prof.columns = ['_'.join(col).strip() for col in prof.columns.values]    
    return prof 

def save_profile(profile_df, out_dir = 'reports'):
    os.makedirs(out_dir, exist_ok = True)
    out_path = os.path.join(out_dir, 'cluster_profile.csv')
    profile_df.to_csv(out_path, index = True)
    return out_path

def plot_cluster_scatter(df_with_labels, x_col, y_col, out_path = None):
    clusters = sorted(df_with_labels['clusters'].unique())
    plt.figure(figsize = (7, 6))
    
    for c in clusters:
        sub = df_with_labels[df_with_labels['clusters'] == c]
        plt.scatter(sub[x_col], sub[y_col], alpha = 0.7, label = f'Cluster {c}')
        
    plt.xlabel(x_col)
    plt.ylabel(y_col)
    plt.title(f'{x_col} vs {y_col} by Cluster')
    plt.legend()
    plt.tight_layout()
    
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok = True)
        plt.savefig(out_path, dpi = 150)
        plt.close()
    else:
        plt.show()
        
def plot_pca2(X_scaled_array, labels, out_path = None, random_state = 42):
    pca = PCA(n_components = 2, random_state = random_state)
    Z = pca.fit_transform(X_scaled_array)
    plt.figure(figsize = (7, 6))
    
    for c in sorted(np.unique(labels)):
        mask = (labels == c)
        plt.scatter(Z[mask, 0], Z[mask, 1], alpha = 0.7, label = f'Cluster {c}')
        
    plt.xlabel('PCA 1')
    plt.ylabel('PCA 2')
    plt.title('PCA(2) of Scaled Features by Cluster')
    plt.legend()
    plt.tight_layout()
    
    if out_path:
        os.makedirs(os.path.dirname(out_path), exist_ok = True)
        plt.savefig(out_path, dpi = 150)
        plt.close()
    else:
        plt.show()