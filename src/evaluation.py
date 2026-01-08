"""
Evaluation metrics for clustering quality assessment.

Implements metrics including:
- Silhouette Score
- Calinski-Harabasz Index
- Davies-Bouldin Index
- Adjusted Rand Index (ARI)
- Normalized Mutual Information (NMI)
- Cluster Purity
"""

import numpy as np
from sklearn.metrics import (
    silhouette_score, calinski_harabasz_score, 
    davies_bouldin_score, adjusted_rand_score,
    normalized_mutual_info_score
)
from scipy.spatial.distance import cdist
from typing import Dict, Optional, Tuple


def silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Silhouette Score.
    
    Range: [-1, 1]
    Higher is better.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        labels: Cluster labels for each sample
        
    Returns:
        Silhouette score
    """
    return silhouette_score(X, labels)


def calinski_harabasz(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Calinski-Harabasz Index (Variance Ratio Criterion).
    
    Higher is better.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        labels: Cluster labels for each sample
        
    Returns:
        Calinski-Harabasz index
    """
    return calinski_harabasz_score(X, labels)


def davies_bouldin(X: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute Davies-Bouldin Index.
    
    Lower is better.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        labels: Cluster labels for each sample
        
    Returns:
        Davies-Bouldin index
    """
    return davies_bouldin_score(X, labels)


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute Adjusted Rand Index (ARI).
    
    Range: [-1, 1] where 1 is perfect agreement
    Higher is better.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted cluster labels
        
    Returns:
        Adjusted Rand Index
    """
    return adjusted_rand_score(labels_true, labels_pred)


def normalized_mutual_information(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute Normalized Mutual Information (NMI).
    
    Range: [0, 1] where 1 is perfect agreement
    Higher is better.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted cluster labels
        
    Returns:
        Normalized Mutual Information
    """
    return normalized_mutual_info_score(labels_true, labels_pred)


def cluster_purity(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """
    Compute Cluster Purity.
    
    Range: [0, 1] where 1 is perfect purity
    Higher is better.
    
    Args:
        labels_true: Ground truth labels
        labels_pred: Predicted cluster labels
        
    Returns:
        Cluster Purity
    """
    # Create contingency matrix
    n_samples = len(labels_true)
    unique_pred = np.unique(labels_pred)
    unique_true = np.unique(labels_true)
    
    purity = 0.0
    for pred_label in unique_pred:
        mask = labels_pred == pred_label
        if mask.sum() > 0:
            true_labels_in_cluster = labels_true[mask]
            most_common_true_label = np.bincount(true_labels_in_cluster).argmax()
            purity += (true_labels_in_cluster == most_common_true_label).sum()
    
    return purity / n_samples


def compute_all_metrics(X: np.ndarray, 
                       labels_pred: np.ndarray,
                       labels_true: Optional[np.ndarray] = None) -> Dict[str, float]:
    """
    Compute all available clustering metrics.
    
    Args:
        X: Feature matrix of shape (n_samples, n_features)
        labels_pred: Predicted cluster labels
        labels_true: Ground truth labels (optional, for ARI, NMI, Purity)
        
    Returns:
        Dictionary of metric names and values
    """
    results = {}
    
    # Unsupervised metrics
    try:
        results['Silhouette'] = silhouette(X, labels_pred)
    except:
        results['Silhouette'] = np.nan
    
    try:
        results['Calinski-Harabasz'] = calinski_harabasz(X, labels_pred)
    except:
        results['Calinski-Harabasz'] = np.nan
    
    try:
        results['Davies-Bouldin'] = davies_bouldin(X, labels_pred)
    except:
        results['Davies-Bouldin'] = np.nan
    
    # Supervised metrics (if ground truth provided)
    if labels_true is not None:
        try:
            results['ARI'] = adjusted_rand_index(labels_true, labels_pred)
        except:
            results['ARI'] = np.nan
        
        try:
            results['NMI'] = normalized_mutual_information(labels_true, labels_pred)
        except:
            results['NMI'] = np.nan
        
        try:
            results['Purity'] = cluster_purity(labels_true, labels_pred)
        except:
            results['Purity'] = np.nan
    
    return results


def print_metrics(metrics: Dict[str, float], method_name: str = "Method"):
    """
    Pretty print clustering metrics.
    
    Args:
        metrics: Dictionary of metric names and values
        method_name: Name of the clustering method
    """
    print(f"\n{'='*60}")
    print(f"CLUSTERING METRICS: {method_name}")
    print(f"{'='*60}")
    
    # Unsupervised metrics
    unsupervised_metrics = ['Silhouette', 'Calinski-Harabasz', 'Davies-Bouldin']
    supervised_metrics = ['ARI', 'NMI', 'Purity']
    
    print("\n📊 Unsupervised Metrics:")
    for metric in unsupervised_metrics:
        if metric in metrics:
            value = metrics[metric]
            if not np.isnan(value):
                direction = "↑" if metric != 'Davies-Bouldin' else "↓"
                print(f"  {metric:25s}: {value:8.4f} {direction}")
    
    print("\n🎯 Supervised Metrics (if labels available):")
    for metric in supervised_metrics:
        if metric in metrics:
            value = metrics[metric]
            if not np.isnan(value):
                print(f"  {metric:25s}: {value:8.4f} ↑")
    
    print(f"{'='*60}\n")


if __name__ == '__main__':
    # Example usage
    np.random.seed(42)
    
    # Create synthetic data
    n_samples = 1000
    X = np.random.randn(n_samples, 10)
    labels_pred = np.random.randint(0, 5, n_samples)  # 5 clusters
    labels_true = np.random.randint(0, 3, n_samples)  # 3 true classes
    
    # Compute metrics
    metrics = compute_all_metrics(X, labels_pred, labels_true)
    print_metrics(metrics, "Random Clustering (Example)")
