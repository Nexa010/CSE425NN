"""
Clustering algorithms for unsupervised music clustering.

Implements:
- K-Means clustering
- Agglomerative clustering
- DBSCAN clustering
"""

import numpy as np
from sklearn.cluster import KMeans, AgglomerativeClustering, DBSCAN
from sklearn.metrics import silhouette_samples
from typing import Tuple, Optional, Dict
import warnings

warnings.filterwarnings('ignore')


class ClusteringPipeline:
    """Unified interface for clustering algorithms."""
    
    def __init__(self, X: np.ndarray):
        """
        Initialize clustering pipeline.
        
        Args:
            X: Feature matrix of shape (n_samples, n_features)
        """
        self.X = X
        self.n_samples = X.shape[0]
        self.results = {}
    
    def kmeans(self, n_clusters: int = 5, 
               n_init: int = 10, 
               random_state: int = 42) -> Tuple[np.ndarray, Dict]:
        """
        K-Means clustering.
        
        Args:
            n_clusters: Number of clusters
            n_init: Number of times to run K-Means with different centroid seeds
            random_state: Random seed
            
        Returns:
            (cluster_labels, clustering_info_dict)
        """
        kmeans = KMeans(n_clusters=n_clusters, 
                       n_init=n_init, 
                       random_state=random_state,
                       verbose=0)
        labels = kmeans.fit_predict(self.X)
        
        info = {
            'method': 'K-Means',
            'n_clusters': n_clusters,
            'inertia': kmeans.inertia_,
            'n_iter': kmeans.n_iter_,
            'centroid_counts': np.bincount(labels)
        }
        
        self.results['kmeans'] = info
        print(f"✅ K-Means completed: {n_clusters} clusters, inertia={kmeans.inertia_:.2f}")
        
        return labels, info
    
    def agglomerative(self, n_clusters: int = 5,
                     linkage: str = 'ward') -> Tuple[np.ndarray, Dict]:
        """
        Agglomerative (Hierarchical) clustering.
        
        Args:
            n_clusters: Number of clusters
            linkage: Linkage criterion ('ward', 'complete', 'average', 'single')
            
        Returns:
            (cluster_labels, clustering_info_dict)
        """
        agg = AgglomerativeClustering(n_clusters=n_clusters, linkage=linkage)
        labels = agg.fit_predict(self.X)
        
        info = {
            'method': 'Agglomerative',
            'n_clusters': n_clusters,
            'linkage': linkage,
            'centroid_counts': np.bincount(labels)
        }
        
        self.results['agglomerative'] = info
        print(f"✅ Agglomerative completed: {n_clusters} clusters, linkage={linkage}")
        
        return labels, info
    
    def dbscan(self, eps: float = 0.5,
              min_samples: int = 5) -> Tuple[np.ndarray, Dict]:
        """
        DBSCAN clustering.
        
        Args:
            eps: Maximum distance between samples
            min_samples: Minimum samples in neighborhood
            
        Returns:
            (cluster_labels, clustering_info_dict)
        """
        dbscan = DBSCAN(eps=eps, min_samples=min_samples)
        labels = dbscan.fit_predict(self.X)
        
        n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
        n_noise = list(labels).count(-1)
        
        info = {
            'method': 'DBSCAN',
            'eps': eps,
            'min_samples': min_samples,
            'n_clusters': n_clusters,
            'n_noise_points': n_noise,
            'centroid_counts': np.bincount(labels)
        }
        
        self.results['dbscan'] = info
        print(f"✅ DBSCAN completed: {n_clusters} clusters, {n_noise} noise points")
        
        return labels, info
    
    def find_optimal_clusters_elbow(self, max_clusters: int = 10,
                                   random_state: int = 42) -> Tuple[int, np.ndarray]:
        """
        Find optimal number of clusters using elbow method.
        
        Args:
            max_clusters: Maximum number of clusters to try
            random_state: Random seed
            
        Returns:
            (optimal_k, inertias_array)
        """
        inertias = []
        K_range = range(2, max_clusters + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state, verbose=0)
            kmeans.fit(self.X)
            inertias.append(kmeans.inertia_)
        
        # Simple elbow heuristic: max difference in inertia change
        diffs = np.diff(inertias)
        diff_diffs = np.diff(diffs)
        optimal_k = np.argmax(diff_diffs) + 2
        
        print(f"✅ Elbow method: suggested k={optimal_k}")
        return optimal_k, np.array(inertias)
    
    def find_optimal_clusters_silhouette(self, max_clusters: int = 10,
                                        random_state: int = 42) -> Tuple[int, np.ndarray]:
        """
        Find optimal number of clusters using silhouette method.
        
        Args:
            max_clusters: Maximum number of clusters to try
            random_state: Random seed
            
        Returns:
            (optimal_k, silhouette_scores_array)
        """
        from sklearn.metrics import silhouette_score
        
        silhouette_scores = []
        K_range = range(2, max_clusters + 1)
        
        for k in K_range:
            kmeans = KMeans(n_clusters=k, n_init=10, random_state=random_state, verbose=0)
            labels = kmeans.fit_predict(self.X)
            score = silhouette_score(self.X, labels)
            silhouette_scores.append(score)
        
        optimal_k = K_range[np.argmax(silhouette_scores)]
        print(f"✅ Silhouette method: suggested k={optimal_k} (score={max(silhouette_scores):.4f})")
        
        return optimal_k, np.array(silhouette_scores)
    
    def spectral(self, n_clusters=2, affinity='rbf', random_state=42):
        """
        Perform Spectral Clustering
        
        Args:
            n_clusters: Number of clusters
            affinity: 'rbf', 'nearest_neighbors', or 'precomputed'
            random_state: Random seed
        
        Returns:
            labels, info dict
        """
        from sklearn.cluster import SpectralClustering
        
        model = SpectralClustering(
            n_clusters=n_clusters,
            affinity=affinity,
            random_state=random_state,
            n_jobs=-1
        )
        
        labels = model.fit_predict(self.X)
        
        info = {
            'n_clusters': n_clusters,
            'affinity': affinity,
            'labels': labels
        }
        
        print(f"✅ Spectral clustering completed: {n_clusters} clusters, affinity={affinity}")
        return labels, info




    def summary(self):
        """Print summary of clustering results."""
        if not self.results:
            print("⚠️ No clustering results. Run a clustering method first.")
            return
        
        print("\n" + "="*80)
        print("CLUSTERING RESULTS SUMMARY")
        print("="*80)
        
        for method, info in self.results.items():
            print(f"\n{info['method']}:")
            print(f"  Number of clusters: {info['n_clusters']}")
            for key, value in info.items():
                if key not in ['method', 'n_clusters', 'centroid_counts']:
                    print(f"  {key}: {value}")
        
        print("\n" + "="*80 + "\n")


if __name__ == '__main__':
    # Example usage
    np.random.seed(42)
    
    # Create synthetic data
    X = np.random.randn(1000, 10)
    
    # Create pipeline
    pipeline = ClusteringPipeline(X)
    
    # Find optimal clusters
    opt_k_elbow, inertias = pipeline.find_optimal_clusters_elbow(max_clusters=10)
    opt_k_silhouette, silhouette_scores = pipeline.find_optimal_clusters_silhouette(max_clusters=10)
    
    # Run clustering methods
    labels_kmeans, info_kmeans = pipeline.kmeans(n_clusters=opt_k_silhouette)
    labels_agg, info_agg = pipeline.agglomerative(n_clusters=opt_k_silhouette)
    labels_dbscan, info_dbscan = pipeline.dbscan(eps=1.0, min_samples=5)
    
    # Print summary
    pipeline.summary()
