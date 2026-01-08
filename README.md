# VAE-Based Unsupervised Music Clustering
## Hybrid Language Music Analysis (English + Bangla)

**Course:** Neural Networks  
**Project:** Variational Autoencoders for Unsupervised Clustering  
**Submission Due:** January 10, 2026  
**Status:**  Dataset Ready, Implementation in Progress

---

##  Project Overview

This project implements Variational Autoencoders (VAE) for unsupervised clustering of hybrid language music tracks (English songs from Million Song Dataset + Bangla songs from Kaggle). The goal is to extract meaningful latent representations from audio features and/or lyrics, then perform clustering and compare with baseline methods.

###  Key Features
- **Hybrid Dataset:** 12,000 songs (10,000 English + 2,000 Bangla)
- **Audio Features:** 24-dimensional (tempo, duration, loudness, key, mode, timbre)
- **Lyrics Coverage:** 4,350 songs with lyrics (36.3%)
- **Evaluation Metrics:** Silhouette, Calinski-Harabasz, Davies-Bouldin, ARI, NMI, Purity

---

##  Project Structure

```
425_project/
├── data/
│   ├── english/              # English songs (MSD)
│   │   ├── english_songs.csv
│   │   └── english_vocabulary.txt
│   ├── bangla/               # Bangla songs (Kaggle)
│   │   ├── BanglaSongLyrics.csv
│   │   └── bangla_vocabulary.txt
│   └── hybrid/               # Combined dataset
│       └── hybrid_dataset.csv (12,000 × 36 features)
├── notebooks/
│   ├── dataset_verification.ipynb    # Dataset inspection & validation
│   ├── vae_easy_task.ipynb           # Basic VAE + K-Means
│   ├── vae_medium_task.ipynb         # CNN VAE + multi-modal
│   └── vae_hard_task.ipynb           # CVAE/Beta-VAE + advanced
├── src/
│   ├── dataset.py            # Data loading and preprocessing
│   ├── vae.py                # VAE implementations
│   ├── clustering.py         # Clustering algorithms
│   └── evaluation.py         # Evaluation metrics
├── results/                  # Output visualizations & metrics
├── README.md                 # This file
└── requirements.txt          # Python dependencies
```

---

##  Getting Started

### Prerequisites
```bash
python 3.12+
pip install pandas numpy scikit-learn torch matplotlib seaborn
```

### Setup
1. Clone or navigate to project directory:
```bash
cd e:\425_project
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Verify dataset:
```bash
jupyter notebook notebooks/dataset_verification.ipynb
```

---

##  Dataset Summary

| Metric | Value |
|--------|-------|
| Total Samples | 12,000 songs |
| Audio Features | 24-dimensional |
| English Songs | 10,000 (83.3%) |
| Bangla Songs | 2,000 (16.7%) |
| Songs with Lyrics | 4,350 (36.3%) |
| Complete Samples | 12,000 (100%) |
| Train/Test Split | 80/20 |

### Audio Features (24-dimensional)
- **Temporal:** tempo, duration, time_signature
- **Amplitude:** loudness, mode
- **Harmonic:** key
- **Timbre:** 12-dim mean + 12-dim std (24 total)

---

## Implementation Tasks

### ✅ Completed

#### Project Setup
- [x] Data loading and preprocessing
- [x] Dataset verification and EDA
- [x] Project structure setup
- [x] Evaluation metrics module (Silhouette, ARI, NMI, Purity, Davies-Bouldin, Calinski-Harabasz)
- [x] Clustering algorithms module (K-Means, Hierarchical, Spectral, DBSCAN)

#### Easy Task (Complete) ✅
- [x] Basic VAE implementation
- [x] VAE + K-Means clustering
- [x] t-SNE and UMAP visualizations
- [x] Baseline comparison: PCA + K-Means
- [x] Silhouette Score and Calinski-Harabasz metrics

#### Medium Task (Complete) ✅
- [x] Convolutional VAE (ConvVAE) implementation
- [x] Dense VAE vs ConvVAE comparison
- [x] Hybrid feature representation (audio + lyrics metadata)
- [x] K-Means clustering on multiple architectures
- [x] Agglomerative Clustering (ward, complete, average linkages)
- [x] DBSCAN clustering
- [x] Silhouette Score, Davies-Bouldin Index, ARI evaluation
- [x] Cross-method comparison and analysis

#### Hard Task (Complete) ✅
- [x] Beta-VAE implementation (β=4)
- [x] Conditional VAE (CVAE) implementation
- [x] Multi-modal clustering (audio + lyrics metadata)
- [x] Comprehensive metrics (Silhouette, NMI, ARI, Purity)
- [x] Latent space visualizations (t-SNE and UMAP, colored by language)
- [x] Cluster distribution analysis over languages
- [x] VAE reconstruction examples (Basic VAE vs Beta-VAE)
- [x] Spectral clustering on Beta-VAE latent space
- [x] Direct spectral clustering on raw audio features
- [x] Comparison with PCA + K-Means, Autoencoder + K-Means
- [x] 14 methods comprehensive comparison table

#### Results & Documentation
- [x] Results CSV with all 14 methods
- [x] 4 publication-quality visualizations (t-SNE, UMAP, distributions, reconstructions)
- [x] Comprehensive comparison analysis
- [x] NeurIPS-format LaTeX report template setup
- [x] GitHub repository structure

###  Final Statistics
- **Total Methods Implemented:** 14
- **Total Visualizations:** 4 publication-quality figures
- **Models Trained:** 5 (Basic VAE, Beta-VAE, CVAE, ConvVAE, Autoencoder)
- **Clustering Algorithms:** 4 (K-Means, Hierarchical, Spectral, DBSCAN)
- **Evaluation Metrics:** 6 (Silhouette, Calinski-Harabasz, Davies-Bouldin, ARI, NMI, Purity)
- **Dataset Size:** 12,000 songs (10,000 English + 2,000 Bangla)
- **Best Method:** Beta-VAE + Hierarchical (Ward) - ARI: 0.9488, Purity: 0.9896

### 🎯 Key Findings
1. ✅ Beta-VAE dramatically outperforms Basic VAE (ARI: 0.90 vs 0.32)
2. ✅ VAE encoding is essential (Beta-VAE: 0.90 vs Raw features: -0.0007)
3. ✅ Hierarchical clustering (Ward) achieves best balance
4. ✅ Beta-VAE trades reconstruction quality for superior clustering
5. ✅ Hybrid features (audio + lyrics) showed mixed results
6. ✅ Visual analysis confirms near-perfect language separation in Beta-VAE

---

##  Task Levels & Grading

### Easy Task (20 marks)
- **Goal:** Basic VAE with K-Means clustering
- **Requirements:**
  - Implement VAE with Dense encoder/decoder
  - Extract latent representations (2D-10D)
  - Perform K-Means clustering on latent space
  - Visualize with t-SNE/UMAP
  - Compare with PCA + K-Means baseline
  - Compute Silhouette Score & Calinski-Harabasz Index
- **Timeline:** Week 1

### Medium Task (25 marks)
- **Goal:** Enhanced VAE with multi-modal fusion
- **Requirements:**
  - Implement CNN VAE for spectrogram/MFCC features
  - Fuse audio embeddings + lyrics embeddings
  - Experiment with K-Means, Agglomerative, DBSCAN
  - Compute Davies-Bouldin Index & Adjusted Rand Index
  - Analysis and comparison with Easy task
- **Timeline:** Week 1-2

### Hard Task (25 marks)
- **Goal:** Advanced architectures & disentangled representations
- **Requirements:**
  - Implement CVAE or Beta-VAE
  - Multi-modal clustering (audio + lyrics + genre/language)
  - Compute NMI & Cluster Purity
  - Extensive visualizations (latent space, reconstructions)
  - Compare with baselines: PCA, AE, spectral clustering
- **Timeline:** Week 2-3

### Other Components
- **Evaluation Metrics (10 marks):** Correct computation of all 6 metrics
- **Visualization (10 marks):** Clear latent space and cluster plots
- **Report Quality (10 marks):** NeurIPS-format PDF with methods, results, discussion
- **GitHub (10 marks):** Organized code, reproducibility, clear README

---

##  Usage Examples

### Load Dataset
```python
from src.dataset import MusicDataset

dataset = MusicDataset()
dataset.load()
X = dataset.get_audio_features()
X_normalized = dataset.normalize_features()
dataset.summary()
```

### Run Clustering
```python
from src.clustering import ClusteringPipeline
from src.evaluation import compute_all_metrics

pipeline = ClusteringPipeline(X_normalized)

# Find optimal clusters
opt_k, scores = pipeline.find_optimal_clusters_silhouette(max_clusters=10)

# Run K-Means
labels, info = pipeline.kmeans(n_clusters=opt_k)

# Evaluate
metrics = compute_all_metrics(X_normalized, labels)
```

### Evaluate Metrics
```python
from src.evaluation import print_metrics

metrics = compute_all_metrics(X_normalized, labels_pred, labels_true)
print_metrics(metrics, "K-Means Clustering")
```

---

##  Expected Results

### Baseline Metrics (PCA + K-Means)
- Silhouette Score: ~0.3-0.5
- Calinski-Harabasz: ~50-150

### Expected VAE Performance (Easy Task)
- Silhouette Score: ~0.4-0.6 (better than baseline)
- Calinski-Harabasz: ~100-300

### Expected Advanced VAE (Medium/Hard)
- Silhouette Score: ~0.5-0.7
- NMI: ~0.3-0.5
- Cluster Purity: ~0.6-0.8

---

##  Report Format

The final report will follow **NeurIPS 2024** format with sections:
1. **Abstract** (150-250 words)
2. **Introduction** (motivation and background)
3. **Related Work** (VAE, clustering, music analysis)
4. **Method** (VAE architecture, feature extraction, clustering)
5. **Experiments** (dataset, preprocessing, hyperparameters)
6. **Results** (metrics table, visualizations, comparisons)
7. **Discussion** (findings, limitations, interpretations)
8. **Conclusion** (summary, future work)
9. **References**

**Project Report:** [https://www.overleaf.com/latex/templates/neurips-2024/tpsbbrdqcmsh](https://www.overleaf.com/read/dzhwtkjpthmq#ce4e73)

---

##  References

### Datasets
- [Million Song Dataset](http://millionsongdataset.com/)
- [Bangla Song Lyrics (Kaggle)](https://www.kaggle.com/datasets/faiazrahman/bangla-song-lyrics)
- [MusiXmatch Lyrics](https://www.kaggle.com/datasets/PromptCloudHQ/lyrics-training-dataset)

### Methods
- Kingma & Welling (2014): Auto-Encoding Variational Bayes
- Rezende et al. (2014): Stochastic Backpropagation
- Larsen et al. (2016): The Variational Fair Autoencoder
- Louizos et al. (2016): The Variational Fair Autoencoder

### Tools
- PyTorch: Deep learning framework
- scikit-learn: Machine learning utilities
- librosa: Audio analysis
- matplotlib/seaborn: Visualization

---

##  Contact & Support

**Project Lead:** [Syeda Mahmuda, 22301142]  
**Course:** CSE425 Neural Networks, [Fall 2025]  
**Instructor:** [Moin Mostakim]

---

##  License

This project is for educational purposes. Dataset usage adheres to respective licenses:
- Million Song Dataset: Creative Commons
- Bangla Lyrics: Kaggle Community License

---

##  Last Updated
**January 08, 2026**

---


