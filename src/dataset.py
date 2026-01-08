"""
Dataset loading and preprocessing module for VAE-based music clustering.

Provides utilities to load the hybrid English-Bangla music dataset,
normalize features, and create train/test splits.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional


class MusicDataset:
    """Load and preprocess hybrid language music dataset."""
    
    def __init__(self, dataset_path: str = '../data/hybrid/hybrid_dataset.csv'):
        """
        Initialize dataset loader.
        
        Args:
            dataset_path: Path to hybrid_dataset.csv
        """
        self.dataset_path = Path(dataset_path)
        self.df = None
        self.audio_features = None
        self.scaler = StandardScaler()
        self.X_scaled = None
        
    def load(self) -> pd.DataFrame:
        """Load hybrid dataset from CSV."""
        self.df = pd.read_csv(self.dataset_path)
        print(f"✅ Loaded {len(self.df)} samples with {len(self.df.columns)} features")
        return self.df
    
    def get_audio_features(self) -> np.ndarray:
        """
        Extract audio features (24-dimensional).
        
        Returns:
            numpy array of shape (n_samples, 24)
        """
        if self.df is None:
            self.load()
        
        # Audio feature columns
        feature_cols = ['tempo', 'duration', 'loudness', 'key', 'mode', 'time_signature']
        feature_cols += [col for col in self.df.columns if col.startswith('timbre_')]
        
        self.audio_features = self.df[feature_cols].values.astype(np.float32)
        print(f"✅ Extracted {self.audio_features.shape[1]} audio features")
        return self.audio_features
    
    def normalize_features(self, features: Optional[np.ndarray] = None) -> np.ndarray:
        """
        Normalize audio features using StandardScaler.
        
        Args:
            features: Features to normalize. If None, uses get_audio_features()
            
        Returns:
            Normalized features of same shape
        """
        if features is None:
            features = self.get_audio_features()
        
        self.X_scaled = self.scaler.fit_transform(features)
        print(f"✅ Normalized features: mean={self.X_scaled.mean():.4f}, std={self.X_scaled.std():.4f}")
        return self.X_scaled
    
    def get_metadata(self) -> pd.DataFrame:
        """Get metadata columns (track_id, title, artist, language, has_lyrics, word_counts)."""
        if self.df is None:
            self.load()
        
        metadata_cols = ['track_id', 'title', 'artist', 'language', 'has_lyrics', 'word_counts']
        return self.df[metadata_cols].copy()
    
    def get_language_labels(self) -> np.ndarray:
        """Get language labels (0=English, 1=Bangla)."""
        if self.df is None:
            self.load()
        
        language_map = {'English': 0, 'Bangla': 1}
        return self.df['language'].map(language_map).values
    
    def get_lyrics_mask(self) -> np.ndarray:
        """Get boolean mask indicating songs with lyrics."""
        if self.df is None:
            self.load()
        
        return self.df['has_lyrics'].values.astype(bool)
    
    def train_test_split(self, test_size: float = 0.2, 
                        random_state: int = 42) -> Tuple[np.ndarray, np.ndarray, 
                                                         np.ndarray, np.ndarray]:
        """
        Split data into train and test sets.
        
        Args:
            test_size: Fraction of data for testing
            random_state: Random seed
            
        Returns:
            (X_train, X_test, indices_train, indices_test)
        """
        if self.X_scaled is None:
            self.normalize_features()
        
        indices = np.arange(len(self.X_scaled))
        X_train, X_test, idx_train, idx_test = train_test_split(
            self.X_scaled, indices, test_size=test_size, random_state=random_state
        )
        
        print(f"✅ Train/Test split: {len(X_train)} / {len(X_test)}")
        return X_train, X_test, idx_train, idx_test
    
    @property
    def n_samples(self) -> int:
        """Number of samples in dataset."""
        if self.df is None:
            self.load()
        return len(self.df)
    
    @property
    def n_features(self) -> int:
        """Number of audio features (24)."""
        return 30
    
    def summary(self):
        """Print dataset summary."""
        if self.df is None:
            self.load()
        
        print("\n" + "="*80)
        print("DATASET SUMMARY")
        print("="*80)
        print(f"Total Samples: {len(self.df)}")
        print(f"Audio Features: {self.n_features}")
        print(f"\nLanguage Distribution:")
        print(self.df['language'].value_counts())
        print(f"\nLyrics Availability:")
        print(self.df.groupby('language')['has_lyrics'].agg(['sum', 'count']))
        print("="*80 + "\n")
    
    def load_text_embeddings(self, embeddings_path: str = 'data/embeddings/text_embeddings.npy') -> np.ndarray:
        """
        Load precomputed text embeddings.
        
        Args:
            embeddings_path: Path to text_embeddings.npy
            
        Returns:
            numpy array of shape (n_samples, embedding_dim)
        """
        try:
            embeddings = np.load(embeddings_path)
            print(f"✅ Loaded text embeddings: {embeddings.shape}")
            return embeddings
        except FileNotFoundError:
            print(f"❌ Embeddings file not found: {embeddings_path}")
            print("Run: python scripts/compute_text_embeddings.py")
            return None


if __name__ == '__main__':
    # Example usage
    dataset = MusicDataset()
    dataset.load()
    dataset.get_audio_features()
    dataset.normalize_features()
    dataset.summary()
    
    X_train, X_test, idx_train, idx_test = dataset.train_test_split()
    print(f"Training features shape: {X_train.shape}")
    print(f"Testing features shape: {X_test.shape}")
