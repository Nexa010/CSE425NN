"""
VAE implementations for music clustering project.
Includes: Basic VAE (Easy), Beta-VAE, and CVAE (Hard).
"""

import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
from typing import Tuple

from src.dataset import MusicDataset


class VAE(nn.Module):
    """Basic Variational Autoencoder (Easy Task)."""
    
    def __init__(self, input_dim: int = 30, latent_dim: int = 16, 
                 hidden_dims: Tuple[int, ...] = (128, 64)):
        super(VAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim

        # Encoder
        enc_layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev_dim, h))
            enc_layers.append(nn.ReLU())
            enc_layers.append(nn.BatchNorm1d(h))
            enc_layers.append(nn.Dropout(0.2))
            prev_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

        # Decoder
        dec_layers = []
        prev_dim = latent_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev_dim, h))
            dec_layers.append(nn.ReLU())
            dec_layers.append(nn.BatchNorm1d(h))
            dec_layers.append(nn.Dropout(0.2))
            prev_dim = h
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    def encode(self, x):
        """Get latent representation (mu) for clustering."""
        h = self.encoder(x)
        mu = self.fc_mu(h)
        return mu


class BetaVAE(VAE):
    """
    Beta-VAE for disentangled representations (Hard Task).
    Uses weighted KL divergence: beta > 1 encourages disentanglement.
    """
    def __init__(self, input_dim: int = 30, latent_dim: int = 16, 
                 hidden_dims: Tuple[int, ...] = (128, 64), beta: float = 4.0):
        super().__init__(input_dim, latent_dim, hidden_dims)
        self.beta = beta
        print(f"✅ Beta-VAE initialized with β={beta}")


class CVAE(nn.Module):
    """
    Conditional VAE for Hard Task.
    Conditions on language labels (English=0, Bangla=1).
    """
    def __init__(self, input_dim: int = 30, latent_dim: int = 16,
                 hidden_dims: Tuple[int, ...] = (128, 64), n_conditions: int = 2):
        super(CVAE, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_conditions = n_conditions
        
        # Encoder: input + one-hot condition
        enc_input_dim = input_dim + n_conditions
        enc_layers = []
        prev_dim = enc_input_dim
        for h in hidden_dims:
            enc_layers.append(nn.Linear(prev_dim, h))
            enc_layers.append(nn.ReLU())
            enc_layers.append(nn.BatchNorm1d(h))
            enc_layers.append(nn.Dropout(0.2))
            prev_dim = h
        self.encoder = nn.Sequential(*enc_layers)
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)
        
        # Decoder: latent + one-hot condition
        dec_input_dim = latent_dim + n_conditions
        dec_layers = []
        prev_dim = dec_input_dim
        for h in reversed(hidden_dims):
            dec_layers.append(nn.Linear(prev_dim, h))
            dec_layers.append(nn.ReLU())
            dec_layers.append(nn.BatchNorm1d(h))
            dec_layers.append(nn.Dropout(0.2))
            prev_dim = h
        dec_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*dec_layers)
        
        print(f"✅ CVAE initialized with {n_conditions} condition classes")
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x, c):
        """
        Forward pass with conditioning.
        
        Args:
            x: Input (batch_size, input_dim)
            c: Condition labels (batch_size,) - integers
        """
        # One-hot encode condition
        c_onehot = F.one_hot(c.long(), num_classes=self.n_conditions).float()
        
        # Encode
        xc = torch.cat([x, c_onehot], dim=1)
        h = self.encoder(xc)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        
        # Decode
        zc = torch.cat([z, c_onehot], dim=1)
        recon = self.decoder(zc)
        
        return recon, mu, logvar
    
    def encode(self, x, c):
        """Get latent representation for clustering."""
        c_onehot = F.one_hot(c.long(), num_classes=self.n_conditions).float()
        xc = torch.cat([x, c_onehot], dim=1)
        h = self.encoder(xc)
        return self.fc_mu(h)


def loss_function(recon_x, x, mu, logvar, beta=1.0):
    """
    VAE loss function.
    
    Args:
        recon_x: Reconstructed input
        x: Original input
        mu: Latent mean
        logvar: Latent log variance
        beta: Weight for KL term (1.0 for standard VAE, >1 for Beta-VAE)
    
    Returns:
        (total_loss, recon_loss, kld_loss)
    """
    recon_loss = nn.functional.mse_loss(recon_x, x, reduction='mean')
    kld = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total_loss = recon_loss + beta * kld
    return total_loss, recon_loss.detach().item(), kld.detach().item()


def train_vae(model, dataloader, device, epochs=20, lr=1e-3, beta=1.0, is_cvae=False):
    """
    Train VAE model.
    
    Args:
        model: VAE, BetaVAE, or CVAE model
        dataloader: Training dataloader
        device: cuda or cpu
        epochs: Number of training epochs
        lr: Learning rate
        beta: Beta parameter for Beta-VAE
        is_cvae: True if training CVAE (needs labels)
    """
    optimizer = optim.Adam(model.parameters(), lr=lr)
    model.train()
    
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_recon = 0.0
        total_kld = 0.0
        
        for batch_data in dataloader:
            if is_cvae:
                x, labels = batch_data
                x = x.to(device)
                labels = labels.to(device)
                
                optimizer.zero_grad()
                recon, mu, logvar = model(x, labels)
                loss, recon_l, kld_l = loss_function(recon, x, mu, logvar, beta)
            else:
                x = batch_data[0].to(device)
                
                optimizer.zero_grad()
                recon, mu, logvar = model(x)
                loss, recon_l, kld_l = loss_function(recon, x, mu, logvar, beta)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * x.size(0)
            total_recon += recon_l * x.size(0)
            total_kld += kld_l * x.size(0)
        
        n = len(dataloader.dataset)
        if epoch % 5 == 0 or epoch == 1:
            print(f"Epoch {epoch:3d}/{epochs} - Loss: {total_loss/n:.6f}, "
                  f"Recon: {total_recon/n:.6f}, KLD: {total_kld/n:.6f}")
    
    return model


if __name__ == '__main__':
    # Quick verification run
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    ds = MusicDataset(dataset_path=os.path.join('data', 'hybrid', 'hybrid_dataset.csv'))
    df = ds.load()
    X = ds.get_audio_features()
    X = ds.normalize_features(X)

    # Use subset for quick test
    n_samples = min(2000, X.shape[0])
    X_small = X[:n_samples]

    X_tensor = torch.from_numpy(X_small).float()
    dataset = TensorDataset(X_tensor)
    loader = DataLoader(dataset, batch_size=128, shuffle=True)

    # Test Basic VAE
    print("\n=== Testing Basic VAE ===")
    model = VAE(input_dim=X.shape[1], latent_dim=16).to(device)
    model = train_vae(model, loader, device, epochs=3, lr=1e-3)

    # Save checkpoint
    os.makedirs('results', exist_ok=True)
    torch.save(model.state_dict(), 'results/vae_basic_checkpoint.pth')
    print(f"✅ Saved checkpoint to: results/vae_basic_checkpoint.pth")


# ============================================================================
# CONVOLUTIONAL VAE (Medium Task)
# ============================================================================

class Conv1DEncoder(nn.Module):
    """1D Convolutional encoder for audio features."""
    def __init__(self, in_channels=1, hidden_channels=32, latent_dim=16):
        super().__init__()
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.latent_dim = latent_dim
        
        # 1D Conv layers
        self.conv1 = nn.Conv1d(in_channels, hidden_channels, kernel_size=3, stride=2, padding=1)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        self.conv2 = nn.Conv1d(hidden_channels, hidden_channels*2, kernel_size=3, stride=2, padding=1)
        self.bn2 = nn.BatchNorm1d(hidden_channels*2)
        self.conv3 = nn.Conv1d(hidden_channels*2, hidden_channels*4, kernel_size=3, stride=2, padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_channels*4)
        
        # Flatten and project to latent
        self.fc_flatten = nn.Linear(hidden_channels*4 * 4, 256)
    
    def forward(self, x):
        # x shape: (B, 1, 30) for 30 audio features
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))
        x = x.reshape(x.size(0), -1)
        x = F.relu(self.fc_flatten(x))
        return x


class Conv1DDecoder(nn.Module):
    """1D Convolutional decoder for audio features."""
    def __init__(self, latent_dim=16, hidden_channels=32, output_size=30):
        super().__init__()
        self.latent_dim = latent_dim
        self.hidden_channels = hidden_channels
        self.output_size = output_size
        
        # Expand latent to conv shape
        self.fc_expand = nn.Linear(latent_dim, hidden_channels*4 * 4)
        
        # 1D ConvTranspose layers
        self.deconv3 = nn.ConvTranspose1d(hidden_channels*4, hidden_channels*2, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn3 = nn.BatchNorm1d(hidden_channels*2)
        self.deconv2 = nn.ConvTranspose1d(hidden_channels*2, hidden_channels, kernel_size=3, stride=2, padding=1, output_padding=1)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        self.deconv1 = nn.ConvTranspose1d(hidden_channels, 1, kernel_size=3, stride=2, padding=1, output_padding=1)
    
    def forward(self, z):
        # z shape: (B, latent_dim)
        x = F.relu(self.fc_expand(z))
        x = x.reshape(x.size(0), self.hidden_channels*4, 4)
        x = F.relu(self.bn3(self.deconv3(x)))
        x = F.relu(self.bn2(self.deconv2(x)))
        x = self.deconv1(x)
        x = x.squeeze(1)  # Remove channel dim
        return x


class ConvVAE(nn.Module):
    """Convolutional VAE for audio features (Medium Task)."""
    
    def __init__(self, input_size=30, latent_dim=16, hidden_channels=32):
        super().__init__()
        self.input_size = input_size
        self.latent_dim = latent_dim
        
        self.encoder = Conv1DEncoder(in_channels=1, hidden_channels=hidden_channels, latent_dim=latent_dim)
        self.fc_mu = nn.Linear(256, latent_dim)
        self.fc_logvar = nn.Linear(256, latent_dim)
        self.decoder = Conv1DDecoder(latent_dim=latent_dim, hidden_channels=hidden_channels, output_size=input_size)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
    
    def forward(self, x):
        # x shape: (B, 30) -> reshape to (B, 1, 30)
        x = x.unsqueeze(1)
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar
    
    def encode(self, x):
        """Get latent representation (mu) for clustering."""
        x = x.unsqueeze(1)
        h = self.encoder(x)
        mu = self.fc_mu(h)
        return mu


# ============================================================================
# 2D Convolutional VAE (spectrogram / MFCC input)
# ============================================================================
class Conv2DEncoder(nn.Module):
    """2D convolutional encoder for spectrogram inputs."""
    def __init__(self, in_channels=1, base_channels=32, input_size=(128, 128)):
        super().__init__()
        self.in_channels = in_channels
        self.base_channels = base_channels
        self.input_size = input_size

        self.conv1 = nn.Conv2d(in_channels, base_channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.conv2 = nn.Conv2d(base_channels, base_channels*2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(base_channels*2)
        self.pool = nn.MaxPool2d(2)

        # Compute flattened dimension after two poolings
        h, w = input_size
        h2, w2 = h // 4, w // 4
        self.flatten_dim = (base_channels*2) * h2 * w2
        self.fc = nn.Linear(self.flatten_dim, 512)

    def forward(self, x):
        # x: (B, C=1, H, W)
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.pool(x)
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))
        return x


class Conv2DDecoder(nn.Module):
    """2D convolutional decoder for spectrogram inputs."""
    def __init__(self, latent_dim=16, base_channels=32, output_size=(128,128)):
        super().__init__()
        self.latent_dim = latent_dim
        self.base_channels = base_channels
        self.output_size = output_size

        h, w = output_size
        h2, w2 = h // 4, w // 4
        self.expand_dim = (base_channels*2) * h2 * w2
        self.fc = nn.Linear(latent_dim, self.expand_dim)

        self.deconv1 = nn.ConvTranspose2d(base_channels*2, base_channels, kernel_size=4, stride=2, padding=1)
        self.bn1 = nn.BatchNorm2d(base_channels)
        self.deconv2 = nn.ConvTranspose2d(base_channels, 1, kernel_size=4, stride=2, padding=1)

    def forward(self, z):
        x = F.relu(self.fc(z))
        # reshape to (B, base_channels*2, h2, w2)
        h, w = self.output_size
        h2, w2 = h // 4, w // 4
        x = x.view(x.size(0), self.base_channels*2, h2, w2)
        x = F.relu(self.bn1(self.deconv1(x)))
        x = self.deconv2(x)
        return x


class Conv2DVAE(nn.Module):
    """2D Convolutional VAE for spectrogram inputs."""
    def __init__(self, input_size=(128,128), latent_dim=64, base_channels=32):
        super().__init__()
        self.input_size = input_size
        self.latent_dim = latent_dim
        self.base_channels = base_channels

        self.encoder = Conv2DEncoder(in_channels=1, base_channels=base_channels, input_size=input_size)
        self.fc_mu = nn.Linear(512, latent_dim)
        self.fc_logvar = nn.Linear(512, latent_dim)

        self.decoder = Conv2DDecoder(latent_dim=latent_dim, base_channels=base_channels, output_size=input_size)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # x: (B, H, W) or (B, 1, H, W)
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)
        recon = self.decoder(z)
        return recon, mu, logvar

    def encode(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(1)
        h = self.encoder(x)
        mu = self.fc_mu(h)
        return mu
