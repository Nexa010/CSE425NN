import torch
import torch.nn as nn

class Autoencoder(nn.Module):
    """Standard Autoencoder (non-variational)"""
    def __init__(self, input_dim=30, latent_dim=16, hidden_dims=(256, 128)):
        super(Autoencoder, self).__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        
        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        encoder_layers.append(nn.Linear(prev_dim, latent_dim))
        self.encoder = nn.Sequential(*encoder_layers)
        
        # Decoder
        decoder_layers = []
        prev_dim = latent_dim
        for h_dim in reversed(hidden_dims):
            decoder_layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(0.2)
            ])
            prev_dim = h_dim
        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)
    
    def encode(self, x):
        return self.encoder(x)
    
    def decode(self, z):
        return self.decoder(z)
    
    def forward(self, x):
        z = self.encode(x)
        recon = self.decode(z)
        return recon, z

def train_autoencoder(model, dataloader, device, epochs=40, lr=1e-3):
    """Train standard autoencoder"""
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()
    
    for epoch in range(1, epochs + 1):
        total_loss = 0
        n = 0
        
        for batch in dataloader:
            if isinstance(batch, list):
                x = batch[0]
            else:
                x = batch[0] if isinstance(batch, tuple) else batch
            
            x = x.to(device)
            
            # Forward
            recon, z = model(x)
            loss = criterion(recon, x)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            n += 1
        
        print(f"Epoch {epoch:3d}/{epochs} - Loss: {total_loss/n:.6f}")
    
    return model
