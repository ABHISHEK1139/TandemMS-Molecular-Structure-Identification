"""Test JESTR Dual Encoder Architecture on GPU.
"""
import sys, torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from torch_geometric.data import Data, Batch
from torch_geometric.nn import GINConv, global_mean_pool, global_max_pool

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

class MoleculeGIN(nn.Module):
    def __init__(self, in_dim=9, hidden_dim=128, out_dim=256):
        super().__init__()
        self.node_embed = nn.Linear(in_dim, hidden_dim)
        
        # 3 GIN layers
        self.conv1 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv2 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        self.conv3 = GINConv(nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        ))
        
        self.head = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        
    def forward(self, x, edge_index, batch):
        h = F.relu(self.node_embed(x))
        h = F.relu(self.conv1(h, edge_index)) + h
        h = F.relu(self.conv2(h, edge_index)) + h
        h = F.relu(self.conv3(h, edge_index)) + h
        
        # Mean + Max readout
        h_mean = global_mean_pool(h, batch)
        h_max = global_max_pool(h, batch)
        h_pool = torch.cat([h_mean, h_max], dim=-1)
        
        z = self.head(h_pool)
        return F.normalize(z, p=2, dim=-1)

class SpectrumPeakTransformer(nn.Module):
    def __init__(self, in_dim=4, hidden_dim=128, out_dim=256, n_heads=4, n_layers=2):
        super().__init__()
        self.in_proj = nn.Linear(in_dim, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim, nhead=n_heads, dim_feedforward=hidden_dim * 2,
            batch_first=True, activation="gelu", dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim)
        )
        
    def forward(self, peaks, pad_mask=None):
        # peaks: (B, K, 4)
        # pad_mask: (B, K) True where padded
        h = F.gelu(self.in_proj(peaks))
        h = self.transformer(h, src_key_padding_mask=pad_mask)
        
        # Masked average pooling
        if pad_mask is not None:
            valid_mask = (~pad_mask).unsqueeze(-1).float()
            h_pool = (h * valid_mask).sum(dim=1) / torch.clamp(valid_mask.sum(dim=1), min=1.0)
        else:
            h_pool = h.mean(dim=1)
            
        z = self.head(h_pool)
        return F.normalize(z, p=2, dim=-1)

# Instantiate models
mol_net = MoleculeGIN().to(DEVICE)
spec_net = SpectrumPeakTransformer().to(DEVICE)

print(f"Device: {DEVICE}")
print(f"MoleculeGIN parameters: {sum(p.numel() for p in mol_net.parameters()):,}")
print(f"SpectrumPeakTransformer parameters: {sum(p.numel() for p in spec_net.parameters()):,}")

# Test forward pass with dummy batch
B = 16
K = 64
dummy_peaks = torch.randn(B, K, 4).to(DEVICE)
dummy_mask = (torch.rand(B, K) > 0.8).to(DEVICE)
# Ensure at least 1 peak valid
dummy_mask[:, 0] = False

# Dummy graphs
dummy_data_list = [
    Data(x=torch.randn(10, 9), edge_index=torch.randint(0, 10, (2, 20)))
    for _ in range(B)
]
batch_graphs = Batch.from_data_list(dummy_data_list).to(DEVICE)

# Forward
z_spec = spec_net(dummy_peaks, dummy_mask)
z_mol = mol_net(batch_graphs.x, batch_graphs.edge_index, batch_graphs.batch)

# Contrastive cosine similarity
tau = 0.07
sim_matrix = (z_spec @ z_mol.T) / tau
labels = torch.arange(B, device=DEVICE)
loss = 0.5 * (F.cross_entropy(sim_matrix, labels) + F.cross_entropy(sim_matrix.T, labels))

print(f"z_spec shape: {z_spec.shape}, norm: {torch.norm(z_spec[0]).item():.3f}")
print(f"z_mol shape: {z_mol.shape}, norm: {torch.norm(z_mol[0]).item():.3f}")
print(f"Contrastive Loss on dummy batch: {loss.item():.4f}")
