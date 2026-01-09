import torch
import torch.nn as nn
import torch.nn.functional as F

class PCNS_Net(nn.Module):
    """
    PCNS-Net (Physics-Causal Neuro-Symbolic Network).
    A lightweight CNN designed to infer physical state vectors (x, y, vx, vy)
    from binary geometric masks.
    """
    def __init__(self):
        super(PCNS_Net, self).__init__()
        
        # --- Vision Encoder ---
        # Input: 1 channel (grayscale mask), 64x64 resolution
        self.conv1 = nn.Conv2d(1, 16, 3, 1, 1)
        self.conv2 = nn.Conv2d(16, 32, 3, 1, 1)
        self.conv3 = nn.Conv2d(32, 64, 3, 1, 1)
        self.pool = nn.MaxPool2d(2, 2)
        
        # Flatten: 64x64 -> 32 -> 16 -> 8
        self.flatten_dim = 64 * 8 * 8 
        
        # --- State Regressor ---
        self.fc1 = nn.Linear(self.flatten_dim, 128)
        
        # Output Head: [Position_X, Position_Y, Velocity_X, Velocity_Y]
        self.physics_head = nn.Linear(128, 4)
        
    def forward(self, x):
        # Feature Extraction
        x = F.relu(self.pool(self.conv1(x)))
        x = F.relu(self.pool(self.conv2(x)))
        x = F.relu(self.pool(self.conv3(x)))
        
        x = x.view(-1, self.flatten_dim)
        
        # State Estimation
        features = F.relu(self.fc1(x))
        state_pred = self.physics_head(features)
        
        return state_pred