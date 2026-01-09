import torch
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from data_gen import PhysicsDataGenerator
from model import PCNS_Net

class PhysicsDataset(Dataset):
    def __init__(self, data_list):
        self.data = data_list
    def __len__(self):
        return len(self.data)
    def __getitem__(self, idx):
        img, label, next_pos = self.data[idx]
        return torch.from_numpy(img).permute(2, 0, 1), torch.from_numpy(label), torch.from_numpy(next_pos)

def physics_loss_function(pred_state, target_state, target_next_pos):
    """
    Physics-Informed Loss: Minimizes position error AND causal violation.
    """
    # 1. State Loss (Supervised)
    supervised_loss = F.mse_loss(pred_state, target_state)
    
    # 2. Causal Loss (Physics Consistency)
    # Does P_t + V_t = P_t+1?
    pred_px, pred_py = pred_state[:, 0], pred_state[:, 1]
    pred_vx, pred_vy = pred_state[:, 2], pred_state[:, 3]
    
    calc_next_pos = torch.stack([pred_px + pred_vx, pred_py + pred_vy], dim=1)
    consistency_loss = F.mse_loss(calc_next_pos, target_next_pos)
    
    return supervised_loss + (0.5 * consistency_loss)

def train():
    gen = PhysicsDataGenerator(num_samples=3000)
    dataset = PhysicsDataset(gen.generate())
    dataloader = DataLoader(dataset, batch_size=32, shuffle=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PCNS_Net().to(device)
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    print(f"Training NeuroKinematics on {device}...")
    
    for epoch in range(15):
        total_loss = 0
        for batch in dataloader:
            imgs, targets, targets_next = batch
            imgs, targets, targets_next = imgs.to(device), targets.to(device), targets_next.to(device)
            
            optimizer.zero_grad()
            preds = model(imgs)
            loss = physics_loss_function(preds, targets, targets_next)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        print(f"Epoch {epoch+1}/15 | Loss: {total_loss/len(dataloader):.5f}")

    torch.save(model.state_dict(), "neurokinematics_model.pth")
    print("Model saved: neurokinematics_model.pth")

if __name__ == "__main__":
    train()