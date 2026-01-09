import torch
import numpy as np
from torch.utils.data import DataLoader
from model import PCNS_Net
from data_gen import PhysicsDataGenerator
from train import PhysicsDataset

def evaluate():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("NeuroKinematics Evaluation Protocol Started...")
    
    # Generate UNSEEN test data
    gen = PhysicsDataGenerator(num_samples=500)
    dataloader = DataLoader(PhysicsDataset(gen.generate()), batch_size=500)
    
    model = PCNS_Net().to(device)
    try:
        model.load_state_dict(torch.load("neurokinematics_model.pth", map_location=device))
        model.eval()
    except:
        print("Model file not found. Run train.py first.")
        return

    with torch.no_grad():
        for imgs, targets, _ in dataloader:
            imgs = imgs.to(device)
            targets = targets.cpu().numpy()
            preds = model(imgs).cpu().numpy()
            break 
            
    # Denormalize Metrics
    true_pos = targets[:, :2] * 64
    pred_pos = preds[:, :2] * 64
    true_vel = targets[:, 2:] * 10
    pred_vel = preds[:, 2:] * 10
    
    pos_error = np.sqrt(np.sum((true_pos - pred_pos)**2, axis=1))
    vel_error = np.sqrt(np.sum((true_vel - pred_vel)**2, axis=1))
    
    print("-" * 40)
    print("BENCHMARK RESULTS (N=500)")
    print("-" * 40)
    print(f"Position Error (Mean): {np.mean(pos_error):.4f} px")
    print(f"Velocity Error (Mean): {np.mean(vel_error):.4f} units")
    print("-" * 40)
    
    if np.mean(pos_error) < 2.0:
        print("STATUS: OPTIMAL ACCURACY ✅")
    else:
        print("STATUS: OPTIMIZATION REQUIRED ⚠️")

if __name__ == "__main__":
    evaluate()