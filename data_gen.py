import numpy as np
import cv2
import os

class PhysicsDataGenerator:
    """
    Generates synthetic datasets of Newtonian mechanics (bouncing balls)
    to train the NeuroKinematics model.
    """
    def __init__(self, img_size=64, num_samples=2000):
        self.img_size = img_size
        self.num_samples = num_samples
        
    def generate(self):
        print(f"Generating {self.num_samples} physics samples...")
        data = []
        
        for _ in range(self.num_samples):
            # Canvas
            img_t0 = np.zeros((self.img_size, self.img_size, 1), dtype=np.float32)
            
            # Physics Properties
            radius = 3
            x = np.random.randint(10, self.img_size-10)
            y = np.random.randint(10, self.img_size-10)
            vx = np.random.randint(-3, 4)
            vy = np.random.randint(-3, 4)
            
            # Render T0 (Current State)
            cv2.circle(img_t0, (x, y), radius, (1.0), -1)
            
            # Calculate T1 (Future State) for Loss Calculation
            next_x = x + vx
            next_y = y + vy
            
            # Boundary Clamping
            next_x = max(radius, min(self.img_size-radius, next_x))
            next_y = max(radius, min(self.img_size-radius, next_y))
            
            # Normalized Labels
            label_state = np.array([
                x / self.img_size, 
                y / self.img_size, 
                vx / 10.0, 
                vy / 10.0
            ], dtype=np.float32)
            
            label_next_pos = np.array([
                next_x / self.img_size,
                next_y / self.img_size
            ], dtype=np.float32)

            data.append((img_t0, label_state, label_next_pos))
            
        return data

if __name__ == "__main__":
    gen = PhysicsDataGenerator()
    gen.generate()