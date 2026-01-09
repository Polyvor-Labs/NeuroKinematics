import cv2
import torch
import numpy as np
import os
from collections import deque
from model import PCNS_Net

# --- PHYSICS ENGINE MODULE ---
class PhysicsEngine:
    def __init__(self):
        self.history = deque(maxlen=10) # Temporal Buffer

    def update(self, x, y):
        self.history.append((x, y))

    def get_velocity(self):
        """
        Calculates derivative of position over time (velocity)
        using a sliding window average for stability.
        """
        if len(self.history) < 5:
            return 0.0

        p_now = self.history[-1]
        p_old = self.history[-5]

        vx = (p_now[0] - p_old[0]) / 5.0
        vy = (p_now[1] - p_old[1]) / 5.0
        
        return np.sqrt(vx**2 + vy**2)

def nothing(x):
    pass

# --- MAIN RUNNER ---
class NeuroKinematicsRunner:
    def __init__(self, input_path, output_path, model_path='neurokinematics_model.pth'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"🚀 NeuroKinematics Engine Initialized")
        print(f"🎬 Input Source: {input_path}")
        
        # Load Model
        self.model = PCNS_Net().to(self.device)
        try:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
            self.model.eval()
        except FileNotFoundError:
            print("❌ Error: Model file not found. Please run train.py.")
            exit()
            
        # Setup Video
        self.cap = cv2.VideoCapture(input_path)
        if not self.cap.isOpened():
            print("❌ Error: Could not open input.")
            exit()

        self.fps = int(self.cap.get(cv2.CAP_PROP_FPS))
        if self.fps == 0: self.fps = 30
        self.out_w, self.out_h = 800, 600
        
        # Setup Writer
        fourcc = cv2.VideoWriter_fourcc(*'MJPG') 
        self.writer = cv2.VideoWriter(output_path, fourcc, self.fps, (self.out_w, self.out_h))
        
        self.physics = PhysicsEngine()
        
        # UI Tuner
        cv2.namedWindow("Neuro Tuner")
        cv2.createTrackbar("Sensitivity", "Neuro Tuner", 30, 80, nothing) 
        cv2.createTrackbar("Min Radius", "Neuro Tuner", 20, 100, nothing)
        cv2.createTrackbar("Max Radius", "Neuro Tuner", 100, 300, nothing)

    def get_geometric_mask(self, frame):
        """
        Performs geometric abstraction using Hough Circle Transform.
        Returns a binary mask for the Neural Network.
        """
        display_frame = cv2.resize(frame, (self.out_w, self.out_h))
        gray = cv2.cvtColor(display_frame, cv2.COLOR_BGR2GRAY)
        gray_blurred = cv2.medianBlur(gray, 5)
        
        # Tuner Params
        sens = cv2.getTrackbarPos("Sensitivity", "Neuro Tuner")
        min_r = cv2.getTrackbarPos("Min Radius", "Neuro Tuner")
        max_r = cv2.getTrackbarPos("Max Radius", "Neuro Tuner")
        if sens < 10: sens = 10
        
        circles = cv2.HoughCircles(gray_blurred, cv2.HOUGH_GRADIENT, dp=1.2, minDist=100,
                                   param1=50, param2=sens, minRadius=min_r, maxRadius=max_r)
        
        mask_for_ai = np.zeros_like(gray)
        found = False
        center = None
        radius = 0
        
        if circles is not None:
            found = True
            circles = np.round(circles[0, :]).astype("int")
            largest = sorted(circles, key=lambda x: x[2], reverse=True)[0]
            (x, y, r) = largest
            center = (x, y)
            radius = r
            
            # Generate Synthetic Stimulus for AI
            cv2.circle(mask_for_ai, (x, y), r, (255), -1)
            
        return mask_for_ai, display_frame, found, center, radius

    def run(self):
        print("\n=== SYSTEM ONLINE ===")
        print("Press 'R' to Start/Restart Recording.")
        print("Press 'Q' to Quit.\n")
        
        recording = False
        
        while True:
            ret, frame = self.cap.read()
            if not ret:
                if recording: break
                else:
                    self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    self.physics.history.clear()
                    continue

            mask, hud, found, center, radius = self.get_geometric_mask(frame)
            
            if found:
                self.physics.update(center[0], center[1])
                speed = self.physics.get_velocity()
                
                # --- VISUALIZATION LAYER ---
                # 1. Object Marker
                cv2.circle(hud, center, radius, (0, 255, 0), 2)
                cv2.circle(hud, center, 4, (0, 0, 255), -1)
                
                # 2. Ghost Trail (Motion History)
                if len(self.physics.history) > 1:
                    for i in range(1, len(self.physics.history)):
                        pt1 = self.physics.history[i-1]
                        pt2 = self.physics.history[i]
                        thickness = int(i * 0.8) + 1
                        cv2.line(hud, pt1, pt2, (0, 255, 0), thickness)

                # 3. Telemetry
                cv2.putText(hud, f"VELOCITY: {speed:.1f}", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            else:
                cv2.putText(hud, "ACQUIRING TARGET...", (20, 50), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                if len(self.physics.history) > 0: self.physics.history.clear()

            if recording:
                self.writer.write(hud)
                cv2.circle(hud, (750, 50), 10, (0, 0, 255), -1)

            cv2.imshow("NeuroKinematics View", hud)
            cv2.imshow("Neuro Tuner", np.zeros((1, 300), dtype=np.uint8))

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'): break
            elif key == ord('r'):
                print("🎥 Recording Sequence Started...")
                recording = True
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.physics.history.clear()

        self.cap.release()
        self.writer.release()
        cv2.destroyAllWindows()
        print(f"✅ Output Saved: {output_path}")

if __name__ == "__main__":
    # CHANGE THIS TO YOUR VIDEO FILE
    input_file = "video.mp4"
    output_file = "neurokinematics_result.avi"
    
    if os.path.exists(input_file):
        app = NeuroKinematicsRunner(input_file, output_file)
        app.run()
    else:
        print(f"❌ Input file '{input_file}' not found.")