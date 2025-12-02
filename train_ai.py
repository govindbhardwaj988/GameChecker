import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib

print("🤖 Initializing AI Pipeline...")

# 1. GENERATE SYNTHETIC TRAINING DATA
# We simulate 5,000 different PC builds playing different games
# Features: [GPU_Score, CPU_Score, Game_Req_GPU, Game_Req_CPU]
# Target: FPS

n_samples = 5000
np.random.seed(42)

# Random Hardware Scores (1,000 to 40,000)
user_gpu = np.random.randint(2000, 45000, n_samples)
user_cpu = np.random.randint(2000, 45000, n_samples)

# Random Game Requirements
game_req_gpu = np.random.randint(2000, 20000, n_samples)
game_req_cpu = np.random.randint(2000, 15000, n_samples)

# REAL PHYSICS SIMULATION (The "Truth" the AI must learn)
# Logic: Base 60 FPS * (User / Req). 
# But we add "Noise" to make it realistic (drivers, heat, background apps)
base_fps = 60 * (user_gpu / game_req_gpu)

# Apply CPU Bottleneck: If User CPU < Game CPU, FPS drops hard
bottleneck_factor = np.where(user_cpu < game_req_cpu, 0.6, 1.0)

# Final Simulated FPS (with some random variance +/- 10%)
y_fps = base_fps * bottleneck_factor * np.random.uniform(0.9, 1.1, n_samples)
y_fps = np.clip(y_fps, 0, 300) # Cap at 300 FPS

# Create DataFrame
X = pd.DataFrame({
    'User_GPU': user_gpu,
    'User_CPU': user_cpu,
    'Game_Req_GPU': game_req_gpu,
    'Game_Req_CPU': game_req_cpu
})

# 2. BUILD THE PIPELINE
# Step A: Scaler (Normalize numbers so big numbers don't confuse the AI)
# Step B: Regressor (The Brain - Random Forest)
ai_pipeline = Pipeline([
    ('scaler', StandardScaler()),
    ('model', RandomForestRegressor(n_estimators=50, random_state=42))
])

# 3. TRAIN THE MODEL
print(f"Training on {n_samples} simulated scenarios...")
X_train, X_test, y_train, y_test = train_test_split(X, y_fps, test_size=0.2)
ai_pipeline.fit(X_train, y_train)

# 4. EVALUATE
score = ai_pipeline.score(X_test, y_test)
print(f"✅ Model Trained! Accuracy (R² Score): {score:.2f}")

# 5. SAVE THE BRAIN
joblib.dump(ai_pipeline, 'fps_ai_model.pkl')
print("💾 Model saved to 'fps_ai_model.pkl'")