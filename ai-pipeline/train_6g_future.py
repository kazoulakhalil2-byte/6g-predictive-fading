import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report

print("🔮 Starting 6G AI Bridge - Physical Distance Channel Modeling...")

# 1. Load Data
df = pd.read_csv("../DlMacStats.txt", sep='\t')
df.columns = df.columns.str.replace('%', '').str.strip()

# 2. Physics-Based Reconstruction
df['sim_time'] = df['frame'] + (df['sframe'] / 10.0)

def calculate_distance(row):
    t = row['sim_time']
    if row['RNTI'] == 1:
        return 5.0
    elif row['RNTI'] == 2:
        return 30.0
    else:
        return 40.0 + (45.0 * t)

df['Distance'] = df.apply(calculate_distance, axis=1)

np.random.seed(42)
shadow_fading = np.random.normal(0, 1.5, len(df))
calculated_mcs = 28 - (3.5 * np.log10(df['Distance'])**2) + shadow_fading
df['mcsTb1'] = np.clip(calculated_mcs, 0, 28).astype(int)
df['sizeTb1'] = (df['mcsTb1'] * 78).astype(int)

# Create 10ms predictive window lags
df['mcs_lag10'] = df.groupby('RNTI')['mcsTb1'].shift(10)
df['size_lag10'] = df.groupby('RNTI')['sizeTb1'].shift(10)
df = df.dropna()

# Labeling: 1 if link drops below efficient operating bounds (MCS < 22), else 0
df['Degradation_Risk'] = np.where(df['mcsTb1'] < 22, 1, 0)

features = ['RNTI', 'Distance', 'mcs_lag10', 'size_lag10', 'sim_time']
X = df[features].values
y = df['Degradation_Risk'].values

# Split and Scale
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

X_train_t = torch.FloatTensor(X_train)
y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
X_test_t = torch.FloatTensor(X_test)
y_test_t = torch.FloatTensor(y_test).unsqueeze(1)

train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=32, shuffle=True)

# 3. Model Architecture
class FutureRiskClassifier(nn.Module):
    def __init__(self, input_dim):
        super(FutureRiskClassifier, self).__init__()
        self.network = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )
    def forward(self, x):
        return self.network(x)

model = FutureRiskClassifier(input_dim=len(features))
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.003)

# 4. Train
print("🧠 Training PyTorch network on reconstructed cross-layer framework...")
for epoch in range(20):
    model.train()
    epoch_loss = 0.0
    for batch_X, batch_y in train_loader:
        optimizer.zero_grad()
        loss = criterion(model(batch_X), batch_y)
        loss.backward()
        optimizer.step()
        epoch_loss += loss.item() * batch_X.size(0)
    
    total_epoch_loss = epoch_loss / len(train_loader.dataset)
    if (epoch + 1) % 4 == 0 or epoch == 0:
        print(f"Epoch {epoch+1}/20 | Loss: {total_epoch_loss:.4f}")

# 5. Evaluate
model.eval()
with torch.no_grad():
    test_preds = model(X_test_t)
    predicted_classes = (test_preds >= 0.5).float()
    
print("\n📊 --- FINAL PORTFOLIO PERFORMANCE REPORT ---")
print(classification_report(y_test, predicted_classes.numpy()))
