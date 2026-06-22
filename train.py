import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm
import warnings

warnings.filterwarnings('ignore')

# ==============================
# 1. CẤU HÌNH (CONFIG)
# ==============================
BASE_DIR = "/kaggle/input/datasets/payutch/fall-video-dataset"
CACHE_PATH = "/kaggle/working/cache.npz"

SEQUENCE_LENGTH = 30
STRIDE = 10
BATCH_SIZE = 128 
EPOCHS = 50 
LR = 1e-3

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("🚀 Đang sử dụng thiết bị:", device)

def load_csv_fast(path):
    try:
        df = pd.read_csv(path)
        data = df[["X", "Y", "Confidence"]].values
        if len(data) % 17 != 0 or len(data) == 0: return None
        return data.reshape(-1, 17, 3).astype(np.float32)
    except:
        return None

# ==============================
# 2. TRÍCH XUẤT ĐẶC TRƯNG (FEATURE TRACKER)
# ==============================
class PersonFeatureTracker:
    def __init__(self):
        self.prev_com_x, self.prev_com_y, self.prev_head_y = None, None, None
        self.prev_area, self.prev_bh = None, None
        self.prev_com_v_y, self.prev_head_v_y = 0, 0
        self.last_valid_feat = np.zeros(50, dtype=np.float32)

    def process_frame(self, kps):
        valid_mask = kps[:, 2] > 0.1
        valid_count = valid_mask.sum()
        avg_conf = kps[:, 2].mean()

        if valid_count < 5:
            return self.last_valid_feat

        pts = kps[valid_mask]
        
        min_x, min_y = pts[:, 0].min(), pts[:, 1].min()
        max_x, max_y = pts[:, 0].max(), pts[:, 1].max()
        bw = max_x - min_x + 1e-6
        bh = max_y - min_y + 1e-6
        diagonal = np.sqrt(bw**2 + bh**2) + 1e-6
        area = bw * bh

        com_x, com_y = pts[:, 0].mean(), pts[:, 1].mean()
        head_pts = kps[:5][kps[:5, 2] > 0.1]
        head_y = head_pts[:, 1].mean() if len(head_pts) > 0 else com_y
        feet_pts = kps[15:17][kps[15:17, 2] > 0.1]
        feet_y = feet_pts[:, 1].mean() if len(feet_pts) > 0 else com_y

        com_v_x = (com_x - self.prev_com_x) / (diagonal + bh*0.5) if self.prev_com_x is not None else 0
        com_v_y = (com_y - self.prev_com_y) / (diagonal + bh*0.5) if self.prev_com_y is not None else 0
        head_v_y = (head_y - self.prev_head_y) / (diagonal + bh*0.5) if self.prev_head_y is not None else 0

        com_a_y = com_v_y - self.prev_com_v_y
        head_a_y = head_v_y - self.prev_head_v_y
        
        height_delta = (bh - self.prev_bh) / (bh + 1e-6) if self.prev_bh is not None else 0

        neck_x, neck_y = (kps[5][0] + kps[6][0]) / 2, (kps[5][1] + kps[6][1]) / 2
        mid_hip_x, mid_hip_y = (kps[11][0] + kps[12][0]) / 2, (kps[11][1] + kps[12][1]) / 2
        spine_angle = np.arctan2(neck_y - mid_hip_y, neck_x - mid_hip_x)

        head_to_feet_dist = (feet_y - head_y) / diagonal 
        torso_angle = np.arctan2(kps[5][1] - kps[11][1], kps[5][0] - kps[11][0])
        aspect_ratio = bw / bh 
        area_norm = area / (diagonal**2)

        spread_x = pts[:, 0].std() / diagonal
        spread_y = pts[:, 1].std() / diagonal

        norm_kps = kps.copy()
        norm_kps[:, 0] = (norm_kps[:, 0] - com_x) / diagonal
        norm_kps[:, 1] = (norm_kps[:, 1] - com_y) / diagonal

        head_v_x = (neck_x - self.prev_com_x) / (diagonal + bh*0.5) if self.prev_com_x is not None else 0

        self.prev_com_x, self.prev_com_y, self.prev_head_y = com_x, com_y, head_y
        self.prev_area, self.prev_bh = area, bh
        self.prev_com_v_y, self.prev_head_v_y = com_v_y, head_v_y

        feat = np.concatenate([
            norm_kps[:, :2].flatten(), 
            [aspect_ratio, area_norm, com_v_x, com_v_y, head_v_x, head_v_y, 
             com_a_y, head_a_y, height_delta, head_to_feet_dist, torso_angle, 
             spine_angle, spread_x, spread_y, valid_count / 17.0, avg_conf]
        ])
        
        self.last_valid_feat = feat
        return feat

def create_sequences(features, label):
    X, y = [], []
    for i in range(0, len(features) - SEQUENCE_LENGTH + 1, STRIDE):
        X.append(features[i:i+SEQUENCE_LENGTH])
        y.append(label)
    return X, y

# ==============================
# ✨ DATA AUGMENTATION 
# ==============================
class FallDataset(TensorDataset):
    def __init__(self, x_tensor, y_tensor, augment=False):
        super().__init__(x_tensor, y_tensor)
        self.augment = augment

    def __getitem__(self, index):
        x = self.tensors[0][index]
        y = self.tensors[1][index]
        if self.augment:
            noise = torch.randn_like(x) * 0.05 
            x = x + noise
        return x, y

# ==============================
# 3. QUẢN LÝ DỮ LIỆU (DATASET)
# ==============================
if os.path.exists(CACHE_PATH):
    print("⚡ Đang tải dataset từ Cache...")
    data = np.load(CACHE_PATH)
    X, y = data["X"], data["y"]
else:
    print("🔄 Đang xây dựng dataset (50 features)...")
    X, y = [], []
    for cls, label in {"Fall":1, "No_Fall":0}.items():
        folder = os.path.join(BASE_DIR, cls, "Keypoints_CSV")
        if not os.path.exists(folder): continue
        files = [f for f in os.listdir(folder) if f.endswith(".csv")]
        for file in tqdm(files, desc=f"{cls}"):
            kps_seq = load_csv_fast(os.path.join(folder, file))
            if kps_seq is None: continue
            tracker = PersonFeatureTracker()
            feats = np.array([tracker.process_frame(kps) for kps in kps_seq], dtype=np.float32)
            if len(feats) < SEQUENCE_LENGTH: continue
            seqs, labels = create_sequences(feats, label)
            X.extend(seqs)
            y.extend(labels)
    X, y = np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    np.savez(CACHE_PATH, X=X, y=y)
    print(f"Tổng số chuỗi đặc trưng được tạo ra là: {len(X)} chuỗi")
    print(f"Kích thước tập dữ liệu (X): {X.shape}")

# 1. Chia Train/Test 
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)

# 2. Chỉ tính mean và std trên X_train
X_train_flat = X_train.reshape(-1, X_train.shape[-1])
mean = X_train_flat.mean(axis=0)
std = X_train_flat.std(axis=0) + 1e-6

np.save("/kaggle/working/mean.npy", mean)
np.save("/kaggle/working/std.npy", std)

# 3. Chuẩn hóa cả 2 tập bằng mean/std của Train
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std

train_loader = DataLoader(FallDataset(torch.tensor(X_train), torch.tensor(y_train), augment=True), batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(FallDataset(torch.tensor(X_test), torch.tensor(y_test), augment=False), batch_size=BATCH_SIZE)

# ==============================
# 4. KIẾN TRÚC MẠNG Bi-GRU 
# ==============================
class CustomGRUCell(nn.Module):
    def __init__(self, input_size, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.weight_ih = nn.Linear(input_size, 3 * hidden_size)
        self.weight_hh = nn.Linear(hidden_size, 3 * hidden_size)

    def forward(self, x, h_prev):
        gi = self.weight_ih(x)
        gh = self.weight_hh(h_prev)
        i_r, i_z, i_n = gi.chunk(3, dim=1)
        h_r, h_z, h_n = gh.chunk(3, dim=1)

        reset_gate = torch.sigmoid(i_r + h_r)
        update_gate = torch.sigmoid(i_z + h_z)
        new_gate = torch.tanh(i_n + reset_gate * h_n)
        h_t = (1 - update_gate) * new_gate + update_gate * h_prev
        
        return h_t

class CustomBiGRU(nn.Module):
    def __init__(self, input_size, hidden_size, num_layers=3, dropout=0.3):
        super().__init__()
        self.num_layers = num_layers
        self.hidden_size = hidden_size
        self.dropout = nn.Dropout(dropout)
        self.forward_cells = nn.ModuleList()
        self.backward_cells = nn.ModuleList()

        for i in range(num_layers):
            layer_input_size = input_size if i == 0 else hidden_size * 2
            self.forward_cells.append(CustomGRUCell(layer_input_size, hidden_size))
            self.backward_cells.append(CustomGRUCell(layer_input_size, hidden_size))

    def forward(self, x):
        batch_size, seq_len, _ = x.size()
        device = x.device
        h_n = torch.zeros(self.num_layers * 2, batch_size, self.hidden_size, device=device)
        current_input = x

        for layer_idx in range(self.num_layers):
            h_forward = torch.zeros(batch_size, self.hidden_size, device=device)
            h_backward = torch.zeros(batch_size, self.hidden_size, device=device)
            forward_outputs = []
            backward_outputs = []

            for t in range(seq_len):
                x_t = current_input[:, t, :]
                h_forward = self.forward_cells[layer_idx](x_t, h_forward)
                forward_outputs.append(h_forward)

            for t in range(seq_len - 1, -1, -1):
                x_t = current_input[:, t, :]
                h_backward = self.backward_cells[layer_idx](x_t, h_backward)
                backward_outputs.insert(0, h_backward) 

            forward_outputs = torch.stack(forward_outputs, dim=1)
            backward_outputs = torch.stack(backward_outputs, dim=1)
            layer_output = torch.cat([forward_outputs, backward_outputs], dim=-1)

            if layer_idx < self.num_layers - 1:
                current_input = self.dropout(layer_output)

            h_n[layer_idx * 2] = h_forward
            h_n[layer_idx * 2 + 1] = h_backward

        return layer_output, h_n

class BiGRUModel(nn.Module):
    def __init__(self, input_size=50): 
        super().__init__()
        self.gru = CustomBiGRU(input_size, 128, num_layers=3, dropout=0.3)
        self.fc1 = nn.Linear(256, 64) 
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.5)
        self.fc2 = nn.Linear(64, 1)

    def forward(self, x):
        _, h = self.gru(x)
        h_forward = h[-2, :, :]
        h_backward = h[-1, :, :]
        h_concat = torch.cat((h_forward, h_backward), dim=1) 
        out = self.relu(self.fc1(h_concat))
        out = self.dropout(out)
        return self.fc2(out).view(-1)

# ==============================
# 5. KHỞI TẠO MÔ HÌNH & TỐI ƯU
# ==============================
model = BiGRUModel(input_size=50).to(device)

# Trọng số cân bằng class (chống lệch dữ liệu)
pos_weight = torch.tensor([(y_train==0).sum() / (y_train==1).sum()]).to(device)
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)


optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-2)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

# ==============================
# 6. HUẤN LUYỆN (TRAINING LOOP VỚI TQDM)
# ==============================
print("\n🔥 Bắt đầu huấn luyện Custom Bi-GRU...")
best_acc = 0

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    
    # Thanh tiến độ cho tập Train
    train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1:02d}/{EPOCHS} [Train]", leave=False)
    
    for xb, yb in train_pbar:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        
        # Cập nhật Loss realtime lên thanh tiến độ
        train_pbar.set_postfix({'loss': f"{loss.item():.4f}"})

    # Chế độ Đánh giá
    model.eval()
    correct, total = 0, 0
    
    # Thanh tiến độ cho tập Test
    test_pbar = tqdm(test_loader, desc=f"Epoch {epoch+1:02d}/{EPOCHS} [Test ]", leave=False)
    
    with torch.no_grad():
        for xb, yb in test_pbar:
            xb, yb = xb.to(device), yb.to(device)
            probs = torch.sigmoid(model(xb))
            pred = (probs > 0.5).float()
            correct += (pred == yb).sum().item()
            total += yb.size(0)

    acc = 100 * correct / total
    scheduler.step(acc)
    
    # In kết quả sau khi epoch kết thúc
    print(f"✅ Epoch {epoch+1:02d} | Loss: {total_loss/len(train_loader):.4f} | Acc: {acc:.2f}%")

    if acc > best_acc:
        best_acc = acc
        torch.save(model.state_dict(), "/kaggle/working/fall_custom_gru.pth")
        print(f"   -> 🌟 Lưu model tốt nhất mới! (Acc: {best_acc:.2f}%)")

print(f"\n🎯 ĐỘ CHÍNH XÁC CAO NHẤT (BEST ACCURACY): {best_acc:.2f}%")

# ==============================
# 7. ĐÁNH GIÁ CHI TIẾT (EVALUATION REPORT)
# ==============================
print("\n🔍 ĐANG TÍNH TOÁN BÁO CÁO CHI TIẾT CHO MODEL TỐT NHẤT...")

model.load_state_dict(torch.load("/kaggle/working/fall_custom_gru.pth", map_location=device))
model.eval()

all_preds = []
all_labels = []

with torch.no_grad():
    for xb, yb in test_loader:
        xb = xb.to(device)
        probs = torch.sigmoid(model(xb))
        pred = (probs > 0.5).float()
        all_preds.extend(pred.cpu().numpy())
        all_labels.extend(yb.cpu().numpy())

# Báo cáo Classification
print("\n📈 BÁO CÁO PHÂN LOẠI (CLASSIFICATION REPORT):")
print(classification_report(all_labels, all_preds, target_names=["Không ngã (0)", "Ngã (1)"]))

# Ma trận nhầm lẫn
cm = confusion_matrix(all_labels, all_preds)
print("🧮 MA TRẬN NHẦM LẪN (CONFUSION MATRIX):")
print("                Dự đoán Không ngã | Dự đoán Ngã")
print(f"Thực tế Không ngã | {cm[0][0]:<15} | {cm[0][1]}")
print(f"Thực tế Ngã       | {cm[1][0]:<15} | {cm[1][1]}")