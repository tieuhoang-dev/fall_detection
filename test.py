import os
import cv2
import time
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from threading import Thread
from ultralytics import YOLO
import warnings

warnings.filterwarnings('ignore')

# ==============================
# 1. CẤU HÌNH (CONFIG) & TỐI ƯU HÓA
# ==============================
SEQUENCE_LENGTH = 30
STABILITY_THRESHOLD = 5 
CONF_CHECK_THRESHOLD = 0.4 
TARGET_WIDTH = 640 

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Đang chạy Interface trên thiết bị: {device}")

# Bật tối ưu hóa của CuDNN cho NVIDIA GPU giúp tăng tốc phần cứng
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True

# ==============================
# 2. MODEL ĐỒNG BỘ: MẠNG BI-GRU "CODE CHAY"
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
# 3. TỰ ĐỘNG LOAD MODEL & THAM SỐ TỪ THƯ MỤC HIỆN TẠI
# ==============================
CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
WEIGHTS_PATH = os.path.join(CURRENT_DIR, "fall_custom_gru.pth")
MEAN_PATH = os.path.join(CURRENT_DIR, "mean.npy")
STD_PATH = os.path.join(CURRENT_DIR, "std.npy")

model = BiGRUModel().to(device)
try:
    model.load_state_dict(torch.load(WEIGHTS_PATH, map_location=device))
    print(f"✅ Đã load weights thành công từ: {WEIGHTS_PATH}")
except Exception as e:
    print(f"❌ Lỗi load model: {e}. Vui lòng kiểm tra lại file weights.")
model.eval()

try:
    mean = np.load(MEAN_PATH)
    std = np.load(STD_PATH)
    print("✅ Đã load mean.npy và std.npy thành công!")
except:
    print("❌ Cảnh báo: Không tìm thấy file mean.npy và std.npy")
    mean = np.zeros(50)
    std = np.ones(50)

# Khởi tạo YOLO (Sử dụng model Nano để tối ưu tốc độ)
yolo = YOLO("yolov8n-pose.pt").to(device)

# ==============================
# 4. TỐI ƯU ĐỌC CAMERA BẰNG ĐA LUỒNG (THREADING)
# ==============================
class ThreadedCamera:
    def __init__(self, source=0):
        self.cap = cv2.VideoCapture(source)
        self.ret, self.frame = self.cap.read()
        self.stopped = False
        
        # Bật luồng đọc nền
        self.thread = Thread(target=self.update, args=())
        self.thread.daemon = True
        self.thread.start()

    def update(self):
        while True:
            if self.stopped:
                return
            self.ret, self.frame = self.cap.read()

    def read(self):
        return self.ret, self.frame

    def release(self):
        self.stopped = True
        self.thread.join()
        self.cap.release()
        
    def get(self, prop_id):
        return self.cap.get(prop_id)

# ==============================
# 5. DRAW SKELETON & TRÍCH XUẤT ĐẶC TRƯNG
# ==============================
SKELETON = [
    (5,7),(7,9),(6,8),(8,10), 
    (5,6),(5,11),(6,12),(11,12), 
    (11,13),(13,15),(12,14),(14,16) 
]

def draw_skeleton(frame, kps):
    for x, y, c in kps:
        if c > 0.3:
            cv2.circle(frame, (int(x), int(y)), 5, (0, 255, 255), -1)

    for i, j in SKELETON:
        if kps[i][2] > 0.3 and kps[j][2] > 0.3:
            pt1 = (int(kps[i][0]), int(kps[i][1]))
            pt2 = (int(kps[j][0]), int(kps[j][1]))
            cv2.line(frame, pt1, pt2, (255, 0, 0), 2)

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
            return self.last_valid_feat, avg_conf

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
        return feat, avg_conf

class TrackState:
    def __init__(self):
        self.feature_tracker = PersonFeatureTracker()
        self.seq = deque(maxlen=SEQUENCE_LENGTH)
        self.conf_seq = deque(maxlen=SEQUENCE_LENGTH)
        self.fall_counter = 0
        self.label = "NORMAL"
        self.prob = 0.0
        self.smooth_prob = 0.0 

# ==============================
# MAIN PIPELINE 
# ==============================
def run(source=0, is_live_camera=True):
    # Nếu là camera trực tiếp thì dùng luồng (Thread), nếu là video tĩnh thì dùng mặc định để không bị lỡ frame
    if is_live_camera:
        cap = ThreadedCamera(source)
        time.sleep(1.0) # Đợi camera khởi động
    else:
        cap = cv2.VideoCapture(source)

    active_tracks = {} 
    
    # Cấu hình lưu file video mp4
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = None
    output_filename = "output_fall_detection.mp4"
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    if fps == 0: fps = 30 

    print("🚀 Bắt đầu quá trình nhận diện...")

    while True:
        ret, frame = cap.read()
        if not ret or frame is None: 
            break
        
        if is_live_camera:
            frame = frame.copy()

        original_h, original_w, _ = frame.shape
        
        # Khởi tạo VideoWriter ở frame hợp lệ đầu tiên
        if video_writer is None:
            video_writer = cv2.VideoWriter(output_filename, fourcc, fps, (original_w, original_h))

        scale = TARGET_WIDTH / original_w
        target_h = int(original_h * scale)
        frame_resized = cv2.resize(frame, (TARGET_WIDTH, target_h))

        results = yolo.track(frame_resized, persist=True, tracker="bytetrack.yaml", verbose=False)[0]

        if results.boxes.id is not None and results.keypoints is not None:
            track_ids = results.boxes.id.int().cpu().tolist()

            keypoints_batch = results.keypoints.data.cpu().numpy()
            keypoints_batch[:, :, 0] /= scale
            keypoints_batch[:, :, 1] /= scale

            boxes_batch = results.boxes.xyxy.cpu().numpy()
            boxes_batch /= scale

            for track_id, kps, box in zip(track_ids, keypoints_batch, boxes_batch):
                if track_id not in active_tracks:
                    active_tracks[track_id] = TrackState()
                
                state = active_tracks[track_id]

                feat, frame_conf = state.feature_tracker.process_frame(kps)
                state.seq.append(feat)
                state.conf_seq.append(frame_conf)

                if len(state.seq) == SEQUENCE_LENGTH:
                    avg_seq_conf = np.mean(state.conf_seq)
                    
                    if avg_seq_conf > CONF_CHECK_THRESHOLD:
                        x = (np.array(state.seq) - mean) / std
                        x_tensor = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)

                        with torch.no_grad():
                            state.prob = torch.sigmoid(model(x_tensor)).item()

                        # Luật chống nhiễu phần cứng
                        current_aspect_ratio = feat[34] 
                        current_com_v_y = feat[37]

                        if state.prob > 0.7 and current_aspect_ratio < 0.8 and current_com_v_y < 0.02:
                            state.prob = 0.0 

                        # EMA: Làm mượt xác suất
                        alpha = 0.6 
                        state.smooth_prob = alpha * state.prob + (1 - alpha) * state.smooth_prob

                        if state.smooth_prob > 0.7: 
                            state.fall_counter += 1
                        else:
                            state.fall_counter = 0 

                        if state.fall_counter >= STABILITY_THRESHOLD:
                            state.label = "FALL DETECTED!"
                        else:
                            state.label = "NORMAL"
                    else:
                        state.label = "LOW CONFIDENCE"
                        state.prob = 0.0
                        state.smooth_prob = 0.0

                draw_skeleton(frame, kps)
                
                x1, y1, x2, y2 = map(int, box)
                color = (0, 0, 255) if state.label == "FALL DETECTED!" else (0, 255, 0)
                
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
                
                label_text = f"ID:{track_id} {state.label} {state.smooth_prob:.2f}"
                cv2.putText(frame, label_text, (x1, max(20, y1 - 10)), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)

        # Ghi video
        if video_writer is not None:
            video_writer.write(frame)

        # Hiển thị
        cv2.imshow("Multi-Person Fall Detection (Custom GRU)", frame)
        if cv2.waitKey(1) & 0xFF == 27: break 

    cap.release()
    if video_writer is not None:
        video_writer.release()
        print(f"\n💾 Đã lưu thành công file video kết quả tại: {output_filename}")
    cv2.destroyAllWindows()

# ==============================
# RUN PIPELINE
# ==============================
if __name__ == "__main__":
    print("\n🎬 CHỌN NGUỒN VIDEO ĐỂ CHẠY:")
    print("1: Dùng Webcam điện thoại (qua IP Webcam)")
    print("2: Truyền file Video (.mp4, .avi, ...)")
    print("3: Dùng Webcam máy tính")

    mode = input("\n👉 Nhập lựa chọn của bạn (1, 2 hoặc 3): ")

    if mode == "1":
        url = input("📡 Nhập địa chỉ URL của IP Webcam (VD: http://192.168.1.10:8080/video): ")
        print(f"🎥 Đang kết nối tới Webcam điện thoại: {url}")
        run(url, is_live_camera=True)
    elif mode == "2":
        path = input("📂 Nhập đường dẫn tới video (VD: test.mp4): ")
        path = path.strip('"').strip("'") 
        print(f"▶️ Đang chạy video: {path}")
        run(path, is_live_camera=False) 
    elif mode == "3":
        print("🎥 Đang mở Webcam máy tính...")
        run(0, is_live_camera=True) 
    else:
        print("❌ Lựa chọn không hợp lệ!")