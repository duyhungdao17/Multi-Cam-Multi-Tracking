import cv2
import json
import os

# --- Thông số ---
camera_id = "cam_02"         # Thay đổi theo camera
image_path = "../scene_001/camera_0002/frames/000000.jpg"   # Thay bằng ảnh camera của bạn
output_file = f"output/calibration_{camera_id}.json"

selected_points = []

def click_event(event, x, y, flags, param):
    global selected_points
    if event == cv2.EVENT_LBUTTONDOWN:
        print(f"Chọn điểm ảnh: ({x}, {y})")
        selected_points.append([x, y])
        cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
        cv2.imshow("Chọn điểm", img)

# --- Đọc ảnh ---
img = cv2.imread(image_path)
if img is None:
    raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

clone = img.copy()
cv2.imshow("Chọn điểm", img)
cv2.setMouseCallback("Chọn điểm", click_event)
cv2.waitKey(0)
cv2.destroyAllWindows()

print(f"Đã chọn {len(selected_points)} điểm ảnh: {selected_points}")

# --- Nhập tọa độ world ---
world_points = []
for i, p in enumerate(selected_points):
    xw = float(input(f"Nhập tọa độ world X cho điểm {i+1}: "))
    yw = float(input(f"Nhập tọa độ world Y cho điểm {i+1}: "))
    world_points.append([xw, yw])

# --- Tạo JSON ---
calib_data = {
    "camera_id": camera_id,
    "image_points": selected_points,
    "world_points": world_points
}

# --- Lưu ---
with open(output_file, "w") as f:
    json.dump(calib_data, f, indent=4)

print(f"✅ Calibration lưu vào: {output_file}")
