import cv2 
import numpy as np
import json

KEYPOINTS = [
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
    "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
    "head", "neck"
]

class PerspectiveTransform:
    def __init__(self, calibration=None):
        # Ngưỡng pose
        self.pose_thr = 0.5
        # Ma trận homography mặc định (ma trận đơn vị)
        self.homography_matrix = np.eye(3)
        # Hệ số ratio có thể tự học (tăng dần khi có new_ratio)
        self.ratio = np.array([3.5, 7., 2., 1.6, 7., 5., 3.])

        # Nếu có file calibration JSON
        if calibration and isinstance(calibration, str) and calibration.endswith('.json') and os.path.exists(calibration):
            try:
                with open(calibration, 'r') as f:
                    data = json.load(f)
                # Giả sử JSON có key 'homography' chứa list 3x3
                if 'homography' in data:
                    self.homography_matrix = np.array(data['homography'])
                    print(f"✅ Calibration loaded từ {calibration}")
                else:
                    print(f"⚠️ Calibration file {calibration} không có key 'homography', dùng ma trận đơn vị")
            except Exception as e:
                print(f"⚠️ Không đọc được calibration {calibration}: {e}")
        else:
            # Không dùng giá trị mặc định cứng, nhưng cho phép tự học ratio
            print("⚠️ Không có calibration, hệ thống sẽ tự học ratio và vị trí.")

    def run(self, tracker, new_ratio=None, cam_id=None):
        for i, trk in enumerate(tracker.tracked_stracks):
            tlbr = trk.tlbr.tolist()
            pose = trk.pose

            # Cập nhật ratio theo new_ratio để hệ thống tự học
            if new_ratio is not None:
                self.ratio = self.ratio * 0.9 + new_ratio * 0.1

            # Tính điểm dưới cùng
            if pose is None:
                w = abs(tlbr[0] - tlbr[2])
                bottom = [(tlbr[0] + tlbr[2]) / 2, tlbr[1] + w * self.ratio[0], 1]
            else:
                keys = dict(zip(KEYPOINTS, pose['keypoints'].tolist()))
                min_dist = float('inf')
                min_key = ''
                for key in keys.keys():
                    if keys[key][2] > self.pose_thr:
                        dist = abs(keys[key][1] - tlbr[3])
                        if dist < min_dist:
                            min_dist = dist
                            min_key = key
                h = tlbr[3] - tlbr[1]

                if min_key == '':
                    w = abs(tlbr[0] - tlbr[2])
                    bottom = [(tlbr[0]+tlbr[2])/2, tlbr[1]+w*self.ratio[0], 1]
                elif 'ankle' in min_key:
                    bottom = [(tlbr[0]+tlbr[2])/2, tlbr[3], 1]
                elif 'head' in min_key:
                    bottom = [(tlbr[0]+tlbr[2])/2, tlbr[3] + h*self.ratio[1], 1]
                else:
                    bottom = [(tlbr[0]+tlbr[2])/2, tlbr[3], 1]

            # Chiếu sang bản đồ
            bottom_transformed = self.transform(self.homography_matrix, bottom)
            trk.location = [np.array(bottom_transformed), None]

    @staticmethod
    def transform(H, cam_observed_position):
        pos = np.array([[cam_observed_position[0]], [cam_observed_position[1]], [1]])
        est = H @ pos
        est = est / est[2, 0]
        return est[:2, 0].tolist()
