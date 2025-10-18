import os
import cv2
import json
from trackers.botsort.bot_sort import TrackState
from ultralytics import YOLO
from mmpose.apis import init_model

from trackers.botsort.bot_sort import BoTSORT
from trackers.multicam_tracker.cluster_track import MCTracker
from trackers.multicam_tracker.clustering import Clustering, ID_Distributor
from perspective_transform.model import PerspectiveTransform
from tools.utils import (
    _COLORS, finalize_cams, write_results_testset, 
    update_result_lists_testset, write_vids
)


def run(args, conf_thres, iou_thres, frame_dirs, result_paths, calibration_files, cam_ids, scene):
    # --- Detection model ---
    detection = YOLO('yolov8x.pt')

    # --- Pose model ---
    config_file = 'mmpose/configs/body_2d_keypoint/rtmpose/crowdpose/rtmpose-m_8xb64-210e_crowdpose-256x192.py'
    checkpoint_file = 'https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/rtmpose-m_simcc-crowdpose_pt-aic-coco_210e-256x192-e6192cac_20230224.pth'
    pose = init_model(config_file, checkpoint_file, device='cuda:0')

    # --- Trackers cho từng camera ---
    trackers = [
        BoTSORT(
            track_buffer=args['track_buffer'],
            max_batch_size=args['max_batch_size'],
            appearance_thresh=args['sct_appearance_thresh'],
            euc_thresh=args['sct_euclidean_thresh']
        )
        for _ in frame_dirs
    ]

    # --- Perspective transforms với calibration hoặc tự học ---
    perspective_transforms = []
    for cam_idx, calib_file in enumerate(calibration_files):
        if calib_file and os.path.exists(calib_file):
            with open(calib_file, 'r') as f:
                calib_data = json.load(f)
            perspective_transforms.append(PerspectiveTransform(calib_data))
            print(f"✅ Camera {cam_idx+1} load calibration từ {calib_file}")
        else:
            # Không dùng giá trị mặc định, để hệ thống tự học / hiệu chỉnh
            perspective_transforms.append(PerspectiveTransform())
            print(f"⚠️ Camera {cam_idx+1} không có calibration, cho phép tự học")

    clustering = Clustering(
        appearance_thresh=args['clt_appearance_thresh'],
        euc_thresh=args['clt_euclidean_thresh'],
        match_thresh=0.8
    )
    mc_tracker = MCTracker(appearance_thresh=args['mct_appearance_thresh'], match_thresh=0.8, scene=scene)
    id_distributor = ID_Distributor()

    # --- Lấy danh sách frame ---
    frame_lists = []
    for dir_path in frame_dirs:
        frames = sorted([os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.endswith(('.jpg', '.png'))])
        frame_lists.append(frames)

    total_frames = min(len(f) for f in frame_lists)
    print(f"▶️ Chạy {scene}: {len(frame_dirs)} camera, {total_frames} frames")

    results_lists = [[] for _ in frame_dirs]

    # --- Tạo video writers ---
    src_handlers = []
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_size = None
    for cam_idx, frames in enumerate(frame_lists):
        first_frame = cv2.imread(frames[0])
        if first_frame is None:
            raise ValueError(f"Không đọc được frame đầu tiên của camera {cam_idx}")
        h, w = first_frame.shape[:2]
        if video_size is None:
            video_size = (w, h)
        out_path = f'reoutput_cam{cam_idx+1}_with_calibration.mp4'
        writer = cv2.VideoWriter(out_path, fourcc, args['frame_rate'], video_size)
        src_handlers.append(writer)

    # --- Vòng lặp xử lý từng frame ---
    for frame_idx in range(total_frames):
        imgs = []
        for cam_i, (tracker, perspective_transform, frames) in enumerate(zip(trackers, perspective_transforms, frame_lists)):
            img_path = frames[frame_idx]
            img = cv2.imread(img_path)
            if img is None:
                continue

            # Detection
            dets = detection(img, conf=conf_thres, iou=iou_thres, classes=0, verbose=False)[0].boxes.data.cpu().numpy()

            # Tracking
            online_targets, new_ratio = tracker.update(dets, img, img_path, pose)
            perspective_transform.run(tracker, new_ratio)

            # Gán ID global
            for t in tracker.tracked_stracks:
                t.t_global_id = id_distributor.assign_id() if t.state == TrackState.Tracked else -2

            imgs.append(img)

        # --- Multi-camera tracking ---
        groups = clustering.update(trackers, frame_idx, scene)
        mc_tracker.update(trackers, groups)
        clustering.update_using_mctracker(trackers, mc_tracker)

        if frame_idx % 5 == 0:
            mc_tracker.refinement_clusters()

        update_result_lists_testset(trackers, results_lists, frame_idx, cam_ids, scene)

        if args['write_vid']:
            write_vids(trackers, imgs, [(None, w) for w in src_handlers], pose, _COLORS, mc_tracker, frame_idx)

        print(f"Frame {frame_idx+1}/{total_frames} ✅")

    # --- Giải phóng video writers ---
    for w in src_handlers:
        w.release()

    # --- Finalize và ghi kết quả ---
    finalize_cams([(None, w) for w in src_handlers])
    for result_path in result_paths:
        write_results_testset(results_lists, result_path)
    print("🎉 Hoàn tất chạy hai thư mục frame!")


if __name__ == '__main__':
    args = {
        'max_batch_size' : 32,
        'track_buffer' : 150,
        'with_reid' : True,
        'sct_appearance_thresh' : 0.4,
        'sct_euclidean_thresh' : 0.1,
        'clt_appearance_thresh' : 0.35,
        'clt_euclidean_thresh' : 0.3,
        'mct_appearance_thresh' : 0.4,
        'frame_rate' : 30,
        'write_vid' : True,
    }

    scene = "custom_scene"
    frame_dirs = [
        "./scene_001/camera_0001/frames",
        "./scene_001/camera_0002/frames"
    ]
    result_paths = ["results_cam1.txt", "results_cam2.txt"]
    cam_ids = ["cam_01", "cam_02"]

    # List file calibration (nếu có)
    calibration_files = [
        "./calibration/output/calibration_cam_01.json",
        "./calibration/output/calibration_cam_02.json"
    ]

    run(
        args=args,
        conf_thres=0.1,
        iou_thres=0.45,
        frame_dirs=frame_dirs,
        result_paths=result_paths,
        calibration_files=calibration_files,
        cam_ids=cam_ids,
        scene=scene
    )
