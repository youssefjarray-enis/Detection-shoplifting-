"""Stage 4: MediaPipe Body & Hand Pose Analysis with Skeleton Tracking."""
import cv2
import logging
import numpy as np
from typing import List, Dict, Any, Optional
from collections import deque
import mediapipe as mp

logger = logging.getLogger("VisShopAI.PoseEstimator")

# Standard skeleton limb connections for visualization
SKELETON_CONNECTIONS = [
    ("left_shoulder", "right_shoulder"),
    ("left_shoulder", "left_elbow"),
    ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"),
    ("right_elbow", "right_wrist"),
    ("left_shoulder", "left_hip"),
    ("right_shoulder", "right_hip"),
    ("left_hip", "right_hip"),
    ("left_hip", "left_knee"),
    ("right_hip", "right_knee")
]

class PersonPoseHistory:
    """Stores temporal sequence of body/hand landmarks for a specific person track ID."""

    def __init__(self, track_id: int, maxlen: int = 30):
        self.track_id = track_id
        self.maxlen = maxlen
        self.history: deque = deque(maxlen=maxlen)

    def append(self, pose_data: Dict[str, Any]):
        self.history.append(pose_data)

    def get_recent(self, count: int = 15) -> List[Dict[str, Any]]:
        return list(self.history)[-count:]


class PoseEstimator:
    """MediaPipe Pose estimator for per-person ROI crops and skeleton extraction."""

    def __init__(
        self,
        static_image_mode: bool = False,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.3,
        min_tracking_confidence: float = 0.3,
        adaptive_frame_skipping: bool = False,
        frame_interval_cpu: int = 1,
        frame_interval_gpu: int = 1,
        is_gpu: bool = False
    ):
        self.adaptive_frame_skipping = adaptive_frame_skipping
        self.frame_interval = frame_interval_gpu if is_gpu else frame_interval_cpu
        self._frame_index: int = 0

        self.mp_pose = mp.solutions.pose
        self.pose = self.mp_pose.Pose(
            static_image_mode=static_image_mode,
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
            enable_segmentation=False
        )

        self.pose_histories: Dict[int, PersonPoseHistory] = {}
        self.last_full_landmarks = None

    def process_person(
        self,
        frame: np.ndarray,
        track_id: int,
        box_xyxy: List[float],
        force_process: bool = False
    ) -> Optional[Dict[str, Any]]:
        """
        Processes a tracked person's ROI and maps landmarks to frame coordinates.
        Returns structured landmarks dictionary mapped to global frame coordinates.
        """
        self._frame_index += 1
        fh, fw = frame.shape[:2]

        # Check adaptive frame skipping
        if self.adaptive_frame_skipping and not force_process:
            if self._frame_index % self.frame_interval != 0:
                history = self.pose_histories.get(track_id)
                if history and len(history.history) > 0:
                    return history.history[-1]

        x1, y1, x2, y2 = [float(value) for value in box_xyxy]
        margin_x = max(1, int(round((x2 - x1) * 0.05)))
        margin_y = max(1, int(round((y2 - y1) * 0.05)))
        roi_left = max(0, int(np.floor(x1 - margin_x)))
        roi_top = max(0, int(np.floor(y1 - margin_y)))
        roi_right = min(fw, int(np.ceil(x2 + margin_x)))
        roi_bottom = min(fh, int(np.ceil(y2 + margin_y)))
        roi = frame[roi_top:roi_bottom, roi_left:roi_right]
        roi_height, roi_width = roi.shape[:2]
        results = None
        if roi_height > 0 and roi_width > 0:
            rgb_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
            results = self.pose.process(rgb_roi)

        pose_data = {
            "track_id": track_id,
            "has_pose": False,
            "has_left_hand": False,
            "has_right_hand": False,
            "landmarks": {}
        }

        if results and results.pose_landmarks:
            pose_data["has_pose"] = True
            lm = results.pose_landmarks.landmark

            keypoint_indices = {
                "nose": 0,
                "left_shoulder": 11,
                "right_shoulder": 12,
                "left_elbow": 13,
                "right_elbow": 14,
                "left_wrist": 15,
                "right_wrist": 16,
                "left_hip": 23,
                "right_hip": 24,
                "left_knee": 25,
                "right_knee": 26
            }

            for name, idx in keypoint_indices.items():
                if idx < len(lm):
                    point = lm[idx]
                    vis = float(getattr(point, "visibility", 1.0))
                    frame_x = (roi_left + float(point.x) * roi_width) / fw
                    frame_y = (roi_top + float(point.y) * roi_height) / fh
                    pose_data["landmarks"][name] = {
                        "x": frame_x,
                        "y": frame_y,
                        "px": int(frame_x * fw),
                        "py": int(frame_y * fh),
                        "roi_x": float(point.x),
                        "roi_y": float(point.y),
                        "visibility": vis
                    }

            # Graceful occlusion fallback: if hips are missing or low visibility, estimate from shoulders/elbows
            ls = pose_data["landmarks"].get("left_shoulder")
            rs = pose_data["landmarks"].get("right_shoulder")
            lh = pose_data["landmarks"].get("left_hip")
            rh = pose_data["landmarks"].get("right_hip")

            if ls and rs and (not lh or lh["visibility"] < 0.4):
                torso_len = 0.28 * roi_height / fh
                estimated_y = min(1.0, ls["y"] + torso_len)
                pose_data["landmarks"]["left_hip"] = {
                    "x": ls["x"],
                    "y": estimated_y,
                    "px": int(ls["x"] * fw),
                    "py": int(estimated_y * fh),
                    "roi_x": ls["roi_x"],
                    "roi_y": min(1.0, ls["roi_y"] + 0.28),
                    "visibility": 0.5
                }
            if rs and ls and (not rh or rh["visibility"] < 0.4):
                torso_len = 0.28 * roi_height / fh
                estimated_y = min(1.0, rs["y"] + torso_len)
                pose_data["landmarks"]["right_hip"] = {
                    "x": rs["x"],
                    "y": estimated_y,
                    "px": int(rs["x"] * fw),
                    "py": int(estimated_y * fh),
                    "roi_x": rs["roi_x"],
                    "roi_y": min(1.0, rs["roi_y"] + 0.28),
                    "visibility": 0.5
                }

        # Update person pose history
        if track_id not in self.pose_histories:
            self.pose_histories[track_id] = PersonPoseHistory(track_id)
        self.pose_histories[track_id].append(pose_data)

        return pose_data

    def get_history(self, track_id: int) -> Optional[PersonPoseHistory]:
        return self.pose_histories.get(track_id)

    def close(self):
        """Releases MediaPipe resources."""
        if hasattr(self, "pose") and self.pose is not None:
            self.pose.close()
