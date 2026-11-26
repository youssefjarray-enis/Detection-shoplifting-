"""DeepSORT tracking for detected retail objects."""
from collections import deque
from typing import Any, Deque, Dict, List, Tuple

import numpy as np
from deep_sort_realtime.deepsort_tracker import DeepSort


def filter_objects_near_hands(
    detections: List[Dict[str, Any]],
    poses: List[Dict[str, Any]],
    person_tracks: List[Dict[str, Any]],
    frame_shape: Tuple[int, ...],
    margin_ratio: float = 0.08,
    min_margin_px: float = 8.0,
) -> List[Dict[str, Any]]:
    """Keep object detections whose boxes touch or nearly touch a visible wrist."""
    frame_height, frame_width = frame_shape[:2]
    tracks_by_id = {track["track_id"]: track for track in person_tracks}
    wrists = []

    for pose in poses:
        person_track = tracks_by_id.get(pose.get("track_id"))
        if not person_track:
            continue
        x1, y1, x2, y2 = person_track["box_xyxy"]
        person_height = max(1.0, y2 - y1)
        margin = max(min_margin_px, person_height * margin_ratio)
        landmarks = pose.get("landmarks", {})

        for wrist_name in ("left_wrist", "right_wrist"):
            wrist = landmarks.get(wrist_name)
            if not wrist or wrist.get("visibility", 1.0) < 0.5:
                continue
            wrist_x = float(wrist["x"]) * frame_width
            wrist_y = float(wrist["y"]) * frame_height
            if (
                x1 - margin <= wrist_x <= x2 + margin
                and y1 - margin <= wrist_y <= y2 + margin
            ):
                wrists.append((wrist_x, wrist_y, margin, pose["track_id"]))

    touched_detections = []
    for detection in detections:
        if detection.get("class_id") == 0 or detection.get("class_name") == "person":
            continue
        x1, y1, x2, y2 = detection["box_xyxy"]
        for wrist_x, wrist_y, margin, owner_track_id in wrists:
            distance_x = max(x1 - wrist_x, 0.0, wrist_x - x2)
            distance_y = max(y1 - wrist_y, 0.0, wrist_y - y2)
            if distance_x ** 2 + distance_y ** 2 <= margin ** 2:
                touched_detections.append({
                    **detection,
                    "owner_track_id": owner_track_id,
                })
                break

    return touched_detections


class ObjectTrack:
    """Stores the latest box and observed center trajectory for one object."""

    def __init__(
        self,
        track_id: int,
        class_name: str,
        bbox: List[float],
        max_history: int,
        owner_track_id: int,
    ):
        self.track_id = track_id
        self.class_name = class_name
        self.bbox = bbox
        self.owner_track_id = owner_track_id
        self.trajectory: Deque[Tuple[float, float]] = deque(maxlen=max_history)
        self.missed_frames = 0
        self.update(bbox)

    def update(self, bbox: List[float]) -> None:
        x1, y1, x2, y2 = bbox
        self.bbox = bbox
        self.trajectory.append(((x1 + x2) / 2.0, (y1 + y2) / 2.0))
        self.missed_frames = 0


class MultiObjectTracker:
    """Tracks each detected object class independently of people and other classes."""

    def __init__(
        self,
        max_age: int = 30,
        n_init: int = 2,
        nn_budget: int = 100,
        max_cosine_distance: float = 0.3,
        embedder: str = "mobilenet",
        max_history: int = 60,
    ):
        self.max_age = max_age
        self.max_history = max_history
        self.tracker_options = {
            "max_age": max_age,
            "n_init": n_init,
            "nn_budget": nn_budget,
            "max_cosine_distance": max_cosine_distance,
            "embedder": embedder,
            "half": False,
            "bgr": True,
        }
        self.trackers: Dict[str, DeepSort] = {}
        self.tracks: Dict[Tuple[str, int], ObjectTrack] = {}

    def update(
        self,
        detections: List[Dict[str, Any]],
        frame: np.ndarray,
        touched_detections: List[Dict[str, Any]],
    ) -> List[Dict[str, Any]]:
        object_detections: Dict[str, List[Dict[str, Any]]] = {}
        for detection in detections:
            if detection.get("class_id") == 0 or detection.get("class_name") == "person":
                continue
            class_name = str(detection.get("class_name", "object"))
            object_detections.setdefault(class_name, []).append(detection)
        touched_by_class: Dict[str, List[Dict[str, Any]]] = {}
        for detection in touched_detections:
            class_name = str(detection.get("class_name", "object"))
            touched_by_class.setdefault(class_name, []).append(detection)
            if class_name not in self.trackers:
                options = {**self.tracker_options, "n_init": 1}
                self.trackers[class_name] = DeepSort(**options)

        active_results = []
        observed_keys = set()
        newly_selected_keys = set()
        for class_name, tracker in self.trackers.items():
            formatted = [
                (det["box_ltwh"], det["confidence"], class_name)
                for det in object_detections.get(class_name, [])
            ]
            raw_tracks = tracker.update_tracks(formatted, frame=frame)
            class_tracks = [track for track in raw_tracks if track.is_confirmed()]

            for touched in touched_by_class.get(class_name, []):
                best_track = None
                best_iou = 0.0
                for track in class_tracks:
                    track_box = track.to_ltrb(orig=True)
                    iou = self._intersection_over_union(
                        touched["box_xyxy"], track_box
                    )
                    if iou > best_iou:
                        best_iou = iou
                        best_track = track
                if best_track is not None and best_iou >= 0.1:
                    key = (class_name, int(best_track.track_id))
                    if key not in self.tracks:
                        self.tracks[key] = ObjectTrack(
                            key[1],
                            class_name,
                            [float(value) for value in best_track.to_ltrb()],
                            self.max_history,
                            int(touched["owner_track_id"]),
                        )
                        newly_selected_keys.add(key)

            for track in class_tracks:
                track_id = int(track.track_id)
                key = (class_name, track_id)
                if key not in self.tracks:
                    continue
                observed_keys.add(key)

                h, w = frame.shape[:2]
                x1, y1, x2, y2 = [float(value) for value in track.to_ltrb()]
                bbox = [
                    max(0.0, min(float(w - 1), x1)),
                    max(0.0, min(float(h - 1), y1)),
                    max(0.0, min(float(w - 1), x2)),
                    max(0.0, min(float(h - 1), y2)),
                ]

                object_track = self.tracks[key]
                if (
                    getattr(track, "time_since_update", 0) == 0
                    and key not in newly_selected_keys
                ):
                    object_track.update(bbox)

                active_results.append({
                    "track_id": track_id,
                    "owner_track_id": object_track.owner_track_id,
                    "class_name": class_name,
                    "box_xyxy": bbox,
                    "trajectory": list(object_track.trajectory),
                    "confidence": float(track.get_det_conf() or 0.85),
                })

        stale_keys = []
        for key, object_track in self.tracks.items():
            if key not in observed_keys:
                object_track.missed_frames += 1
                if object_track.missed_frames > self.max_age:
                    stale_keys.append(key)
        for key in stale_keys:
            del self.tracks[key]

        return active_results

    @staticmethod
    def _intersection_over_union(
        box_a: List[float], box_b: List[float]
    ) -> float:
        x1 = max(box_a[0], box_b[0])
        y1 = max(box_a[1], box_b[1])
        x2 = min(box_a[2], box_b[2])
        y2 = min(box_a[3], box_b[3])
        intersection = max(0.0, x2 - x1) * max(0.0, y2 - y1)
        area_a = max(0.0, box_a[2] - box_a[0]) * max(
            0.0, box_a[3] - box_a[1]
        )
        area_b = max(0.0, box_b[2] - box_b[0]) * max(
            0.0, box_b[3] - box_b[1]
        )
        union = area_a + area_b - intersection
        return intersection / union if union > 0 else 0.0
