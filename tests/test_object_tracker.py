import numpy as np

from core import object_tracker
from core.object_tracker import filter_objects_near_hands
from core.overlay import VideoOverlayRenderer


class FakeTrack:
    track_id = "4"
    time_since_update = 0

    def __init__(self, detection):
        self.bbox, self.confidence, _ = detection

    def is_confirmed(self):
        return True

    def to_ltrb(self, orig=False):
        x, y, width, height = self.bbox
        return [x, y, x + width, y + height]

    def get_det_conf(self):
        return self.confidence


class FakeDeepSort:
    def __init__(self, **_kwargs):
        pass

    def update_tracks(self, detections, frame):
        return [FakeTrack(detection) for detection in detections]


def test_object_tracker_keeps_class_and_trajectory(monkeypatch):
    monkeypatch.setattr(object_tracker, "DeepSort", FakeDeepSort)
    tracker = object_tracker.MultiObjectTracker(n_init=1)
    frame = np.zeros((100, 100, 3), dtype=np.uint8)
    bottle = {
        "class_id": 39,
        "class_name": "bottle",
        "box_ltwh": [10, 20, 10, 20],
        "confidence": 0.9,
    }
    person = {
        "class_id": 0,
        "class_name": "person",
        "box_ltwh": [30, 20, 20, 40],
        "confidence": 0.9,
    }

    touched_bottle = {
        **bottle,
        "box_xyxy": [10, 20, 20, 40],
        "owner_track_id": 8,
    }
    book = {
        "class_id": 73,
        "class_name": "book",
        "box_ltwh": [70, 70, 15, 15],
        "box_xyxy": [70, 70, 85, 85],
        "confidence": 0.95,
    }
    bottle["box_xyxy"] = [10, 20, 20, 40]
    first = tracker.update([bottle, book, person], frame, [touched_bottle])
    bottle["box_ltwh"] = [20, 20, 10, 20]
    bottle["box_xyxy"] = [20, 20, 30, 40]
    second = tracker.update([bottle, book], frame, [])

    assert len(first) == len(second) == 1
    assert second[0]["class_name"] == "bottle"
    assert second[0]["track_id"] == 4
    assert second[0]["owner_track_id"] == 8
    assert second[0]["trajectory"] == [(15.0, 30.0), (25.0, 30.0)]


def test_only_objects_near_a_visible_customer_wrist_are_selected():
    bottle = {
        "class_id": 39,
        "class_name": "bottle",
        "box_xyxy": [52, 48, 62, 62],
    }
    book = {
        "class_id": 73,
        "class_name": "book",
        "box_xyxy": [80, 80, 95, 95],
    }
    pose = {
        "track_id": 7,
        "landmarks": {
            "left_wrist": {"x": 0.5, "y": 0.5, "visibility": 0.9},
            "right_wrist": {"x": 0.8, "y": 0.8, "visibility": 0.1},
        },
    }
    person_track = {"track_id": 7, "box_xyxy": [10, 10, 60, 90]}

    selected = filter_objects_near_hands(
        [bottle, book], [pose], [person_track], (100, 100, 3)
    )

    assert selected == [{**bottle, "owner_track_id": 7}]


def test_overlay_draws_tracked_object_box():
    frame = np.zeros((200, 300, 3), dtype=np.uint8)
    output = VideoOverlayRenderer().render(
        frame=frame,
        tracks=[],
        active_alerts={},
        fps=20.0,
        tracked_objects=[{
            "track_id": 4,
            "owner_track_id": 7,
            "class_name": "bottle",
            "box_xyxy": [50, 60, 80, 90],
            "trajectory": [(55, 65), (60, 70)],
        }],
    )

    assert tuple(output[60, 55]) == (0, 255, 255)
