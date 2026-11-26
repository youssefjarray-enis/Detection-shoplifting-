from types import SimpleNamespace

import numpy as np

from core.pose_estimator import PoseEstimator


class FakePose:
    def __init__(self):
        self.images = []

    def process(self, image):
        self.images.append(image.copy())
        landmarks = [SimpleNamespace(x=0.0, y=0.0, visibility=0.9) for _ in range(27)]
        landmarks[15] = SimpleNamespace(x=0.25, y=0.5, visibility=0.9)
        return SimpleNamespace(
            pose_landmarks=SimpleNamespace(landmark=landmarks)
        )


def test_process_person_uses_roi_and_maps_wrist_to_frame_coordinates():
    estimator = PoseEstimator.__new__(PoseEstimator)
    estimator.adaptive_frame_skipping = False
    estimator.frame_interval = 1
    estimator._frame_index = 0
    estimator.pose = FakePose()
    estimator.pose_histories = {}
    frame = np.zeros((100, 200, 3), dtype=np.uint8)

    pose = estimator.process_person(frame, 7, [40, 20, 140, 80])

    assert estimator.pose.images[0].shape == (66, 110, 3)
    wrist = pose["landmarks"]["left_wrist"]
    assert wrist["x"] == 0.3125
    assert wrist["y"] == 0.5
    assert wrist["px"] == 62
    assert wrist["py"] == 50
