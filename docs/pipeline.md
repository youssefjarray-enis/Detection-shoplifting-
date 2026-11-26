# VisShop AI — Vision Pipeline & Behavioral Inference

## The Six Processing Stages

### Stage 1: Video Capture (`core/video_capture.py`)
- Ingests USB video devices (using `CAP_DSHOW` on Windows), RTSP streams, IP streams, and offline video files.
- Real-time reconnection supervisor attempts reconnection every $N$ seconds upon signal drop.
- Automatic frame dimension normalization to target surveillance resolution (1280x720).
- Real-time measured FPS computation using moving-window timestamp deltas.

### Stage 2: Person and Object Detection (`core/yolo_detector.py`)
- Employs **YOLOv11n** as primary detector with fallback to **YOLOv8n**.
- Detects people plus selected COCO bags and retail objects (bottle, cup, phone, and book).
- Outputs bounding boxes normalized to full frame coordinates with detector confidence.

### Stage 3: Multi-Person Tracking (`core/deepsort_tracker.py`)
- Assigns persistent, non-biometric numerical tracking IDs (`Track #1`, `Track #2`).
- Preserves 2D spatial trajectory histories for each individual.
- Maintains tracking state across partial occlusions for up to 30 frames (`max_age`).
- A separate class-specific DeepSORT tracker (`core/object_tracker.py`) starts an object track only after the object touches or comes very near a visible customer wrist; it records the customer's track ID and the object's trajectory.
- After that initial hand interaction, the tracker follows the selected object using its class detections even when the object moves away from the wrist. Other objects remain hidden unless they also interact with a hand.
- Contact is estimated using wrist landmark proximity, with a tolerance scaled to the person's bounding-box height.
- The live feed draws selected object boxes and trajectories in yellow, independently of the person skeleton and ID.

### Stage 4: Body & Hand Pose Analysis (`core/pose_estimator.py`)
- Crops each tracked person independently with a 5% proportional margin before pose inference, preventing one customer's pose from being reused for another.
- Executes MediaPipe Pose in `static_image_mode=True` on each person crop and maps wrist landmarks back to full-frame coordinates for object-contact matching.
- Extracts 33 body pose landmarks, including both wrists for hand-contact matching.
- Normalizes coordinates relative to the person's own torso bounding frame.
- Employs adaptive frame skipping: skips intermediate frames on CPU to preserve high throughput while caching trajectory continuity.

### Stage 5: Modular Behavior Classification (`core/action_classifier.py`)
Computes four independent behavioral confidence scores ($0.0 \le S \le 1.0$):
1. **Pocket Concealment:** Hand-to-hip proximity, dwell duration below waistband, downward reach.
2. **Under-Clothing Concealment:** Hand dwell inside torso core (between shoulders and hips), inward trajectory.
3. **Backpack Concealment:** Hand reaches behind neck/shoulder region, manipulation dwell near rear straps.
4. **Handbag Concealment:** Hand reaches lateral flank/hip region with repeated oscillating dwell.

### Stage 6: Four-Level Anti-False-Positive Filter (`core/false_alert_filter.py`)
1. **Level 1 (Contextual Rules):** Requires minimum sustained kinematic dwell (default: 5 frames) and proximity thresholds.
2. **Level 2 (Temporal Smoothing):** Weighted Moving Average (WMA) using a 20-observation sliding window.
3. **Level 3 (Hysteresis):** Dual-threshold mechanism requiring $\ge 0.68$ to activate and dropping below $0.35$ to deactivate.
4. **Level 4 (Cooldown Anti-Spam):** Suppresses redundant alerts for the same track and behavior within a 3.0-second cooldown window.
