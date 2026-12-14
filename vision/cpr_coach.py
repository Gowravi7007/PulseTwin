"""Stage 4: Side-view CPR rate coach for pillow or manikin practice only.

Tracks wrist vertical oscillation speed (compressions/min), never claims to measure
compression depth, stops if a real horizontal person is detected, and never saves images.
"""

from collections import deque
import math
import time

# MediaPipe Pose landmark indices used for side-view wrist tracking and safety check.
NOSE = 0
L_SHOULDER, R_SHOULDER = 11, 12
L_WRIST, R_WRIST = 15, 16
L_HIP, R_HIP = 23, 24
L_ANKLE, R_ANKLE = 27, 28


def _xy(lm, index):
    p = lm[index]
    return float(p.x), float(p.y), float(getattr(p, "visibility", 1.0))

TARGET_LO = 100.0
TARGET_HI = 120.0

PERSON_STOP_MSG = "STOP: real person detected — use a pillow or manikin only"


def is_lying_person(lm, min_vis=0.6):
    """Return True if nose, both shoulders, both hips, and both ankles are visible and horizontal."""
    if lm is None or len(lm) < 29:
        return False
    check = (
        NOSE,
        L_SHOULDER, R_SHOULDER,
        L_HIP, R_HIP,
        L_ANKLE, R_ANKLE,
    )
    for idx in check:
        if _xy(lm, idx)[2] < min_vis:
            return False
    ls = _xy(lm, L_SHOULDER)
    rs = _xy(lm, R_SHOULDER)
    lh = _xy(lm, L_HIP)
    rh = _xy(lm, R_HIP)
    mid_sho = (0.5 * (ls[0] + rs[0]), 0.5 * (ls[1] + rs[1]))
    mid_hip = (0.5 * (lh[0] + rh[0]), 0.5 * (lh[1] + rh[1]))
    dx = abs(mid_sho[0] - mid_hip[0])
    dy = abs(mid_sho[1] - mid_hip[1])
    return dx > 0.12 and dy < 0.45 * dx


def extract_wrist_y(lm, min_vis=0.45):
    """Return vertical normalized Y of the most visible wrist (or average if both visible)."""
    if lm is None or len(lm) <= R_WRIST:
        return None
    lw = _xy(lm, L_WRIST)
    rw = _xy(lm, R_WRIST)
    vis = []
    if lw[2] >= min_vis:
        vis.append(lw[1])
    if rw[2] >= min_vis:
        vis.append(rw[1])
    if not vis:
        return None
    return sum(vis) / len(vis)


def cue_for_rate(bpm):
    if bpm is None or bpm <= 0.0:
        return "start compressions (target 100-120 /min, rate only)"
    if bpm < TARGET_LO:
        return "faster (target 100-120 /min, rate only)"
    if bpm <= TARGET_HI:
        return "good (100-120 /min, rate only - depth not measured)"
    return "slower (target 100-120 /min, rate only)"


class CprRateTracker:
    """Detect downward compression peaks from normalized wrist Y over time."""

    def __init__(self, window_sec=6.0, min_amp=0.012, min_interval_sec=0.25):
        self.window_sec = float(window_sec)
        self.min_amp = float(min_amp)
        self.min_interval_sec = float(min_interval_sec)
        self._samples = deque()  # (t, y)
        self._peaks = deque()    # timestamps of downward compressions (local max of +y)
        self._state = "seeking_down"
        self._ext_y = None
        self._ext_t = None

    def reset(self):
        self._samples.clear()
        self._peaks.clear()
        self._state = "seeking_down"
        self._ext_y = None
        self._ext_t = None

    def update(self, t_sec, wrist_y):
        t = float(t_sec)
        # Drop stale peaks if user paused compressions.
        while self._peaks and (t - self._peaks[0]) > self.window_sec:
            self._peaks.popleft()
        if wrist_y is None:
            return self.bpm(t), cue_for_rate(self.bpm(t))

        y = float(wrist_y)
        self._samples.append((t, y))
        while self._samples and (t - self._samples[0][0]) > 0.25:
            self._samples.popleft()
        ys = sum(v for _, v in self._samples) / len(self._samples)

        if self._ext_y is None:
            self._ext_y = ys
            self._ext_t = t
            return 0.0, cue_for_rate(0.0)

        if self._state == "seeking_down":
            if ys >= self._ext_y:
                self._ext_y = ys
                self._ext_t = t
            elif (self._ext_y - ys) >= self.min_amp:
                if not self._peaks or (self._ext_t - self._peaks[-1]) >= self.min_interval_sec:
                    self._peaks.append(self._ext_t)
                self._state = "seeking_up"
                self._ext_y = ys
                self._ext_t = t
        else:
            if ys <= self._ext_y:
                self._ext_y = ys
                self._ext_t = t
            elif (ys - self._ext_y) >= self.min_amp:
                self._state = "seeking_down"
                self._ext_y = ys
                self._ext_t = t

        rate = self.bpm(t)
        return rate, cue_for_rate(rate)

    def bpm(self, now_sec=None):
        if len(self._peaks) < 2:
            return 0.0
        if now_sec is not None and (now_sec - self._peaks[-1]) > 2.2:
            return 0.0
        intervals = [self._peaks[i] - self._peaks[i - 1] for i in range(1, len(self._peaks))]
        valid = [dt for dt in intervals if 0.25 <= dt <= 2.0]
        if not valid:
            return 0.0
        mean_dt = sum(valid) / len(valid)
        return 60.0 / mean_dt


class CprSession:
    """Live or DEMO DATA CPR coaching session polled incrementally."""

    def __init__(self, camera_index=0, demo=False, show_window=True):
        self.camera_index = camera_index
        self.demo = demo
        self.show_window = show_window
        self.tracker = CprRateTracker()
        self.cap = None
        self.pose = None
        self.mp_pose = None
        self.mp_draw = None
        self.source = "demo" if demo else "camera"
        self.start_t = time.monotonic()

    def start(self):
        self.start_t = time.monotonic()
        self.tracker.reset()
        if self.demo:
            self.source = "demo"
            return
        import cv2
        import mediapipe as mp

        cap = cv2.VideoCapture(self.camera_index)
        if not cap or not cap.isOpened():
            if cap:
                cap.release()
            self.demo = True
            self.source = "demo"
            return
        self.cap = cap
        self.mp_pose = mp.solutions.pose
        self.mp_draw = mp.solutions.drawing_utils
        self.pose = self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self.source = "camera"

    def step(self):
        """Process one frame and return (bpm, cue, source, blocked_person, quit_requested)."""
        t = time.monotonic() - self.start_t
        if self.demo:
            # Sample compression rate (~108 /min) tagged DEMO DATA; rate only, never depth.
            bpm = 108.0 + 4.0 * math.sin(t * 0.4)
            return bpm, cue_for_rate(bpm), "demo", False, False

        import cv2

        ok, frame = self.cap.read()
        if not ok or frame is None:
            return self.tracker.bpm(t), cue_for_rate(self.tracker.bpm(t)), self.source, False, False

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = self.pose.process(rgb)
        lm = res.pose_landmarks.landmark if res.pose_landmarks else None

        blocked = is_lying_person(lm)
        if blocked:
            self.tracker.reset()
            bpm, cue = 0.0, PERSON_STOP_MSG
        else:
            wy = extract_wrist_y(lm)
            bpm, cue = self.tracker.update(t, wy)

        quit_req = False
        if self.show_window:
            vis = frame.copy()
            if res.pose_landmarks:
                self.mp_draw.draw_landmarks(vis, res.pose_landmarks, self.mp_pose.POSE_CONNECTIONS)
            col = (40, 60, 240) if blocked else (40, 220, 80)
            cv2.putText(vis, f"CPR: {bpm:.0f} /min  {cue}", (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.62, col, 2)
            cv2.putText(
                vis,
                "Pillow or manikin only (side view). Rate only, not depth.",
                (16, vis.shape[0] - 16),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (200, 220, 255),
                1,
            )
            cv2.imshow("PulseTwin - CPR Coach (no frames saved)", vis)
            k = cv2.waitKey(1) & 0xFF
            if k in (27, ord("q"), ord("Q")):
                quit_req = True

        return bpm, cue, self.source, blocked, quit_req

    def close(self):
        if self.pose is not None:
            self.pose.close()
            self.pose = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        if self.show_window and not self.demo:
            import cv2
            cv2.destroyAllWindows()
