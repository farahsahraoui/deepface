# built-in dependencies
import math
import time
from typing import Any, List, Optional, Sequence, Tuple

# 3rd party dependencies
from numpy.typing import NDArray
import cv2

# project dependencies
from deepface.commons import folder_utils, weight_utils
from deepface.commons.logger import Logger

logger = Logger()

HAND_MODEL_FILE = "hand_landmarker.task"
HAND_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/latest/hand_landmarker.task"
)

# mediapipe hand landmark indices
WRIST = 0
THUMB = (1, 2, 3, 4)  # cmc, mcp, ip, tip
FINGERS = (
    (5, 6, 7, 8),  # index: mcp, pip, dip, tip
    (9, 10, 11, 12),  # middle
    (13, 14, 15, 16),  # ring
    (17, 18, 19, 20),  # pinky
)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)  # fmt: skip

HAND_COLOR = (0, 200, 255)
TIP_UP_COLOR = (0, 255, 0)
TIP_DOWN_COLOR = (0, 0, 255)

Point = Sequence[float]
# (handedness label, landmark pixel points, which of the five fingers are up)
HandResult = Tuple[str, List[Tuple[int, int]], List[bool]]


def _dist(a: Point, b: Point) -> float:
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def _angle(a: Point, b: Point, c: Point) -> float:
    """Angle in degrees at b, formed by the segments b->a and b->c."""
    ba = [x - y for x, y in zip(a, b)]
    bc = [x - y for x, y in zip(c, b)]
    norm = math.sqrt(sum(v * v for v in ba)) * math.sqrt(sum(v * v for v in bc))
    if norm == 0:
        return 0.0
    cos = sum(x * y for x, y in zip(ba, bc)) / norm
    return math.degrees(math.acos(max(-1.0, min(1.0, cos))))


def fingers_up(landmarks: Sequence[Point]) -> List[bool]:
    """
    Decide which fingers are held up.
    Args:
        landmarks: 21 hand landmarks as (x, y, z). World landmarks (metres) work
            best because they are the same whichever way the hand is turned.
    Returns:
        five booleans: thumb, index, middle, ring, pinky
    """
    wrist = landmarks[WRIST]

    # a finger is up when its tip is clearly further from the wrist than its middle
    # joint is. a curled finger folds its tip back in towards the palm.
    states = []
    for _, pip, _, tip in FINGERS:
        states.append(_dist(wrist, landmarks[tip]) > 1.1 * _dist(wrist, landmarks[pip]))

    # the thumb bends sideways, so the wrist test does not suit it. it is up when
    # it is straight and its tip sits well away from the base of the index finger.
    _, t_mcp, t_ip, t_tip = THUMB
    index_mcp = landmarks[FINGERS[0][0]]
    palm_width = _dist(index_mcp, landmarks[FINGERS[3][0]])
    thumb_straight = _angle(landmarks[t_mcp], landmarks[t_ip], landmarks[t_tip]) > 150
    thumb_out = _dist(landmarks[t_tip], index_mcp) > 0.8 * palm_width
    thumb_beyond_joint = _dist(landmarks[t_tip], index_mcp) > _dist(landmarks[t_ip], index_mcp)

    return [thumb_straight and thumb_out and thumb_beyond_joint] + states


def count_fingers(landmarks: Sequence[Point]) -> int:
    """Number of fingers held up on one hand (0 to 5)."""
    return sum(fingers_up(landmarks))


class HandCounter:
    """
    Finds hands in video frames with MediaPipe and counts the fingers each holds up.
    """

    def __init__(self, max_hands: int = 2):
        try:
            # pylint: disable=import-outside-toplevel
            import mediapipe as mp
            from mediapipe.tasks.python import vision
            from mediapipe.tasks.python.core.base_options import BaseOptions
        except ModuleNotFoundError as err:
            raise ImportError(
                "Finger counting needs mediapipe 0.10 or newer. "
                "Please install it using: pip install -U mediapipe"
            ) from err

        folder_utils.initialize_folder()
        model_path = weight_utils.download_weights_if_necessary(
            file_name=HAND_MODEL_FILE, source_url=HAND_MODEL_URL
        )
        options = vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._mp = mp
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._last_ts = -1
        logger.info("hand landmarker is built")

    def detect(self, img: NDArray[Any]) -> List[HandResult]:
        """
        Detect hands in a BGR frame.
        Returns:
            one (label, pixel_points, fingers_up) tuple per hand. label is "Left" or "Right"
            as mediapipe sees it.
        """
        # timestamps must strictly increase in video mode
        ts = max(int(time.time() * 1000), self._last_ts + 1)
        self._last_ts = ts

        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, ts)

        height, width = img.shape[:2]
        hands: List[HandResult] = []
        for i, image_landmarks in enumerate(result.hand_landmarks):
            points = [(int(lm.x * width), int(lm.y * height)) for lm in image_landmarks]
            world = result.hand_world_landmarks[i] if result.hand_world_landmarks else None
            coords = (
                [(lm.x, lm.y, lm.z) for lm in world]
                if world
                else [(lm.x * width, lm.y * height, lm.z * width) for lm in image_landmarks]
            )
            label = result.handedness[i][0].category_name if result.handedness else "Hand"
            hands.append((label, points, fingers_up(coords)))
        return hands

    def close(self) -> None:
        self._landmarker.close()


def overlay_hands(
    img: NDArray[Any],
    hands: List[HandResult],
) -> NDArray[Any]:
    """
    Draw each hand's skeleton, mark raised fingertips green and folded ones red, and
    write the finger count above the hand. A total is shown when more than one hand is up.
    """
    for _, points, states in hands:
        for a, b in HAND_CONNECTIONS:
            cv2.line(img, points[a], points[b], HAND_COLOR, 2)
        tips = [THUMB[3]] + [finger[3] for finger in FINGERS]
        for tip, is_up in zip(tips, states):
            cv2.circle(img, points[tip], 7, TIP_UP_COLOR if is_up else TIP_DOWN_COLOR, -1)

        count = sum(states)
        xs = [p[0] for p in points]
        ys = [p[1] for p in points]
        label = f"{count} finger" + ("" if count == 1 else "s")
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)
        x = max(0, min(xs))
        y = max(th + 10, min(ys) - 10)
        cv2.rectangle(img, (x, y - th - 8), (x + tw + 8, y + 4), (0, 0, 0), -1)
        cv2.putText(img, label, (x + 4, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, TIP_UP_COLOR, 2)

    if len(hands) > 1:
        total = sum(sum(states) for _, _, states in hands)
        label = f"Total: {total} fingers"
        height, width = img.shape[:2]
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
        x, y = width - tw - 20, height - 20
        cv2.rectangle(img, (x - 8, y - th - 8), (x + tw + 8, y + 8), (0, 0, 0), -1)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 1, TIP_UP_COLOR, 2)

    return img


def build_hand_counter(enable: bool) -> Optional[HandCounter]:
    """Build the hand counter, or explain why finger counting is off and carry on."""
    if not enable:
        return None
    try:
        return HandCounter()
    except ImportError as err:
        logger.warn(f"{err}. The stream will run without finger counting.")
    except Exception as err:  # pylint: disable=broad-except
        logger.warn(f"Finger counting is off: {err}")
    return None
