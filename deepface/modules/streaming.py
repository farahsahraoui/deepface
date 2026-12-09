# built-in dependencies
import os
from importlib import metadata
import threading
import time
import traceback
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, cast

# 3rd party dependencies
import numpy as np
from numpy.typing import NDArray
import cv2

# project dependencies
from deepface import DeepFace
from deepface.commons.logger import Logger
from deepface.modules import hands as hand_utils

logger = Logger()

# dependency configuration
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"


IDENTIFIED_IMG_SIZE = 112
TEXT_COLOR = (255, 255, 255)

# emotion labels shown on screen
EMOTION_LABELS_FR = {
    "angry": "colère",
    "disgust": "dégoût",
    "fear": "peur",
    "happy": "joie",
    "sad": "tristesse",
    "surprise": "surprise",
    "neutral": "neutre",
}

# fonts able to draw accented letters, tried in order (windows, linux, mac)
FONT_CANDIDATES = (
    "arial.ttf",
    "segoeui.ttf",
    "DejaVuSans.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    "/Library/Fonts/Arial.ttf",
    "/System/Library/Fonts/Supplemental/Arial.ttf",
)


# pylint: disable=unused-variable, too-many-positional-arguments, unused-argument
def analysis(
    db_path: str,
    model_name: str = "VGG-Face",
    detector_backend: str = "opencv",
    distance_metric: str = "cosine",
    enable_face_analysis: bool = True,
    source: int = 0,
    time_threshold: int = 5,
    frame_threshold: int = 5,
    anti_spoofing: bool = False,
    output_path: Optional[str] = None,
    debug: bool = False,
    count_fingers: bool = True,
) -> None:
    """
    Run real time face recognition and facial attribute analysis

    Args:
        db_path (string): Path to the folder containing image files. All detected faces
            in the database will be considered in the decision-making process.

        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face)

        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8n', 'yolov8m', 'yolov8l', 'yolov11n',
            'yolov11s', 'yolov11m', 'yolov11l', 'yolov12n', 'yolov12s', 'yolov12m', 'yolov12l'
            'centerface' or 'skip' (default is opencv).

        distance_metric (string): Metric for measuring similarity. Options: 'cosine',
            'euclidean', 'euclidean_l2', 'angular' (default is cosine).

        enable_face_analysis (bool): Flag to enable face analysis (default is True).

        source (Any): The source for the video stream (default is 0, which represents the
            default camera).

        time_threshold (int): how many seconds a recognized person keeps their name before
            the database is searched again for them (default is 5). The video itself never
            freezes: faces are analyzed continuously in the background.

        frame_threshold (int): no longer used, kept so existing calls still work.

        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).

        output_path (str): Path to save the output video. (default is None
            If None, no video is saved).

        debug (bool): set this to True to log how long each analysis takes

        count_fingers (bool): show how many fingers each visible hand holds up
            (default is True). Needs mediapipe.
    Returns:
        None
    """
    __validate_opencv_gui()

    # finger counting is optional: if mediapipe is missing the stream still runs
    hand_counter = hand_utils.build_hand_counter(enable=count_fingers)

    # initialize models
    build_demography_models(enable_face_analysis=enable_face_analysis)
    build_facial_recognition_model(model_name=model_name)
    # call a dummy find function for db_path once to create embeddings before starting webcam
    _ = search_identity(
        detected_face=np.zeros([224, 224, 3]),
        db_path=db_path,
        detector_backend=detector_backend,
        distance_metric=distance_metric,
        model_name=model_name,
    )

    cap = cv2.VideoCapture(source if isinstance(source, str) else int(source))
    if not cap.isOpened():
        logger.error(f"Cannot open video source: {source}")
        return

    # Get video properties
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS)

    # Ensure the output directory exists if output_path is provided
    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    # Initialize video writer if output_path is provided
    video_writer = (
        cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),  # type: ignore[attr-defined]
            fps,
            (width, height),
        )
        if output_path
        else None
    )

    if video_writer is not None and not video_writer.isOpened():
        video_writer.release()
        cap.release()
        raise ValueError(f"Cannot open video output: {output_path}")

    # live cameras (webcam, IP camera) are read in a background thread that keeps only the
    # newest frame, so the picture never lags behind because of an old buffered frame
    reader = LatestFrameReader(cap) if is_live_source(source) else None

    # faces and hands are analyzed in their own background threads on the newest frame,
    # while this loop shows every frame with the most recent results drawn on top
    face_worker = AnalysisWorker(
        FaceAnalyzer(
            db_path=db_path,
            model_name=model_name,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            enable_face_analysis=enable_face_analysis,
            anti_spoofing=anti_spoofing,
            recheck_seconds=time_threshold,
            debug=debug,
        ),
        name="face-analysis",
    )
    hand_worker = (
        AnalysisWorker(hand_counter.detect, name="hand-analysis")
        if hand_counter is not None
        else None
    )

    frame_interval = 1.0 / fps if reader is None and fps and fps > 0 else 0.0
    last_shown = 0.0

    try:
        while True:
            if reader is not None:
                has_frame, img = reader.read()
            else:
                has_frame, img = cap.read()
            if not has_frame or img is None:
                break

            face_worker.submit(img)
            if hand_worker is not None:
                hand_worker.submit(img)

            faces: List[FaceResult] = face_worker.latest() or []
            hands: List[hand_utils.HandResult] = (
                (hand_worker.latest() or []) if hand_worker is not None else []
            )

            display_img = draw_results(
                img=img.copy(), faces=faces, hands=hands, anti_spoofing=anti_spoofing
            )

            # Save the frame to output video if writer is initialized
            if video_writer:
                video_writer.write(display_img)

            # a video file plays at its own speed instead of as fast as it can be decoded
            if frame_interval:
                wait = frame_interval - (time.time() - last_shown)
                if wait > 0:
                    time.sleep(wait)
                last_shown = time.time()

            cv2.imshow("img", display_img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        # Release resources
        face_worker.stop()
        if hand_worker is not None:
            hand_worker.stop()
        if reader is not None:
            reader.stop()
        if hand_counter is not None:
            hand_counter.close()
        cap.release()
        if video_writer:
            video_writer.release()
        cv2.destroyAllWindows()


def is_live_source(source: Any) -> bool:
    """
    A webcam index or a network stream (IP Webcam, rtsp, ...) is live: only its newest
        frame matters. A video file is not: every frame of it should be shown.
    """
    if isinstance(source, int):
        return True
    text = str(source).strip().lower()
    return text.isdigit() or text.startswith(
        ("http://", "https://", "rtsp://", "rtsps://", "rtmp://", "udp://", "tcp://")
    )


class LatestFrameReader:  # pylint: disable=too-many-instance-attributes
    """
    Reads a live video source in a background thread and keeps only the newest frame.
        Cameras, IP cameras above all, queue frames up while the program is busy. Reading
        them all as they arrive means the window always shows what the camera sees now.
    """

    def __init__(self, cap: Any):
        self._cap = cap
        self._cond = threading.Condition()
        self._frame: Optional[NDArray[Any]] = None
        self._frame_id = 0
        self._shown_id = 0
        self._ended = False
        self._stopped = threading.Event()
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:  # pylint: disable=broad-except
            pass
        self._thread = threading.Thread(target=self._run, name="frame-reader", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stopped.is_set():
            has_frame, img = self._cap.read()
            with self._cond:
                if not has_frame or img is None:
                    self._ended = True
                else:
                    self._frame = img
                    self._frame_id += 1
                self._cond.notify_all()
            if self._ended:
                return

    def read(self, timeout: float = 5.0) -> Tuple[bool, Optional[NDArray[Any]]]:
        """
        Wait for a frame newer than the last one returned.
        Returns:
            (has_frame, frame). has_frame is False once the source stops sending frames.
            If no new frame comes within timeout, the last one is returned again so the
            window stays responsive.
        """
        with self._cond:
            self._cond.wait_for(
                lambda: self._ended or self._frame_id > self._shown_id, timeout=timeout
            )
            if self._frame_id > self._shown_id:
                self._shown_id = self._frame_id
                return True, self._frame
            if self._ended:
                return False, None
            return self._frame is not None, self._frame

    def stop(self) -> None:
        self._stopped.set()
        self._thread.join(timeout=2)


class AnalysisWorker:
    """
    Runs a slow function in a background thread on the newest frame it was given.
        Frames that arrive while it is busy are skipped, so it never falls behind, and
        the display loop can keep showing every frame with the latest result.
    """

    def __init__(self, func: Callable[[NDArray[Any]], Any], name: str):
        self._func = func
        self._cond = threading.Condition()
        self._pending: Optional[NDArray[Any]] = None
        self._result: Any = None
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name=name, daemon=True)
        self._thread.start()

    def submit(self, img: NDArray[Any]) -> None:
        """Hand over the newest frame. A frame that was not picked up yet is replaced."""
        with self._cond:
            self._pending = img
            self._cond.notify()

    def latest(self) -> Any:
        """The result of the most recent analysis, None before the first one is done."""
        with self._cond:
            return self._result

    def _run(self) -> None:
        while True:
            with self._cond:
                self._cond.wait_for(lambda: self._stopped or self._pending is not None)
                if self._stopped:
                    return
                img = cast(NDArray[Any], self._pending)
                self._pending = None
            try:
                result = self._func(img)
            except Exception as err:  # pylint: disable=broad-except
                logger.error(f"{self._thread.name} failed: {err} - {traceback.format_exc()}")
                continue
            with self._cond:
                self._result = result

    def stop(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        # the current analysis may take a moment, do not wait for it forever
        self._thread.join(timeout=5)


@dataclass
class FaceResult:
    """What the stream shows for one face."""

    coordinates: Tuple[int, int, int, int, bool, float]
    emotion: Optional[Dict[str, float]] = None
    name: Optional[str] = None
    target_img: Optional[NDArray[Any]] = None
    confidence: float = 0


class FaceAnalyzer:  # pylint: disable=too-many-instance-attributes, too-few-public-methods
    """
    Finds the faces in a frame, reads their emotion and recognizes who they are.
        Searching the database is the slowest step, so a face that stays in view keeps its
        name and is searched again only every recheck_seconds (every second if unknown).
        Emotions are read on every pass and smoothed a little so they do not flicker.
    """

    UNKNOWN_RECHECK_SECONDS = 1.0
    EMOTION_SMOOTHING = 0.5  # weight of the newest reading

    def __init__(
        self,
        db_path: str,
        model_name: str,
        detector_backend: str,
        distance_metric: str,
        enable_face_analysis: bool,
        anti_spoofing: bool,
        recheck_seconds: float,
        debug: bool = False,
    ):
        self.db_path = db_path
        self.model_name = model_name
        self.detector_backend = detector_backend
        self.distance_metric = distance_metric
        self.enable_face_analysis = enable_face_analysis
        self.anti_spoofing = anti_spoofing
        self.recheck_seconds = recheck_seconds
        self.debug = debug
        # faces seen in the previous pass, with when they were last searched
        self._tracks: List[Tuple[FaceResult, float]] = []

    def __call__(self, img: NDArray[Any]) -> List[FaceResult]:
        tic = time.time()
        faces_coordinates = grab_facial_areas(
            img=img, detector_backend=self.detector_backend, anti_spoofing=self.anti_spoofing
        )
        detected_faces = extract_facial_areas(img=img, faces_coordinates=faces_coordinates)

        now = time.time()
        results: List[FaceResult] = []
        tracks: List[Tuple[FaceResult, float]] = []
        unmatched = list(self._tracks)
        for coordinates, detected_face in zip(faces_coordinates, detected_faces):
            previous = _pop_closest_track(unmatched, coordinates)
            face = FaceResult(coordinates=coordinates)

            if self.enable_face_analysis:
                emotion = analyze_emotion(detected_face)
                if emotion is not None and previous is not None and previous[0].emotion:
                    emotion = _blend(previous[0].emotion, emotion, self.EMOTION_SMOOTHING)
                face.emotion = emotion

            checked_at = now
            needs_search = True
            if previous is not None:
                last, last_checked = previous
                wait = (
                    self.recheck_seconds if last.name is not None else self.UNKNOWN_RECHECK_SECONDS
                )
                if now - last_checked < wait:
                    face.name, face.target_img, face.confidence = (
                        last.name,
                        last.target_img,
                        last.confidence,
                    )
                    checked_at = last_checked
                    needs_search = False
            if needs_search:
                face.name, face.target_img, face.confidence = search_identity(
                    detected_face=detected_face,
                    db_path=self.db_path,
                    detector_backend=self.detector_backend,
                    distance_metric=self.distance_metric,
                    model_name=self.model_name,
                )

            results.append(face)
            tracks.append((face, checked_at))

        self._tracks = tracks
        if self.debug:
            logger.info(f"analyzed {len(results)} face(s) in {time.time() - tic:.2f}s")
        return results


def _pop_closest_track(
    tracks: List[Tuple[FaceResult, float]],
    coordinates: Tuple[int, int, int, int, bool, float],
) -> Optional[Tuple[FaceResult, float]]:
    """Take out the previous face that overlaps this one the most, if any overlaps enough."""
    best_idx, best_iou = -1, 0.3
    for idx, (face, _) in enumerate(tracks):
        iou = _iou(face.coordinates[:4], coordinates[:4])
        if iou > best_iou:
            best_idx, best_iou = idx, iou
    return tracks.pop(best_idx) if best_idx >= 0 else None


def _iou(a: Sequence[int], b: Sequence[int]) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0


def _blend(old: Dict[str, float], new: Dict[str, float], weight: float) -> Dict[str, float]:
    return {key: weight * value + (1 - weight) * old.get(key, value) for key, value in new.items()}


def analyze_emotion(detected_face: NDArray[Any]) -> Optional[Dict[str, float]]:
    """Emotion probabilities (0-100) of an already cropped face."""
    demographies: List[Dict[str, Any]] = cast(
        List[Dict[str, Any]],
        DeepFace.analyze(
            img_path=detected_face,
            actions=("emotion",),
            detector_backend="skip",
            enforce_detection=False,
            silent=True,
        ),
    )
    if len(demographies) == 0:
        return None
    return {key: float(value) for key, value in demographies[0]["emotion"].items()}


def draw_results(
    img: NDArray[Any],
    faces: List[FaceResult],
    hands: List[hand_utils.HandResult],
    anti_spoofing: bool = False,
) -> NDArray[Any]:
    """Draw the latest analysis results onto a frame."""
    for face in faces:
        x, y, w, h, _, _ = face.coordinates
        img = highlight_facial_areas(
            img=img, faces_coordinates=[face.coordinates], anti_spoofing=anti_spoofing
        )
        if face.emotion:
            img = overlay_emotion(img=img, emotion_probas=face.emotion, x=x, y=y, w=w, h=h)
        img = overlay_name(img=img, name=face.name, x=x, y=y, w=w, h=h)
        if face.name is not None and face.target_img is not None:
            img = overlay_identified_face(
                img=img,
                target_img=face.target_img,
                label=face.name,
                x=x,
                y=y,
                w=w,
                h=h,
                confidence=face.confidence,
            )
    return hand_utils.overlay_hands(img=img, hands=hands)


def build_facial_recognition_model(model_name: str) -> None:
    """
    Build facial recognition model
    Args:
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
    Returns
        input_shape (tuple): input shape of given facial recognitio n model.
    """
    _ = DeepFace.build_model(task="facial_recognition", model_name=model_name)
    logger.info(f"{model_name} is built")


def search_identity(
    detected_face: NDArray[Any],
    db_path: str,
    model_name: str,
    detector_backend: str,
    distance_metric: str,
) -> Tuple[Optional[str], Optional[NDArray[Any]], float]:
    """
    Search an identity in facial database.
    Args:
        detected_face (np.ndarray): extracted individual facial image
        db_path (string): Path to the folder containing image files. All detected faces
            in the database will be considered in the decision-making process.
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8', 'yolov11n', 'yolov11s', 'yolov11m',
            'centerface' or 'skip' (default is opencv).
        distance_metric (string): Metric for measuring similarity. Options: 'cosine',
            'euclidean', 'euclidean_l2', 'angular', (default is cosine).
    Returns:
        result (tuple): result consisting of following objects
            identified image path (str)
            identified image itself (np.ndarray)
    """
    target_path = None
    target_img = None
    confidence = 0
    try:
        results = cast(
            List[List[Dict[str, Any]]],
            DeepFace.find(
                img_path=detected_face,
                db_path=db_path,
                model_name=model_name,
                detector_backend=detector_backend,
                distance_metric=distance_metric,
                enforce_detection=False,
                silent=True,
                return_type="dict",
            ),
        )
    except ValueError as err:
        if f"No item found in {db_path}" in str(err):
            logger.warn(
                f"No item is found in {db_path}."
                "So, no facial recognition analysis will be performed."
            )
            results = []
        else:
            raise err
    if len(results) == 0:
        # you may consider to return unknown person's image here
        return target_path, target_img, confidence

    # detected face is coming from parent, safe to access 1st index
    candidates = results[0]

    if len(candidates) == 0:
        return target_path, target_img, confidence

    # candidates are sorted by distance, so 1st one is the closest
    candidate = candidates[0]
    target_path = candidate["identity"]
    confidence = candidate["confidence"]
    logger.info(f"Hello, {target_path} (confidence: {confidence}%)")

    target_img = load_identity_image(target_path=target_path, detector_backend=detector_backend)

    return (
        identity_name(target_path=target_path, db_path=db_path),
        target_img,
        confidence,
    )


@lru_cache(maxsize=128)
def load_identity_image(target_path: str, detector_backend: str) -> NDArray[Any]:
    """
    The matched database photo, cropped to its face when it has exactly one, at
        IDENTIFIED_IMG_SIZE. Cached, because the same person is matched again and again.
    """
    target_objs: List[Dict[str, Any]] = cast(
        List[Dict[str, Any]],
        DeepFace.extract_faces(
            img_path=target_path,
            detector_backend=detector_backend,
            enforce_detection=False,
            align=True,
        ),
    )

    # extract facial area of the identified image if and only if it has one face
    # otherwise, show image as is
    if len(target_objs) == 1:
        target_img = target_objs[0]["face"] * 255
        target_img = target_img[:, :, ::-1]
    else:
        target_img = cv2.imread(target_path)

    resized = cv2.resize(target_img, (IDENTIFIED_IMG_SIZE, IDENTIFIED_IMG_SIZE))
    return cast(NDArray[Any], resized.astype(np.uint8))


def identity_name(target_path: str, db_path: str) -> str:
    """
    Turn a matched database image path into a person's name.
        db/farah.jpg -> farah
        db/farah/photo_1.jpg -> farah (sub folder name is the person's name)
    Args:
        target_path (str): path of the matched image in the database
        db_path (str): database folder
    Returns:
        name (str): person's name
    """
    try:
        relative = os.path.relpath(target_path, db_path)
    except ValueError:  # e.g. different drives on windows
        relative = os.path.basename(target_path)
    parts = [part for part in relative.replace("\\", "/").split("/") if part not in ("", ".")]
    if len(parts) > 1 and parts[0] != "..":
        return parts[0]
    return os.path.splitext(os.path.basename(target_path))[0]


def __validate_opencv_gui() -> None:
    """
    Streaming shows frames in a window, which requires the gui features of opencv.
        deepface depends on opencv-contrib-python-headless, which does not have them.
        opencv-contrib-python is recommended, because opencv-python overwrites the cv2 module
        and it does not have cascade classifier since opencv 5.
    """
    for package in ["opencv-python", "opencv-contrib-python"]:
        try:
            metadata.distribution(package)
            return
        except metadata.PackageNotFoundError:
            continue

    raise ImportError(
        "Streaming requires opencv-contrib-python because it shows frames in a window, "
        "but deepface depends on opencv-contrib-python-headless, which cannot. "
        "Please install it using 'pip install opencv-contrib-python'."
    )


def build_demography_models(enable_face_analysis: bool) -> None:
    """
    Build demography analysis models
    Args:
        enable_face_analysis (bool): Flag to enable face analysis (default is True).
    Returns:
        None
    """
    if enable_face_analysis is False:
        return
    DeepFace.build_model(task="facial_attribute", model_name="Emotion")
    logger.info("Emotion model is just built")


def highlight_facial_areas(
    img: NDArray[Any],
    faces_coordinates: List[Tuple[int, int, int, int, bool, float]],
    anti_spoofing: bool = False,
) -> NDArray[Any]:
    """
    Highlight detected faces with rectangles in the given image
    Args:
        img (np.ndarray): image itself
        faces_coordinates (list): list of face coordinates as tuple with x, y, w and h
            also is_real and antispoof_score keys
        anti_spoofing (boolean): Flag to enable anti spoofing (default is False).
    Returns:
        img (np.ndarray): image with highlighted facial areas
    """
    for x, y, w, h, is_real, antispoof_score in faces_coordinates:
        # highlight facial area with rectangle

        if anti_spoofing is False:
            color = (67, 67, 67)
        else:
            if is_real is True:
                color = (0, 255, 0)
            else:
                color = (0, 0, 255)
        cv2.rectangle(img, (x, y), (x + w, y + h), color, 1)
    return img


def countdown_to_freeze(
    img: NDArray[Any],
    faces_coordinates: List[Tuple[int, int, int, int, bool, float]],
    frame_threshold: int,
    num_frames_with_faces: int,
) -> NDArray[Any]:
    """
    Highlight time to freeze in the image's facial areas
    Args:
        img (np.ndarray): image itself
        faces_coordinates (list): list of face coordinates as tuple with x, y, w and h
        frame_threshold (int): how many sequantial frames required with face(s) to freeze
        num_frames_with_faces (int): how many sequantial frames do we have with face(s)
    Returns:
        img (np.ndarray): image with counter values
    """
    for x, y, w, h, is_real, antispoof_score in faces_coordinates:
        cv2.putText(
            img,
            str(frame_threshold - (num_frames_with_faces % frame_threshold)),
            (int(x + w / 4), int(y + h / 1.5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            4,
            (255, 255, 255),
            2,
        )
    return img


def countdown_to_release(
    img: Optional[NDArray[Any]], tic: float, time_threshold: int
) -> Optional[NDArray[Any]]:
    """
    Highlight time to release the freezing in the image top left area
    Args:
        img (np.ndarray): image itself
        tic (float): time specifying when freezing started
        time_threshold (int): freeze time threshold
    Returns:
        img (np.ndarray): image with time to release the freezing
    """
    # do not take any action if it is not frozen yet
    if img is None:
        return img
    toc = time.time()
    time_left = int(time_threshold - (toc - tic) + 1)
    cv2.rectangle(img, (10, 10), (90, 50), (67, 67, 67), -10)
    cv2.putText(
        img,
        str(time_left),
        (40, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 255, 255),
        1,
    )
    return img


def grab_facial_areas(
    img: NDArray[Any],
    detector_backend: str,
    threshold: int = 130,
    anti_spoofing: bool = False,
) -> List[Tuple[int, int, int, int, bool, float]]:
    """
    Find facial area coordinates in the given image
    Args:
        img (np.ndarray): image itself
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8', 'yolov11n', 'yolov11s', 'yolov11m',
            'centerface' or 'skip' (default is opencv).
        threshold (int): threshold for facial area, discard smaller ones
    Returns
        result (list): list of tuple with x, y, w and h coordinates
    """
    try:
        face_objs: List[Dict[str, Any]] = cast(
            List[Dict[str, Any]],
            DeepFace.extract_faces(
                img_path=img,
                detector_backend=detector_backend,
                # you may consider to extract with larger expanding value
                expand_percentage=0,
                anti_spoofing=anti_spoofing,
            ),
        )
        faces = [
            (
                face_obj["facial_area"]["x"],
                face_obj["facial_area"]["y"],
                face_obj["facial_area"]["w"],
                face_obj["facial_area"]["h"],
                face_obj.get("is_real", True),
                face_obj.get("antispoof_score", 0),
            )
            for face_obj in face_objs
            if face_obj["facial_area"]["w"] > threshold
        ]
        return faces
    except:  # to avoid exception if no face detected
        return []


def extract_facial_areas(
    img: NDArray[Any], faces_coordinates: List[Tuple[int, int, int, int, bool, float]]
) -> List[NDArray[Any]]:
    """
    Extract facial areas as numpy array from given image
    Args:
        img (np.ndarray): image itself
        faces_coordinates (list): list of facial area coordinates as tuple with
            x, y, w and h values also is_real and antispoof_score keys
    Returns:
        detected_faces (list): list of detected facial area images
    """
    detected_faces = []
    for x, y, w, h, is_real, antispoof_score in faces_coordinates:
        detected_face = img[int(y) : int(y + h), int(x) : int(x + w)]
        detected_faces.append(detected_face)
    return detected_faces


def identify_faces(
    detected_faces: List[NDArray[Any]],
    db_path: str,
    detector_backend: str,
    distance_metric: str,
    model_name: str,
) -> List[Tuple[Optional[str], Optional[NDArray[Any]], float]]:
    """
    Search every detected face in the database
    Args:
        detected_faces (list): list of extracted detected face images as numpy
        db_path, detector_backend, distance_metric, model_name: see search_identity
    Returns:
        matches (list): (name, matched image, confidence) per face, name is None if unknown
    """
    return [
        search_identity(
            detected_face=detected_face,
            db_path=db_path,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            model_name=model_name,
        )
        for detected_face in detected_faces
    ]


def perform_facial_recognition(
    img: NDArray[Any],
    detected_faces: List[NDArray[Any]],
    faces_coordinates: List[Tuple[int, int, int, int, bool, float]],
    db_path: str,
    detector_backend: str,
    distance_metric: str,
    model_name: str,
    matches: Optional[List[Tuple[Optional[str], Optional[NDArray[Any]], float]]] = None,
) -> Tuple[NDArray[Any], List[Optional[str]]]:
    """
    Perform facial recognition
    Args:
        img (np.ndarray): image itself
        detected_faces (list): list of extracted detected face images as numpy
        faces_coordinates (list): list of facial area coordinates as tuple with
            x, y, w and h values also is_real and antispoof_score keys
        db_path (string): Path to the folder containing image files. All detected faces
            in the database will be considered in the decision-making process.
        detector_backend (string): face detector backend. Options: 'opencv', 'retinaface',
            'mtcnn', 'ssd', 'dlib', 'mediapipe', 'yolov8', 'yolov11n', 'yolov11s',
            'yolov11m', 'centerface' or 'skip' (default is opencv).
        distance_metric (string): Metric for measuring similarity. Options: 'cosine',
            'euclidean', 'euclidean_l2', 'angular' (default is cosine).
        model_name (str): Model for face recognition. Options: VGG-Face, Facenet, Facenet512,
            OpenFace, DeepFace, DeepID, Dlib, ArcFace, SFace and GhostFaceNet (default is VGG-Face).
        matches (list): results of identify_faces, searched here if not given
    Returns:
        img (np.ndarray): image with identified face informations
        identities (list): name of each face in faces_coordinates, None if unidentified
    """
    if matches is None:
        matches = identify_faces(
            detected_faces=detected_faces,
            db_path=db_path,
            detector_backend=detector_backend,
            distance_metric=distance_metric,
            model_name=model_name,
        )
    identities: List[Optional[str]] = []
    for idx, (x, y, w, h, is_real, antispoof_score) in enumerate(faces_coordinates):
        target_label, target_img, confidence = matches[idx]
        identities.append(target_label)

        img = overlay_name(img=img, name=target_label, x=x, y=y, w=w, h=h)

        if target_label is None or target_img is None:
            continue

        img = overlay_identified_face(
            img=img,
            target_img=target_img,
            label=target_label,
            x=x,
            y=y,
            w=w,
            h=h,
            confidence=confidence,
        )

    return img, identities


def perform_demography_analysis(
    enable_face_analysis: bool,
    img: NDArray[Any],
    faces_coordinates: List[Tuple[int, int, int, int, bool, float]],
    detected_faces: List[NDArray[Any]],
) -> NDArray[Any]:
    """
    Perform emotion analysis on given image (age and gender are not predicted)
    Args:
        enable_face_analysis (bool): Flag to enable face analysis.
        img (np.ndarray): image itself
        faces_coordinates (list): list of face coordinates as tuple with
            x, y, w and h values also is_real and antispoof_score keys
        detected_faces (list): list of extracted detected face images as numpy
    Returns:
        img (np.ndarray): image with analyzed demography information
    """
    if enable_face_analysis is False:
        return img
    for idx, (x, y, w, h, is_real, antispoof_score) in enumerate(faces_coordinates):
        emotion = analyze_emotion(detected_faces[idx])
        if emotion is None:
            continue
        img = overlay_emotion(img=img, emotion_probas=emotion, x=x, y=y, w=w, h=h)
    return img


def overlay_name(
    img: NDArray[Any], name: Optional[str], x: int, y: int, w: int, h: int
) -> NDArray[Any]:
    """
    Write the person's name in a bar attached to the bottom of the face box
    Args:
        img (np.ndarray): image itself
        name (str): identified person's name, None shows "Unknown"
        x (int): x coordinate of the face on the given image
        y (int): y coordinate of the face on the given image
        w (int): w coordinate of the face on the given image
        h (int): h coordinate of the face on the given image
    Returns:
        img (np.ndarray): image with the name bar
    """
    label = name if name is not None else "Unknown"
    # green for known people, gray for unknown ones (BGR)
    bar_color = (80, 175, 76) if name is not None else (67, 67, 67)
    bar_height = 24

    # below the face if there is room, otherwise inside the bottom of the face box
    top = y + h if y + h + bar_height <= img.shape[0] else y + h - bar_height
    cv2.rectangle(img, (x, top), (x + w, top + bar_height), bar_color, cv2.FILLED)
    cv2.putText(
        img,
        label,
        (x + 5, top + bar_height - 7),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        TEXT_COLOR,
        1,
    )
    return img


def overlay_identified_face(
    img: NDArray[Any],
    target_img: NDArray[Any],
    label: str,
    x: int,
    y: int,
    w: int,
    h: int,
    confidence: float,
) -> NDArray[Any]:
    """
    Overlay the identified face onto image itself
    Args:
        img (np.ndarray): image itself
        target_img (np.ndarray): identified face's image
        label (str): name of the identified face
        x (int): x coordinate of the face on the given image
        y (int): y coordinate of the face on the given image
        w (int): w coordinate of the face on the given image
        h (int): h coordinate of the face on the given image
        confidence (float): confidence score of the identified face
    Returns:
        img (np.ndarray): image with overlayed identity
    """

    # show classification label with confidence
    label = f"{label} ({confidence}%)"
    try:
        if y - IDENTIFIED_IMG_SIZE > 0 and x + w + IDENTIFIED_IMG_SIZE < img.shape[1]:
            # top right
            img[
                y - IDENTIFIED_IMG_SIZE : y,
                x + w : x + w + IDENTIFIED_IMG_SIZE,
            ] = target_img

            overlay = img.copy()
            opacity = 0.4
            cv2.rectangle(
                img,
                (x + w, y),
                (x + w + IDENTIFIED_IMG_SIZE, y + 20),
                (46, 200, 255),
                cv2.FILLED,
            )
            cv2.addWeighted(
                overlay,
                opacity,
                img,
                1 - opacity,
                0,
                img,
            )

            cv2.putText(
                img,
                label,
                (x + w, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                1,
            )

            # connect face and text
            cv2.line(
                img,
                (x + int(w / 2), y),
                (x + 3 * int(w / 4), y - int(IDENTIFIED_IMG_SIZE / 2)),
                (67, 67, 67),
                1,
            )
            cv2.line(
                img,
                (x + 3 * int(w / 4), y - int(IDENTIFIED_IMG_SIZE / 2)),
                (x + w, y - int(IDENTIFIED_IMG_SIZE / 2)),
                (67, 67, 67),
                1,
            )

        elif y + h + IDENTIFIED_IMG_SIZE < img.shape[0] and x - IDENTIFIED_IMG_SIZE > 0:
            # bottom left
            img[
                y + h : y + h + IDENTIFIED_IMG_SIZE,
                x - IDENTIFIED_IMG_SIZE : x,
            ] = target_img

            overlay = img.copy()
            opacity = 0.4
            cv2.rectangle(
                img,
                (x - IDENTIFIED_IMG_SIZE, y + h - 20),
                (x, y + h),
                (46, 200, 255),
                cv2.FILLED,
            )
            cv2.addWeighted(
                overlay,
                opacity,
                img,
                1 - opacity,
                0,
                img,
            )

            cv2.putText(
                img,
                label,
                (x - IDENTIFIED_IMG_SIZE, y + h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                1,
            )

            # connect face and text
            cv2.line(
                img,
                (x + int(w / 2), y + h),
                (
                    x + int(w / 2) - int(w / 4),
                    y + h + int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (67, 67, 67),
                1,
            )
            cv2.line(
                img,
                (
                    x + int(w / 2) - int(w / 4),
                    y + h + int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (x, y + h + int(IDENTIFIED_IMG_SIZE / 2)),
                (67, 67, 67),
                1,
            )

        elif y - IDENTIFIED_IMG_SIZE > 0 and x - IDENTIFIED_IMG_SIZE > 0:
            # top left
            img[y - IDENTIFIED_IMG_SIZE : y, x - IDENTIFIED_IMG_SIZE : x] = target_img

            overlay = img.copy()
            opacity = 0.4
            cv2.rectangle(
                img,
                (x - IDENTIFIED_IMG_SIZE, y),
                (x, y + 20),
                (46, 200, 255),
                cv2.FILLED,
            )
            cv2.addWeighted(
                overlay,
                opacity,
                img,
                1 - opacity,
                0,
                img,
            )

            cv2.putText(
                img,
                label,
                (x - IDENTIFIED_IMG_SIZE, y + 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                1,
            )

            # connect face and text
            cv2.line(
                img,
                (x + int(w / 2), y),
                (
                    x + int(w / 2) - int(w / 4),
                    y - int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (67, 67, 67),
                1,
            )
            cv2.line(
                img,
                (
                    x + int(w / 2) - int(w / 4),
                    y - int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (x, y - int(IDENTIFIED_IMG_SIZE / 2)),
                (67, 67, 67),
                1,
            )

        elif (
            x + w + IDENTIFIED_IMG_SIZE < img.shape[1]
            and y + h + IDENTIFIED_IMG_SIZE < img.shape[0]
        ):
            # bottom righ
            img[
                y + h : y + h + IDENTIFIED_IMG_SIZE,
                x + w : x + w + IDENTIFIED_IMG_SIZE,
            ] = target_img

            overlay = img.copy()
            opacity = 0.4
            cv2.rectangle(
                img,
                (x + w, y + h - 20),
                (x + w + IDENTIFIED_IMG_SIZE, y + h),
                (46, 200, 255),
                cv2.FILLED,
            )
            cv2.addWeighted(
                overlay,
                opacity,
                img,
                1 - opacity,
                0,
                img,
            )

            cv2.putText(
                img,
                label,
                (x + w, y + h - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                TEXT_COLOR,
                1,
            )

            # connect face and text
            cv2.line(
                img,
                (x + int(w / 2), y + h),
                (
                    x + int(w / 2) + int(w / 4),
                    y + h + int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (67, 67, 67),
                1,
            )
            cv2.line(
                img,
                (
                    x + int(w / 2) + int(w / 4),
                    y + h + int(IDENTIFIED_IMG_SIZE / 2),
                ),
                (x + w, y + h + int(IDENTIFIED_IMG_SIZE / 2)),
                (67, 67, 67),
                1,
            )
        else:
            logger.info("cannot put facial recognition info on the image")
    except Exception as err:  # pylint: disable=broad-except
        logger.error(f"{str(err)} - {traceback.format_exc()}")
    return img


@lru_cache(maxsize=8)
def _load_font(size: int) -> Any:
    """A truetype font of the given pixel size, or None if Pillow or a font is missing."""
    try:
        # pylint: disable=import-outside-toplevel
        from PIL import ImageFont
    except ImportError:
        return None
    for candidate in FONT_CANDIDATES:
        try:
            return ImageFont.truetype(candidate, size)
        except OSError:
            continue
    try:
        return ImageFont.load_default(size=size)  # Pillow 10.1 or newer
    except (TypeError, OSError):
        return None


@lru_cache(maxsize=256)
def _text_mask(text: str, size: int) -> Optional[Tuple[NDArray[Any], int]]:
    """The text drawn once as a grayscale mask, with its ascent. Cached per label."""
    font = _load_font(size)
    if font is None:
        return None
    # pylint: disable=import-outside-toplevel
    from PIL import Image, ImageDraw

    ascent, descent = font.getmetrics()
    width = max(1, int(font.getlength(text)) + 2)
    canvas = Image.new("L", (width, ascent + descent))
    ImageDraw.Draw(canvas).text((0, 0), text, font=font, fill=255)
    return np.asarray(canvas), ascent


def put_text(
    img: NDArray[Any],
    text: str,
    org: Tuple[int, int],
    color: Tuple[int, int, int] = TEXT_COLOR,
    size: int = 15,
) -> NDArray[Any]:
    """
    Write text that may hold accents (é, è, û, ...), which cv2.putText cannot draw.
        org is the bottom left corner of the text, as in cv2.putText. Falls back to
        cv2.putText without accents if Pillow or a font is missing.
    """
    rendered = _text_mask(text, size)
    if rendered is None:
        plain = "".join(
            c for c in unicodedata.normalize("NFKD", text) if not unicodedata.combining(c)
        )
        cv2.putText(img, plain, org, cv2.FONT_HERSHEY_SIMPLEX, size / 30, color, 1)
        return img

    mask, ascent = rendered
    x, y = int(org[0]), int(org[1]) - ascent
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + mask.shape[1], img.shape[1]), min(y + mask.shape[0], img.shape[0])
    if x0 >= x1 or y0 >= y1:
        return img
    alpha = mask[y0 - y : y1 - y, x0 - x : x1 - x, None].astype(np.float32) / 255
    roi = img[y0:y1, x0:x1].astype(np.float32)
    img[y0:y1, x0:x1] = (roi * (1 - alpha) + np.array(color, np.float32) * alpha).astype(img.dtype)
    return img


def overlay_emotion(
    img: NDArray[Any], emotion_probas: Dict[str, float], x: int, y: int, w: int, h: int
) -> NDArray[Any]:
    """
    Overlay the analyzed emotion of face onto image itself
    Args:
        img (np.ndarray): image itself
        emotion_probas (dict): probability of different emotionas dictionary
        x (int): x coordinate of the face on the given image
        y (int): y coordinate of the face on the given image
        w (int): w coordinate of the face on the given image
        h (int): h coordinate of the face on the given image
    Returns:
        img (np.ndarray): image with overlay emotion analsis results
    """
    emotions = sorted(emotion_probas.items(), key=lambda item: item[1], reverse=True)

    # background of mood box

    # transparency
    overlay = img.copy()
    opacity = 0.4

    # put gray background to the right of the detected image
    if x + w + IDENTIFIED_IMG_SIZE < img.shape[1]:
        cv2.rectangle(
            img,
            (x + w, y),
            (x + w + IDENTIFIED_IMG_SIZE, y + h),
            (64, 64, 64),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, opacity, img, 1 - opacity, 0, img)

    # put gray background to the left of the detected image
    elif x - IDENTIFIED_IMG_SIZE > 0:
        cv2.rectangle(
            img,
            (x - IDENTIFIED_IMG_SIZE, y),
            (x, y + h),
            (64, 64, 64),
            cv2.FILLED,
        )
        cv2.addWeighted(overlay, opacity, img, 1 - opacity, 0, img)

    for index, (current_emotion, score) in enumerate(emotions):
        emotion_label = EMOTION_LABELS_FR.get(current_emotion, current_emotion)
        emotion_score = score / 100

        filled_bar_x = 35  # this is the size if an emotion is 100%
        bar_x = int(filled_bar_x * emotion_score)

        if x + w + IDENTIFIED_IMG_SIZE < img.shape[1]:

            text_location_y = y + 20 + (index + 1) * 20
            text_location_x = x + w

            if text_location_y < y + h:
                put_text(img, emotion_label, (text_location_x, text_location_y), TEXT_COLOR)

                cv2.rectangle(
                    img,
                    (x + w + 70, y + 13 + (index + 1) * 20),
                    (
                        x + w + 70 + bar_x,
                        y + 13 + (index + 1) * 20 + 5,
                    ),
                    (255, 255, 255),
                    cv2.FILLED,
                )

        elif x - IDENTIFIED_IMG_SIZE > 0:

            text_location_y = y + 20 + (index + 1) * 20
            text_location_x = x - IDENTIFIED_IMG_SIZE

            if text_location_y <= y + h:
                put_text(img, emotion_label, (text_location_x, text_location_y), TEXT_COLOR)

                cv2.rectangle(
                    img,
                    (
                        x - IDENTIFIED_IMG_SIZE + 70,
                        y + 13 + (index + 1) * 20,
                    ),
                    (
                        x - IDENTIFIED_IMG_SIZE + 70 + bar_x,
                        y + 13 + (index + 1) * 20 + 5,
                    ),
                    (255, 255, 255),
                    cv2.FILLED,
                )

    return img


def overlay_age_gender(
    img: NDArray[Any], apparent_age: float, gender: str, x: int, y: int, w: int, h: int
) -> NDArray[Any]:
    """
    Overlay the analyzed age and gender of face onto image itself
    Args:
        img (np.ndarray): image itself
        apparent_age (float): analyzed apparent age
        gender (str): analyzed gender
        x (int): x coordinate of the face on the given image
        y (int): y coordinate of the face on the given image
        w (int): w coordinate of the face on the given image
        h (int): h coordinate of the face on the given image
    Returns:
        img (np.ndarray): image with overlay age and gender analsis results
    """
    logger.debug(f"{apparent_age} years old {gender}")
    analysis_report = f"{int(apparent_age)} {gender}"

    info_box_color = (46, 200, 255)

    # show its age and gender on the top of the image
    if y - IDENTIFIED_IMG_SIZE + int(IDENTIFIED_IMG_SIZE / 5) > 0:

        triangle_coordinates = np.array(
            [
                (x + int(w / 2), y),
                (
                    x + int(w / 2) - int(w / 10),
                    y - int(IDENTIFIED_IMG_SIZE / 3),
                ),
                (
                    x + int(w / 2) + int(w / 10),
                    y - int(IDENTIFIED_IMG_SIZE / 3),
                ),
            ]
        )

        cv2.drawContours(
            img,
            [triangle_coordinates],  # type: ignore[list-item]
            0,
            info_box_color,
            -1,
        )

        cv2.rectangle(
            img,
            (
                x + int(w / 5),
                y - IDENTIFIED_IMG_SIZE + int(IDENTIFIED_IMG_SIZE / 5),
            ),
            (x + w - int(w / 5), y - int(IDENTIFIED_IMG_SIZE / 3)),
            info_box_color,
            cv2.FILLED,
        )

        cv2.putText(
            img,
            analysis_report,
            (x + int(w / 3.5), y - int(IDENTIFIED_IMG_SIZE / 2.1)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 111, 255),
            2,
        )

    # show its age and gender on the top of the image
    elif y + h + IDENTIFIED_IMG_SIZE - int(IDENTIFIED_IMG_SIZE / 5) < img.shape[0]:

        triangle_coordinates = np.array(
            [
                (x + int(w / 2), y + h),
                (
                    x + int(w / 2) - int(w / 10),
                    y + h + int(IDENTIFIED_IMG_SIZE / 3),
                ),
                (
                    x + int(w / 2) + int(w / 10),
                    y + h + int(IDENTIFIED_IMG_SIZE / 3),
                ),
            ]
        )

        cv2.drawContours(
            img,
            [triangle_coordinates],  # type: ignore[list-item]
            0,
            info_box_color,
            -1,
        )

        cv2.rectangle(
            img,
            (x + int(w / 5), y + h + int(IDENTIFIED_IMG_SIZE / 3)),
            (
                x + w - int(w / 5),
                y + h + IDENTIFIED_IMG_SIZE - int(IDENTIFIED_IMG_SIZE / 5),
            ),
            info_box_color,
            cv2.FILLED,
        )

        cv2.putText(
            img,
            analysis_report,
            (x + int(w / 3.5), y + h + int(IDENTIFIED_IMG_SIZE / 1.5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 111, 255),
            2,
        )

    return img
