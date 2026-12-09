import threading
import time
from unittest import TestCase
from unittest.mock import MagicMock, patch

import numpy as np

from deepface.modules import streaming


def _wait_for(condition, timeout=2.0):
    end = time.time() + timeout
    while time.time() < end:
        if condition():
            return True
        time.sleep(0.01)
    return False


class LiveSourceTests(TestCase):
    def test_cameras_and_network_streams_are_live(self):
        for source in (0, 1, "0", "http://192.168.1.20:8080/video", "rtsp://cam/stream"):
            self.assertTrue(streaming.is_live_source(source), source)

    def test_video_files_are_not_live(self):
        for source in ("clip.mp4", "C:/videos/test.avi"):
            self.assertFalse(streaming.is_live_source(source), source)


class LatestFrameReaderTests(TestCase):
    def test_returns_newest_frame_and_skips_buffered_ones(self):
        frames = [np.full((2, 2, 3), i, dtype=np.uint8) for i in range(1, 6)]
        release = threading.Event()
        cap = MagicMock()

        def read():
            if frames:
                return True, frames.pop(0)
            release.wait()
            return False, None

        cap.read.side_effect = read
        reader = streaming.LatestFrameReader(cap)
        self.assertTrue(_wait_for(lambda: not frames))
        has_frame, img = reader.read(timeout=1)
        self.assertTrue(has_frame)
        self.assertEqual(int(img[0, 0, 0]), 5)  # frames 1-4 were dropped

        release.set()
        has_frame, img = reader.read(timeout=1)
        self.assertFalse(has_frame)
        reader.stop()


class AnalysisWorkerTests(TestCase):
    def test_runs_in_background_on_latest_frame(self):
        seen = []
        busy = threading.Event()
        go = threading.Event()

        def slow(img):
            busy.set()
            go.wait()
            seen.append(int(img[0, 0, 0]))
            return int(img[0, 0, 0])

        worker = streaming.AnalysisWorker(slow, name="test")
        self.assertIsNone(worker.latest())
        worker.submit(np.full((1, 1, 3), 1, dtype=np.uint8))
        self.assertTrue(busy.wait(1))
        # while it is busy, newer frames replace each other
        for value in (2, 3, 4):
            worker.submit(np.full((1, 1, 3), value, dtype=np.uint8))
        go.set()
        self.assertTrue(_wait_for(lambda: worker.latest() == 4))
        self.assertEqual(seen, [1, 4])
        worker.stop()

    def test_error_does_not_stop_the_worker(self):
        calls = []

        def flaky(img):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("boom")
            return "ok"

        worker = streaming.AnalysisWorker(flaky, name="test")
        worker.submit(np.zeros((1, 1, 3)))
        self.assertTrue(_wait_for(lambda: len(calls) == 1))
        worker.submit(np.zeros((1, 1, 3)))
        self.assertTrue(_wait_for(lambda: worker.latest() == "ok"))
        worker.stop()


class FaceAnalyzerTests(TestCase):
    def setUp(self):
        self.img = np.zeros((480, 640, 3), dtype=np.uint8)
        self.face = (100, 100, 150, 150, True, 0)

    def _analyzer(self):
        return streaming.FaceAnalyzer(
            db_path="my_db", model_name="VGG-Face", detector_backend="opencv",
            distance_metric="cosine", enable_face_analysis=True, anti_spoofing=False,
            recheck_seconds=5,
        )

    def test_known_face_is_not_searched_on_every_frame(self):
        analyzer = self._analyzer()
        known = ("farah", np.zeros((112, 112, 3), dtype=np.uint8), 90.0)
        moved = (110, 105, 150, 150, True, 0)
        with patch.object(streaming, "grab_facial_areas", side_effect=[[self.face], [moved]]), \
                patch.object(streaming, "analyze_emotion", return_value={"happy": 100.0}), \
                patch.object(streaming, "search_identity", return_value=known) as search:
            first = analyzer(self.img)
            second = analyzer(self.img)
        self.assertEqual(search.call_count, 1)
        self.assertEqual(first[0].name, "farah")
        self.assertEqual(second[0].name, "farah")
        self.assertEqual(second[0].coordinates, moved)

    def test_known_face_is_searched_again_after_recheck_seconds(self):
        analyzer = self._analyzer()
        known = ("farah", None, 90.0)
        with patch.object(streaming, "grab_facial_areas", return_value=[self.face]), \
                patch.object(streaming, "analyze_emotion", return_value=None), \
                patch.object(streaming, "search_identity", return_value=known) as search, \
                patch.object(streaming.time, "time", side_effect=[0, 0, 6, 6]):
            analyzer(self.img)
            analyzer(self.img)
        self.assertEqual(search.call_count, 2)

    def test_tie_in_time_still_reuses_the_name(self):
        analyzer = self._analyzer()
        with patch.object(streaming, "grab_facial_areas", return_value=[self.face]), \
                patch.object(streaming, "analyze_emotion", return_value=None), \
                patch.object(streaming, "search_identity", return_value=("farah", None, 90.0)) \
                as search, patch.object(streaming.time, "time", return_value=0):
            analyzer(self.img)
            analyzer(self.img)
        self.assertEqual(search.call_count, 1)

    def test_emotion_is_smoothed_between_frames(self):
        analyzer = self._analyzer()
        with patch.object(streaming, "grab_facial_areas", return_value=[self.face]), \
                patch.object(streaming, "analyze_emotion",
                             side_effect=[{"happy": 100.0, "sad": 0.0},
                                          {"happy": 0.0, "sad": 100.0}]), \
                patch.object(streaming, "search_identity", return_value=(None, None, 0)):
            analyzer(self.img)
            second = analyzer(self.img)
        self.assertEqual(second[0].emotion, {"happy": 50.0, "sad": 50.0})


class FrenchEmotionTests(TestCase):
    def test_all_emotions_have_french_labels(self):
        self.assertEqual(
            streaming.EMOTION_LABELS_FR,
            {"angry": "colère", "disgust": "dégoût", "fear": "peur", "happy": "joie",
             "sad": "tristesse", "surprise": "surprise", "neutral": "neutre"},
        )

    def test_overlay_writes_french_labels(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        with patch.object(streaming, "put_text") as put_text:
            streaming.overlay_emotion(
                img, {"happy": 70.0, "angry": 20.0, "disgust": 10.0}, x=100, y=100, w=200, h=200
            )
        labels = [call.args[1] for call in put_text.call_args_list]
        self.assertEqual(labels, ["joie", "colère", "dégoût"])

    def test_put_text_draws_accented_text(self):
        img = np.zeros((40, 120, 3), dtype=np.uint8)
        streaming.put_text(img, "dégoût", (5, 25))
        self.assertTrue(img.any())

    def test_put_text_falls_back_without_pillow(self):
        img = np.zeros((40, 120, 3), dtype=np.uint8)
        with patch.object(streaming, "_text_mask", return_value=None), \
                patch.object(streaming.cv2, "putText") as put_text:
            streaming.put_text(img, "colère", (5, 25))
        self.assertEqual(put_text.call_args.args[1], "colere")


class DrawResultsTests(TestCase):
    def test_draws_name_emotion_and_hands(self):
        img = np.zeros((480, 640, 3), dtype=np.uint8)
        face = streaming.FaceResult(
            coordinates=(100, 150, 150, 150, True, 0),
            emotion={"happy": 90.0, "sad": 10.0},
            name="farah",
            target_img=np.zeros((112, 112, 3), dtype=np.uint8),
            confidence=88.0,
        )
        with patch.object(streaming.hand_utils, "overlay_hands",
                          side_effect=lambda img, hands: img) as hands:
            out = streaming.draw_results(img.copy(), [face], hands=[])
        self.assertTrue(out[150:300, 250:362].any())  # emotion panel right of the face
        self.assertTrue(out[300:324, 100:250].any())  # name bar below the face
        hands.assert_called_once()
