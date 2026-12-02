import os
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from deepface.modules import streaming


def _demography(img_path, actions, **kwargs):
    result = {"emotion": {"happy": 90.0, "sad": 10.0}}
    if "age" in actions:
        result["age"] = 30
    if "gender" in actions:
        result["dominant_gender"] = "Woman"
    return [result]


class IdentityNameTests(TestCase):
    def test_file_name_without_extension(self):
        path = os.path.join("my_db", "farah.jpg")
        self.assertEqual(streaming.identity_name(path, "my_db"), "farah")

    def test_sub_folder_is_the_name(self):
        path = os.path.join("my_db", "farah", "photo_1.jpg")
        self.assertEqual(streaming.identity_name(path, "my_db"), "farah")

    def test_absolute_paths(self):
        db = os.path.abspath("my_db")
        self.assertEqual(streaming.identity_name(os.path.join(db, "sam.png"), db), "sam")


class StreamLabelTests(TestCase):
    def setUp(self):
        self.img = np.zeros((480, 640, 3), dtype=np.uint8)
        # one known face and one stranger
        self.faces = [(50, 150, 150, 150, True, 0), (400, 150, 150, 150, True, 0)]
        self.crops = [np.zeros((150, 150, 3)), np.ones((150, 150, 3))]

    def test_recognition_returns_name_per_face(self):
        known = ("farah", np.zeros((112, 112, 3), dtype=np.uint8), 88.0)
        with patch.object(streaming, "search_identity", side_effect=[known, (None, None, 0)]):
            _, identities = streaming.perform_facial_recognition(
                img=self.img, detected_faces=self.crops, faces_coordinates=self.faces,
                db_path="my_db", detector_backend="opencv", distance_metric="cosine",
                model_name="VGG-Face",
            )
        self.assertEqual(identities, ["farah", None])

    def test_age_gender_only_for_unidentified(self):
        with patch.object(streaming.DeepFace, "analyze", side_effect=_demography) as analyze, \
                patch.object(streaming, "overlay_age_gender", side_effect=lambda img, **kw: img) as age_gender:
            streaming.perform_demography_analysis(
                enable_face_analysis=True, img=self.img, faces_coordinates=self.faces,
                detected_faces=self.crops, identities=["farah", None],
            )
        actions = [call.kwargs["actions"] for call in analyze.call_args_list]
        self.assertEqual(actions, [("emotion",), ("age", "gender", "emotion")])
        age_gender.assert_called_once()
        self.assertEqual(age_gender.call_args.kwargs["x"], 400)

    def test_without_identities_everyone_gets_age_gender(self):
        with patch.object(streaming.DeepFace, "analyze", side_effect=_demography) as analyze, \
                patch.object(streaming, "overlay_age_gender", side_effect=lambda img, **kw: img) as age_gender:
            streaming.perform_demography_analysis(
                enable_face_analysis=True, img=self.img, faces_coordinates=self.faces,
                detected_faces=self.crops,
            )
        self.assertEqual(analyze.call_count, 2)
        self.assertEqual(age_gender.call_count, 2)

    def test_name_bar_fits_at_image_bottom(self):
        img = streaming.overlay_name(self.img.copy(), "farah", x=10, y=300, w=150, h=170)
        self.assertEqual(img.shape, self.img.shape)
        self.assertTrue(img[460:470, 10:160].any())
