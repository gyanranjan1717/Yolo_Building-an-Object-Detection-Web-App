import io
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from api import app


class TestYoloApi(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(app)

    def test_health(self):
        resp = self.client.get("/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertIn("yolov8n", data["models"])

    def test_detect_mocked(self):
        fake_box = MagicMock()
        fake_box.cls = [MagicMock(item=lambda: 0)]
        fake_box.conf = [MagicMock(item=lambda: 0.91)]
        fake_box.xyxy = [MagicMock(tolist=lambda: [10.0, 20.0, 100.0, 200.0])]

        fake_result = MagicMock()
        fake_result.names = {0: "person"}
        fake_result.boxes = [fake_box]
        fake_result.plot.return_value = np.zeros((64, 64, 3), dtype=np.uint8)

        fake_model = MagicMock()
        fake_model.predict.return_value = [fake_result]

        buf = io.BytesIO()
        Image.new("RGB", (64, 64), color="red").save(buf, format="JPEG")
        buf.seek(0)

        with patch("api.get_model", return_value=fake_model):
            resp = self.client.post(
                "/detect",
                files={"file": ("test.jpg", buf, "image/jpeg")},
                data={"confidence": "0.5", "iou": "0.45", "model": "yolov8n"},
            )

        self.assertEqual(resp.status_code, 200)
        body = resp.json()
        self.assertEqual(body["count"], 1)
        self.assertEqual(body["detections"][0]["class_name"], "person")
        self.assertTrue(len(body["annotated_image_b64"]) > 0)


if __name__ == "__main__":
    unittest.main()
