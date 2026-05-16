from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.core.diagnostics import saturate_control, tracking_loss_reason
from app.core.feature_extractor import FEATURE_COLUMNS, extract_motion_features
from app.core.type_stabilizer import TypeStabilizer
from app.core.uav_type_identifier import detect_uav_type


class CoreTests(unittest.TestCase):
    def test_extract_motion_features(self) -> None:
        time = np.arange(0.0, 1.0, 0.1)
        df = pd.DataFrame({"time": time, "uav_x": time, "uav_y": 0.0, "uav_z": 2.0})
        features = extract_motion_features(df)
        self.assertIsNotNone(features)
        self.assertGreater(features["mean_speed"], 0.0)
        self.assertTrue(set(FEATURE_COLUMNS).issubset(features.keys()))

    def test_detect_uav_type_knn_top_k(self) -> None:
        rows = []
        for idx, uav_type in enumerate(["multirotor", "fixed_wing", "fixed_wing"]):
            row = {name: float(idx + 1) for name in FEATURE_COLUMNS}
            row.update(
                {
                    "reference_id": f"ref_{idx}",
                    "source_dataset": "unit",
                    "source_mode": "demo",
                    "flight_id": f"flight_{idx}",
                    "uav_type": uav_type,
                }
            )
            rows.append(row)
        reference = pd.DataFrame(rows)
        current = {name: 2.2 for name in FEATURE_COLUMNS}
        result = detect_uav_type(current, reference, method="knn", k=3)
        self.assertEqual(result["detected_uav_type"], "fixed_wing")
        self.assertIn("nearest_reference_type", result)
        self.assertEqual(len(result["top_k_references"]), 3)

    def test_type_stabilizer_confirmation(self) -> None:
        stabilizer = TypeStabilizer("multirotor", confidence_threshold=0.6, switch_confirmation_count=2)
        first = stabilizer.update("fixed_wing", 0.9)
        second = stabilizer.update("fixed_wing", 0.9)
        self.assertEqual(first["type_status"], "candidate")
        self.assertEqual(second["type_status"], "changed")
        self.assertEqual(second["effective_uav_type"], "fixed_wing")

    def test_saturation_logic(self) -> None:
        value, saturated = saturate_control(50.0, 10.0)
        self.assertEqual(value, 10.0)
        self.assertTrue(saturated)

    def test_tracking_loss_reason(self) -> None:
        self.assertEqual(tracking_loss_reason(50.0, 10.0, 45.0, 35.0), "azimuth_out_of_sector")
        self.assertEqual(tracking_loss_reason(50.0, 40.0, 45.0, 35.0), "azimuth_and_elevation_out_of_sector")
        self.assertEqual(tracking_loss_reason(10.0, 10.0, 45.0, 35.0), "none")


if __name__ == "__main__":
    unittest.main()

