import base64
import io
import math
import sys
import unittest
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from core import export_bundle, file_rows, validate_records
from demo import make_demo
from excel_writer import write_workbook


class InterchangeTests(unittest.TestCase):
    def test_uploaded_lowercase_and_requested_phase_alias(self):
        for headers in (("mag0", "meg0"), ("mag0", "deg0"), (" Mag0 ", " Deg0 ")):
            memory = io.BytesIO()
            write_workbook(memory, [("input", headers, [[.7, -120]])])
            rows = file_rows({"filename": "input.xlsx", "content_base64": base64.b64encode(memory.getvalue()).decode()})
            self.assertEqual(validate_records(rows), [{"sample_id": "1", "mag": .7, "deg": -120.0}])
        with self.assertRaisesRegex(ValueError, "缺少相位列"):
            validate_records([{"mag0": .7, "wrong": 10}])
        with self.assertRaisesRegex(ValueError, "不一致"):
            validate_records([{"mag0": .7, "deg0": 10, "meg0": 20}])

    def test_returned_reflection_coefficient_has_magnitude_phase_and_components(self):
        demo = make_demo()
        for row in demo["predictions"]:
            real, imag = row["estimated_matched_real"], row["estimated_matched_imag"]
            self.assertAlmostEqual(math.hypot(real, imag), row["estimated_matched_mag"])
            self.assertAlmostEqual(math.degrees(math.atan2(imag, real)), row["estimated_matched_deg"])
            self.assertAlmostEqual(real**2+imag**2, row["estimated_reflected_power_ratio"])
        payload = export_bundle(demo)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            xml = archive.read("xl/worksheets/sheet1.xml").decode("utf-8")
            for field in ("estimated_matched_mag", "estimated_matched_deg", "estimated_matched_real", "estimated_matched_imag"):
                self.assertIn(field, xml)

    def test_xlsx_input_roundtrip(self):
        memory = io.BytesIO()
        write_workbook(memory, [("input", ["Mag0", "Deg0"], [[.4, 60], [.7, -179]])])
        records = file_rows({"filename": "input.xlsx", "content_base64": base64.b64encode(memory.getvalue()).decode()})
        validated = validate_records(records)
        self.assertEqual(validated[1], {"sample_id": "2", "mag": .7, "deg": -179.0})

    def test_export_contains_only_prediction_recommendation_and_notes(self):
        demo = make_demo()
        payload = export_bundle(demo)
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            self.assertIsNone(archive.testzip())
            for name in archive.namelist():
                if name.endswith('.xml'):
                    ET.fromstring(archive.read(name))
            workbook = ET.fromstring(archive.read('xl/workbook.xml'))
            ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
            self.assertEqual([s.get("name") for s in workbook.findall("x:sheets/x:sheet", ns)],
                             ["模型预测结果", "预计推荐", "说明"])

    def test_invalid_inputs_rejected(self):
        for rows in ([{"mag": float('nan'), "deg": 0}], [{"mag": 1.1, "deg": 0}], []):
            with self.assertRaises(ValueError):
                validate_records(rows)


if __name__ == '__main__':
    unittest.main()
