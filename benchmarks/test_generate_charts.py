"""Guard native-only plots and independent FTQ measurements."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

import generate_charts as charts


class NativeComparisonTests(unittest.TestCase):
    results = Path(__file__).parent / "results"

    def test_coverage(self):
        qwen = charts.parse_bench_file(self.results / "cuda_4090_qwen4.txt")
        rates = charts.parse_ftq_cli_info(self.results / "ftq_cli_info.txt")
        for theme in charts.THEMES.values():
            svg = charts.build_bitrates_svg(rates, qwen["gguf"], theme)
            markers = ET.fromstring(svg).findall(".//{*}circle")
            self.assertEqual(len(markers), 57)
            self.assertTrue(all(m.get("fill") == "#00E7B0" for m in markers))
            for row in qwen["gguf"]:
                self.assertIn(row["name"], svg)
            with self.assertRaises(ValueError):
                charts.build_bitrates_svg(rates[:-1], qwen["gguf"], theme)

    def test_legacy_fallbacks_do_not_affect_metrics(self):
        source = self.results / "cuda_4090_inkling2.txt"
        expected = charts.parse_bench_file(source)
        self.assertEqual(len(expected["ftq"]), 13)
        self.assertEqual({r["name"] for r in expected["gguf"]}, {"Q4_0", "IQ4_NL", "Q5_0", "Q8_0"})
        lines = source.read_text().splitlines()
        count = 0
        for i, line in enumerate(lines):
            cells = line.strip("|").split("|")
            if cells[0].strip() in charts.INKLING_FALLBACKS:
                for j in (2, 4, 6, 7, 9, 11, 12, 14):
                    cells[j] = "invalid"
                lines[i] = "|" + "|".join(cells) + "|"
                count += 1
        self.assertEqual(count, 13)
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "legacy.txt"
            p.write_text("\n".join(lines))
            self.assertEqual(charts.parse_bench_file(p), expected)

    def test_rejects_native_label_with_upgraded_storage(self):
        raw = (self.results / "quality32_4090_inkling2.txt").read_text()
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "mislabeled.txt"
            p.write_text(raw.replace("Q4_0 | 4.500", "Q4_0 | 5.500"))
            with self.assertRaisesRegex(ValueError, "Q4_0 storage cost"):
                charts.parse_bench_file(p)

    def test_independent_series(self):
        qwen, ink = [charts.parse_bench_file(self.results / f"quality32_4090_{m}.txt")
                     for m in ("qwen4", "inkling2")]
        for theme in charts.THEMES.values():
            quality = charts.build_quality_svg(qwen, theme)
            speed = charts.build_latency_svg("Inkling-2-Mini", [("CUDA", ink)], theme)
            root = ET.fromstring(quality)
            labels = [el.text for el in root.findall(".//{*}text")]
            self.assertIn("Normalized mean squared error (NMSE)", labels)
            self.assertIn("Effective bits per weight (bpw)", labels)
            self.assertNotIn("Inkling", quality)
            self.assertNotIn("dB", quality)
            for row in qwen["gguf"]:
                self.assertEqual(labels.count(row["name"]), 1)
            points = root.findall(".//{*}circle")[1:]  # Skip the legend.
            self.assertEqual(len(points), 13)
            for point, row in zip(points, qwen["ftq"]):
                self.assertEqual(point.get("fill"), "#00E7B0")
                self.assertAlmostEqual((float(point.get("cx")) - 100) / 120 + 1, row["bpw"])
                nmse = 10 ** ((110 - float(point.get("cy"))) / 80)
                self.assertAlmostEqual(nmse, 10 ** (-row["sqnr"] / 10))
            for name in charts.INKLING_FALLBACKS:
                self.assertNotIn(f">{name}</text>", speed)
            for chart in (quality, speed):
                root = ET.fromstring(chart)
                for label in root.findall(".//{*}text"):
                    self.assertLess(float(label.attrib["y"]) + 5, float(root.attrib["height"]))
                self.assertNotIn("N/A", chart)
                self.assertNotIn("×", chart)


if __name__ == "__main__":
    unittest.main()
