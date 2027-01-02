"""README identity and chart colours, brand bible v1.1 (entry 51).

No numpy needed: PNG headers and pixels are read with Pillow only,
and the test skips where Pillow is unavailable.
"""
import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

try:
    from PIL import Image
except ImportError:
    Image = None


@unittest.skipIf(Image is None, "Pillow unavailable")
class VisualIdentityTests(unittest.TestCase):
    def test_readme_carries_mark_and_identity(self):
        readme = (ROOT / "README.md").read_text()
        self.assertIn("assets/readme-banner.png", readme)
        banner = ROOT / "assets/readme-banner.png"
        with Image.open(banner) as img:
            self.assertEqual(img.format, "PNG")
            self.assertEqual(img.size, (2560, 800))

    def test_chart_uses_paper_tokens_not_off_system_blue(self):
        with Image.open(ROOT / "assets/memory-chart.png") as img:
            self.assertEqual(img.size, (2560, 972))
            colours = set(img.convert("RGB").getdata())
        self.assertIn((247, 238, 220), colours)   # Warm Paper
        self.assertIn((123, 46, 5), colours)      # Deep Rust
        self.assertIn((117, 84, 51), colours)     # Muted
        self.assertNotIn((46, 109, 179), colours)  # old blue
        self.assertNotIn((255, 255, 255), colours)

    def test_make_media_regenerates_same_palette(self):
        src = (ROOT / "scripts/make_media.py").read_text()
        self.assertIn("colours = [(123, 46, 5), (117, 84, 51)]", src)

    def test_manifest_records_banner_and_chart(self):
        manifest = json.loads(
            (ROOT / "assets/media.manifest.json").read_text())
        for name in ("readme-banner.png", "memory-chart.png"):
            entry = manifest["outputs"][name]
            self.assertTrue(entry["lossless"])
            self.assertEqual(entry["bytes"],
                             (ROOT / "assets" / name).stat().st_size)


if __name__ == "__main__":
    unittest.main()
