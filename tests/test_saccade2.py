"""Saccade-2 adapter with stand-ins, no download. Set SACCADE2_DIR to a local model folder for the real check."""
import os
import unittest
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

from saccade import Hit, Saccade
from saccade.cli import as_dict
from saccade.saccade2 import SaccadeTwo


def stub(point):
    m = SaccadeTwo.__new__(SaccadeTwo)
    m.ocr, m.predict, m.base, m.icon, m.taus, m.options = Mock(return_value=[]), Mock(return_value=None), None, None, {}, {}
    m.extended = Mock(return_value=Mock(revise=Mock(return_value=(point, "core"))))
    return m


class AdapterTests(unittest.TestCase):
    image = Image.new("RGB", (64, 48))

    def test_point_and_shared_screen(self):
        m = stub((5, 6))
        hits = m.locate(self.image, ["a", "b"])
        self.assertEqual([(h.x, h.y, h.instruction, h.stage, h.confidence) for h in hits], [(5, 6, "a", "core", None), (5, 6, "b", "core", None)])
        m.ocr.assert_called_once()
        self.assertIsInstance(m.locate(self.image, "a"), Hit)

    def test_nothing_found(self):
        self.assertIsNone(stub((-1, -1)).locate(self.image, "a"))
        self.assertIsNone(as_dict(None, "a")["x"])

    def test_nothing_found_never_clicks(self):
        from saccade import cli
        with patch.object(Saccade, "from_pretrained", return_value=stub((-1, -1))), patch("saccade.screen.capture", return_value=(self.image, (0, 0))), \
                patch("saccade.screen.click") as click, patch("builtins.print"):
            with self.assertRaises(SystemExit):
                cli.main(["screen", "a", "--click"])
            click.assert_not_called()

    def test_output(self):
        self.assertEqual(as_dict(Hit(1.4, 2.6, "a", 0.5), "a", 10, 20), {"instruction": "a", "x": 11, "y": 23, "confidence": 0.5})
        self.assertEqual(as_dict(Hit(1, 2, "a", None, stage="core"), "a")["stage"], "core")

    def test_cpu_only(self):
        with self.assertRaises(ValueError):
            SaccadeTwo("unused", device="cuda")


@unittest.skipUnless(os.environ.get("SACCADE2_DIR"), "SACCADE2_DIR is not set")
class RealModelTest(unittest.TestCase):
    def test_magnifier(self):
        im = Image.new("RGB", (1280, 720), "#f3f3f3")
        d = ImageDraw.Draw(im)
        d.ellipse((1200, 18, 1216, 34), outline="black", width=2)
        d.line((1214, 32, 1222, 40), fill="black", width=2)
        hit = Saccade.from_pretrained(os.environ["SACCADE2_DIR"], threads=4).locate(im, "the search icon")
        self.assertTrue(1198 <= hit.x <= 1224 and 16 <= hit.y <= 42, hit)


if __name__ == "__main__":
    unittest.main()
