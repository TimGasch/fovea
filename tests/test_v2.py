import unittest
from pathlib import Path
from unittest.mock import Mock

import torch
from PIL import Image
from safetensors.torch import load_file

from saccade.pipeline import Hit
from saccade.spatial import SpatialHead, resolve
from saccade.v2 import POSITION, Saccade2, select_tokens, trim_padding

WEIGHTS = Path(__file__).resolve().parents[1] / "saccade" / "spatial_v2.safetensors"


def token(x, y, text, p=1.0):
    return ([x - 5, y - 5, x + 5, y + 5], text, p)


class TestAlpha(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.head = SpatialHead().eval()
        cls.head.load_state_dict(load_file(str(WEIGHTS)))

    def test_windows_rows(self):
        tokens = [token(20, 200, "Drucker"), token(210, 80, "Öffnen"), token(210, 198, "Öffnen")]
        for order in (tokens, list(reversed(tokens))):
            result = resolve(self.head, '„Öffnen“ rechts neben „Drucker“', order, 0.5, (900, 600))
            self.assertEqual(result.point, (420, 396))

    def test_web_columns(self):
        tokens = [token(110, 30, "Blue pack"), token(110, 310, "Select"), token(325, 280, "Select")]
        choice = resolve(self.head, "the 'Select' button below 'Blue pack'", tokens, 1, (600, 450))
        self.assertEqual(choice.point, (110, 310))

    def test_fallback(self):
        tokens = [token(20, 20, "Run"), token(100, 20, "Run")]
        for q in ["Run", "'Run' near 'Unknown'", "'Run' near 'Name'"]:
            self.assertIsNone(resolve(self.head, q, tokens, 1, (200, 200)))
        for anchors in ([token(60, 20, 'Name')], [token(20, 10, 'Name'), token(100, 10, 'Name')]):
            self.assertIsNone(resolve(self.head, "'Run' near 'Name'", tokens + anchors, 1, (200, 200)))

    def test_token_budgets(self):
        ui = [token(10, i * 10, f"Item {i}") for i in range(60)] + [token(40, 50, "Anmelden")]
        icons = [token(10, 10, "speaker", .5), token(20, 20, "noise", .1)]
        tokens = select_tokens([token(5, 5, "text")] * 512, icons, ui, ["Anmelden"])
        self.assertEqual(len(tokens), 512)
        names = [entry[1] for entry in tokens]
        self.assertIn("anmelden", [n.lower() for n in names])
        self.assertIn("speaker", names)
        self.assertNotIn("noise", names)

    def test_padding(self):
        for count in (0, 3):
            args = [torch.zeros(1, 512, 32), torch.zeros(1, 512, 4), torch.arange(512)[None] < count,
                    torch.tensor([[1, 2, 0, 0], [1, 2, 3, 0]]), torch.zeros(2), torch.zeros(2, 512, 5)]
            ids, box, valid, queries, _, match = trim_padding(args)
            self.assertEqual([x.shape[1] for x in (ids, box, valid, match)], [max(1, count)] * 4)
            self.assertEqual(queries.shape, (2, 3))

    def test_position_words(self):
        for q in ("laptop", "Desktops", "inside"):
            self.assertIsNone(POSITION.search(q))
        for q in ("leftmost tab", "oben rechts", "Top-right corner"):
            self.assertIsNotNone(POSITION.search(q))

    def test_structure_after_limit(self):
        m = Saccade2.__new__(Saccade2)
        m.icon_limit, m.spatial = 40, self.head
        m._extract = Mock(return_value=(None, 1, [], [token(12, 12, "star", .8)]))
        m._ground = Mock(return_value=[Hit(12, 13, "Öffnen", .5)])
        elements = [{"name": f"Item {i}", "box": (20, i * 8, 40, i * 8 + 5)} for i in range(59)]
        elements += [{"name": "Öffnen", "box": (40, 50, 80, 65)},
                     {"name": "Öffnen", "box": (20, 200, 80, 250), "enabled": False}]
        image = Image.new("RGB", (900, 600))
        hit = m.locate(image, "Öffnen", structure=elements)
        names = [t[1] for t in m._ground.call_args.args[-1]]
        self.assertEqual(names.count("öffnen"), 1)
        self.assertIn("star", names)
        self.assertEqual((hit.x, hit.y, hit.spatial), (12, 13, None))
        self.assertEqual(m.locate(image, []), [])


if __name__ == "__main__":
    unittest.main()
