import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from saccade import Saccade
from saccade.saccade2 import SaccadeTwo
from saccade.v2 import Saccade2


class LoaderTests(unittest.TestCase):
    def test_select_by_config(self):
        with tempfile.TemporaryDirectory() as folder:
            for config, expected in [({}, Saccade), ({"ranker": {"file": "ranker.safetensors"}}, Saccade2),
                                     ({"family": "Saccade", "version": 2}, SaccadeTwo)]:
                with self.subTest(config=config), patch.object(expected, "__init__", return_value=None):
                    Path(folder, "config.json").write_text(json.dumps(config), encoding="utf-8")
                    self.assertIs(type(Saccade.from_pretrained(folder)), expected)
