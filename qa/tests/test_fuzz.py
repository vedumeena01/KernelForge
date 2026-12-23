"""TEST ONLY. Damaged documents must give a verdict, never a crash."""
import copy
import random
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]
import check  # noqa: E402
import verify_results as vr  # noqa: E402
from test_check import HAND, document, verify  # noqa: E402
from test_verify_results import Folder  # noqa: E402

JUNK = [None, True, "", "x", -1, 0, 1.5, 1e308, 10 ** 400, [], {}, [[]], {"a": 1}, "1x1", "\u00e9", float("nan")]


def leaves(node, path=()):
    items = node.items() if isinstance(node, dict) else enumerate(node) if isinstance(node, list) else ()
    for key, value in items:
        yield path + (key,)
        yield from leaves(value, path + (key,))


def damage(doc, rng):
    doc = copy.deepcopy(doc)
    path = rng.choice(list(leaves(doc)))
    node = doc
    for key in path[:-1]:
        node = node[key]
    node[path[-1]] = rng.choice(JUNK)
    return doc


class Fuzz(unittest.TestCase):
    def test_result_folders(self):
        rng = random.Random(1)
        with tempfile.TemporaryDirectory() as tmp:
            for i in range(400):
                f = Folder()
                f.csv_rows = copy.deepcopy(f.rows)
                part = rng.choice(["rows", "samples", "hardware", "top"])
                setattr(f, part, damage(getattr(f, part), rng))
                try:
                    f.write(tmp)
                    self.assertIn(vr.validate(tmp, True).exit_code, (0, 1, 3))
                except Exception as exc:
                    self.fail(f"iteration {i} ({part}): {exc!r}")

    def test_case_documents(self):
        rng = random.Random(2)
        for i in range(2000):
            op = rng.choice(list(HAND))
            doc = damage({**document(op), "op": op}, rng)
            try:
                check.check_document(doc, op, "v", HAND[op][0], "cuda", 1, True)
            except check.CheckError:
                pass
            except Exception as exc:
                self.fail(f"iteration {i} ({op}): {exc!r}")
        self.assertTrue(verify(document("reduce")))


if __name__ == "__main__":
    unittest.main()
