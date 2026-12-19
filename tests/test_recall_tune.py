import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rankmill.experiment import output_lock, tune
from rankmill.recall_tune import SELECTION, compare_recall_if_used, tune_recall


class RecallTuneTests(unittest.TestCase):
    def test_floor_is_saved_and_a_higher_ndcg_lower_recall_never_leads(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus.jsonl").write_text('{"_id":"d","text":"rain"}\n')
            (root / "queries.jsonl").write_text('{"_id":"q","text":"rain"}\n')
            (root / "qrels").mkdir()
            (root / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq\td\t1\n")
            out = root / "run"
            with patch("rankmill.recall_tune.evaluate", side_effect=[
                {"q": (.6, .7)}, {"q": (.9, .69)}, {"q": (.8, .7)},
            ]):
                tune_recall(root, out, 2, 42)
                saved = (out / "run.json").read_bytes()
                with self.assertRaisesRegex(ValueError, "another output directory"):
                    tune(root, out, 3, 42)
                self.assertEqual((out / "run.json").read_bytes(), saved)
                tune_recall(root, out, 3, 42)
            run = json.loads((out / "run.json").read_text())
            self.assertEqual(run["selection"], SELECTION)
            self.assertEqual(run["baseline_recall"], .7)
            self.assertEqual([r["kept"] for r in run["trials"]], [True, False, True])
            self.assertEqual(run["best"], run["trials"][2]["recipe"])
            with patch("rankmill.recall_tune.compare_run") as compare:
                self.assertTrue(compare_recall_if_used(root, out))
                self.assertEqual(compare.call_count, 1)

    def test_tune_recall_rejects_concurrent_run_in_same_output_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "corpus.jsonl").write_text('{"_id":"d","text":"rain"}\n')
            (root / "queries.jsonl").write_text('{"_id":"q","text":"rain"}\n')
            (root / "qrels").mkdir()
            (root / "qrels/train.tsv").write_text("query-id\tcorpus-id\tscore\nq\td\t1\n")
            out = root / "run"
            tune_recall(root, out, 2, 42)
            saved = (out / "run.json").read_bytes()
            with output_lock(out):
                with self.assertRaisesRegex(ValueError, "locked by another tune run"):
                    tune_recall(root, out, 4, 42)
            self.assertEqual((out / "run.json").read_bytes(), saved)
            tune_recall(root, out, 4, 42)
            self.assertEqual(len(json.loads((out / "run.json").read_text())["trials"]), 4)
