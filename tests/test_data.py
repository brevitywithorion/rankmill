import json
import tempfile
import unittest
from pathlib import Path

from rankmill.data import judgments, read_rows
from rankmill.experiment import metrics


class ReadRowsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.valid_first = json.dumps({"_id": "1", "title": "first", "text": "valid body"})

    def _write_jsonl(self, name: str, lines: list[str]) -> Path:
        path = self.root / name
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_valid_rows_preserved(self):
        path = self._write_jsonl(
            "corpus.jsonl",
            [
                self.valid_first,
                json.dumps({"_id": 2, "text": "second body"}),
            ],
        )
        rows = read_rows(path)
        self.assertEqual(set(rows), {"1", "2"})
        self.assertEqual(rows["1"]["title"], "first")
        self.assertEqual(rows["2"]["text"], "second body")

    def test_blank_lines_skipped_and_line_numbers_kept(self):
        path = self._write_jsonl(
            "corpus.jsonl",
            [self.valid_first, "", json.dumps({"_id": "2", "text": "second body"}), "  "],
        )
        self.assertEqual(set(read_rows(path)), {"1", "2"})
        # The reported line is the real one: skipped lines still count.
        path = self._write_jsonl("bad.jsonl", [self.valid_first, "", "not json"])
        with self.assertRaisesRegex(ValueError, r":3 invalid JSON"):
            read_rows(path)
        # A file with only blank lines keeps the empty-file error.
        path = self._write_jsonl("blank.jsonl", ["", "  "])
        with self.assertRaisesRegex(ValueError, "empty file"):
            read_rows(path)

    def test_invalid_json_on_line_2_reports_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_INVALID_JSON"
        path = self._write_jsonl(
            "bad_json.jsonl",
            [
                self.valid_first,
                f'{{"_id": "2", "text": "{secret}"',
            ],
        )
        with self.assertRaises(ValueError) as ctx:
            read_rows(path)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("invalid JSON", message)
        self.assertNotIn(secret, message)

    def test_non_object_rows_on_line_2_report_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_NON_OBJECT"
        for label, bad_line in [
            ("list", json.dumps([secret])),
            ("string", json.dumps(secret)),
            ("number", "42"),
            ("null", "null"),
        ]:
            with self.subTest(kind=label):
                path = self._write_jsonl(f"non_obj_{label}.jsonl", [self.valid_first, bad_line])
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:2", message)
                self.assertNotIn(secret, message)

    def test_non_string_or_int_ids_rejected(self):
        for bad in ("null", "[1, 2]", "1.5", "true", "{\"a\": 1}"):
            with self.subTest(bad=bad):
                path = self._write_jsonl(
                    "bad_id.jsonl", [f'{{"_id": {bad}, "text": "cat"}}']
                )
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:1", message)
                self.assertIn("_id", message)

    def test_empty_and_whitespace_ids_rejected(self):
        for bad in ("", "   "):
            with self.subTest(bad=bad):
                path = self._write_jsonl(
                    "empty_id.jsonl", [json.dumps({"_id": bad, "text": "cat"})]
                )
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:1", message)
                self.assertIn("_id", message)

    def test_integer_id_kept_and_counts_as_duplicate_of_string(self):
        path = self._write_jsonl(
            "int_id.jsonl", ['{"_id": 7, "text": "cat"}']
        )
        self.assertEqual(set(read_rows(path)), {"7"})
        # 1 and "1" are the same ID, so the second row is a duplicate.
        path = self._write_jsonl(
            "dup.jsonl", ['{"_id": 1, "text": "a"}', '{"_id": "1", "text": "b"}']
        )
        with self.assertRaises(ValueError) as ctx:
            read_rows(path)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("duplicate", message)

    def test_missing_required_fields_on_line_2_report_file_and_line_without_doc_text(self):
        secret = "PRIVATE_DOC_PAYLOAD_MISSING_FIELD"
        cases = [
            ("missing_id", {"text": secret}, "_id"),
            ("missing_text", {"_id": "2", "title": secret}, "text"),
            ("missing_both", {"title": secret}, "_id"),
        ]
        for label, payload, expected_field in cases:
            with self.subTest(case=label):
                path = self._write_jsonl(
                    f"{label}.jsonl",
                    [self.valid_first, json.dumps(payload)],
                )
                with self.assertRaises(ValueError) as ctx:
                    read_rows(path)
                message = str(ctx.exception)
                self.assertIn(f"{path}:2", message)
                self.assertIn(expected_field, message)
                self.assertNotIn(secret, message)


class JudgmentsTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.docs = {"d1": {"text": "cat"}, "d2": {"text": "dog"}}
        self.queries = {"q1": {"text": "cat"}, "q2": {"text": "dog"}}

    def _write_qrels(self, lines: list[str]) -> Path:
        path = self.root / "qrels" / "train.tsv"
        path.parent.mkdir(exist_ok=True)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return path

    def test_float_score_reports_file_line_and_expectation(self):
        path = self._write_qrels(["query-id\tcorpus-id\tscore", "q1\td1\t1.0"])
        with self.assertRaises(ValueError) as ctx:
            judgments(path, self.docs, self.queries)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("score must be a whole number", message)
        self.assertIn("'1.0'", message)

    def test_missing_score_reports_file_and_physical_line(self):
        path = self._write_qrels(["query-id\tcorpus-id\tscore", "", "q1\td1"])
        with self.assertRaises(ValueError) as ctx:
            judgments(path, self.docs, self.queries)
        self.assertIn(f"{path}:3 score must be a whole number", str(ctx.exception))

    def test_missing_columns_are_named(self):
        for header, missing in [
            (["query-id\tcorpus-id"], "score"),
            (["corpus-id\tscore"], "query-id"),
            (["query-id\tscore"], "corpus-id"),
        ]:
            with self.subTest(missing=missing):
                path = self._write_qrels(header + ["q1\td1\t1"])
                with self.assertRaises(ValueError) as ctx:
                    judgments(path, self.docs, self.queries)
                message = str(ctx.exception)
                self.assertIn(str(path), message)
                self.assertIn(f"missing column(s): {missing}", message)

    def test_valid_qrels_still_loads(self):
        path = self._write_qrels(
            ["query-id\tcorpus-id\tscore", "q1\td1\t2", "q1\td2\t0"]
        )
        self.assertEqual(judgments(path, self.docs, self.queries), {"q1": {"d1": 2}})

    def test_conflicting_judgments_rejected_in_both_orders(self):
        for first, second in [(1, 3), (3, 1), (0, 1), (1, 0)]:
            with self.subTest(first=first, second=second):
                path = self._write_qrels(
                    [
                        "query-id\tcorpus-id\tscore",
                        f"q1\td1\t{first}",
                        "q1\td2\t2",
                        "",
                        f"q1\td1\t{second}",
                    ]
                )
                with self.assertRaises(ValueError) as ctx:
                    judgments(path, self.docs, self.queries)
                message = str(ctx.exception)
                self.assertIn(f"{path}:5", message)
                self.assertIn("conflicting", message)

    def test_identical_duplicates_do_not_change_labels_or_scores(self):
        clean_path = self._write_qrels(
            ["query-id\tcorpus-id\tscore", "q1\td1\t2", "q1\td2\t0", "q2\td1\t0"]
        )
        clean_labels = judgments(clean_path, self.docs, self.queries)
        dup_path = self._write_qrels(
            [
                "query-id\tcorpus-id\tscore",
                "q1\td1\t2",
                "q1\td2\t0",
                "q2\td1\t0",
                "q1\td1\t2",
                "q1\td2\t0",
                "q2\td1\t0",
            ]
        )
        dup_labels = judgments(dup_path, self.docs, self.queries)
        self.assertEqual(dup_labels, {"q1": {"d1": 2}})
        self.assertEqual(dup_labels, clean_labels)
        self.assertEqual(
            metrics(["d2", "d1"], dup_labels["q1"]),
            metrics(["d2", "d1"], clean_labels["q1"]),
        )


    def test_invalid_utf8_in_jsonl_names_file_and_line(self):
        path = self.root / "corpus.jsonl"
        path.write_bytes(
            b'{"_id": "d1", "text": "ok"}\n'
            b'{"_id": "d2", "text": "caf\xff"}\n'
        )
        with self.assertRaises(ValueError) as ctx:
            read_rows(path)
        message = str(ctx.exception)
        self.assertIn(f"{path}:2", message)
        self.assertIn("not valid UTF-8", message)

    def test_invalid_utf8_in_qrels_names_file_and_line(self):
        path = self.root / "train.tsv"
        path.write_bytes(
            b"query-id\tcorpus-id\tscore\n"
            b"q1\td1\t1\n"
            b"q1\td\xff\t1\n"
        )
        with self.assertRaises(ValueError) as ctx:
            judgments(path, self.docs, self.queries)
        message = str(ctx.exception)
        self.assertIn(f"{path}:3", message)
        self.assertIn("not valid UTF-8", message)

    def test_valid_utf8_with_bom_loads_jsonl_and_qrels(self):
        jsonl_path = self.root / "bom.jsonl"
        jsonl_path.write_bytes(
            b'\xef\xbb\xbf{"_id": "d1", "text": "caf\xc3\xa9"}\n'
        )
        rows = read_rows(jsonl_path)
        self.assertEqual(rows["d1"]["text"], "caf\u00e9")

        qrels_path = self.root / "bom.tsv"
        qrels_path.write_bytes(
            b"\xef\xbb\xbfquery-id\tcorpus-id\tscore\n"
            b"q1\td1\t2\n"
        )
        self.assertEqual(judgments(qrels_path, self.docs, self.queries), {"q1": {"d1": 2}})


if __name__ == "__main__":
    unittest.main()
