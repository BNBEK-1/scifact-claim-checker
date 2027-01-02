import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path

from claimcheck.data import load_claims, load_corpus


def write_rows(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


class DatasetTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def test_loads_corpus_with_string_ids_and_clean_sentences(self):
        write_rows(self.root / "corpus.jsonl", [
            {"doc_id": 1, "title": "A study", "abstract": ["Sentence one.\n", " ", "Sentence two."]},
        ])
        doc = load_corpus(self.root)[0]
        self.assertEqual(doc["doc_id"], "1")
        self.assertEqual(doc["abstract"], ["Sentence one.", "Sentence two."])
        self.assertEqual(doc["text"], "A study Sentence one. Sentence two.")

    def test_empty_corpus_is_rejected(self):
        (self.root / "corpus.jsonl").write_text("", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "is empty"):
            load_corpus(self.root)

    def test_invalid_jsonl_names_the_broken_line(self):
        (self.root / "corpus.jsonl").write_text('{"doc_id": 1}\n{bad json}\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "line 2"):
            load_corpus(self.root)

    def test_test_split_is_rejected_because_it_has_no_labels(self):
        with self.assertRaisesRegex(ValueError, "train or dev"):
            load_claims("test", self.root)

    def test_extracts_known_files_inside_the_data_folder_only(self):
        data_dir = self.root / "data"
        data_dir.mkdir()
        with tarfile.open(data_dir / "scifact.tar.gz", "w:gz") as archive:
            for name in ("../../claims_dev.jsonl", "data/other.txt"):
                content = b'{"claim": "x"}\n'
                info = tarfile.TarInfo(name)
                info.size = len(content)
                archive.addfile(info, io.BytesIO(content))
        self.assertEqual(load_claims("dev", data_dir), [{"claim": "x"}])
        self.assertEqual([path.name for path in self.root.iterdir()], ["data"])
        self.assertFalse((data_dir / "other.txt").exists())

    def test_broken_archive_is_removed_so_the_next_run_can_retry(self):
        (self.root / "scifact.tar.gz").write_bytes(b"not an archive")
        with self.assertRaisesRegex(RuntimeError, "invalid"):
            load_corpus(self.root)
        self.assertFalse((self.root / "scifact.tar.gz").exists())


if __name__ == "__main__":
    unittest.main()
