"""可信题库的纯 CPU 离线回归测试：不导入 transformers，不下载书籍或模型。"""

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import fulldepth_workloads as fw


class FakeTokenizer:
    """每个字符一个 token，显式 BOS=0，让预算差一问题可被直接观察。"""

    bos_token_id = 0
    all_special_ids = [0]

    def __call__(self, text, add_special_tokens=False):
        assert not add_special_tokens
        return {"input_ids": [ord(ch) + 1 for ch in text]}

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        return "".join("<BOS>" if int(i) == 0 else chr(int(i) - 1) for i in ids)


class WorkloadTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.tok = FakeTokenizer()
        cls.out = cls.root / "frozen"
        with patch.object(fw, "_fetch_book", side_effect=AssertionError("离线测试禁止下载")):
            cls.meta = fw.build_synthetic("offline/fake", 4096, cls.out, cls.root / "cache",
                                          seed=20260726, n=3, tokenizer=cls.tok,
                                          filler_text="A quiet river passes a green hill. ")

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def _ids(self, row):
        return np.load(self.out / f"{row['seq_id']}.npy", allow_pickle=False)

    def _body(self, row):
        ids = self._ids(row)
        return self.tok.decode(ids[row["body_start"]:row["body_stop"]])

    def test_exact_length_and_whole_question_with_bos(self):
        self.assertEqual(len(self.meta), 9)
        for row in self.meta:
            ids = self._ids(row)
            self.assertEqual(ids.dtype, np.int64)
            self.assertEqual(len(ids), 4096)
            self.assertEqual(ids[0], self.tok.bos_token_id)
            self.assertEqual(self.tok.decode(ids[row["question_start"]:]), row["question"])
            self.assertTrue(row["question"].endswith("\nAnswer:"))

    def test_exact_length_without_bos_and_tiny_wrapping_filler(self):
        tok = FakeTokenizer()
        tok.bos_token_id = None
        rows = fw.build_synthetic("offline/fake", 4097, self.root / "no_bos", self.root / "cache",
                                  seed=12, n=1, tokenizer=tok, filler_text="x")
        for row in rows:
            ids = np.load(self.root / "no_bos" / f"{row['seq_id']}.npy")
            self.assertEqual(len(ids), 4097)
            self.assertEqual(row["bos_tokens"], 0)
            self.assertEqual(tok.decode(ids[row["question_start"]:]), row["question"])

    def test_niah_gold_is_unique_presented_single_target(self):
        for row in self.meta:
            if row["workload"] != "niah":
                continue
            found = re.findall(r"The special magic number for ([a-z]+) is (\d+)\.", self._body(row))
            self.assertEqual(len(found), 8)
            self.assertEqual(len({key for key, _ in found}), 8)
            answers = {key: int(number) for key, number in found}
            self.assertEqual(answers[row["target"]], row["answer"])
            self.assertEqual(row["variant"], "multi_needle_single_target")

    def test_fwe_gold_recounts_final_complete_words(self):
        for row in self.meta:
            if row["workload"] != "fwe":
                continue
            body = self._body(row)
            actual = Counter(re.findall(r"[a-z]+", body))
            self.assertEqual(dict(actual), row["word_counts"])
            self.assertTrue(set(actual).issubset(row["word_pool"]))
            ranked = sorted(actual, key=lambda word: (-actual[word], word))
            self.assertEqual(row["top3"], ranked[:3])
            self.assertGreater(actual[ranked[2]], actual[ranked[3]])
            self.assertEqual(sum(actual.values()), row["complete_word_count"])
            self.assertEqual(re.sub(r"[a-z.\s]", "", body), "")

    def test_top3_boundary_ties_fail_but_internal_ties_are_valid(self):
        with self.assertRaisesRegex(ValueError, "严格频数间隔"):
            fw._strict_top3({"a": 10, "b": 8, "c": 6, "d": 6})
        with self.assertRaises(ValueError):
            fw._strict_top3({"a": 3, "b": 2, "c": 1})
        top3, gap = fw._strict_top3({"last": 12, "middle": 12, "first": 12, "fourth": 2})
        self.assertEqual(set(top3), {"last", "middle", "first"})
        self.assertEqual(gap, 10)

    def test_fwe_gold_does_not_assume_sampling_weight_order(self):
        class ScriptedRandom:
            """故意让实际抽样偏离预期权重，重现旧构建器会标错答案的情形。"""

            position = 0
            cycle = [4] * 15 + [5] * 13 + [6] * 11 + [7] * 2

            def sample(self, population, n):
                return list(population)[:n]

            def choices(self, population, weights, k):
                choice = self.cycle[self.position % len(self.cycle)]
                self.position += 1
                return [choice]

        ids, row = fw._fwe(self.tok, 4096, ScriptedRandom())
        actual = Counter(re.findall(r"[a-z]+", self.tok.decode(ids[row["body_start"]:row["body_stop"]])))
        self.assertEqual(set(row["top3"]), set(fw.WORD_POOL[4:7]))
        self.assertNotEqual(set(row["top3"]), set(fw.WORD_POOL[:3]))
        self.assertEqual(row["word_counts"], dict(actual))

    def test_vt_unique_variables_and_independent_multihop_solver(self):
        for row in self.meta:
            if row["workload"] != "vt":
                continue
            definitions = re.findall(r"VAR (X_\d+) = (VAR X_\d+|\d+) \.", self._body(row))
            self.assertEqual(len(definitions), 48)
            self.assertEqual(len({name for name, _ in definitions}), 48)
            table = dict(definitions)
            current, visited, hops = row["var"], set(), 0
            while True:
                self.assertNotIn(current, visited)
                visited.add(current)
                value = table[current]
                if not value.startswith("VAR "):
                    break
                current = value[4:]
                hops += 1
            self.assertEqual(int(value), row["answer"])
            self.assertEqual(hops, 3)
            self.assertEqual(hops, row["hop_count"])
            full_text = self.tok.decode(self._ids(row))
            self.assertIn("NOT a sequential program", full_text)
            self.assertIn("references to definitions later in the passage are valid", full_text)
            positions = {name: i for i, (name, _) in enumerate(definitions)}
            self.assertTrue(any(rhs.startswith("VAR ") and positions[rhs[4:]] > positions[name]
                                for name, rhs in definitions))

    def test_vt_bad_graphs_and_duplicate_definitions_fail(self):
        for definitions in ({"A": "B"}, {"A": "B", "B": "A"}):
            with self.assertRaises(ValueError):
                fw._resolve(definitions, "A")
        with self.assertRaisesRegex(ValueError, "重复"):
            fw._parse_definitions("VAR X_A = 12 . VAR X_A = 13 .")

    def test_determinism_and_prefix_stability_when_n_grows(self):
        other = self.root / "repeat"
        meta = fw.build_synthetic("offline/fake", 4096, other, self.root / "cache", seed=20260726,
                                  n=4, tokenizer=self.tok,
                                  filler_text="A quiet river passes a green hill. ")
        table = {row["seq_id"]: row for row in meta}
        for row in self.meta:
            self.assertEqual(row, table[row["seq_id"]])
            self.assertEqual((self.out / f"{row['seq_id']}.npy").read_bytes(),
                             (other / f"{row['seq_id']}.npy").read_bytes())

    def test_validate_configuration_and_refuse_overwrite(self):
        self.assertEqual(fw.validate_manifest(self.out, model_name="offline/fake", seq_len=4096,
                                              seed=20260726, n=3), self.meta)
        for options in (dict(model_name="wrong"), dict(seq_len=2048), dict(seed=1), dict(n=2)):
            with self.assertRaisesRegex(ValueError, "配置不匹配"):
                fw.validate_manifest(self.out, **options)
        before = (self.out / "meta.json").read_bytes()
        with self.assertRaises(FileExistsError):
            fw.build_synthetic("offline/fake", 4096, self.out, self.root / "cache", n=1,
                                tokenizer=self.tok, filler_text="x")
        self.assertEqual((self.out / "meta.json").read_bytes(), before)

    def test_publish_into_precreated_empty_directory(self):
        dest = self.root / "precreated"
        dest.mkdir()
        rows = fw.build_synthetic("offline/fake", 4096, dest, self.root / "cache", n=1,
                                  tokenizer=self.tok, filler_text="x")
        self.assertEqual(len(fw.validate_manifest(dest)), len(rows))

    def test_token_and_metadata_tamper_detected(self):
        import shutil
        for name in ("niah_0.npy", "meta.json"):
            dest = self.root / ("tamper_" + name)
            shutil.copytree(self.out, dest)
            path = dest / name
            path.write_bytes(path.read_bytes() + b" ")
            with self.assertRaisesRegex(ValueError, "哈希不匹配"):
                fw.validate_manifest(dest)

    def test_question_truncation_rejected_even_after_file_hash_refresh(self):
        import shutil
        dest = self.root / "broken_question"
        shutil.copytree(self.out, dest)
        row = self.meta[0]
        path = dest / f"{row['seq_id']}.npy"
        ids = np.load(path)
        ids[-1] = ord("!") + 1
        np.save(path, ids)
        manifest = json.loads((dest / "workload_manifest.json").read_text())
        manifest["files"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
        (dest / "workload_manifest.json").write_text(json.dumps(manifest))
        with self.assertRaisesRegex(ValueError, "token 哈希不匹配"):
            fw.validate_manifest(dest)

    def test_too_short_and_empty_filler_leave_no_partial_dataset(self):
        for name, length, filler in (("too_short", 32, "x"), ("empty_filler", 4096, "")):
            dest = self.root / name
            with self.assertRaises(ValueError):
                fw.build_synthetic("offline/fake", length, dest, self.root / "cache", n=1,
                                    tokenizer=self.tok, filler_text=filler)
            self.assertFalse(dest.exists())
            self.assertEqual(list(self.root.glob(f".{name}.building-*")), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
