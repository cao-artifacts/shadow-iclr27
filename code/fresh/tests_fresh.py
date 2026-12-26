#!/usr/bin/env python3
"""CPU unit tests of the fresh-input builder and the new-family scorers (round-1 plan step S49).

Run from the repository root after `source code/env.sh`:  python3 code/fresh/tests_fresh.py
No model, tokenizer or network is needed: a word-level toy tokenizer stands in for the real ones.
"""
import json
import os
import random
import re
import sys
import tempfile
import unittest
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (os.path.join(REPO, "code", "main_campaign", "code"), HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

import numpy as np  # noqa: E402

import fulldepth  # noqa: E402
import fresh_tasks as ft  # noqa: E402
import build_fresh as bf  # noqa: E402

TREC_CLASSES = ['Food', 'Date', 'Order, rank', 'Speed', 'Disease and medicine', 'Word with a special property',
                'Abbreviation', 'Language', 'Letter like a-z', 'Other entity', 'Animal', 'Expression abbreviated',
                'Price', 'Techniques and method', 'Musical instrument', 'Mountain', 'Currency name', 'Event',
                'Product', 'State', 'Individual', 'Organ of body', 'Reason', 'Manner of an action', 'City',
                'Religion', 'Invention, book and other creative piece', 'Distance, linear measure', 'Temperature',
                'Postcode or other code', 'Size, area and volume', 'Sport', 'Country', 'Other location',
                'Lasting time of somethin', 'Equivalent term', 'Description of something', 'Weight', 'Vehicle',
                'Color', 'Other number', 'Definition of something', 'Element and substance',
                'Description of a person', 'Symbols and sign', 'Number of something', 'Plant', 'Percent, fraction',
                'Group or organization of person', 'Title of a person']


class ToyTok:
    """Word-level tokenizer: tokens are \\S+ runs, ids a stable hash; BOS optional."""

    def __init__(self, bos=1):
        self.bos_token_id = bos

    def __call__(self, text, add_special_tokens=False, return_offsets_mapping=False):
        spans = [(m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        ids = [10 + zlib.crc32(text[a:b].encode()) % 50000 for a, b in spans]
        out = {"input_ids": ids}
        if return_offsets_mapping:
            out["offset_mapping"] = spans
        return out


def trec_row(gold):
    return dict(workload="trec", answers=[gold], all_classes=TREC_CLASSES)


def pr_row(k):
    return dict(workload="passage_retrieval_en", answers=[f"Paragraph {k}"])


class TestTrecScorer(unittest.TestCase):
    def test_no_class_is_substring_of_another(self):
        self.assertEqual([(a, b) for a in TREC_CLASSES for b in TREC_CLASSES if a != b and a in b], [])

    def test_basic(self):
        s = ft.score_trec(trec_row("Other location"), " Other location\nQuestion: foo\nType: City")
        self.assertTrue(s["correct"])
        self.assertEqual(s["partial"], 1.0)
        s = ft.score_trec(trec_row("City"), "City or Country")
        self.assertFalse(s["correct"])
        self.assertEqual(s["partial"], 0.5)
        s = ft.score_trec(trec_row("City"), "Country")
        self.assertFalse(s["correct"])
        self.assertEqual(s["partial"], 0.0)
        # LongBench matching is case-sensitive and uses the first line after leading newlines
        self.assertFalse(ft.score_trec(trec_row("City"), "city")["correct"])
        self.assertTrue(ft.score_trec(trec_row("City"), "\n\nCity\nCountry")["correct"])
        self.assertFalse(ft.score_trec(trec_row("City"), "Hmm\nCity")["correct"])

    def test_correct_equals_score_one(self):
        rng = random.Random(0)
        n = 0
        for gold in TREC_CLASSES:
            preds = [gold, "", "Type: " + gold, gold + " (" + gold + ")"]
            preds += [" / ".join(rng.sample(TREC_CLASSES, k)) for k in (1, 2, 3) for _ in range(20)]
            preds += [gold + " and " + rng.choice(TREC_CLASSES) for _ in range(10)]
            for p in preds:
                s = ft.score_trec(trec_row(gold), p)
                self.assertEqual(s["correct"], s["partial"] == 1.0, (gold, p))
                n += 1
        self.assertEqual(n, 3700)

    def test_verbatim_longbench_quirk(self):
        # remove-while-iterating: with classes ['a', 'ab', 'abc'] and gold 'abc', 'a' and 'ab' are both substrings
        # of gold; LongBench's loop removes 'a', skips 'ab' -> score 1/2 (kept verbatim)
        self.assertEqual(ft.classification_score("abc", "abc", all_classes=["a", "ab", "abc"]), 0.5)


class TestPassageScorer(unittest.TestCase):
    def test_cases(self):
        r = pr_row(15)
        self.assertTrue(ft.score_passage_retrieval(r, "Paragraph 15")["correct"])
        self.assertTrue(ft.score_passage_retrieval(r, " Paragraph 15.\nParagraph 3")["correct"])
        self.assertFalse(ft.score_passage_retrieval(r, "paragraph 15")["correct"])
        s = ft.score_passage_retrieval(r, "Paragraph 3, Paragraph 15")
        self.assertFalse(s["correct"])
        self.assertEqual(s["partial"], 0.5)
        s = ft.score_passage_retrieval(r, "15")
        self.assertFalse(s["correct"])
        self.assertEqual(s["partial"], 1.0)
        self.assertFalse(ft.score_passage_retrieval(r, "Paragraph 1")["correct"])
        self.assertFalse(ft.score_passage_retrieval(r, "Paragraph 150")["correct"])
        self.assertFalse(ft.score_passage_retrieval(r, "")["correct"])

    def test_retrieval_score_verbatim(self):
        self.assertEqual(ft.retrieval_score("Paragraph 2 or 2", "Paragraph 2"), 1.0)
        self.assertEqual(ft.retrieval_score("none", "Paragraph 2"), 0.0)


class TestDispatch(unittest.TestCase):
    def test_old_tasks_unchanged(self):
        row = dict(workload="niah", answer=1234567)
        self.assertEqual(ft.score_fresh(row, " 1234567\n"), fulldepth.score(row, " 1234567\n"))
        row = dict(workload="lb_hotpotqa", answers=["Paris"])
        self.assertEqual(ft.score_fresh(row, "Paris"), fulldepth.score(row, "Paris"))

    def test_registry(self):
        self.assertEqual(ft.max_new_fresh("trec"), 64)
        self.assertEqual(ft.max_new_fresh("passage_retrieval_en"), 32)
        self.assertEqual(ft.max_new_fresh("lb_2wikimqa"), fulldepth.MAX_NEW["lb"])
        self.assertEqual(ft.max_new_fresh("fwe"), fulldepth.MAX_NEW["fwe"])
        self.assertEqual(ft.primary_fresh("trec"), "correct")
        self.assertEqual(ft.primary_fresh("lb_hotpotqa"), "partial")
        with self.assertRaises(ValueError):
            ft.score_new(dict(workload="lb_trec"), "x")

    def test_unpatched_fulldepth_fails_loudly(self):
        # the new names must not be taken for LongBench QA tasks by the archived code
        for t in ft.NEW_TASKS:
            self.assertFalse(t.startswith("lb_"))
            self.assertNotIn(t, fulldepth.MAX_NEW)
            with self.assertRaises(ValueError):
                fulldepth.score(dict(workload=t, answers=["x"]), "x")

    def test_prompts_have_placeholders(self):
        for t in ft.NEW_TASKS:
            self.assertEqual(sorted(re.findall(r"\{(\w+)\}", ft.PROMPTS[t])), ["context", "input"])


def toy_records(n, rng, short_every=5, words=(4200, 17000)):
    recs = []
    for i in range(n):
        k = rng.randint(*words) if i % short_every else 300
        ctx = " ".join(f"w{rng.randint(0, 999)}" for _ in range(k))
        recs.append(dict(_id=f"id{i}", input=f"question {i} ?", context=ctx, answers=[f"ans{i}"], length=k))
    return recs


class TestLongBenchRule(unittest.TestCase):
    def test_equals_build_longbench(self):
        """build_lb_family(extras=False, cap=40) == fulldepth.build_longbench, bytes of .npy and meta."""
        rng = random.Random(1)
        tok = ToyTok(bos=1)
        with tempfile.TemporaryDirectory() as tmp:
            data = os.path.join(tmp, "data")
            os.makedirs(data)
            for ds in fulldepth.LB_DATASETS:
                with open(os.path.join(data, ds + ".jsonl"), "w") as f:
                    for r in toy_records(52, rng):
                        f.write(json.dumps(r) + "\n")
            ref = os.path.join(tmp, "ref")
            os.makedirs(ref)
            fulldepth.build_longbench("toy", ref, 16384, data_dir=data, tokenizer=tok)
            mine = os.path.join(tmp, "mine")
            os.makedirs(mine)
            meta = []
            for ds in fulldepth.LB_DATASETS:
                src = os.path.join(data, ds + ".jsonl")
                meta += bf.build_lb_family(tok, bf.load_jsonl(src), "lb_" + ds, fulldepth.LB_PROMPT, 16384, "toy",
                                           fulldepth._file_sha256(src), mine, "lb_" + ds, cap=40, extras=False)
            with open(os.path.join(mine, "meta_lb.json"), "w") as f:
                json.dump(meta, f, indent=1)
            names = sorted(os.listdir(ref))
            self.assertEqual(names, sorted(os.listdir(mine)))
            self.assertEqual(len(names), 81)
            for n in names:
                self.assertEqual(bf.sha256_file(os.path.join(ref, n)), bf.sha256_file(os.path.join(mine, n)), n)
            self.assertTrue(any(m["truncated"] for m in meta))

    def test_exclusion_and_all_eligible(self):
        rng = random.Random(2)
        tok = ToyTok(bos=None)
        recs = toy_records(30, rng)
        with tempfile.TemporaryDirectory() as tmp:
            meta = bf.build_lb_family(tok, recs, "lb_hotpotqa", fulldepth.LB_PROMPT, 16384, "toy", "x", tmp,
                                      "lb_hotpotqa", exclude=frozenset({"id1", "id2"}))
            ids = [m["lb_id"] for m in meta]
            self.assertNotIn("id1", ids)
            self.assertNotIn("id0", ids)            # short (i % 5 == 0)
            self.assertEqual(len(ids), sum(1 for i in range(30) if i % 5 and i not in (1, 2)))
            self.assertEqual([m["seq_id"] for m in meta], [f"lb_hotpotqa_{j}" for j in range(len(meta))])
            for m in meta:
                arr = np.load(os.path.join(tmp, m["seq_id"] + ".npy"))
                self.assertLessEqual(len(arr), 16384 - fulldepth.LB_HEADROOM)
                self.assertEqual(m["N"], len(arr))
                self.assertEqual(m["truncated"], m["n_prompt_tokens"] > 16384 - fulldepth.LB_HEADROOM)
                self.assertGreaterEqual(m["n_prompt_tokens"], fulldepth.LB_MIN_TOKENS)

    def test_truncation_keeps_both_ends(self):
        tok = ToyTok(bos=7)
        prompt = " ".join(f"t{i}" for i in range(20000))
        item = bf.lb_tokens(tok, prompt, 16384)
        max_len = 16384 - 512 - 1
        self.assertEqual(len(item["ids"]), max_len + 1)
        self.assertEqual(item["ids"][0], 7)
        full = tok(prompt)["input_ids"]
        self.assertEqual(item["ids"][1:1 + max_len // 2], full[:max_len // 2])
        self.assertEqual(item["ids"][-(max_len - max_len // 2):], full[-(max_len - max_len // 2):])
        self.assertIsNone(bf.lb_tokens(tok, " ".join(["x"] * 4095), 16384))
        self.assertIsNotNone(bf.lb_tokens(tok, " ".join(["x"] * 4096), 16384))

    def test_gold_paragraph_intact(self):
        tok = ToyTok(bos=1)
        rng = random.Random(3)
        paras = [f"Paragraph {k}: " + " ".join(f"p{k}w{rng.randint(0, 99)}" for _ in range(700)) for k in range(1, 31)]
        rec = dict(context="\n\n".join(paras), input="abstract", answers=["Paragraph 15"])
        tmpl = ft.PROMPTS["passage_retrieval_en"]
        prompt = tmpl.format(context=rec["context"], input=rec["input"])
        a, b = bf.gold_paragraph_span(tmpl, rec)
        self.assertTrue(prompt[a:b].startswith("Paragraph 15:"))
        item = bf.lb_tokens(tok, prompt, 16384, want_offsets=True)
        self.assertTrue(item["truncated"])
        # paragraph 15 of 30 sits in the middle of a ~21K-token prompt: it is cut out
        self.assertFalse(bf.span_kept(item["offsets"], item["keep"], a, b))
        rec2 = dict(rec, answers=["Paragraph 1"])
        a2, b2 = bf.gold_paragraph_span(tmpl, rec2)
        self.assertTrue(bf.span_kept(item["offsets"], item["keep"], a2, b2))
        rec3 = dict(rec, answers=["Paragraph 30"])
        a3, b3 = bf.gold_paragraph_span(tmpl, rec3)
        self.assertTrue(bf.span_kept(item["offsets"], item["keep"], a3, b3))


class TestConflicts(unittest.TestCase):
    def ref(self):
        return dict(niah_values={1111111}, vt_values={22222}, vt_names={"X_333333"},
                    fwe_top3={frozenset({"time", "year", "way"})})

    def test_rules(self):
        ref = self.ref()
        self.assertIsNotNone(bf.synthetic_conflict(dict(workload="niah", needles={"a": 1111111, "b": 5}), ref))
        self.assertIsNone(bf.synthetic_conflict(dict(workload="niah", needles={"a": 1111112}), ref))
        self.assertIsNotNone(bf.synthetic_conflict(
            dict(workload="vt", var="X_1", definitions={"X_1": "X_2", "X_2": 22222}), ref))
        self.assertIsNotNone(bf.synthetic_conflict(
            dict(workload="vt", var="X_333333", definitions={"X_333333": 5}), ref))
        self.assertIsNone(bf.synthetic_conflict(
            dict(workload="vt", var="X_1", definitions={"X_1": "X_333333", "X_333333": 5}), ref))
        self.assertIsNotNone(bf.synthetic_conflict(dict(workload="fwe", top3=["way", "time", "year"]), ref))
        self.assertIsNone(bf.synthetic_conflict(dict(workload="fwe", top3=["way", "time", "man"]), ref))


class TestAllocation(unittest.TestCase):
    def fake(self, avail):
        return dict(runs={run: dict(tasks={t: dict(n_confirm=n) for t, n in a.items()}) for run, a in avail.items()})

    def test_17a_numbers(self):
        big = 999
        avail = {
            "fd_llama3b_16k_fresh": dict(niah=big, fwe=big, vt=big, lb_hotpotqa=155, lb_2wikimqa=134, trec=180,
                                         passage_retrieval_en=180),
            "fd_qwen8b_16k_fresh": dict(niah=big, fwe=big, vt=big, lb_hotpotqa=155, lb_2wikimqa=137, trec=180,
                                        passage_retrieval_en=180),
            "fd_mistral7b_16k_fresh": dict(niah=big, fwe=big, vt=big, lb_hotpotqa=122, lb_2wikimqa=122, trec=160,
                                           passage_retrieval_en=160),
            "fd_llama31_8b_16k_fresh": dict(niah=big, fwe=big, vt=big, lb_hotpotqa=122, lb_2wikimqa=122, trec=160,
                                            passage_retrieval_en=160)}
        al = bf.allocation(self.fake(avail))
        self.assertEqual((al["fd_llama3b_16k_fresh"]["n"]["niah"], al["fd_llama3b_16k_fresh"]["n"]["fwe"]), (260, 261))
        self.assertEqual((al["fd_qwen8b_16k_fresh"]["n"]["niah"], al["fd_qwen8b_16k_fresh"]["n"]["fwe"]), (259, 259))
        m = al["fd_mistral7b_16k_fresh"]["n"]
        self.assertEqual(m, dict(vt=10, niah=94, fwe=94, lb_hotpotqa=94, lb_2wikimqa=94, trec=94))
        for v in al.values():
            self.assertTrue(v["feasible"])
        self.assertEqual(al["fd_llama3b_16k_fresh"]["total"], 1000)
        self.assertEqual(al["fd_mistral7b_16k_fresh"]["total"], 480)

    def test_caps_redistribute(self):
        avail = {r: dict(niah=500, fwe=500, vt=500, lb_hotpotqa=50, lb_2wikimqa=60, trec=70, passage_retrieval_en=70)
                 for r in bf.runs_config()["runs"]}
        al = bf.allocation(self.fake(avail))
        m = al["fd_mistral7b_16k_fresh"]
        self.assertEqual(m["total"], 480)
        self.assertEqual(m["n"]["lb_hotpotqa"], 50)
        self.assertTrue(m["feasible"])


if __name__ == "__main__":
    unittest.main(verbosity=1)
