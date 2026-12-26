"""New task family of the fresh end-to-end inputs (round-1 plan step S49).

The round-3 preregistration (docs/research_notes/17a_e2e_preregistration.md, section 6.4)
names two ordered candidates for the new task family of the S56 confirmation:

  1. LongBench ``trec``: question-type classification from many in-context examples
     spread over the whole context (50 classes).
  2. LongBench ``passage_retrieval_en``: which of 30 Wikipedia paragraphs an abstract comes from.

This module holds everything that the S56 runner patch has to register for them and nothing else:
the verbatim LongBench prompt templates and ``MAX_NEW`` values, the ``PRIMARY`` metric, and the
scorers.  The workload names deliberately do NOT start with ``lb_``: ``fulldepth.score`` and
``fulldepth.MAX_NEW`` would otherwise treat them silently as QA-F1 tasks with 32 new tokens.  With
these names an unpatched runner fails loudly (KeyError / ValueError) instead.

Scorers (17a sec. 6.4, LongBench ``eval.py``/``metrics.py`` at commit 2e00731f):
  * the prediction is the first line of the generated text after stripping leading newlines
    (LongBench applies this to trec; the fulldepth runners stop at the first newline anyway);
    no lower-casing (LongBench matching is case-sensitive);
  * trec: ``partial`` = LongBench ``classification_score`` (verbatim, including its
    remove-while-iterating loop); ``correct`` = the set of class names that occur in the
    prediction is exactly {gold}.  For the 50 LongBench TREC classes no class name is a substring
    of another, so ``correct`` == (``classification_score`` == 1); ``tests_fresh.py`` checks this;
  * passage_retrieval_en: ``correct`` = the first ``Paragraph k`` in the prediction has k equal to
    the gold paragraph number; ``partial`` = LongBench ``retrieval_score`` (verbatim).

``score_fresh`` dispatches the five old tasks to ``fulldepth.score`` unchanged.
"""
import json
import os
import re

SCHEMA = "fresh-newtask-v1"
NEW_TASKS = ("trec", "passage_retrieval_en")          # ordered candidates, 17a sec. 6.4

# LongBench config/dataset2prompt.json and dataset2maxlen.json (commit 2e00731f8d0bff23dc4325161044d0ed8af94c1e),
# copied verbatim; sha256 of the two config files are recorded in data/sources/sources_fresh.json.
PROMPTS = {
    "trec": "Please determine the type of the question below. Here are some examples of questions.\n\n"
            "{context}\n{input}",
    "passage_retrieval_en": "Here are 30 paragraphs from Wikipedia, along with an abstract. Please determine "
                            "which paragraph the abstract is from.\n\n{context}\n\nThe following is an abstract."
                            "\n\n{input}\n\nPlease enter the number of the paragraph that the abstract is from. "
                            "The answer format must be like \"Paragraph 1\", \"Paragraph 2\", etc.\n\n"
                            "The answer is: ",
}
MAX_NEW = {"trec": 64, "passage_retrieval_en": 32}
PRIMARY = {"trec": "correct", "passage_retrieval_en": "correct"}
META_FILE = "meta_newtask.json"


def first_line(text):
    """LongBench eval.py for trec: prediction.lstrip('\\n').split('\\n')[0]."""
    return text.lstrip("\n").split("\n")[0]


def classification_score(prediction, ground_truth, **kwargs):
    """LongBench metrics.classification_score, verbatim (commit 2e00731f)."""
    em_match_list = []
    all_classes = kwargs["all_classes"]
    for class_name in all_classes:
        if class_name in prediction:
            em_match_list.append(class_name)
    for match_term in em_match_list:
        if match_term in ground_truth and match_term != ground_truth:
            em_match_list.remove(match_term)
    if ground_truth in em_match_list:
        score = (1.0 / len(em_match_list))
    else:
        score = 0.0
    return score


def retrieval_score(prediction, ground_truth, **kwargs):
    """LongBench metrics.retrieval_score, verbatim (commit 2e00731f)."""
    pattern = r'Paragraph (\d+)'
    matches = re.findall(pattern, ground_truth)
    ground_truth_id = matches[0]
    numbers = re.findall(r"\d+", prediction)
    right_num = 0
    for number in numbers:
        if str(number) == str(ground_truth_id):
            right_num += 1
    final_score = 0.0 if len(numbers) == 0 else right_num / len(numbers)
    return float(final_score)


def score_trec(mrow, text):
    pred = first_line(text)
    classes = list(mrow["all_classes"])
    golds = list(mrow["answers"])
    partial = max(classification_score(pred, g, all_classes=classes) for g in golds)
    found = sorted({c for c in classes if c in pred})
    correct = any(set(found) == {g} for g in golds)
    return dict(pred=pred, gold=golds, correct=bool(correct), partial=float(partial),
                classes_found=found)


def score_passage_retrieval(mrow, text):
    pred = first_line(text)
    golds = list(mrow["answers"])
    gold_ids = [re.findall(r"Paragraph (\d+)", g)[0] for g in golds]
    m = re.search(r"Paragraph (\d+)", pred)
    first = m.group(1) if m else None
    correct = first is not None and first in gold_ids
    partial = max(retrieval_score(pred, g) for g in golds)
    return dict(pred=pred, gold=golds, correct=bool(correct), partial=float(partial),
                first_paragraph=first)


def score_new(mrow, text):
    wl = mrow["workload"]
    if wl == "trec":
        return score_trec(mrow, text)
    if wl == "passage_retrieval_en":
        return score_passage_retrieval(mrow, text)
    raise ValueError(f"not a new-family workload: {wl}")


def score_fresh(mrow, text):
    """All seven fresh workloads: old ones through fulldepth.score (unchanged), new ones here."""
    if mrow["workload"] in NEW_TASKS:
        return score_new(mrow, text)
    import fulldepth
    return fulldepth.score(mrow, text)


def max_new_fresh(workload):
    if workload in NEW_TASKS:
        return MAX_NEW[workload]
    import fulldepth
    return fulldepth.MAX_NEW["lb" if workload.startswith("lb_") else workload]


def primary_fresh(workload):
    if workload in NEW_TASKS:
        return PRIMARY[workload]
    import fulldepth
    return fulldepth.PRIMARY[workload]


def load_meta_fresh(wl_dir, include_new=True):
    """fulldepth.load_meta (meta.json + meta_lb.json) plus meta_newtask.json when present."""
    import fulldepth
    meta = fulldepth.load_meta(wl_dir)
    path = os.path.join(wl_dir, META_FILE)
    if include_new and os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            meta += json.load(f)
    return meta
