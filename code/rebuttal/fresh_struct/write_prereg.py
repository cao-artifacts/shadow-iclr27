#!/usr/bin/env python3
"""Write code/rebuttal/fresh_struct/prereg.json (run once, before any capture of the Set A / Set B / Mistral-training
items; re-running refuses to overwrite a different existing file unless --force is given, which must then be
recorded in a deviation note).  Decision rules are copied verbatim from the archived files named next to them,
together with the sha256 of those files.  Prints the sha256 of prereg.json.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
S = HERE.parents[2]
R = S / "iclr.rank"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def rel(p):
    p = Path(p).resolve()
    try:
        return str(p.relative_to(S))
    except ValueError:
        return str(p)


def verbatim(path, *keys):
    obj = json.loads(Path(path).read_text())
    for k in keys:
        obj = obj[k]
    return dict(source=rel(path), source_sha256=sha(path), key=".".join(keys), text=obj)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "prereg.json"))
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    cfg = json.loads((HERE / "pipeline.json").read_text())
    models = cfg["models"]
    colls = cfg["collections"]
    man_path = S / "data" / "wl_fresh" / "MANIFEST.json"
    man = json.loads(man_path.read_text())
    tasks5 = ["niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"]
    runs = {"llama": "fd_llama3b_16k_fresh", "qwen": "fd_qwen8b_16k_fresh", "mistral": "fd_mistral7b_16k_fresh"}
    sets = []
    for run in runs.values():
        t = man["runs"][run]["tasks"]
        for task in tasks5:
            sets.append({int(s.rsplit("_", 1)[1]) for s in t[task]["confirm"] + t[task]["pilot"]})
    common = sorted(set.intersection(*sets))
    i16, train = colls["setA"]["items"], colls["mistral_train"]["items"]
    assert common[:16] == i16 and common[16:18] == train, (common[:20], i16, train)

    # ---- code identities
    code_files = ["code/anchor/capsweep.py", "code/anchor/h2lab.py", "code/anchor/b4_confirm.py", "code/anchor/b0_sweep.py",
                  "code/anchor/capagg.py", "code/anchor/b4_aggregate.py", "code/anchor/rankstats.py",
                  "code/round2/T6/t6a_projected.py", "code/round2/T6/t6b_basis.py", "code/round2/T6/aggregate.py",
                  "code/round1/S22/b6_subspace.py", "code/round1/S22/aggregate.py", "code/round1/S21/aggregate.py",
                  "code/anchor/diag/a2_paired.py", "code/round1/S28/runpod_capture_r3.py", "code/round1/S28/s28_pod_check.py",
                  "code/round1/S28/capture_io.py", "code/main_campaign/code/runpod_capture.py", "code/main_campaign/code/capture.py",
                  "code/main_campaign/code/fulldepth_models.py", "code/main_campaign/code/fulldepth_workloads.py",
                  "code/main_campaign/code/structure_h2.py", "code/main_campaign/code/structure_campaign_common.py",
                  "code/rebuttal/fresh_struct/runpod_capture_r3m.py", "code/rebuttal/fresh_struct/fit_geometry_fresh.py",
                  "code/rebuttal/fresh_struct/analyzers/b6_subspace_all.py", "code/rebuttal/fresh_struct/pod_driver.py",
                  "code/rebuttal/fresh_struct/pipeline.json", "code/rebuttal/fresh_struct/pod/p2_setup.sh",
                  "code/rebuttal/fresh_struct/pod/run_stage.sh", "code/rebuttal/fresh_struct/pod/download_models.py",
                  "code/rebuttal/fresh_struct/pod/requirements_pod_fallback.txt", "code/rebuttal/fresh_struct/make_bundle.sh",
                  "code/rebuttal/fresh_struct/tests_runpod_capture_r3m.py"]
    code_sha = {f: sha(S / f) for f in code_files}
    for f in ("code/rebuttal/offline/norms128.py", "code/rebuttal/offline/qrow_budget.py", "code/rebuttal/offline/fastcfg.py",
              "code/rebuttal/offline/gatecore.py", "code/rebuttal/offline/common.py",
              "data/wl_rebuttal/setb/MANIFEST.json", "data/wl_rebuttal/setb/SHA256SUMS"):
        code_sha[f] = sha(S / f) if (S / f).exists() else "absent at prereg time: its sha256 is recorded in run_info.json of every sweep that uses it"
    code_sha["iclr.rank/code/runpod/e2e_setup.sh"] = sha(R / "code/runpod/e2e_setup.sh")

    # ---- expected counts
    expected = {}
    for an in cfg["analyzers"]:
        for cname in an["collections"]:
            coll = colls[cname]
            items = an.get("items") or coll["items"]
            tasks = [t for t in coll["tasks"] if t in (an.get("tasks") or coll["tasks"])]
            wpu = len(an.get("windows", "quarter,late").split(","))
            for m in coll["wl"]:
                L = models[m]["layers"]
                expected[f"{an['name']}.{cname}.{m}"] = dict(
                    windows=len(items) * len(tasks) * L * 2 * wpu, clusters=len(items) * len(tasks),
                    windows_per_cluster=L * 2 * wpu, items=items, tasks=tasks,
                    exact=not an.get("allow_skips", False))
    sequences = {f"{c}.{m}": len(v["items"]) * len(v["tasks"]) for c, v in colls.items() for m in v["wl"]}

    prereg = dict(
        schema="fresh_struct-prereg-v1",
        title="Operator-level structural replication (fixed-rank pairs, restricted basis, exact-set correction, "
              "projected-only and sink controls) on frozen fresh inputs and a third model",
        written_utc=dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        written_before="any capture or operator-level analysis of the Set A items, the Set B items or the Mistral training "
                       "items; the only operator-level numbers computed by this work package are the dry-run checks on the "
                       "ARCHIVED test sequence niah_4 (results/rebuttal/fresh_struct/dryrun) and the geometry reproduction "
                       "on the ARCHIVED training items 0-1 (results/rebuttal/fresh_struct/geometry_check)",
        statement_of_knowledge=dict(
            end_to_end_known="The end-to-end task results of the Set A items are known: they are S49 fresh inputs, and the "
                             "S56 confirmation run (results/shadow_fresh, results/e2e_fresh) scored the first n confirm items "
                             "per task on Llama-3.2-3B, Qwen3-8B-Base and Mistral-7B-v0.3, plus exact-only pilots of the first "
                             "20 Mistral items per old task. Those runs logged gate errors at m = N/4 only.",
            operator_level_never_run="No operator-level (structural) analysis of any Set A, Set B or Mistral-training item "
                                     "has ever been run: no capture of these items exists, and no local/global basis, P2, "
                                     "restricted basis, captured variance, exact-set or sink quantity has been computed on them.",
            selection_by_index_only="Items are chosen by index only, by the rules below, without looking at any result of "
                                    "any kind (task scores, gate errors or anything else)."),
        item_rules=dict(
            setA=dict(rule="I16 = the first 16 indices, in ascending order, i such that <task>_i is eligible (in the "
                           "`confirm` or `pilot` role, i.e. not a zero-overlap conflict) for all five tasks "
                           "(niah, vt, fwe, lb_hotpotqa, lb_2wikimqa) in all three runs fd_llama3b_16k_fresh, "
                           "fd_qwen8b_16k_fresh, fd_mistral7b_16k_fresh of data/wl_fresh/MANIFEST.json",
                      manifest=rel(man_path), manifest_sha256=sha(man_path), n_common_eligible=len(common), items=i16,
                      sequences_per_model=80, same_items_for_all_models=True,
                      note="synthetic item i has the same needles/definitions/word pool and question in the three runs "
                           "(same seed and index); LongBench item i is the i-th eligible record of each model's run"),
            mistral_train=dict(rule="the next two common eligible indices after I16, ascending", items=train,
                               sequences=10, training_windows_per_head=20,
                               purpose="fit R and the frozen global basis of Mistral-7B-v0.3 exactly as the main "
                                       "campaign fitted them for Llama/Qwen on development items 0-1; never analysed"),
            setB=dict(rule="items 0..15 of each synthetic task (niah, vt, fwe) of the frozen run dirs "
                           "data/wl_rebuttal/setb/fd_{llama3b,qwen8b,mistral7b}_16k_setb (16,384 tokens; built by "
                           "code/rebuttal/setb from books never used in development). If a run dir is absent at bundle "
                           "time, that model's Set B is skipped and reported as not run; the sha256 of every Set B file is "
                           "recorded in BUNDLE.sha256.", items=colls["setB"]["items"], tasks=colls["setB"]["tasks"],
                      sequences_per_model=48,
                      manifest="data/wl_rebuttal/setb/MANIFEST.json",
                      manifest_sha256=sha(S / "data/wl_rebuttal/setb/MANIFEST.json") if (S / "data/wl_rebuttal/setb/MANIFEST.json").exists() else None,
                      builder="code/rebuttal/setb (README.md: per-item distinct filler segments of Gutenberg #1023/#599/#1400; VT items renumbered 0..15, generator indices in setb_provenance)"),
            b6sub_subset=dict(rule="the basis-layer support controls (b6_subspace) run on the first 8 indices of I16 only, "
                                   "to bound CPU time", items=[1, 2, 4, 5, 6, 8, 9, 11])),
        models={m: dict(hf=v["hf"], revision=v["revision"], layers=v["layers"], query_heads=v["hq"], kv_heads=v["hkv"],
                        captured_query_heads=[0, v["hq"] // 2], captured_kv_heads=[0, (v["hq"] // 2) // (v["hq"] // v["hkv"])],
                        model_manifest=f"data/wl_fresh/{runs[m]}/model_manifest.json",
                        model_manifest_sha256=sha(S / "data" / "wl_fresh" / runs[m] / "model_manifest.json"))
                for m, v in models.items()},
        environment=dict(image="runpod/pytorch:1.2.0-rc.162-cu1281-torch2130-ubuntu2204-cluster", python="3.12",
                         torch="2.13.0 (+cu129 on the archived pods)", transformers="4.57.6", huggingface_hub="0.36.2",
                         numpy="2.5.2 on the archived pods", gpu="1x NVIDIA H100 80GB HBM3 or H200 (S37: re-captures on H200 "
                         "were bit-identical to the archived H100 captures)", tf32="off (capturer asserts; analyses export "
                         "NVIDIA_TF32_OVERRIDE=0)", fallback="code/rebuttal/fresh_struct/pod/requirements_pod_fallback.txt"),
        capture=dict(tool="code/rebuttal/fresh_struct/runpod_capture_r3m.py (= S28 runpod_capture_r3.py + mistral family "
                          "mapping; default head plan)", heads="query heads 0 and Hq/2 of every layer, K/V by the GQA map",
                     dtype="bf16 Q/K/V of all positions", verification="independent fp32 tiled causal attention vs the "
                     "native o_proj input, relative Frobenius < 5e-2 per layer (archived FAIL_TOL)", windows="quarter "
                     "(N//4//32)*32 and late (N//32-1)*32, 32 queries, anchor = first query (h2lab.window_spec)"),
        geometry=dict(
            llama_qwen=dict(file="iclr.rank/data/geometry_compact.npz", sha256=sha(R / "data/geometry_compact.npz"),
                            use="unchanged (fitted on development items 0-1 by structure_h2.fit_geometry)",
                            reproduction=dict(report="results/rebuttal/fresh_struct/geometry_check/compare_vs_archived.json",
                                              result="fit_geometry_fresh.py fit on the archived captures, items 0-1: 128/128 "
                                                     "units bitwise equal to the archived npz")),
            mistral=dict(rule="fit_geometry_fresh.py fit on the mistral_train captures: structure_h2.weighted_key_stats, "
                              "whitening (eigenvalue floor max(tr/d * 1e-6, 1e-12)), eigenbasis; 20 windows per head; merged "
                              "into a copy of the archived npz with the Llama/Qwen arrays verified bitwise unchanged")),
        analyzers=[dict(name=an["name"], spec=an["spec"], group=an.get("group"), device=an["device"], dtype=an["dtype"],
                        workers=an.get("workers", "nproc - 4 on the pod (CPU lane)"), omp_per_worker=an.get("omp_per_worker", 1),
                        save_npz=an["save_npz"], collections=an["collections"], items=an.get("items", "collection items"),
                        tasks=an.get("tasks", "collection tasks"), windows=an.get("windows", "quarter,late"),
                        conditional_on_file=an.get("if_exists"), purpose=an["purpose"], gate=an.get("gate"),
                        primary_keys=an.get("primary_keys"))
                   for an in cfg["analyzers"]],
        aggregation=dict(
            convention=verbatim(S / "results/round2/T6/rules.frozen.json", "aggregation"),
            implementation="capagg.level_cluster_stat / paired_cluster_stat (= b4_aggregate, 2000 resamples, seed "
                           "202609102, clusters task:item, clusters equal within task, tasks equal) and T6 "
                           "aggregate.multi_cluster_boot for ratios (closures, shares); S69 paired per-row changes use the "
                           "with-anchor 32-row means for means/CIs and rows 1-31 for fractions/Spearman (a2_paired "
                           "conventions); the S22 window quantiles (capture q50) are numpy linear quantiles over windows",
            split="each collection is its own evaluation set (no fitting on it); every model separately",
            clusters_per_task=dict(setA=16, setB=16, b6sub=8)),
        reporting_levels=[
            dict(level="setA.all_tasks", tasks=tasks5, note="primary replication on frozen fresh inputs, per model"),
            dict(level="setA.filler_independent", tasks=["fwe", "lb_hotpotqa", "lb_2wikimqa"],
                 note="no shared book filler with development: fresh NIAH/VT items share 93-99% of their 8-grams with "
                      "development inputs (same filler stream), FWE ~10% (shared word pool), LongBench <= 2% "
                      "(rebuttal/diagnosis/experiment-recon.md sec. 4.4)"),
            dict(level="setB", tasks=["niah", "vt", "fwe"], note="synthetic items on new books (filler-independent NIAH/VT)"),
            dict(level="per_task", note="every quantity per task (cluster mean and interval over the task's items)"),
            dict(level="per_item", note="every quantity per item (mean over its windows) with the item ids, for every model")],
        expected=dict(sequences=sequences, windows=expected,
                      note="exact counts asserted by pod_driver check (windows, clusters, windows per cluster, no duplicates, "
                           "finite primary keys, no skips) for every analyzer x collection x model that ran"),
        decision_rules=dict(
            application="Every rule is applied unchanged, per model and per reporting level. Where an archived rule says "
                        "'both models', the fresh result is stated per model for all three models and as 'all three' "
                        "jointly; no threshold is changed.",
            S69_fixed_rank=dict(
                verbatim=verbatim(S / "results/round1/S69/A2_paired.json", "branch", "rule"),
                pairs="main pair global.r1 -> local.r8 (branch); descriptive pairs local.r1 -> local.r8, global.r8 -> local.r8 "
                      "(the introduction's fixed-rank comparison), local.r4 -> local.r8; quantities mean dE_diag and dE_P2 "
                      "with CIs",
                route="h2lab analyzer rows (b0 candidate set) instead of the main-campaign H2 arrays; on the archived test "
                      "split, capagg.paired_cluster_stat on the S20 h2lab rows reproduces the S69 numbers and intervals to "
                      "every printed digit (recon sec. 3.2)"),
            S21_rule3_gap_closure=verbatim(S / "results/round1/S21/prereg_rules.frozen.json", "rule_gap_closure"),
            T6=dict(verbatim=verbatim(S / "results/round2/T6/rules.frozen.json", "decisions"),
                    primary=["T6a_1_polynomial_localization", "T6a_2_omitted_directions", "T6a_3_reading",
                             "T6a_4_reference_dependence", "T6b1_1_sink_only", "T6b1_2_nonsink_increment", "T6b1_3_reading",
                             "T6b1_4_nonsink_alone", "T6b1_5_sink_controlled"],
                    not_applicable=["T6a_repro (archived-value reproduction; replaced by the gate stage)"]),
            S36_S53_restricted_basis=dict(
                S36=verbatim(S / "results/round1/S36/prereg.json", "decision_rule_(3)"),
                S53=verbatim(S / "results/round1/S53/prereg.json", "rule"),
                applied_here="per model over head-layer pairs of the two captured heads: A = share with restricted - local "
                             "<= +.003, B = share with restricted - global < 0 (per-pair cluster means over the collection's "
                             "items), and the cluster-mean paired differences with CIs"),
            S22_basis_controls=dict(verbatim=verbatim(S / "results/round1/S22/prereg.json", "rules"),
                                    note="descriptive readings of the basis-layer controls; R1_repro is replaced by the gate stage")),
        gate=dict(control="P3: re-capture niah_4 (Llama, Qwen) and s28_pod_check compare (layer 0 bit-equal or <= 1 bf16 "
                          "ulp) and b4 (<= 2% relative or <= 5e-4 absolute per window mean) against the archive",
                  analyzers={an["name"]: an.get("gate") for an in cfg["analyzers"]},
                  dryrun="results/rebuttal/fresh_struct/dryrun (local CPU, archived niah_4): see reports/gate.json"),
        deviations_from_archived_protocol=[
            "16 items per task (archived test split: 4); intervals are therefore not comparable in width",
            "Set A mixes `confirm` and `pilot` roles of S49 (both are fresh relative to development; roles matter only for S56)",
            "Mistral geometry is fitted on two fresh items per task (no development split exists for Mistral)",
            "(a) uses the h2lab route instead of the H2 arrays (identical on the archived test split)",
            "b6_subspace runs through a wrapper that computes the extra random-basis seeds for every item (archived: seq 4-7 only)",
            "h2lab and b4 run on the GPU in one capsweep pass (archived b0/b4: GPU float32 via their own scripts); t6a/t6b/b6sub on CPU as archived",
            "offline analyzers (code/rebuttal/offline: norms128, qrow_budget, fastcfg) are new; qrow_budget/fastcfg read question_start only from the collection's own meta.json via QROW_META (qrow_budget.py preflight: capture -> .npy -> meta hashes before every pass)"],
        change_policy="No item, rule or threshold changes after the first capture. Any later change is written to "
                      "code/rebuttal/fresh_struct/DEVIATIONS.md with time and reason before the affected numbers are read.",
        code_sha256=code_sha,
    )
    out = Path(a.out)
    text = json.dumps(prereg, indent=1, ensure_ascii=False) + "\n"
    if out.exists() and out.read_text() != text and not a.force:
        old = json.loads(out.read_text())
        old.pop("written_utc", None)
        new = json.loads(text)
        new.pop("written_utc", None)
        if old != new:
            raise SystemExit(f"{out} exists with different content; use --force and record the change")
        print(f"unchanged: {out} sha256 {sha(out)}")
        return 0
    out.write_text(text)
    print(f"wrote {out} sha256 {sha(out)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
