#!/usr/bin/env python3
"""S56: independent check of the merged confirmation units against the archived pod pulls, the inputs and the binding.

  source code/env.sh
  python3 code/round1/S56/verify_merge.py --pull results/round1/S56/pod_pull --merged results/e2e_fresh \
      --parts results/round1/S56/parts.json --binding results/round1/S56/binding.json --wl data/wl_fresh \
      --out results/round1/S56/merge_check.json

Complements collect_units.py (which checks each part for completeness, .failed files and validation.passed):
  * every <run>_p<k> directory exists in exactly one pod pull, and no unit file name occurs twice across pods;
  * the merged directory holds exactly the union of the part files, each byte-identical to its pod original;
  * every unit: file name = <seq_id>.<arm tag>, `run` = <run>_p<k> with k = parts.json assignment, validation.passed,
    provenance.input_sha256 = sha256 of data/wl_fresh/<run>/<seq>.npy = binding npy_sha256, prereg hashes = binding,
    source_sha256 = binding code hashes = the repository files, teacher_force.mode = gold, gate_module = anchor_gate_r3f,
    model and model_manifest = the registered model and revision;
  * pairing: every seq_id has every arm of the binding, all with the same input_sha256;
  * per part: host names (unit `job`) and GPU memory scope, for the ledger.
Read-only on everything except --out.  Exit 1 on any problem.
"""
import argparse
import collections
import glob
import hashlib
import json
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", ".."))
MODEL_OF = {"fd_llama3b_16k_fresh": "llama", "fd_qwen8b_16k_fresh": "qwen", "fd_mistral7b_16k_fresh": "mistral"}
MODEL_ID = {"llama": "unsloth/Llama-3.2-3B", "qwen": "Qwen/Qwen3-8B-Base", "mistral": "mistralai/Mistral-7B-v0.3"}
CODE_PATHS = {"fd_anchor_run_r3f.py": "code/round1/S56/fd_anchor_run_r3f.py",
              "anchor_gate_r3f.py": "code/round1/S56/anchor_gate_r3f.py",
              "anchor_gate_r3.py": "code/anchor/anchor_gate_r3.py",
              "fresh_tasks.py": "code/fresh/fresh_tasks.py",
              "fulldepth.py": "code/main_campaign/code/fulldepth.py",
              "fulldepth_models.py": "code/main_campaign/code/fulldepth_models.py"}


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def tag(arm):
    return arm.replace("/", "-").replace("@", "_")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pull", required=True)
    ap.add_argument("--merged", required=True)
    ap.add_argument("--parts", required=True)
    ap.add_argument("--binding", required=True)
    ap.add_argument("--wl", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    P = json.load(open(a.parts))
    B = json.load(open(a.binding))
    problems = []
    repo_code = {k: sha_file(os.path.join(REPO, v)) for k, v in CODE_PATHS.items()}
    if repo_code != B["code_sha256"]:
        problems.append("repository runner/gate code differs from the binding")
    pods = sorted(d for d in os.listdir(a.pull) if os.path.isdir(os.path.join(a.pull, d, "out", "confirm")))
    rep = dict(step="S56", pods=pods, runs={}, repository_code_sha256_equal_binding=repo_code == B["code_sha256"])
    for run, info in P["runs"].items():
        m = MODEL_OF[run]
        arms = B["models"][m]["arms"]
        tags = {tag(x): x for x in arms}
        npy_cache = {}
        where, origin = {}, {}
        hosts = collections.defaultdict(collections.Counter)
        bad = collections.defaultdict(list)
        units_by_seq = collections.defaultdict(dict)
        for k in range(P["parts"]):
            part = f"{run}_p{k}"
            found = [p for p in pods if os.path.isdir(os.path.join(a.pull, p, "out", "confirm", part))]
            where[part] = found
            if len(found) != 1:
                problems.append(f"{part} found in {len(found)} pod pulls")
                continue
            d = os.path.join(a.pull, found[0], "out", "confirm", part)
            non_json = sorted(os.path.basename(x) for x in glob.glob(os.path.join(d, "*")) + glob.glob(os.path.join(d, ".*"))
                              if not x.endswith(".json"))
            if non_json:
                bad["non_json_files"].extend(f"{part}/{x}" for x in non_json)
            for f in sorted(glob.glob(os.path.join(d, "*.json"))):
                name = os.path.basename(f)
                if name in origin:
                    bad["duplicate_across_parts"].append(name)
                    continue
                origin[name] = (part, f)
        for name, (part, f) in sorted(origin.items()):
            k = int(part.rsplit("_p", 1)[1])
            r = json.load(open(f))
            seq, t = name[:-5].split(".", 1)
            arm = tags.get(t)
            if arm is None or r.get("seq_id") != seq or r.get("arm") != arm:
                bad["name_mismatch"].append(name)
                continue
            if info["assign"].get(seq) != k or r.get("run") != part:
                bad["part_mismatch"].append(name)
            if not (r.get("validation") or {}).get("passed"):
                bad["not_passed"].append(name)
            pv = r.get("provenance") or {}
            if seq not in npy_cache:
                npy = os.path.join(a.wl, run, f"{seq}.npy")
                npy_cache[seq] = sha_file(npy) if os.path.exists(npy) else None
            if pv.get("input_sha256") != npy_cache[seq] or npy_cache[seq] != B["npy_sha256"][m].get(seq):
                bad["input_sha256"].append(name)
            if pv.get("prereg") != B["prereg_sha256_in_units"]:
                bad["prereg"].append(name)
            if (pv.get("source_sha256") or {}) != B["code_sha256"]:
                bad["source_sha256"].append(name)
            if (r.get("teacher_force") or {}).get("mode") != "gold":
                bad["teacher_force"].append(name)
            if r.get("gate_module") != "anchor_gate_r3f":
                bad["gate_module"].append(name)
            if r.get("model") != MODEL_ID[m] or not str(pv.get("model_manifest", "")).startswith(MODEL_ID[m] + "@"):
                bad["model"].append(name)
            hosts[part][str(r.get("job", "")).split("/")[0]] += 1
            units_by_seq[seq][arm] = pv.get("input_sha256")
        want = sorted(s for v in B["seq_ids"][m].values() for s in v)
        for s in want:
            got = units_by_seq.get(s, {})
            if set(got) != set(arms):
                bad["incomplete_pair"].append(s)
            elif len(set(got.values())) != 1:
                bad["pair_input_differs"].append(s)
        extra = sorted(set(units_by_seq) - set(want))
        if extra:
            bad["seq_not_in_binding"].extend(extra)
        # merged directory == union of part files, byte-identical
        mdir = os.path.join(a.merged, run)
        merged = set(os.path.basename(x) for x in glob.glob(os.path.join(mdir, "*.json")))
        units_merged = {x for x in merged if x.split(".", 1)[-1][:-5] in tags}
        if units_merged != set(origin):
            bad["merged_set_differs"].append(f"missing {len(set(origin) - units_merged)}, extra {len(units_merged - set(origin))}")
        n_ident = 0
        for name in sorted(units_merged & set(origin)):
            if sha_file(os.path.join(mdir, name)) == sha_file(origin[name][1]):
                n_ident += 1
            else:
                bad["merged_not_identical"].append(name)
        n_expected = len(want) * len(arms)
        rep["runs"][run] = dict(model=m, arms=arms, n_seq=len(want), n_units_expected=n_expected,
                                n_units_pulled=len(origin), n_units_merged=len(units_merged),
                                merged_byte_identical=n_ident, part_location=where,
                                hosts={p: dict(c) for p, c in sorted(hosts.items())},
                                problems={k: dict(n=len(v), first=v[:10]) for k, v in bad.items()})
        if bad or len(origin) != n_expected:
            problems.append(f"{run}: " + ", ".join(f"{k} {len(v)}" for k, v in bad.items()) +
                            ("" if len(origin) == n_expected else f" count {len(origin)} != {n_expected}"))
    rep["ok"] = not problems
    rep["problems"] = problems
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(rep, open(a.out, "w"), indent=1)
    print(json.dumps(dict(ok=rep["ok"], problems=problems,
                          counts={r: (v["n_units_pulled"], v["n_units_merged"], v["merged_byte_identical"])
                                  for r, v in rep["runs"].items()}), indent=1))
    sys.exit(0 if rep["ok"] else 1)


if __name__ == "__main__":
    main()
