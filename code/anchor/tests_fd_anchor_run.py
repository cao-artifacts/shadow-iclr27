"""CPU 单元测试：端到端运行器与统计脚本。

用一个极小的随机 HF Llama（2 层、hidden 64、4 头、2 kv 头、vocab 256）在 CPU 上验证：
  - 臂名解析与文件名映射；静态分片划分互不重叠且覆盖全集
  - attach 接口后跑 exact 臂，结构门禁（每层一次 prefill、decode 每步每层一次）成立
  - 压缩臂（用桩时是精确前向）能产出成本字段与每层 eps_del 汇总
  - 结果 JSON 原子写入、断点续跑跳过、失败写 .failed
  - fd_anchor_stats 对合成 JSON 输出 Markdown 表与 PNG
真实的 anchor_gate 不在时自动退回 anchor_gate_stub（桩只做精确 sdpa，不测数学正确性）。

运行：OMP_NUM_THREADS=2 python3 claude.private/code/tests_fd_anchor_run.py
"""
from __future__ import annotations

import json
import os
import sys
import tempfile

import numpy as np
import torch

SELF_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, SELF_DIR)

import fd_anchor_run as R           # noqa: E402
import fd_anchor_stats as S         # noqa: E402

CODE_DIR = R.add_project_code_path()
import fulldepth                    # noqa: E402


def gate_module_name():
    try:
        R.load_gate("anchor_gate")
        return "anchor_gate"
    except Exception:
        return "anchor_gate_stub"


class TinyTok:
    """只提供 run_unit 需要的两件事：eos_token_id 与 decode。"""
    eos_token_id = None

    def decode(self, ids, skip_special_tokens=False):
        # 故意不产生换行，保证跑满 max_new，便于校验 decode 步数
        return " ".join(str(int(i) % 97) for i in ids)


def tiny_model():
    from transformers import LlamaConfig, LlamaForCausalLM
    cfg = LlamaConfig(vocab_size=256, hidden_size=64, intermediate_size=128,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=512, attn_implementation="sdpa")
    torch.manual_seed(0)
    model = LlamaForCausalLM(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def test_parse_arm():
    assert {k: v for k, v in R.parse_arm("exact").items() if k != "anchors"} == dict(mode="sdpa", selector="exact", level=None,
                                        remainder="exact")
    p = R.parse_arm("pred_eps0.03")
    assert (p["mode"], p["selector"], p["remainder"]) == ("cut", "pred", "mean")
    assert abs(p["level"] - 0.03) < 1e-12
    f = R.parse_arm("fixed_drop_1/128")
    assert f["selector"] == "fixed" and f["remainder"] == "drop"
    assert abs(f["level"] - 1 / 128) < 1e-12
    t = R.parse_arm("tail_mean_0.05")
    assert t["selector"] == "tail" and abs(t["level"] - 0.05) < 1e-12
    assert R.arm_filename("fixed_mean_1/128") == "fixed_mean_1-128"
    for bad in ("fixed_mean", "pred_eps", "tail_mean_2", "nonsense", "fixed_mean_0"):
        try:
            R.parse_arm(bad)
        except ValueError:
            continue
        raise AssertionError(f"应当拒绝的臂名：{bad}")
    print("ok parse_arm")


def test_shards():
    meta = [dict(seq_id=f"niah_{i}", workload="niah") for i in range(7)]
    arms = ["exact", "fixed_mean_1/8"]
    full = R.unit_list(meta, arms, 0, 1)
    assert len(full) == 14 and len(set(full)) == 14
    parts = [R.unit_list(meta, arms, s, 3) for s in range(3)]
    flat = [u for part in parts for u in part]
    assert sorted(flat) == sorted(full) and len(set(flat)) == 14
    assert max(len(p) for p in parts) - min(len(p) for p in parts) <= 1
    assert R.unit_list(meta, arms, 0, 3, limit=2) == parts[0][:2]
    print("ok unit_list/分片")


def make_meta_row(seq_id="niah_0"):
    return dict(seq_id=seq_id, workload="niah", answer=1234567, N=96,
                model="tiny/random-llama")


def test_run_unit(tmp):
    gate_name = gate_module_name()
    gate = R.load_gate(gate_name)
    model = tiny_model()
    gate.attach(model)
    tok = TinyTok()
    ids = np.arange(2, 98, dtype=np.int64) % 250
    mrow = make_meta_row()
    res = R.run_unit(model, tok, ids, mrow, "exact", gate)
    n_layers = len(model.model.layers)
    max_new = fulldepth.MAX_NEW["niah"]
    assert res["validation"]["prefill_layers"] == list(range(n_layers))
    assert res["validation"]["gen_tokens"] == max_new, res["validation"]["gen_tokens"]
    assert res["decode_calls"] == n_layers * (max_new - 1)
    assert res["n_layers_logged"] == 0 and res["cost_frac"] == 1.0
    assert res["N"] == len(ids) and set(("pred", "gold", "correct", "partial")) <= set(res)
    assert isinstance(res["gen_text"], str) and res["timing"]["total_s"] >= 0

    res2 = R.run_unit(model, tok, ids, mrow, "fixed_mean_1/32", gate)
    assert res2["selector"] == "fixed" and res2["remainder"] == "mean"
    assert abs(res2["level"] - 1 / 32) < 1e-12
    assert res2["n_layers_logged"] == n_layers, res2["n_layers_logged"]
    assert res2["cost_frac"] > 0 and res2["cost_ratio"] > 0
    assert res2["eps_del_mean"] is not None and res2["eps_del_max"] is not None
    assert len(res2["eps_del_per_layer"]) == n_layers
    assert isinstance(res2["frac_hist"], dict)
    if gate_name == "anchor_gate_stub":
        assert abs(res2["cost_frac"] - 1.0) < 1e-9    # 桩不压缩

    # 预测臂缺预测器必须拒绝
    try:
        R.run_unit(model, tok, ids, mrow, "pred_eps0.03", gate)
    except ValueError:
        pass
    else:
        raise AssertionError("pred_* 缺 --predictor 应当报错")

    # 结构门禁：没装接口的模型（层序为空）必须判失败，而不是悄悄当成功
    bare = tiny_model()
    try:
        R.run_unit(bare, tok, ids, mrow, "exact", gate)
    except RuntimeError as exc:
        assert "prefill" in str(exc)
    else:
        raise AssertionError("未安装接口时应当报结构门禁失败")
    print(f"ok run_unit（gate={gate_name}）")
    return gate_name, res, res2


def test_main_loop(tmp, gate_name):
    """搭一个最小的 base/wl 目录，直接驱动 main() 的单位循环（不加载真实模型）。"""
    base = os.path.join(tmp, "exp")
    wl = os.path.join(base, "wl", "fd_smoke")
    os.makedirs(wl, exist_ok=True)
    meta = [make_meta_row("niah_0"), make_meta_row("niah_1")]
    for row in meta:
        np.save(os.path.join(wl, row["seq_id"] + ".npy"),
                np.arange(2, 98, dtype=np.int64) % 250)
    with open(os.path.join(wl, "meta.json"), "w") as f:
        json.dump(meta, f)
    with open(os.path.join(wl, "model_manifest.json"), "w") as f:
        json.dump(dict(schema_version=1, model="tiny/random-llama",
                       model_snapshot="tiny/random-llama@0" * 1), f)
    out = os.path.join(tmp, "out", "fd_smoke")

    model = tiny_model()
    gate = R.load_gate(gate_name)
    gate.attach(model)
    orig_load = R.load_model
    R.load_model = lambda manifest, device="cpu": (model, TinyTok())
    try:
        rc = R.main(["--base", base, "--run", "fd_smoke", "--out", out,
                     "--arms", "exact,fixed_drop_1/8", "--device", "cpu",
                     "--gate-module", gate_name, "--shard", "0", "--nshards", "1"])
        assert rc == 0
        files = sorted(os.listdir(out))
        assert files == ["niah_0.exact.json", "niah_0.fixed_drop_1-8.json",
                         "niah_1.exact.json", "niah_1.fixed_drop_1-8.json"], files
        with open(os.path.join(out, "niah_0.exact.json"), encoding="utf-8") as f:
            row = json.load(f)
        assert row["arm"] == "exact" and row["run"] == "fd_smoke"
        assert row["provenance"]["input_sha256"] and row["provenance"]["source_sha256"]
        assert row["versions"]["torch"] == torch.__version__
        assert row["validation"]["passed"] is True
        mtimes = {f: os.path.getmtime(os.path.join(out, f)) for f in files}
        # 断点续跑：再跑一次不应重写任何文件
        R.main(["--base", base, "--run", "fd_smoke", "--out", out,
                "--arms", "exact,fixed_drop_1/8", "--device", "cpu",
                "--gate-module", gate_name])
        assert {f: os.path.getmtime(os.path.join(out, f)) for f in files} == mtimes

        # 失败单位写 .failed 且不中断
        bad = os.path.join(tmp, "out", "bad")
        np.save(os.path.join(wl, "niah_2.npy"), np.zeros(1, dtype=np.int64))
        meta2 = meta + [make_meta_row("niah_2")]
        with open(os.path.join(wl, "meta.json"), "w") as f:
            json.dump(meta2, f)
        R.main(["--base", base, "--run", "fd_smoke", "--out", bad, "--arms", "exact",
                "--device", "cpu", "--gate-module", gate_name])
        assert os.path.exists(os.path.join(bad, "niah_2.exact.failed"))
        assert os.path.exists(os.path.join(bad, "niah_0.exact.json"))
    finally:
        R.load_model = orig_load
    print("ok main 单位循环 / 断点续跑 / 失败隔离")
    return out


def test_stats(tmp):
    """合成结果 JSON（含 oracle 目录），检查表格与 PNG。"""
    root = os.path.join(tmp, "stats", "fd_smoke")
    os.makedirs(root, exist_ok=True)
    rng = np.random.default_rng(0)
    arms = {"exact": (1.0, 1.0), "fixed_mean_1/32": (0.9, 0.06),
            "pred_eps0.03": (0.95, 0.12)}
    tasks = {"niah": "correct", "vt": "correct", "fwe": "correct",
             "lb_hotpotqa": "partial", "lb_2wikimqa": "partial"}
    for arm, (quality, cost) in arms.items():
        spec = R.parse_arm(arm)
        for task in tasks:
            for i in range(8):
                good = float(rng.random() < quality)
                row = dict(seq_id=f"{task}_{i}", workload=task, arm=arm,
                           selector=spec["selector"], level=spec["level"],
                           remainder=spec["remainder"], correct=bool(good),
                           partial=good, cost_frac=cost, fallback_frac=0.1,
                           eps_del_max=0.02, gate_stub=True)
                with open(os.path.join(root, f"{task}_{i}.{R.arm_filename(arm)}.json"),
                          "w", encoding="utf-8") as f:
                    json.dump(row, f)
    oracle = os.path.join(tmp, "stats", "oracle")
    os.makedirs(oracle, exist_ok=True)
    for arm, cost in (("exact", 1.0), ("0.03", 0.5)):
        for task in tasks:
            for i in range(8):
                with open(os.path.join(oracle, f"{task}_{i}.{arm}.json"), "w") as f:
                    json.dump(dict(seq_id=f"{task}_{i}", workload=task, arm=arm,
                                   correct=True, partial=1.0, cost_frac=cost,
                                   fallback_frac=0.3), f)
    md = os.path.join(tmp, "summary.md")
    png = os.path.join(tmp, "summary.png")
    S.main(["--out", os.path.join(tmp, "stats"), "--run", "fd_smoke",
            "--oracle", oracle, "--md", md, "--png", png,
            "--json", os.path.join(tmp, "summary.json")])
    text = open(md, encoding="utf-8").read()
    for arm in list(arms) + ["oracle_0.03", "oracle_exact"]:
        assert arm in text, arm
    assert "| niah |" in text.replace("  ", " ") or "niah" in text
    assert os.path.getsize(png) > 1000
    table = json.load(open(os.path.join(tmp, "summary.json"), encoding="utf-8"))
    rows = {r["arm"]: r for r in table}
    assert rows["exact"]["n"] == 40 and len(rows["exact"]["per_task"]) == 5
    assert "diff" in rows["fixed_mean_1/32"] and rows["fixed_mean_1/32"]["n_pairs"] == 40
    lo, hi = rows["fixed_mean_1/32"]["lo"], rows["fixed_mean_1/32"]["hi"]
    assert lo <= rows["fixed_mean_1/32"]["diff"] <= hi
    assert abs(rows["fixed_mean_1/32"]["cost_frac"] - 0.06) < 1e-9
    # bootstrap 可复现
    a = S.paired_bootstrap(*[S.load_results(root)[0][k] for k in ("fixed_mean_1/32", "exact")])
    b = S.paired_bootstrap(*[S.load_results(root)[0][k] for k in ("fixed_mean_1/32", "exact")])
    assert a == b
    print("ok stats 表 + 图 + bootstrap 可复现")


def main():
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "2")))
    test_parse_arm()
    test_shards()
    with tempfile.TemporaryDirectory() as tmp:
        gate_name, _, _ = test_run_unit(tmp)
        test_main_loop(tmp, gate_name)
        test_stats(tmp)
    print("ALL TESTS PASSED")


if __name__ == "__main__":
    main()
