#!/usr/bin/env python3
"""RunPod 的有界全深度执行载荷；不创建、停止或销毁任何云资源。

prepare 下载固定权重到 HF_HOME，构建并冻结完整 2,200 单位输入计划。
calibrate 在独立子目录测两个模型的两条真实输入，结果仅供测时诊断。
full 用四个长期 worker 和共享原子队列执行完整计划；STOP 后不再领取新单位。
所有实验产物、输入及日志仅写入显式 phase-root，权重始终留在外部缓存。
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import contextlib
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time
import traceback
import uuid

RUNS = ("fd_llama3b_16k", "fd_qwen8b_16k")
CALIBRATION_IDS = ("niah_0", "lb_hotpotqa_0")
CALIBRATION_ARMS = ("exact", "eps0", "0.03", "0.10")
TASKS = {"niah", "vt", "fwe", "lb_hotpotqa", "lb_2wikimqa"}
HERE = Path(__file__).resolve().parent


def utc_now():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def atomic_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp." + uuid.uuid4().hex)
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_json(path):
    def reject(value):
        raise ValueError(f"非法 JSON 数值：{value}")
    return json.loads(Path(path).read_text(), parse_constant=reject)


def digest(path):
    sha = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def redact(value):
    text = str(value)
    for key, secret in os.environ.items():
        if any(part in key.upper() for part in ("TOKEN", "PASSWORD", "SECRET", "API_KEY")) and len(secret) >= 8:
            text = text.replace(secret, "[已脱敏]")
    return text


def assert_external_cache(root):
    """即使用户误配 HF_HOME 也不能把数十 GB 权重写进结果回收目录。"""
    cache = Path(os.environ.get("HF_HOME", "/runpod-volume/hf")).resolve()
    if cache == root or root in cache.parents:
        raise ValueError("HF_HOME 必须在 phase-root 外，避免把权重当作实验结果回收")
    os.environ["HF_HOME"] = str(cache)
    return cache


def copy_tree_verified(source, target):
    """仅新增或字节一致时复用，绝不覆盖旧结果，也不留下不可回收的符号链接。"""
    source, target = Path(source).resolve(), Path(target).resolve()
    if source == target:
        return
    if not source.is_dir():
        raise FileNotFoundError(f"缺少准备数据：{source}")
    for src in sorted(source.rglob("*")):
        dst = target / src.relative_to(source)
        if src.is_symlink():
            raise ValueError(f"输入不接受符号链接：{src}")
        if src.is_dir():
            dst.mkdir(parents=True, exist_ok=True)
        elif src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists():
                if not dst.is_file() or digest(dst) != digest(src):
                    raise ValueError(f"拒绝覆盖不同的旧文件：{dst}")
            else:
                shutil.copy2(src, dst)


def frozen_unit_keys(plan):
    units = [(row["seq_id"], row["arm"]) for row in plan["units"]]
    if len(units) != len(set(units)):
        raise ValueError("冻结计划含重复单位")
    return set(units)


def validate_plan_scope(base, run, calibration=False):
    """独立重建完整枚举集合，不把相同行数当作完整性。"""
    import fulldepth as fd
    meta = fd.load_meta(str(Path(base) / "wl" / run))
    if len(meta) != len({row["seq_id"] for row in meta}):
        raise ValueError("输入存在重复样本")
    counts = Counter(row["workload"] for row in meta)
    if counts != Counter({task: 40 for task in TASKS}):
        raise ValueError(f"必须是每任务 40 个样本的五任务输入：{dict(counts)}")
    if calibration:
        selected = [row for row in meta if row["seq_id"] in CALIBRATION_IDS]
        if {row["seq_id"] for row in selected} != set(CALIBRATION_IDS):
            raise ValueError("测时输入不完整")
        expected = set(fd.unit_list(selected, list(CALIBRATION_ARMS), [], 0))
    else:
        expected = set(fd.unit_list(meta))
    plan = read_json(Path(base) / "fd" / run / "plan.json")
    if frozen_unit_keys(plan) != expected:
        raise ValueError("冻结单位集合与独立重建的完整实验网格不一致")
    if len(expected) != (8 if calibration else 1100):
        raise ValueError("单位集合偏离本轮冻结规模")
    return plan


def available_plan_units(base, run):
    import fulldepth as fd
    out = Path(base) / "fd" / run
    plan = read_json(out / "plan.json")
    available = []
    for unit in plan["units"]:
        sid, arm = unit["seq_id"], unit["arm"]
        result = out / f"{sid}.{arm}.json"
        if result.exists():
            if not fd.result_matches(read_json(result), plan, sid, arm):
                raise ValueError("补位检查发现已有结果 provenance 无效")
        elif not (out / f"{sid}.{arm}.claim").exists():
            available.append((sid, arm))
    return available


class Payload:
    def __init__(self, args):
        self.args = args
        self.root = Path(args.phase_root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.base = self.root / ("calibration/exp" if args.stage == "calibrate" else "exp")
        self.logdir = self.root / "logs"
        self.logdir.mkdir(exist_ok=True)
        self.started = time.monotonic()
        self.deadline = self.started + args.wall_hours * 3600
        self.children = []
        self.stopping = False
        self.stop_reason = None
        self.state = dict(stage=args.stage, status="starting", started_at=utc_now(),
                          wall_hours=args.wall_hours, phase_root=str(self.root),
                          base=str(self.base), diagnostic_only=args.stage == "calibrate")
        self.cache = assert_external_cache(self.root)

    def status(self, status, **extra):
        self.state.update(status=status, updated_at=utc_now(), elapsed_s=time.monotonic() - self.started,
                          children=[dict(pid=child.pid, returncode=child.poll()) for child in self.children], **extra)
        atomic_json(self.root / "stages" / f"{self.args.stage}.json", self.state)
        atomic_json(self.root / "state.json", self.state)
        print(f"[{utc_now()}] {self.args.stage}: {status}", flush=True)

    def request_stop(self, reason):
        if not self.stopping:
            self.stopping, self.stop_reason = True, reason
            if not (self.root / "STOP").exists():
                atomic_json(self.root / "STOP", dict(reason=reason, time=utc_now()))
            self.status("stopping", stop_reason=reason)

    def check_stop(self):
        if (self.root / "STOP").exists():
            self.request_stop("检测到 STOP，请求优雅收尾")
        if time.monotonic() >= self.deadline - self.args.grace_seconds:
            self.request_stop("接近硬 walltime，停止领取新单位")
        return self.stopping

    def terminate_children(self):
        """只终止本载荷创建的独立进程组；所有组仍在监管器登记的原 SID 内。"""
        for child in self.children:
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGTERM)
        time.sleep(1)
        for child in self.children:
            if child.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
                child.wait()

    def start(self, command, name, gpu=None, offline=False):
        if self.check_stop():
            raise RuntimeError(self.stop_reason)
        env = os.environ.copy()
        env.update(PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", HF_HOME=str(self.cache))
        if offline:
            env.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
        if gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
        log_path = self.logdir / f"{name}.log"
        # 追加保留恢复前日志，但不恢复未知存活的 claim。
        with log_path.open("a", encoding="utf-8") as log:
            log.write(f"\n[{utc_now()}] 启动 {name}\n")
            log.flush()
            child = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, env=env,
                                     cwd=HERE.parent, process_group=0)
        self.children.append(child)
        self.status("running", last_child=dict(name=name, pid=child.pid, gpu=gpu, log=str(log_path)))
        return child

    def wait(self, children, on_success=None):
        next_status = 0
        handled = set()
        while True:
            self.check_stop()
            if any(child.poll() not in (None, 0) for child in children):
                self.request_stop("一个 worker 失败，其他 worker 不再领取新单位")
            for child in list(children):
                if child.poll() is not None and child.pid not in handled:
                    handled.add(child.pid)
                    if child.returncode == 0 and not self.stopping and on_success is not None:
                        replacement = on_success(child)
                        if replacement is not None:
                            children.append(replacement)
            if not any(child.poll() is None for child in children):
                break
            if time.monotonic() >= self.deadline:
                self.terminate_children()
                raise TimeoutError("已到硬 walltime，终止仍在飞单位；保留 claim 和部分结果")
            if time.monotonic() >= next_status:
                self.status("stopping" if self.stopping else "running")
                next_status = time.monotonic() + 30
            time.sleep(1)
        failed = [child.returncode for child in children if child.returncode != 0]
        if failed:
            raise RuntimeError(f"子进程失败，退出码：{failed}；详见 phase-root/logs")

    def run(self, command, name, **kwargs):
        self.wait([self.start(command, name, **kwargs)])

    def fd_command(self, run, stage, calibration=False, **options):
        command = [sys.executable, str(HERE / "fulldepth.py"), "--stage", stage,
                   "--run", run, "--base", str(self.base), "--tile", str(self.args.tile)]
        if calibration:
            command += ["--seq-ids", *CALIBRATION_IDS, "--arms", *CALIBRATION_ARMS, "--no-subset"]
        for key, value in options.items():
            flag = "--" + key.replace("_", "-")
            if value is True:
                command.append(flag)
            elif value is not False and value is not None:
                command.extend([flag, str(value)])
        return command

    def prepare(self):
        # 数据必须由部署方预置；先检查再下载大权重，避免缺素材时白占 GPU。
        import fulldepth as fd
        longbench = Path(fd.find_longbench_dir()).resolve()
        dataset_sources = {}
        for name in ("hotpotqa.jsonl", "2wikimqa.jsonl"):
            source = longbench / name
            if not source.is_file() or not source.stat().st_size:
                raise FileNotFoundError(f"部署方尚未预置 LongBench 素材：{source}")
            dataset_sources[name] = dict(path=str(source), bytes=source.stat().st_size, sha256=digest(source))
        atomic_json(self.root / "dataset_sources.json", dataset_sources)
        books = Path(self.args.books_dir).resolve()
        for name in ("pg1399.txt", "pg996.txt", "pg28054.txt"):
            if not (books / name).is_file():
                raise FileNotFoundError(f"缺少共享填充书籍：{books / name}")
        copy_tree_verified(books, self.base / "books")
        # 下载在独立子进程中，准备工作本身同样受硬 walltime 限制。
        self.run([sys.executable, str(HERE / "runpod_stage.py"), "--download-cache",
                  "--phase-root", str(self.root)], "download-fixed-cache")
        plans = {}
        for run in RUNS:
            self.run(self.fd_command(run, "build", local_files_only=True), f"prepare-{run}", offline=True)
            self.run(self.fd_command(run, "eval", plan_only=True), f"freeze-{run}", offline=True)
            plan = validate_plan_scope(self.base, run)
            plans[run] = dict(protocol_hash=plan["protocol_hash"], units=len(plan["units"]))
        atomic_json(self.root / "prepared.json", dict(prepared_at=utc_now(), plans=plans,
                    expected_units=2200, base=str(self.base), weights_outside_results=str(self.cache)))
        atomic_json(self.root / "PREPARED", dict(complete=True, units=2200))
        self.status("prepared", expected_units=2200)

    def import_inputs(self):
        source = Path(self.args.prepared_root).resolve() if self.args.prepared_root else self.root
        prepared = read_json(source / "prepared.json")
        if prepared.get("expected_units") != 2200:
            raise ValueError("准备阶段不是完整 2200 单位计划")
        for run in RUNS:
            # 先检查准备阶段的完整计划，再复制输入；校准绝不改变正式计划。
            validate_plan_scope(source / "exp", run)
            copy_tree_verified(source / "exp" / "wl" / run, self.base / "wl" / run)
        if self.args.stage == "full":
            for run in RUNS:
                source_plan = source / "exp" / "fd" / run / "plan.json"
                target_plan = self.base / "fd" / run / "plan.json"
                target_plan.parent.mkdir(parents=True, exist_ok=True)
                if source_plan.resolve() != target_plan.resolve():
                    if target_plan.exists() and digest(target_plan) != digest(source_plan):
                        raise ValueError("目标已有不同的正式计划，拒绝覆盖")
                    if not target_plan.exists():
                        shutil.copy2(source_plan, target_plan)
        # 用当前源码、版本、token、metadata 重新生成并比较，漂移立即拒绝。
        for run in RUNS:
            self.run(self.fd_command(run, "eval", calibration=self.args.stage == "calibrate", plan_only=True),
                     f"check-plan-{self.args.stage}-{run}", offline=True)
            validate_plan_scope(self.base, run, calibration=self.args.stage == "calibrate")

    def evaluation_command(self, run):
        remaining = max(0, self.deadline - time.monotonic())
        return self.fd_command(run, "eval", calibration=self.args.stage == "calibrate",
                               max_units=0, stop_file=self.root / "STOP", measure_memory=True,
                               budget=remaining, unit_budget=self.args.unit_budget,
                               safety_margin=self.args.grace_seconds, profile=True)

    def execute(self):
        self.import_inputs()
        gpus = self.args.gpus.split(",")
        self.record_inputs()
        if self.args.stage == "calibrate":
            for run in RUNS:
                self.run(self.evaluation_command(run), f"calibrate-{run}", gpu=gpus[0], offline=True)
        else:
            self.run_full_workers(gpus)
        self.finish_validation()

    def run_full_workers(self, gpus):
        # 开始时每模型两卡；先结束的卡最多切到另一模型一次，避免模型快慢造成空转。
        workers, assignments, events = [], {}, []

        def launch(run, gpu, switched):
            name = f"full-{run}-gpu{gpu}" + ("-rebalance" if switched else "")
            child = self.start(self.evaluation_command(run), name, gpu=gpu, offline=True)
            assignments[child.pid] = dict(run=run, gpu=gpu, switched=switched, log=self.logdir / f"{name}.log")
            events.append(dict(event="launch", at=utc_now(), pid=child.pid, run=run, gpu=gpu, switched=switched))
            atomic_json(self.root / "full_worker_schedule.json", dict(events=events, policy="initial_2_each_one_switch_max"))
            return child

        def replenish(child):
            assignment = assignments[child.pid]
            allowed, reason = self.can_rebalance(assignment)
            events.append(dict(event="exit", at=utc_now(), pid=child.pid, run=assignment["run"],
                               gpu=assignment["gpu"], replenish=allowed, reason=reason))
            atomic_json(self.root / "full_worker_schedule.json", dict(events=events, policy="initial_2_each_one_switch_max"))
            if allowed:
                target = RUNS[1] if assignment["run"] == RUNS[0] else RUNS[0]
                return launch(target, assignment["gpu"], True)
            return None

        for run, gpu in zip((RUNS[0], RUNS[0], RUNS[1], RUNS[1]), gpus):
            workers.append(launch(run, gpu, False))
        self.wait(workers, on_success=replenish)

    def can_rebalance(self, assignment):
        if assignment["switched"]:
            return False, "每张卡最多切换模型一次"
        if self.check_stop():
            return False, "STOP 或硬预算即将耗尽"
        if self.deadline - time.monotonic() <= self.args.unit_budget + self.args.grace_seconds:
            return False, "剩余时间不足以预留新模型单位与退出余量"
        # 不改已冻结的 fulldepth.py；识别其明确打印的两种预算退出，而非把退出码0当作做完。
        log = assignment["log"].read_text(errors="replace")
        if any(marker in log for marker in ("预留单元耗时与退出余量后预算不足", "剩余预算不足以安全开始首个单位")):
            return False, "原 worker 明确因预算退出"
        for run in RUNS:
            if any((self.base / "fd" / run).glob("*.failed")):
                return False, "已有失败单位，禁止把失败当作正常完成补位"
        source = assignment["run"]
        target = RUNS[1] if source == RUNS[0] else RUNS[0]
        if available_plan_units(self.base, source):
            return False, "原模型仍有未领取单位，不把提前退出当作成功完成"
        if not available_plan_units(self.base, target):
            return False, "另一模型没有尚可领取的冻结单位"
        return True, "另一模型仍有未领取单位，复用空闲卡"

    def record_inputs(self):
        import numpy as np
        rows = {}
        for run in RUNS:
            meta = {row["seq_id"]: row for row in __import__("fulldepth").load_meta(str(self.base / "wl" / run))}
            rows[run] = []
            for sid in CALIBRATION_IDS:
                path = self.base / "wl" / run / f"{sid}.npy"
                ids = np.load(path, allow_pickle=False)
                if sid == "niah_0" and len(ids) != 16384:
                    raise ValueError("首条 NIAH 校准必须是真实 16384 token")
                rows[run].append(dict(seq_id=sid, tokens=len(ids), metadata_N=meta[sid]["N"],
                                      input_sha256=digest(path), workload=meta[sid]["workload"]))
        atomic_json(self.root / f"{self.args.stage}_inputs.json", rows)

    def finish_validation(self):
        summaries = {}
        for run in RUNS:
            # 统计器按冻结单位集合验 provenance、层级结构、文件重复和缺失。
            # 统计是 CPU 收尾，预算/STOP 后仍应保留可解释的部分结果。
            command = self.fd_command(run, "stats")
            with (self.logdir / f"stats-{self.args.stage}-{run}.log").open("a") as log:
                result = subprocess.run(command, cwd=HERE.parent, stdout=log, stderr=subprocess.STDOUT,
                                        timeout=120, check=False)
            if result.returncode:
                raise RuntimeError(f"统计器失败：{run}")
            stats = read_json(self.base / "fd" / run / "stats.json")
            audit = stats["completeness"]
            plan = validate_plan_scope(self.base, run, calibration=self.args.stage == "calibrate")
            summaries[run] = dict(protocol_hash=plan["protocol_hash"], completeness=audit,
                                 n_results=stats["n_results"])
        self.summarize_timing()
        atomic_json(self.root / f"{self.args.stage}_validation.json", summaries)
        if not all(item["completeness"]["complete"] for item in summaries.values()):
            raise RuntimeError("完整性验证未通过；缺失/非法单位已写入 stats，不能宣告全部完成")
        sentinel = "ALL_DONE" if self.args.stage == "full" else "CALIBRATION_DONE"
        atomic_json(self.root / sentinel, dict(complete=True, stage=self.args.stage, ended_at=utc_now(),
                    diagnostic_only=self.args.stage == "calibrate",
                    units=sum(item["n_results"] for item in summaries.values()),
                    validation_file=f"{self.args.stage}_validation.json"))
        self.status("complete", completed_units=sum(item["n_results"] for item in summaries.values()))

    def summarize_timing(self):
        rows = []
        for run in RUNS:
            plan_path = self.base / "fd" / run / "plan.json"
            if not plan_path.exists():
                continue
            plan = read_json(plan_path)
            for unit in plan["units"]:
                path = self.base / "fd" / run / f"{unit['seq_id']}.{unit['arm']}.json"
                if not path.exists():
                    continue
                row = read_json(path)
                if not __import__("fulldepth").result_matches(row, plan, unit["seq_id"], unit["arm"]):
                    continue
                rows.append(dict(run=run, seq_id=row["seq_id"], arm=row["arm"], tokens=row["N"],
                                 timing=row["timing"], gpu_memory=row.get("gpu_memory"),
                                 correct=row["correct"], partial=row["partial"],
                                 validation_passed=row["validation"]["passed"]))
        report = dict(stage=self.args.stage, diagnostic_only=self.args.stage == "calibrate",
                      complete_units_observed=len(rows), rows=rows,
                      observed_unit_gpu_hours=sum(row["timing"]["total_s"] for row in rows) / 3600,
                      payload_wall_seconds=time.monotonic() - self.started,
                      note="测时不等于任务质量结论；不含下载/加载的单位 GPU 小时不能代替计费账本。")
        if self.args.stage == "calibrate":
            report["full_pilot_projection"] = project_full_pilot(self.base, rows)
        atomic_json(self.root / f"{self.args.stage}_timing.json", report)
        return report

    def failure(self, exc):
        # 任何中断都保存已完成单位的测时摘要；失败绝不创建成功哨兵。
        with contextlib.suppress(Exception):
            self.summarize_timing()
        failure = dict(stage=self.args.stage, failed_at=utc_now(), error=redact(type(exc).__name__ + ": " + str(exc)),
                       stop_reason=self.stop_reason, elapsed_s=time.monotonic() - self.started,
                       diagnostic_only=self.args.stage == "calibrate")
        atomic_json(self.root / "FAILED", failure)
        self.status("failed", failure=failure)


def project_full_pilot(base, rows):
    """小样本测时外推，不冒充可靠承诺；未测到两个模型的全部臂则不给总数。"""
    import fulldepth as fd
    models = {}
    total = 0.0
    for run in RUNS:
        observed = [row for row in rows if row["run"] == run]
        by_arm = defaultdict(list)
        for row in observed:
            if row["tokens"] > 0:
                by_arm[row["arm"]].append(row["timing"]["total_s"] / row["tokens"] ** 2)
        required = set(CALIBRATION_ARMS)
        expected_units = {(sid, arm) for sid in CALIBRATION_IDS for arm in CALIBRATION_ARMS}
        measured_units = {(row.get("seq_id"), row["arm"]) for row in observed}
        if not required <= set(by_arm) or not expected_units <= measured_units:
            models[run] = dict(available=False, missing_arms=sorted(required - set(by_arm)),
                               missing_units=[dict(seq_id=sid, arm=arm) for sid, arm in sorted(expected_units - measured_units)])
            continue
        meta = fd.load_meta(str(Path(base) / "wl" / run))
        token_lengths = {row["seq_id"]: row["N"] for row in meta}
        # 未测 0.01/0.05/0.003 共用已测正 epsilon 臂的较慢系数。
        sparse = max(max(by_arm[arm]) for arm in ("0.03", "0.10"))
        seconds = 0.0
        for sid, arm in fd.unit_list(meta):
            rate = max(by_arm[arm]) if arm in ("exact", "eps0") else sparse
            seconds += rate * token_lengths[sid] ** 2
        hours = seconds / 3600
        models[run] = dict(available=True, core_gpu_hours=hours,
                           planning_gpu_hours_1p5=1.5 * hours, observed_units=len(observed))
        total += hours
    available = all(model["available"] for model in models.values())
    fixed_wall = max(model["core_gpu_hours"] / 2 for model in models.values()) if available else None
    return dict(available=available, models=models,
                total_core_gpu_hours=total if available else None,
                planning_gpu_hours_1p5=1.5 * total if available else None,
                fixed_two_workers_each_pod_wall_hours=fixed_wall,
                fixed_two_workers_each_allocated_gpu_hours=4 * fixed_wall if available else None,
                fixed_two_workers_each_allocated_gpu_hours_1p5=6 * fixed_wall if available else None,
                dynamic_ideal_pod_wall_hours=total / 4 if available else None,
                dynamic_ideal_allocated_gpu_hours=total if available else None,
                dynamic_planning_allocated_gpu_hours_1p5=1.5 * total if available else None,
                assumptions="每模型仅两条输入；按实测较慢的秒数/N²外推完整1100单位；正epsilon共用较慢值；整pod四卡始终计费，固定两卡每模型按较慢模型决定walltime；动态理想值假设剩余单位充分可并行，实际仍有重新加载/尾部失衡；1.5倍仅规划余量，非置信上界；未包含下载/模型加载/重跑。")


def download_cache(root):
    """下载权重仅依完整 commit；缓存没有任一索引分片时明确失败。"""
    from huggingface_hub import snapshot_download
    from fulldepth_models import PINNED_REVISIONS, MODEL_FILES, TOKENIZER_FILES, create_manifest, verify_cached_manifest
    root = Path(root).resolve()
    assert_external_cache(root)
    report = {}
    for model, revision in PINNED_REVISIONS.items():
        path = Path(snapshot_download(model, revision=revision,
                                      allow_patterns=[*MODEL_FILES, *TOKENIZER_FILES, "*.safetensors"]))
        if path.name != revision or path.parent.name != "snapshots":
            raise RuntimeError("权重下载路径不是请求的固定 HF snapshot")
        index = path / "model.safetensors.index.json"
        names = (set(read_json(index)["weight_map"].values()) if index.is_file()
                 else {"model.safetensors"})
        if not names or any(Path(name).name != name for name in names):
            raise RuntimeError("权重索引含非法分片路径")
        if any(not (path / name).is_file() or (path / name).stat().st_size == 0 for name in names):
            raise RuntimeError("固定模型权重分片缺失或为空")
        manifest = create_manifest(model, local_files_only=True)
        verify_cached_manifest(manifest)
        report[model] = dict(revision=revision, snapshot=str(path), weights_bytes=sum((path / n).stat().st_size for n in names),
                             weight_shards=sorted(names), identity=manifest,
                             weight_integrity_scope="HF 固定 commit 与索引分片存在性；不冒充逐权重 SHA256")
    atomic_json(root / "model_cache.json", report)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("prepare", "calibrate", "full"))
    parser.add_argument("--phase-root", required=True, help="本阶段全部可回收结果的显式目录")
    parser.add_argument("--prepared-root", help="prepare 的 phase-root；省略时采用本阶段 root")
    parser.add_argument("--books-dir", default="/runpod-volume/compress/shared/books")
    parser.add_argument("--gpus", help="calibrate 用一张卡；full 必须给四个互异卡号")
    parser.add_argument("--wall-hours", type=float, help="载荷硬运行时限，包含加载；不含 pod 启动前时间")
    parser.add_argument("--unit-budget", type=float, default=600, help="领取前预留的单单位秒数")
    parser.add_argument("--grace-seconds", type=float, default=120, help="硬超时前停止领取的余量")
    parser.add_argument("--tile", type=int, default=2048)
    parser.add_argument("--download-cache", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.download_cache:
        return args
    if not args.stage:
        parser.error("必须指定 --stage")
    if not Path(args.phase_root).is_absolute() or Path(args.phase_root).resolve() in (Path("/"), Path("/runpod-volume")):
        parser.error("phase-root 必须是专用绝对路径，不能是根目录或卷根")
    args.wall_hours = args.wall_hours if args.wall_hours is not None else (0.9 if args.stage == "calibrate" else 1 if args.stage == "prepare" else 23)
    limit = 1 if args.stage == "calibrate" else 24
    if not math.isfinite(args.wall_hours) or not 0 < args.wall_hours <= limit:
        parser.error(f"本阶段 wall-hours 必须在 (0, {limit}] 内")
    if any(not math.isfinite(value) or value <= 0 for value in (args.unit_budget, args.grace_seconds)):
        parser.error("unit-budget 与 grace-seconds 必须为有限正数")
    if args.grace_seconds >= args.wall_hours * 3600 or args.tile <= 0:
        parser.error("退出余量必须小于总预算，tile 必须为正数")
    args.gpus = args.gpus or ("0,1,2,3" if args.stage == "full" else "0")
    gpu_ids = args.gpus.split(",")
    if any(not gpu.isdecimal() for gpu in gpu_ids) or len(set(gpu_ids)) != len(gpu_ids):
        parser.error("GPU 列表必须是互异非负卡号")
    if len(gpu_ids) != (4 if args.stage == "full" else 1):
        parser.error("full 必须四张卡；prepare/calibrate 只能指定一张卡")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.download_cache:
        download_cache(args.phase_root)
        return 0
    payload = Payload(args)
    # 同一个 phase-root 严禁重复载荷；不要把旧 FAILED/STOP 隐式删除成新一轮。
    with (payload.root / ".payload.lock").open("a+") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print("本 phase-root 已有存活载荷，拒绝重复运行", file=sys.stderr)
            return 2
        if (payload.root / "FAILED").exists() or (payload.root / "ALL_DONE").exists():
            print("本 phase-root 已有终态；请保留现有数据并用新 phase-root", file=sys.stderr)
            return 2
        signal.signal(signal.SIGTERM, lambda *_: payload.request_stop("收到 SIGTERM"))
        signal.signal(signal.SIGINT, lambda *_: payload.request_stop("收到 SIGINT"))
        try:
            payload.status("starting")
            if args.stage == "prepare":
                payload.prepare()
            else:
                payload.execute()
            return 0
        except BaseException as exc:
            payload.terminate_children()
            payload.failure(exc)
            details = redact(traceback.format_exc())
            with (payload.logdir / f"payload-{args.stage}-traceback.log").open("a") as handle:
                handle.write(details + "\n")
            print(details, file=sys.stderr)
            return 1


if __name__ == "__main__":
    raise SystemExit(main())
