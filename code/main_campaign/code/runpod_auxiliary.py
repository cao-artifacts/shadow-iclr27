"""正式主网格之后的有界辅助战役；保留每阶段真实成败，不把失败写成论文结论。"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import hashlib
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temporary, path)


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def select_audit_inputs(manifests, root):
    """固定选择每任务首条、三层；在观察审计误差前冻结，不能按效果挑案例。"""
    combined, selected, information_buckets = [], {}, {}
    for family, path in manifests.items():
        rows = json.loads(path.read_text())
        copied, identities = [], set()
        for row in rows:
            identity = (row['seq_id'], row['layer'])
            if identity in identities:
                raise ValueError('capture 清单存在重复序列/层')
            identities.add(identity)
            source = (path.parent / row['path']).resolve()
            source.relative_to(path.parent.resolve())
            if not source.is_file():
                raise FileNotFoundError(source)
            copied.append(dict(row, path=str(source)))
        information_buckets[family] = sorted(copied, key=lambda r: hashlib.sha256(
            f"{r['seq_id']}:{r['layer']}:20260908".encode()).hexdigest())
        tasks = {}
        for row in copied:
            task = row['seq_id'].rsplit('_', 1)[0]
            tasks.setdefault(task, set()).add(row['seq_id'])
        keep = []
        directory = root/'real_inputs'/family
        directory.mkdir(parents=True, exist_ok=True)
        for task, ids in sorted(tasks.items()):
            sid = min(ids, key=lambda x: int(x.rsplit('_', 1)[1]))
            candidates = sorted([r for r in copied if r['seq_id'] == sid], key=lambda r: r['layer'])
            indices = sorted({0, len(candidates)//2, len(candidates)-1})
            for index in indices:
                row = candidates[index]
                source = Path(row['path'])
                target = directory/source.name
                digest = file_hash(source)
                if row.get('artifact_sha256') and row['artifact_sha256'] != digest:
                    raise ValueError('原始 capture SHA 与其清单不符')
                if target.exists():
                    if file_hash(target) != digest:
                        raise ValueError('已有审计输入与本轮源数据不一致，禁止跳过或覆盖')
                else:
                    try: os.link(source, target)
                    except OSError: shutil.copy2(source, target)
                keep.append(row)
        selected[family] = keep
    # 固定散列打散层/序列，再跨模型交错，不能让预算先被一个模型吃完。
    for index in range(max((len(rows) for rows in information_buckets.values()), default=0)):
        for family in sorted(information_buckets):
            rows = information_buckets[family]
            if index < len(rows): combined.append(rows[index])
    save(root/'information_manifest.json', combined)
    save(root/'real_selection.json', dict(rule='每任务最小序号、按层排序的首/中/末层，未按结果筛选', selected=selected))
    return combined


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', required=True, type=Path)
    ap.add_argument('--prepared-root', required=True, type=Path)
    ap.add_argument('--source', required=True, type=Path)
    ap.add_argument('--wall-hours', type=float, default=3.0)
    args = ap.parse_args()
    if not 0 < args.wall_hours <= 4:
        raise ValueError('辅助战役墙钟上限须在 (0,4] 小时；四卡计费最多约16GPUh')
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    stop = root.parent/'STOP'
    deadline = time.monotonic()+args.wall_hours*3600
    records = []
    python = sys.executable

    def run(name, command, gpu=None, limit=1800):
        remaining = deadline-time.monotonic()
        if stop.exists() or remaining < 60:
            return dict(stage=name, status='skipped_budget', command=command)
        env = os.environ.copy()
        if gpu is not None: env['CUDA_VISIBLE_DEVICES'] = str(gpu)
        started = time.monotonic()
        log = root/'logs'/f'{name}.log'
        log.parent.mkdir(parents=True, exist_ok=True)
        with log.open('w') as output:
            # 新进程组仍属于同一 SID，既能精确清理子树，也不会逃离全局监管。
            process = subprocess.Popen(command, cwd=args.source, env=env, stdout=output,
                                       stderr=subprocess.STDOUT, process_group=0)
            command_deadline = time.monotonic()+min(limit, remaining)
            status = None
            while process.poll() is None:
                if stop.exists() or time.monotonic() >= command_deadline:
                    status = 'stopped' if stop.exists() else 'timeout'
                    try: os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError: pass
                    try: process.wait(timeout=15)
                    except subprocess.TimeoutExpired: pass
                    try: os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError: pass
                    process.wait()
                    break
                time.sleep(1)
            code = process.returncode
            status = status or ('completed' if code == 0 else 'failed')
        return dict(stage=name, status=status, exit_code=code, elapsed_seconds=time.monotonic()-started,
                    command=command, log=str(log))

    runs = {'llama':'fd_llama3b_16k', 'qwen':'fd_qwen8b_16k'}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = []
        for gpu, (family, run_name) in enumerate(runs.items()):
            command = [python, 'code/runpod_capture.py', '--wl-dir',
                       str(args.prepared_root/'exp'/'wl'/run_name), '--out-dir', str(root/'captures'/family),
                       '--budget-hours','1.2','--device','cuda','--stop-file',str(stop)]
            jobs.append(pool.submit(run, f'capture_{family}', command, gpu, 4500))
        records.extend(job.result() for job in jobs)
    manifests = {family:root/'captures'/family/'manifest.json' for family in runs
                 if (root/'captures'/family/'manifest.json').exists()}
    save(root/'stages.json', records)
    if not manifests:
        save(root/'auxiliary_summary.json', dict(status='failed', reason='没有有效真实capture', stages=records))
        return 1
    select_audit_inputs(manifests, root)
    records.append(run('information_collect', [python,'code/information_ladder.py','collect',
                       '--manifest',str(root/'information_manifest.json'),'--out-dir',str(root/'information'),
                       '--device','cuda','--budget-hours','1','--max-heads-per-capture','2'], 0, 3700))
    records.append(run('information_evaluate',[python,'code/information_ladder.py','evaluate',
                       '--in-dir',str(root/'information'),'--output',str(root/'information_report.json')], None, 600))
    frontier = [python,'code/runpod_frontier_audit.py']
    for path in manifests.values(): frontier += ['--capture-manifest',str(path)]
    frontier += ['--out-dir',str(root/'frontier_audit'),'--prefix-lengths','256','512',
                 '--max-captures-per-model','4','--budget-seconds','1200','--device','cuda']
    records.append(run('frontier_audit',frontier,0,1300))
    setup = run('real_methods_setup',['bash','commands/setup_real_methods.sh','/runpod-volume/real-methods'],0,1800)
    records.append(setup)
    if setup['status'] == 'completed':
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs=[]
            for gpu,family in enumerate(manifests):
                command=['/runpod-volume/real-methods/venv/bin/python','code/real_method_audit.py',
                         '--capture-dir',str(root/'real_inputs'/family),'--output',str(root/'real_methods'/family),
                         '--vendor-dir','/runpod-volume/real-methods/vendor','--methods','flexprefill','minference',
                         '--max-heads','1','--budget-seconds','1800','--stop-file',str(stop)]
                jobs.append(pool.submit(run,f'real_methods_{family}',command,gpu,1900))
            records.extend(job.result() for job in jobs)
    save(root/'stages.json',records)
    success = len(manifests)==2 and all(r['status']=='completed' for r in records)
    save(root/'auxiliary_summary.json',dict(status='completed' if success else 'partial_or_failed',
         scope='信息阶梯为有限row-topk原语；真实方法为配置化上游capture/kernel审计；约束DP为真实短前缀有限子语法。',
         inferential_warning='阶段运行结束不代表所有科学声称已成立；以各实验的完整性、数值门和不确定性报告为准。',
         stages=records))
    return 0 if success else 1


if __name__=='__main__':
    raise SystemExit(main())
