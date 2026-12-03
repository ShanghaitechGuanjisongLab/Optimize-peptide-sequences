#!/usr/bin/env python3
"""
af3任务.py — 把 AF3 预测任务接入任务中间层（HyperQueue）
=========================================================
职责：把「一个 AF3 输入 JSON」变成「一个可随时添加/取消的 HQ 任务」：
  1. 任务目录：JSON 副本 + **冻结的** AF3打包推理.sh 快照 + `_启动器.sh`（快照使长驻作业与仓库后续改动彻底解耦，与 小肽优化_节点内 既有设计一致：bash 边读边执行，编辑器原地截断重写会让执行错位）。
  2. 启动器在任务**开始时**内嵌 MSA（查 msa缓存，命中即免搜索，特征逐字节等价于现场搜索），**结束时**把本任务产出的 _data.json 收割回缓存——于是同批后续任务自动复用前序任务算出的肽链 MSA（自愈）。
    3. 经 任务控制.sh 提交（gpus=1，优先级可调），返回预测任务名称。

任务粒度：一任务 = 一条（可变序列、靶标、随机种子）预测 = 一个 AF3 JSON。

用法（库）：
        from af3任务 import submit_all, wait
        names = submit_all(jsons, env, task_root, priority=0)
        wait(names)
用法（命令行）：
    python3 af3任务.py submit --env-json <env.json> [--priority 0] <任务.json……>
        python3 af3任务.py wait <任务名称……>
"""

import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
# 任务控制.sh 在通用任务中间层（与本项目平级的 任务中间层/）；TASKCTL_HOME 可覆盖。本目录是 AF3 专属适配层，中间层本身不含任何任务适配。
_MW = os.environ.get("TASKCTL_HOME") or os.path.join(HERE, "..", "..", "任务中间层")
TASKCTL = os.path.join(_MW, "任务控制.sh")
HQ程序 = os.path.join(_MW, "bin", "hq")
MSA_CACHE = os.path.join(HERE, "msa缓存.py")
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.abspath(_MW))


def pause_at_batch_boundary():
    """维护切换时在加载下一批适配层之前暂停，不打断本批结果入库。"""
    state = os.environ.get("TASKCTL_STATE", os.path.join(_MW, "运行状态"))
    requested = os.path.join(state, "af3-drain.requested")
    if not os.path.isfile(requested):
        return
    ready = requested + ".ready"
    temporary = ready + f".{os.getpid()}.tmp"
    with open(temporary, "w") as stream:
        json.dump({"pid": os.getpid(), "host": os.uname().nodename,
                   "time": time.time()}, stream)
    os.replace(temporary, ready)
    print("AF3 已在下一批适配层加载边界暂停，等待维护切换", flush=True)
    while os.path.isfile(requested):
        time.sleep(1)


pause_at_batch_boundary()


def _sh_quote(s: str) -> str:
    return "'" + str(s).replace("'", "'\\''") + "'"


def 运行配置(env):
    """提取可随预测请求保存的配置，运行时环境由 worker 继承。"""
    return {key: value for key, value in env.items() if re.fullmatch(r"AF3_[A-Z0-9_]+", key) or key in ("PEPOPT_MSA_CACHE", "PEPOPT_COMPILE_CACHE")}


def gen_task(json_path: str, env: dict, task_root: str) -> str:
    """为单个 AF3 JSON 生成自包含任务目录；返回任务目录路径。

    env：AF3_* 环境变量字典（即 小肽优化_节点内.build_runner_env() 的产物）；其中 AF3_BUNDLE_DIR 会被任务目录覆盖，其余原样烧进启动器。
    """
    name = prediction_name(json_path)
    tdir = os.path.join(task_root, name)
    os.makedirs(tdir, exist_ok=True)

    dst_json = os.path.join(tdir, name + ".json")
    shutil.copyfile(json_path, dst_json)

    # 冻结 runner 快照（见模块文档：防止仓库脚本被原地重写时执行错位）。
    # 生成物一律以 `_` 开头：收割与打包逻辑靠该前缀跳过它们，不会当作任务。
    runner_src = os.path.join(env.get("AF3_WORK_DIR", ""), "作业脚本",
                              "AF3打包推理.sh")
    runner_snap = os.path.join(tdir, "_AF3打包推理快照.sh")
    shutil.copyfile(runner_src, runner_snap)
    os.chmod(runner_snap, 0o755)
    cache_snap = os.path.join(tdir, "_编译缓存快照.py")
    shutil.copyfile(os.path.join(HERE, "编译缓存.py"), cache_snap)
    msa_snap = os.path.join(tdir, "_msa缓存快照.py")
    shutil.copyfile(MSA_CACHE, msa_snap)
    env = 运行配置(env)
    env["AF3_COMPILE_CACHE_CONFIG"] = cache_snap
    env["AF3_MSA_CACHE"] = msa_snap

    out_dir = env["AF3_OUT_DIR"]
    lines = [
        "#!/bin/bash",
        "# 自动生成: AF3 单任务启动器（内嵌 MSA → runner → 收割 MSA 入缓存）",
        "set -uo pipefail",
    ]
    for k in sorted(env):
        if k == "AF3_BUNDLE_DIR":
            continue
        lines.append(f"export {k}={_sh_quote(env[k])}")
    lines.append(f"export AF3_BUNDLE_DIR={_sh_quote(tdir)}")
    lines += [
        # 显式模板缺 MSA 时 embed 非零：立即失败，不能带着不完整输入启动 AF3。
        f"{env.get('AF3_PYTHON', 'python3')} {_sh_quote(msa_snap)} embed {_sh_quote(dst_json)}",
        "rc=$?",
        "if [ $rc -ne 0 ]; then exit $rc; fi",
        f"bash {_sh_quote(runner_snap)}",
        "rc=$?",
        # 任务结束时自愈：把本任务算出的 MSA 收割入缓存，供后续任务复用
        f"find {_sh_quote(out_dir)} -maxdepth 2 -name '*_data.json' "
        f"-path {_sh_quote('*' + name + '*')} "
        f"-exec {env.get('AF3_PYTHON', 'python3')} {_sh_quote(msa_snap)} harvest {{}} + 2>/dev/null || true",
        "exit $rc",
    ]
    launcher = os.path.join(tdir, "_启动器.sh")
    with open(launcher, "w") as f:
        f.write("\n".join(lines) + "\n")
    os.chmod(launcher, 0o755)
    return tdir


def queue_jobs():
    """严格读取 HQ 队列；查询失败时不能把队列当成空队列重提任务。"""
    result = subprocess.run(["bash", TASKCTL, "list", "--json"],
                            capture_output=True, text=True, timeout=60)
    if result.returncode:
        raise RuntimeError(f"无法读取 HQ 队列：{result.stderr.strip()}")
    jobs = json.loads(result.stdout or "[]")
    if not isinstance(jobs, list):
        raise ValueError("HQ 队列返回格式异常")
    return jobs


def waiting_target_counts(jobs, targets):
    """只统计 waiting；运行中任务不占每种靶标的待运行保有量。"""
    counts = dict.fromkeys(targets, 0)
    for job in jobs:
        waiting = (job.get("task_stats") or {}).get("waiting", 0)
        if not waiting:
            continue
        for target in targets:
            if re.search(rf"_{re.escape(target.lower())}(?:_s\d+)?$", job.get("name", "").lower()):
                counts[target] += waiting
                break
    return counts


COMPILATION_BUCKETS = (256, 512, 768, 1024, 1280, 1536, 2048,
                       2560, 3072, 3584, 4096, 4608, 5120)


def minimum_gpu_memory(json_path, env=None):
    """按蛋白复合物大小估算充足显存 GiB，作为范围上限，不映射显卡容量。

    当前默认 bfloat16/5 个扩散样本的保守初始容量模型，尚无峰值实测标定：
    ceil((固定开销 + pair 系数 * (bucket / 1024)^2) * 余量)。
    默认固定开销 6 GiB、pair 系数 8 GiB、余量 1.15；三个 AF3_MEMORY_*
    参数可据实测调整。超过默认最大 bucket 时，AF3 按实际 token 数编译。
    """
    settings = os.environ if env is None else env
    fixed = float(settings.get("AF3_MEMORY_FIXED_GB", "6"))
    pair = float(settings.get("AF3_MEMORY_PAIR_GB", "8"))
    margin = float(settings.get("AF3_MEMORY_MARGIN", "1.15"))
    if any(not math.isfinite(value) or value <= 0 for value in (fixed, pair, margin)) \
            or margin < 1:
        raise ValueError("AF3 显存估算系数必须为有限正数，余量必须至少为 1")
    with open(json_path, encoding="utf-8") as stream:
        job = json.load(stream)
    tokens = 0
    for entry in job.get("sequences", []):
        protein = entry.get("protein")
        if not protein:
            raise ValueError("当前显存估算仅支持蛋白体系，不能忽略非蛋白实体")
        chain_ids = protein.get("id")
        copies = len(chain_ids) if isinstance(chain_ids, list) else 1
        tokens += len(protein["sequence"]) * copies
    if tokens <= 0:
        raise ValueError(f"AF3 输入无有效蛋白序列，无法声明所需显存：{json_path}")
    bucket = next((size for size in COMPILATION_BUCKETS if size >= tokens), tokens)
    return math.ceil((fixed + pair * (bucket / 1024) ** 2) * margin)


def 显存需求范围(json_path, env=None):
    上限 = minimum_gpu_memory(json_path, env)
    return 上限 / 2, 上限


def 归一CPU数(值):
    # HQ CLI 拒绝 cpus=0；0.1 是可调度最小请求，实际线程数不受此预约限制。
    数量 = max(0.1, float(值))
    return int(数量) if 数量.is_integer() else 数量


def 默认CPU数():
    return 归一CPU数(os.environ.get("PEPOPT_AF3_CPUS", "1"))


def prediction_name(json_path):
    """读取以已注册序列标签、靶标和单个种子组成的预测任务名。"""
    with open(json_path, encoding="utf-8") as stream:
        payload = json.load(stream)
    name = payload.get("name")
    seeds = payload.get("modelSeeds")
    if not isinstance(seeds, list) or len(seeds) != 1 or type(seeds[0]) is not int or seeds[0] < 0:
        raise ValueError(f"{json_path} 必须为单种子预测声明一个非负整数 modelSeeds")
    parts = re.fullmatch(r"([a-z0-9]+_[a-z0-9]+)(?:_s[0-9]+)?", name) if isinstance(name, str) else None
    if parts is None:
        raise ValueError(f"{json_path} 的预测任务名称无效")
    seed = seeds[0]
    base = parts.group(1)
    expected = base if seed == 1 else f"{base}_s{seed}"
    if name != expected:
        raise ValueError(f"{json_path} 的任务名称与随机种子不一致，应为 {expected}")
    return expected


def submit(json_path: str, env: dict, task_root: str, priority: int = 0,
           gpus: int = 1, cpus: int = None, name: str = None, allow_msa: bool = True) -> str:
    """按任务名提交一个 AF3 预测，返回其唯一标识。

    已有同名任务直接接管；缓存缺失时只登记 GPU 请求并提交 CPU MSA。
    缓存就绪后由 MSA预处理.advance_pending 提交真正的 GPU 推理。"""
    input_name = prediction_name(json_path)
    if name is not None and name != input_name:
        raise ValueError(f"提交名称 {name} 与输入任务名称 {input_name} 不一致")
    name = input_name
    msa_enabled = os.environ.get("PEPOPT_MSA_PIPELINE", "1").lower() not in ("0", "false", "off")
    if gpus and allow_msa and msa_enabled:
        import MSA预处理 as pipeline
        同名 = pipeline.名字到任务([name]).get(name)
        if 同名 is not None:
            return name  # 提交、重提和接管一律以任务名为准，不依赖 HQ 数字编号
        state = pipeline.read_state(pipeline.peptide(json_path))
        if state.get("gpu_pending"):
            pipeline.register_gpu(json_path, env, task_root, priority, gpus, name)
            return name
        if state.get("msa_name") is not None:
            pipeline.register_gpu(json_path, env, task_root, priority, gpus, name)
            return name  # MSA 已提交，新增靶标只补请求，不重复提交预处理
        if pipeline.needed(pipeline.peptide(json_path)):
            pipeline.register_gpu(json_path, env, task_root, priority, gpus, name)
            return name  # 缓存缺失：提交 CPU MSA，不在 GPU 上搜索
        if pipeline.needed(pipeline.peptide(json_path)):
            raise RuntimeError(f"{name} 的小肽 MSA 尚未就绪，禁止占 GPU 现场搜索")
    tdir = gen_task(json_path, env, task_root)
    cpus = 默认CPU数() if cpus is None else 归一CPU数(cpus)
    下限, 上限 = 显存需求范围(json_path, env) if gpus else (0, 0)
    r = subprocess.run(
        ["bash", TASKCTL, "add",
         "--name", name, "--gpus", str(gpus), "--cpus", str(cpus),
         "--gpu-memory", f"{下限:g}:{上限:g}" if gpus else "0",
         "--priority", str(priority),
         "--", "bash", os.path.join(tdir, "_启动器.sh")],
        capture_output=True, text=True)
    m = re.search(r"ID=(\d+)", r.stdout)
    if r.returncode or not m:
        raise RuntimeError(f"提交失败：{r.stdout}{r.stderr}")
    return name


def submit_all(jsons, env: dict, task_root: str, priority: int = 0,
               gpus: int = 1, cpus: int = None):
    """批量提交，返回任务名称列表。

    按文件名排序，同序列的靶标相邻入队。首个错误立即抛出；已提交任务继续运行，禁止直跑回退。"""
    return [submit(json_path, env, task_root, priority=priority, gpus=gpus, cpus=cpus)
            for json_path in sorted(jsons)]


def 需要刷新队列(事件):
    内容 = 事件.get("event")
    if not isinstance(内容, dict):
        raise ValueError("HQ 事件内容无效")
    return 内容.get("type") in ("task-started", "task-finished", "task-failed", "task-canceled", "task-aborted", "worker-connected", "worker-lost", "server-stop")


def 任务事件流():
    环境 = dict(os.environ)
    环境.setdefault("HQ_SERVER_DIR", os.path.join(环境.get("TASKCTL_STATE", os.path.join(_MW, "运行状态")), "server"))
    环境["LD_LIBRARY_PATH"] = 环境.get("HQ_LIBSTDCPP", "/public_bme2/Share200T/管吉松/envs/af3/lib") + ":" + 环境.get("LD_LIBRARY_PATH", "")
    进程 = subprocess.Popen([HQ程序, "journal", "stream"], env=环境, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1)
    try:
        for 行 in 进程.stdout:
            事件 = json.loads(行)
            if not isinstance(事件, dict):
                raise ValueError("HQ 事件必须是 JSON 对象")
            yield 事件
        错误 = 进程.stderr.read().strip()
        返回码 = 进程.wait()
        raise RuntimeError(f"HQ 事件流中断（退出码 {返回码}）：{错误 or '连接已关闭'}")
    finally:
        进程.stdout.close()
        if 进程.poll() is None:
            进程.terminate()
        try:
            进程.wait(timeout=5)
        except subprocess.TimeoutExpired:
            进程.kill()
            进程.wait(timeout=5)
        进程.stderr.close()


class 任务丢失(RuntimeError):
    """当前 HQ 队列缺少请求的任务，携带任务名供编排恢复。"""

    def __init__(self, missing):
        self.missing = sorted(missing)
        super().__init__(f"HQ 队列缺少待等待任务：{self.missing}")


def wait(names, on_poll=None, poll_seconds=15):
    """等待 GPU 任务名称，包含已登记但仍在等待 CPU MSA 的请求。"""
    import MSA预处理 as pipeline
    owned = set(names)
    if not owned:
        return
    已终态作业 = set()

    def 校验与回调():
        pipeline.advance_pending(owned)
        jobs = queue_jobs()
        已终态作业.update(任务["id"] for 任务 in jobs if not 任务.get("is_open", False) and not any((任务.get("task_stats") or {}).get(状态) for 状态 in ("running", "waiting")) and any((任务.get("task_stats") or {}).get(状态) for 状态 in ("finished", "failed", "canceled", "aborted")))
        tracked = {job["name"]: job for job in jobs if job.get("name") in owned}
        missing = owned - tracked.keys()
        pending_msa = pipeline.waiting_for_msa(missing) if missing else set()
        if missing - pending_msa:
            raise 任务丢失(missing - pending_msa)
        failed = {name: job.get("task_stats") for name, job in tracked.items()
                  if any((job.get("task_stats") or {}).get(state)
                         for state in ("failed", "canceled", "aborted"))}
        if failed:
            raise RuntimeError(f"AF3 HQ 任务未成功完成：{failed}")
        pipeline.ensure_prefetch(jobs)
        if on_poll is not None:
            on_poll(jobs)
        if pending_msa:
            return False
        active = {name for name, job in tracked.items()
                  if (job.get("task_stats") or {}).get("running")
                  or (job.get("task_stats") or {}).get("waiting")}
        if not active:
            if any(not (job.get("task_stats") or {}).get("finished")
                   for job in tracked.values()):
                raise RuntimeError("HQ 任务既未运行也未成功完成，状态异常")
            return True
        return False

    if 校验与回调():
        return
    事件流 = 任务事件流()
    try:
        for 事件 in 事件流:
            if not 需要刷新队列(事件):
                continue
            内容 = 事件["event"]
            if 内容.get("type") == "server-stop":
                raise RuntimeError("HQ server 已停止，事件等待不能视为成功")
            if 内容.get("job") in 已终态作业:
                continue
            if 校验与回调():
                return
        raise RuntimeError("HQ 事件流已结束，但待等待任务尚未全部成功")
    finally:
        关闭 = getattr(事件流, "close", None)
        if 关闭 is not None:
            关闭()


def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return 2
    op = sys.argv[1]
    if op == "submit":
        args = sys.argv[2:]
        priority = 0
        env_json = None
        task_root = None
        rest = []
        while args:
            a = args.pop(0)
            if a == "--priority":
                priority = int(args.pop(0))
            elif a == "--env-json":
                env_json = args.pop(0)
            elif a == "--task-root":
                task_root = args.pop(0)
            else:
                rest.append(a)
        if not env_json or not rest:
            print("用法：af3任务.py submit --env-json <env.json> [--priority N] "
                  "[--task-root DIR] <任务.json...>")
            return 2
        with open(env_json) as f:
            env = json.load(f)
        task_root = task_root or os.path.join(
            os.path.dirname(os.path.abspath(rest[0])), "_hq_tasks")
        names = submit_all(rest, env, task_root, priority=priority)
        print("✅ 已提交任务：" + " ".join(names))
    elif op == "wait":
        wait(sys.argv[2:])
        print("✅ 全部任务已到终态")
    else:
        print(f"未知操作：{op}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
