"""用小肽 CPU MSA 任务为 GPU 推理准备共享缓存；不加载模型、不申请 GPU。

**名字驱动版本**：以「可变序列+靶标+随机种子」为唯一标识符（任务名），
不再依赖 HQ 任务号（server 重置后任务号从 1 重排，撞号即崩溃）。
状态文件只存业务键（名字），查询时按名字匹配当前任务号。
"""

import argparse
import hashlib
import json
import math
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import msa缓存 as cache


def peptide(json_path):
    data = json.loads(Path(json_path).read_text())
    for entry in data.get("sequences", []):
        protein = entry.get("protein")
        if protein and "A" in (protein.get("id") or []) and protein.get("sequence"):
            return protein["sequence"]
    raise ValueError(f"{json_path} 没有小肽 A 链")


def needed(sequence):
    return cache.load(sequence) is None


def prepare(sequence, work_dir, cpus):
    """用官方 AF3 数据管线产出真实 MSA，随后原子写入共享缓存。"""
    if not needed(sequence):
        return {"cached": True}
    if not 1 <= int(cpus) <= 256:
        raise ValueError("MSA CPU 数必须为正整数")
    work = Path(work_dir)
    work.mkdir(parents=True, exist_ok=True)
    source = work / "peptide.json"
    temporary = source.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps({"name": "peptide_msa", "modelSeeds": [1], "sequences": [{"protein": {"id": "A", "sequence": sequence}}], "dialect": "alphafold3", "version": 1}), encoding="utf-8")
    temporary.replace(source)
    shutil.rmtree(work / "out", ignore_errors=True)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", AF3_NEED_XLA_7X_FLAG="0")
    python = os.environ.get("AF3_PYTHON") or os.environ.get("PEPOPT_AF3_PYTHON", "/public_bme2/Share200T/管吉松/envs/af3/bin/python")
    env["PATH"] = str(Path(python).parent) + ":" + env.get("PATH", "")
    code_dir = os.environ.get("AF3_CODE_DIR", "/public_bme2/Share200T/管吉松/AlphaFold3")
    db_dir = os.environ.get("AF3_DB_DIR", "/public_bme2/Share200T/管吉松/databases/alphafold3")
    search_cpus = max(1, int(cpus) // 4)
    command = [python, code_dir + "/run_alphafold.py",
               "--json_path=" + str(source), "--output_dir=" + str(work / "out"),
               "--db_dir=" + db_dir, "--norun_inference",
               f"--jackhmmer_n_cpu={search_cpus}", f"--nhmmer_n_cpu={search_cpus}"]
    print(f"MSA 开始：{int(cpus)} CPU；不使用 GPU", flush=True)
    result = subprocess.run(command, env=env)
    if result.returncode:
        raise RuntimeError(f"AF3 小肽数据管线失败，退出码 {result.returncode}")
    data = work / "out" / "peptide_msa" / "peptide_msa_data.json"
    if not data.is_file():
        raise RuntimeError("MSA 数据管线未产生小肽 _data.json")
    cache.extract([str(data)])
    if needed(sequence):
        raise RuntimeError("MSA 数据管线未产生可入库的小肽缓存")
    print("MSA 已写入共享缓存", flush=True)
    return {"cached": False, "cpus": int(cpus)}


def _state_root():
    root = _taskctl_state() / "msa_pipeline"
    root.mkdir(parents=True, exist_ok=True)
    return root


def state_path(sequence):
    return _state_root() / (hashlib.sha1(sequence.encode()).hexdigest()[:20] + ".json")


def read_state(sequence):
    path = state_path(sequence)
    try:
        return json.loads(path.read_text())
    except FileNotFoundError:
        return {}


def write_state(sequence, state):
    path = state_path(sequence)
    temporary = path.with_suffix(f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def _read_states():
    states = []
    for path in _state_root().glob("*.json"):
        try:
            states.append(json.loads(path.read_text()))
        except (FileNotFoundError, json.JSONDecodeError):
            continue
    return states


def _taskctl_state():
    middleware = Path(os.environ.get("TASKCTL_HOME", HERE.parent.parent / "任务中间层"))
    return Path(os.environ.get("TASKCTL_STATE", middleware / "运行状态"))


def hq(*arguments, output="json"):
    root = _taskctl_state()
    middleware = Path(os.environ.get("TASKCTL_HOME", HERE.parent.parent / "任务中间层"))
    env = dict(os.environ, HQ_SERVER_DIR=str(root / "server"))
    env["LD_LIBRARY_PATH"] = "/public_bme2/Share200T/管吉松/envs/af3/lib:" + env.get("LD_LIBRARY_PATH", "")
    result = subprocess.run([str(middleware / "bin" / "hq"), f"--output-mode={output}", *arguments], env=env, text=True, capture_output=True, timeout=60)
    if result.returncode:
        raise RuntimeError("HQ 查询/提交失败：" + result.stderr.strip())
    return result.stdout if output != "json" else json.loads(result.stdout or "null")


def 名字到任务(名字列表=None):
    """按名称查 HQ 任务，返回名称到当前任务快照的映射。"""
    jobs = hq("job", "list", "--all")
    if not isinstance(jobs, list):
        raise ValueError("HQ 队列返回格式异常")
    集合 = set(名字列表) if 名字列表 is not None else None
    return {j.get("name"): j for j in jobs if j.get("name") and (集合 is None or j.get("name") in 集合)}


def reprioritize_waiting():
    """按全库缺口重提仍在纯等待的 GPU 任务；任务名始终不变。
    同名重提交给 HQ 队列去重，取消只使用本次查询得到的当前任务号。"""
    import af3任务 as adapter
    states = _read_states()
    replacements = {}
    for state in states:
        sequence = state.get("sequence")
        pending = state.get("gpu_pending") or []
        if not sequence or not pending:
            continue
        _, priorities = 各靶标优先级(sequence)
        if not state.get("submitted_names"):
            changed = False
            for request in pending:
                target = next((t for t in priorities if (request.get("name") or "").endswith("_" + t.lower())), None)
                if target is not None and priorities[target] > int(request.get("priority", 0)):
                    request["priority"] = priorities[target]
                    changed = True
            if changed:
                write_state(sequence, state)
            continue
        if len(pending) != len(state["submitted_names"]) or needed(sequence):
            continue
        名称列表 = state["submitted_names"]
        任务索引 = 名字到任务(名称列表)
        已处理 = set()
        for 名称 in 名称列表:
            if 名称 in 已处理:
                continue
            任务 = 任务索引.get(名称)
            if 任务 is None:
                continue  # 当前账本里没有同名任务，交给 requeue_lost 处理，不猜任务号
            stats = 任务.get("task_stats") or {}
            if not stats.get("waiting") or any(stats.get(key) for key in ("running", "finished", "failed", "canceled", "aborted")):
                continue  # 只纠正纯等待任务，绝不碰运行中/已终态
            request = next((r for r in pending if r.get("name") == 名称), None)
            if request is None:
                continue
            target = next((t for t in priorities if 名称.endswith("_" + t.lower())), None)
            want = priorities.get(target, 0) if target is not None else 0
            if want <= int(request.get("priority", 0)):
                continue
            adapter.submit(request["json_path"], request["env"], request["task_root"], priority=want, gpus=request.get("gpus", 1), cpus=1, name=名称, allow_msa=False)
            request["priority"] = want
            write_state(sequence, state)
            旧号 = 任务["id"]
            for attempt in range(5):
                try:
                    hq("job", "cancel", str(旧号), output="quiet")
                    break
                except (RuntimeError, OSError):
                    if attempt == 4:
                        raise RuntimeError(f"同名任务 {名称} 已重新提交，但旧任务 {旧号} 取消失败，请手动取消以免重复计算")
                    time.sleep(1)
            已处理.add(名称)
            replacements[名称] = 名称
            print(f"GPU 任务 {名称} 已重新提交优先级 {want}，旧 HQ 号 {旧号} 已取消", flush=True)
    return replacements


def requeue_lost(任务索引=None, states=None):
    """将当前 HQ 快照中缺失的 GPU 请求退回待放行状态。"""
    sys.path.insert(0, str(HERE.parent))
    import 小肽数据库 as database
    任务索引 = 名字到任务() if 任务索引 is None else 任务索引
    states = _read_states() if states is None else states
    rows = None
    released = 0
    for state in states:
        submitted = state.get("submitted_names") or []
        sequence = state.get("sequence")
        missing = set(submitted) - 任务索引.keys()
        if not sequence or not missing:
            continue
        if rows is None:
            rows = database.load_database()
        tag, priorities = 各靶标优先级(sequence)
        pending = []
        for request in state.get("gpu_pending") or []:
            name = request["name"]
            if name not in missing:
                pending.append(request)
                continue
            if not os.path.isfile(request["json_path"]):
                continue
            if re.search(r"_s\d+$", name):
                pending.append(request)
                continue
            target = next((t for t in database.PRODUCT_TARGETS if name.endswith("_" + t.lower())), None)
            if target is not None:
                value = (rows.get(tag) or {}).get(f"iptm_{target.lower()}")
                if (value is not None and math.isfinite(value)) or database.find_summary(database.canonical_dir(tag, target)):
                    continue
                request = dict(request, priority=priorities[target])
            pending.append(request)
        if read_state(sequence) != state:
            continue
        state["gpu_pending"] = pending
        state["submitted_names"] = [name for name in submitted if name not in missing]
        write_state(sequence, state)
        released += 1
        恢复数 = sum(request["name"] in missing for request in pending)
        print(f"序列 {tag} 的 HQ 任务已丢失，待重新放行 {恢复数} 个 GPU 请求", flush=True)
    return released


def _msa_name(sequence):
    return "msa_" + hashlib.sha1(sequence.encode()).hexdigest()[:12]


def free_cpu_capacity():
    workers = hq("worker", "list")
    jobs = hq("job", "list")
    active = [job["id"] for job in jobs if (job.get("task_stats") or {}).get("running")]
    details = hq("job", "info", ",".join(map(str, active))) if active else []
    used = {}
    gpu_busy = set()
    for job in details:
        resources = {item["resource"]: next(iter(item["request"].values()), 0) for variant in job["submits"][0]["array"]["resources"] for item in variant.get("resources", [])}
        for task in job.get("tasks", []):
            if task.get("state") == "running" and task.get("worker") is not None:
                used[task["worker"]] = used.get(task["worker"], 0) + resources.get("cpus", 0) / 10000
                if resources.get("gpus", 0) > 0:
                    gpu_busy.add(task["worker"])
    capacity = {}
    for worker in workers:
        if worker.get("ended") is not None:
            continue
        resources = {item["name"]: item for item in worker["configuration"]["resources"].get("resources", [])}
        cpus = resources.get("cpus", {})
        total = cpus.get("end", -1) - cpus.get("start", 0) + 1 if cpus.get("kind") == "range" else 0
        if resources.get("gpus", {}).get("values") and worker["id"] not in gpu_busy:
            total -= 1
        capacity[worker["id"]] = max(0, int(total - used.get(worker["id"], 0)))
    return capacity


def msa_cpu_count():
    capacity = free_cpu_capacity()
    return max(1, max(capacity.values(), default=1))


MSA最低优先级 = -(2**31)


def _降级等待MSA(name, job):
    """只重提仍在等待的同名 MSA；运行中的任务绝不取消。"""
    stats = job.get("task_stats") or {}
    if not stats.get("waiting") or any(stats.get(key) for key in ("running", "finished", "failed", "canceled", "aborted")):
        return
    old_id = str(job["id"])
    details = hq("job", "info", old_id)
    detail = next(item for item in details if (item.get("info", {}).get("id") or item.get("id")) == int(old_id))
    submit = next(item["array"] for item in detail.get("submits", []) if item.get("array", {}).get("program"))
    program = submit["program"]
    command = ["submit", "--name", name, f"--priority={MSA最低优先级}"]
    for scheme in submit.get("resources", []):
        for resource in scheme.get("resources", []):
            kind = resource["resource"]
            request = resource["request"]
            if kind == "cpus" and "Compact" in request:
                command += ["--cpus", str(int(request["Compact"] / 1000)) if request["Compact"] % 1000 == 0 else str(request["Compact"] / 1000)]
            elif "Compact" in request:
                command += ["--resource", f"{kind}={request['Compact']}"]
    command += ["--cwd", program["cwd"], "--stdout", program["stdout"], "--stderr", program["stderr"], "--", *program["args"]]
    new_id = hq(*command, output="quiet").strip()
    latest = hq("job", "info", old_id)
    current = next(item["info"]["task_stats"] for item in latest if item.get("info", {}).get("id") == int(old_id))
    if any(current.get(key) for key in ("running", "finished", "failed", "canceled", "aborted")) or not current.get("waiting"):
        hq("job", "cancel", new_id, output="quiet")
        print(f"MSA {name} 已在等待期间启动，取消重提 {new_id}，保留原任务 {old_id}", flush=True)
        return
    hq("job", "cancel", old_id, output="quiet")
    print(f"MSA {name} 已降至最低优先级：新 HQ {new_id}，旧等待任务 {old_id} 已取消", flush=True)


def submit_msa(sequence, task_root, priority=0):
    state = read_state(sequence)
    if not needed(sequence):
        return None
    name = _msa_name(sequence)
    existing = 名字到任务([name]).get(name)
    if existing is not None:
        stats = existing.get("task_stats") or {}
        if not any(stats.get(k) for k in ("failed", "canceled", "aborted")):
            state["msa_name"] = name
            write_state(sequence, state)
            if stats.get("waiting"):
                详情 = hq("job", "info", str(existing["id"]))
                条目 = next((item for item in 详情 if (item.get("info", {}).get("id") or item.get("id")) == existing["id"]), {})
                优先级 = next((提交.get("array", {}).get("priority") for 提交 in 条目.get("submits", [])), None)
                if 优先级 is not None and 优先级 != MSA最低优先级:
                    _降级等待MSA(name, existing)
            return name
    cpus = max(4, msa_cpu_count())
    directory = _state_root() / (hashlib.sha1(sequence.encode()).hexdigest()[:20] + "_work")
    command = [sys.executable, str(HERE / "MSA预处理.py"), "run", "--sequence", sequence, "--work-dir", str(directory), "--cpus", str(cpus)]
    logs = _state_root() / "logs"
    logs.mkdir(exist_ok=True)
    result = hq("submit", "--name", name, "--cpus", str(cpus), f"--priority={MSA最低优先级}", "--stdout", str(logs / "%{JOB_ID}.stdout"), "--stderr", str(logs / "%{JOB_ID}.stderr"), "--", *command, output="quiet")
    state.update({"sequence": sequence, "msa_name": name, "cpus": cpus})
    write_state(sequence, state)
    print(f"MSA 任务 {name}（HQ {result.strip()}）：{cpus} CPU；GPU 等待 MSA 完成", flush=True)
    return name


def 各靶标优先级(sequence, fresh=False):
    sys.path.insert(0, str(HERE.parent))
    import 小肽数据库 as database
    import 小肽优化_节点内 as node
    import 小肽优化_无限 as search
    tag = database.resolve_tag(sequence[len(search.FIXED_A):])
    rows = database.load_database()
    row = rows.get(tag) or {}
    缺口 = node.全库靶标缺口(database.PRODUCT_TARGETS, database.load_sequence_registry(), rows)
    priorities = {}
    for target in database.PRODUCT_TARGETS:
        value = row.get(f"iptm_{target.lower()}")
        缺分 = value is None or not math.isfinite(value)
        priorities[target] = 0 if fresh else (node.resample_priority(max(1, 缺口[target])) if 缺分 else 0)
    return tag, priorities


def bind_prefetch_gpu(sequence, fresh=False):
    state = read_state(sequence)
    if state.get("gpu_pending") or state.get("submitted_names"):
        return bool(state.get("gpu_pending") or state.get("submitted_names"))
    sys.path.insert(0, str(HERE.parent))
    import 小肽数据库 as database
    import 小肽优化_节点内 as node
    import 小肽优化_无限 as search
    variable = sequence[len(search.FIXED_A):]
    tag, priorities = 各靶标优先级(sequence, fresh=fresh)
    database.register_sequence(tag, variable, sequence)
    directory = _state_root() / "inputs"
    node.prepare_cycle([sequence], database.PRODUCT_TARGETS, str(directory))
    env = node.build_runner_env(str(directory))
    submit_msa(sequence, str(_state_root() / "gpu_tasks"), max(priorities.values(), default=0))
    for target in database.PRODUCT_TARGETS:
        if not fresh and priorities[target] <= 0:
            continue
        name = f"{tag}_{target.lower()}"
        path = directory / f"{name}.json"
        if path.is_file():
            register_gpu(str(path), env, str(_state_root() / "gpu_tasks"), priorities[target], 1, name)
    return bool(read_state(sequence).get("gpu_pending"))


def _水位状态(jobs=None):
    """返回 (目标水位, 占名额的序列状态字典, 账本, 已提交任务名)。"""
    jobs = hq("job", "list", "--all") if jobs is None else jobs
    在线 = [worker for worker in hq("worker", "list") if worker.get("ended") is None]
    目标水位 = len({worker.get("configuration", {}).get("hostname") for worker in 在线}) * 2
    states = _read_states()
    账本 = {job["name"]: job for job in jobs if job.get("name")}
    已提交任务名 = {job["name"] for job in jobs if job.get("name") and any(
        (job.get("task_stats") or {}).get(key) for key in ("waiting", "running", "finished")
    )}

    def 待算请求(state):
        请求 = {}
        for request in state.get("gpu_pending") or ():
            name = request["name"]
            if not os.path.isfile(request["json_path"]):
                continue
            任务 = 账本.get(name)
            状态 = (任务 or {}).get("task_stats") or {}
            if any(状态.get(key) for key in ("running", "finished", "failed", "canceled", "aborted")):
                continue
            请求[name] = request
        return list(请求.values())

    def 占名额(state, msa在途=False):
        return bool(待算请求(state)) or (msa在途 and not state.get("gpu_pending") and not state.get("submitted_names"))

    可供应 = {}
    for state in states:
        sequence = state.get("sequence")
        if not sequence:
            continue
        job = 账本.get(state.get("msa_name"))
        stats = (job or {}).get("task_stats") or {}
        if any(stats.get(key) for key in ("failed", "canceled", "aborted")):
            continue
        if 占名额(state, msa在途=bool(stats.get("running") or stats.get("waiting"))):
            可供应[sequence] = state
    return 目标水位, 可供应, 账本, 已提交任务名, 待算请求, 占名额


def ensure_prefetch(jobs=None, picker=None):
    目标水位, 可供应, 账本, 已提交任务名, 待算请求, 占名额 = _水位状态(jobs)
    sys.path.insert(0, str(HERE.parent))
    import 小肽数据库 as database
    import 小肽优化_无限 as search
    已登记 = search.attempted_vars()
    rows = database.load_database()
    for tag, entry in database.load_sequence_registry().items():
        peptide_sequence = entry.get("peptide")
        if not peptide_sequence or peptide_sequence in 可供应 or needed(peptide_sequence):
            continue
        已有状态 = read_state(peptide_sequence)
        if 已有状态.get("gpu_pending") or 已有状态.get("submitted_names"):
            if 占名额(已有状态):
                可供应[peptide_sequence] = 已有状态
            continue
        row = rows.get(tag) or {}
        if any(row.get(f"iptm_{target.lower()}") is not None for target in database.PRODUCT_TARGETS):
            continue
        if bind_prefetch_gpu(peptide_sequence) and 占名额(read_state(peptide_sequence)):
            可供应[peptide_sequence] = {"sequence": peptide_sequence, "ready": True}
    if len(可供应) >= 目标水位:
        return next(iter(可供应.values()), None)
    剩余名额 = max(0, 目标水位 - len(可供应))
    for state in _read_states():
        if 剩余名额 <= 0:
            break
        seq = state.get("sequence")
        if not seq or state.get("msa_name") in 账本 or not needed(seq) or not 占名额(state):
            continue
        请求 = 待算请求(state)
        未提交 = [request for request in 请求 if request["name"] not in 已提交任务名.union(state.get("submitted_names") or ())]
        if not 请求 or not 未提交:
            continue
        priorities = [request["priority"] for request in 未提交]
        if not submit_msa(seq, str(_state_root()), max(priorities)):
            continue
        可供应[seq] = state
        剩余名额 -= 1
        print(f"按水位恢复待算小肽 MSA：{seq[:16]}…", flush=True)
    if len(可供应) >= 目标水位:
        return next(iter(可供应.values()), None)
    for peptide_sequence in (picker(目标水位 - len(可供应)) if picker is not None else search.sweep_pick(search.PRODUCT_TARGETS, 目标水位 - len(可供应))):
        if peptide_sequence in 可供应 or peptide_sequence[len(search.FIXED_A):] in 已登记:
            continue
        _, priorities = 各靶标优先级(peptide_sequence, fresh=True)
        msa_name = submit_msa(peptide_sequence, str(_state_root()), max(priorities.values(), default=0))
        bind_prefetch_gpu(peptide_sequence, fresh=True)
        print(f"预取下一条新小肽 MSA：{msa_name}；GPU 请求已绑定，等待 MSA 完成", flush=True)
        可供应[peptide_sequence] = read_state(peptide_sequence)
        if len(可供应) >= 目标水位:
            break
    return next(iter(可供应.values()), None)


def advance_pending(waiting_names=None):
    """按请求状态放行缓存就绪的 GPU：等待占位，运行/完成释放，缺失才重提。"""
    import af3任务 as adapter
    released = []
    states = _read_states()
    if not states:
        return released
    if waiting_names:
        目标水位, 可供应, 账本, 已提交任务名, 待算请求, 占名额 = _水位状态()
        活动任务 = 账本
    else:
        活动任务 = 名字到任务()
    requeue_lost(活动任务, states)
    for state in states:
        sequence = state.get("sequence")
        if not sequence:
            continue
        if waiting_names is not None and len(可供应) >= 目标水位 and sequence not in 可供应:
            continue
        submitted = list(state.get("submitted_names") or ())
        submitted_set = set(submitted)
        requests = state.get("gpu_pending") or []
        pending = [request for request in requests if request["name"] not in submitted_set or request["name"] not in 活动任务]
        if not pending:
            continue
        msa_name = state.get("msa_name")
        if needed(sequence):
            stats = (活动任务.get(msa_name) or {}).get("task_stats") or {}
            pending_names = {request["name"] for request in pending}
            if (waiting_names is None or pending_names & waiting_names) and any(
                    stats.get(key) for key in ("failed", "canceled", "aborted")):
                raise RuntimeError(f"MSA 任务 {msa_name} 未成功，拒绝放行 GPU 推理")
            continue
        有效请求 = [request for request in pending if os.path.isfile(request["json_path"])]
        if not 有效请求:
            continue
        按名 = {}
        for r in 有效请求:
            old = 按名.get(r.get("name"))
            if old is None or int(r.get("priority", 0)) > int(old.get("priority", 0)):
                按名[r.get("name")] = r
        for request in 按名.values():
            name = request.get("name")
            同名活动 = 活动任务.get(name)
            if 同名活动 is not None:
                submitted.append(name)  # 已在队，接管
                released.append(name)
                continue
            # 已有分不重跑（补采种子除外）
            if not re.search(r"_s\d+$", name or ""):
                sys.path.insert(0, str(HERE.parent))
                import 小肽数据库 as database
                import 小肽优化_无限 as search
                rows = database.load_database()
                tag = database.resolve_tag(sequence[len(search.FIXED_A):])
                target = next((t for t in database.PRODUCT_TARGETS if (name or "").endswith("_" + t.lower())), None)
                if target is not None:
                    value = (rows.get(tag) or {}).get(f"iptm_{target.lower()}")
                    if value is not None and math.isfinite(value):
                        continue
            adapter.submit(request["json_path"], request["env"], request["task_root"], priority=request["priority"], gpus=request.get("gpus", 1), cpus=1, name=name, allow_msa=False)
            submitted.append(name)
            released.append(name)
        # 已提交后仍保留原请求，供重提优先级或账本服主切换时复用；同名请求只保留最高优先级版本
        state["gpu_pending"] = [request for request in requests if request["name"] in submitted_set]
        state["gpu_pending"].extend(按名.values())
        state["submitted_names"] = submitted
        write_state(sequence, state)
        print(f"MSA {msa_name} 就绪，已提交 GPU 任务 {submitted}", flush=True)
    return released


def waiting_for_msa(names):
    """返回尚未提交、正在等待 MSA 缓存的 GPU 请求名称。"""
    waiting = set()
    for state in _read_states():
        sequence = state.get("sequence")
        submitted = set(state.get("submitted_names") or ())
        pending = {request["name"] for request in state.get("gpu_pending", [])
                   if request["name"] in names and os.path.isfile(request["json_path"])}
        pending -= submitted
        if pending and sequence and needed(sequence):
            waiting.update(pending)
    return waiting


def register_gpu(json_path, env, task_root, priority, gpus, name):
    from af3任务 import 运行配置

    sequence = peptide(json_path)
    state = read_state(sequence)
    pending = state.setdefault("gpu_pending", [])
    request = {"json_path": str(json_path), "env": 运行配置(env), "task_root": str(task_root), "priority": int(priority), "gpus": int(gpus), "name": name}
    existing = next((item for item in pending if item["name"] == name), None)
    if existing is None:
        pending.append(request)
    elif int(priority) > int(existing.get("priority", 0)):
        existing["priority"] = int(priority)
    state["sequence"] = sequence
    write_state(sequence, state)
    return submit_msa(sequence, task_root, priority)


def rebuild_state(source: Path, destination: Path, *, installed_root: Path | None = None):
    """在生产暂停时，从留存的输入重建独立的名称状态目录。"""
    import af3任务 as adapter
    sys.path.insert(0, str(HERE.parent))
    import 小肽数据库 as database

    if not source.is_dir():
        raise FileNotFoundError(source)
    destination = destination.absolute()
    安装目录 = installed_root.absolute() if installed_root is not None else destination
    if destination.exists():
        raise FileExistsError(destination)

    rows = database.load_database()
    counts = dict(states=0, requests=0, completed=0, inactive=0, missing_inputs=0, missing_seed_inputs=0, recovered_inputs=0)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".msa-rebuild-") as temporary:
        staged = Path(temporary)
        inputs = staged / "inputs"
        inputs.mkdir()
        for path in sorted(source.glob("*.json")):
            state = json.loads(path.read_text(encoding="utf-8"))
            sequence = state["sequence"]
            requests = {}
            for request in state.get("gpu_pending") or ():
                name = request["name"]
                base = re.sub(r"_s\d+$", "", name)
                parsed = database.split_job_name(base)
                if parsed is None:
                    raise ValueError(f"{path.name} 的预测任务名称无效：{name}")
                tag, target = parsed
                if target not in database.PRODUCT_TARGETS:
                    counts["inactive"] += 1
                    continue
                if base == name:
                    score = (rows.get(tag) or {}).get(f"iptm_{target.lower()}")
                    if (score is not None and math.isfinite(score)) or database.find_summary(database.canonical_dir(tag, target)):
                        counts["completed"] += 1
                        continue
                input_path = Path(request["json_path"])
                if not input_path.is_file():
                    副本列表 = [source / "inputs" / f"{name}.json", Path(database.db_root()) / "queue_inputs" / f"{name}.json"]
                    if request.get("task_root"):
                        副本列表.insert(0, Path(request["task_root"]) / name / f"{name}.json")
                    if base == name:
                        副本列表.append(Path(database.canonical_dir(tag, target)) / "input.json")
                    for 副本 in 副本列表:
                        if not 副本.is_file():
                            continue
                        try:
                            if adapter.prediction_name(副本) == name and peptide(副本) == sequence:
                                input_path = 副本
                                counts["recovered_inputs"] += 1
                                break
                        except (OSError, ValueError):
                            continue
                    else:
                        counts["missing_inputs"] += 1
                        counts["missing_seed_inputs"] += base != name
                        continue
                if adapter.prediction_name(input_path) != name or peptide(input_path) != sequence:
                    raise ValueError(f"{path.name} 的预测请求与输入不一致：{name}")
                previous = requests.get(name)
                if previous is None or int(request["priority"]) > int(previous["priority"]):
                    requests[name] = dict(request, json_path=str(input_path))
            if requests:
                for name, request in requests.items():
                    input_name = f"{name}.json"
                    shutil.copyfile(request["json_path"], inputs / input_name)
                    requests[name] = dict(request, json_path=str(安装目录 / "inputs" / input_name), task_root=str(安装目录 / "gpu_tasks"), env=adapter.运行配置(request.get("env", {})))
                new_state = {"sequence": sequence, "msa_name": _msa_name(sequence),
                             "gpu_pending": list(requests.values()), "submitted_names": []}
                (staged / path.name).write_text(json.dumps(new_state, ensure_ascii=False), encoding="utf-8")
                counts["states"] += 1
                counts["requests"] += len(requests)
        staged.rename(destination)
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "advance", "capacity", "rebuild-state"))
    parser.add_argument("--sequence")
    parser.add_argument("--work-dir", type=Path)
    parser.add_argument("--cpus", type=int)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--destination", type=Path)
    parser.add_argument("--installed-root", type=Path)
    args = parser.parse_args()
    if args.command == "capacity":
        print(json.dumps(free_cpu_capacity()))
    elif args.command == "advance":
        print(json.dumps(advance_pending()))
    elif args.command == "rebuild-state":
        if args.source is None or args.destination is None:
            parser.error("rebuild-state 需要 --source 和 --destination")
        print(json.dumps(rebuild_state(args.source, args.destination, installed_root=args.installed_root)))
    else:
        prepare(args.sequence, args.work_dir, args.cpus)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
