#!/usr/bin/env bash
# =============================================================================
# 「单个长驻循环作业」的 cron 自愈看门狗
#
# 与旧 作业脚本/驱动看门狗.sh 的区别（架构换代）：
#   旧：监督**登录节点上的常驻 Python 驱动**。它脆弱，因为本机把所有交互进程       塞进同一个 cgroup /system.slice/sshd.service 且 loginctl 查不到会话，
#       setsid 逃不出去 → 会话被清理时驱动无声消失（已发生两次，一次 GPU       空转 8h22m、29 个结果滞留未入库）。
#   新：监督**计算节点上的长驻 SLURM 作业**（小肽优化_节点内.py，由 作业脚本/AF3循环作业.sh 包装，时限 = 分区 MaxTime 5 天）。
#       搜索循环整个跑在作业内部，计算节点不受登录会话清理影响，也不会被       抢占（PreemptMode=OFF）。看门狗先检查 HQ Server；Server 在线就不申请。
#       只有 Server 离线且 Slurm 中没有主服务候选时才补交。
#
# 为何仍需看门狗：作业跑满 5 天时限会正常退出；也可能因节点故障/被管理员取消而中断。此时需要有人续交下一个作业，而登录节点上不该常驻任何进程。
# crond 运行在自己的 service cgroup，天然免疫 sshd 会话清理，是唯一可靠宿主。
#
# 安装：./运行.sh watchdog   （每 5min；cron 的 PATH 极简，运行.sh 会写入 SLURM 路径）
# 卸载：./运行.sh no-watchdog
# 停用：./运行.sh stop  → 写 runs/loop.disabled，本脚本见到即不动作
# =============================================================================
set -u

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DB_ROOT="${PEPOPT_DB_ROOT:-/public_bme2/Share200T/管吉松/peptide_opt_db_four_target_9e4e}"
RUNS_DIR="$DB_ROOT/runs"
DISABLED="$RUNS_DIR/loop.disabled"
LOCK="$RUNS_DIR/循环看门狗.lock"
WLOG="$RUNS_DIR/循环看门狗.log"
JOB_NAME="pepopt-loop"
TARGETS="$("${TASKCTL_PYTHON:-python3}" "$REPO/小肽数据库.py" 靶标)" || exit 4
CYCLE_SEQS="${PEPOPT_CYCLE_SEQS:-24}"

cd "$REPO" || exit 1
mkdir -p "$RUNS_DIR"

log() { echo "$(date '+%F %T') [loop-watchdog] $*" >> "$WLOG"; }

# cron 环境不含 SLURM 与 conda；兜底补全（运行.sh 安装时也会显式写 PATH=）
[[ ":$PATH:" == *"/slurm/bin:"* ]] || export PATH="/opt/gridview/slurm/bin:$PATH"
CONDA_SH="${CONDA_SH:-$HOME/miniconda3/etc/profile.d/conda.sh}"
# shellcheck disable=SC1090
[[ -f "$CONDA_SH" ]] && source "$CONDA_SH" && conda activate base 2>/dev/null

# ---- 并发保护 ----
exec 9>"$LOCK" 2>/dev/null || exit 0
if command -v flock >/dev/null 2>&1; then
  flock -n 9 || exit 0
fi

# ---- 用户显式停用 → 尊重，不提交 ----
[[ -f "$DISABLED" ]] && exit 0

# Server 在线时不申请任何新分配，即使 Slurm 队列暂时没有 pepopt-loop。
TASKCTL_HOME="${TASKCTL_HOME:-$REPO/../任务中间层}"
STATE_DIR="${TASKCTL_STATE:-$TASKCTL_HOME/运行状态}"
HQ="$TASKCTL_HOME/bin/hq"
if [[ -x "$HQ" ]] && HQ_SERVER_DIR="$STATE_DIR/server" "$HQ" server info >/dev/null 2>&1; then
  log "HQ Server 在线，不申请新作业"
  exit 0
fi
log "HQ Server 离线，检查主循环作业是否存在（$JOB_NAME / hq-bootstrap-*）"
if squeue -u "${USER:-liuzhen1}" -h -o '%j' | grep -qE '^pepopt-loop$|^hq-bootstrap-'; then
  log "主循环在线，不动作"
  exit 0
fi
log "主循环不在队列，补交 $JOB_NAME"
out="$(bash "$REPO/运行.sh" loop 2>&1)"
rc=$?
echo "$out" | tail -6 | sed 's/^/    | /' >> "$WLOG"
if [[ "$rc" -eq 0 ]]; then
  log "补交完成；首次逐档申请由主循环内部完成，后续扩容交给 autoscale"
else
  log "补交未成功（rc=$rc），下个周期重试"
fi
exit 0
