#!/usr/bin/env bash
# obus_watch.sh v2 — 116 带外遥测 + 冻结/猝死取证（与被测进程解耦）
# 用法: obus_watch.sh --out-dir DIR --csv PATH [--interval 5] [--host-every 30] [--grace 25] [--max-dumps 6] [--dump-cooldown 300]
set -u
PYSPY="$HOME/bin/py-spy"
OUT=""; CSV=""; IV=5; HOSTEV=30; GRACE=25; MAXD=6; COOL=300
while [ $# -gt 0 ]; do
  case "$1" in
    --out-dir) OUT="$2"; shift 2;;
    --csv) CSV="$2"; shift 2;;
    --interval) IV="$2"; shift 2;;
    --host-every) HOSTEV="$2"; shift 2;;
    --grace) GRACE="$2"; shift 2;;
    --max-dumps) MAXD="$2"; shift 2;;
    --dump-cooldown) COOL="$2"; shift 2;;
    *) echo "unknown arg $1"; exit 2;;
  esac
done
[ -n "$OUT" ] && [ -n "$CSV" ] || { echo "need --out-dir and --csv"; exit 2; }
mkdir -p "$OUT"
GPU="$OUT/obus_gpu.csv"; HOST="$OUT/obus_host.csv"; EV="$OUT/obus_events.log"; WL="$OUT/obus_watch.log"
[ -f "$GPU" ] || echo "ts,util_pct,mem_used_mib,temp_c,power_w,clk_sm,clk_mem,throttle_hex,gpu_pids" > "$GPU"
[ -f "$HOST" ] || echo "ts,load1,mem_avail_mib,proc_rss_mib,proc_threads,proc_pid,proc_state,nproc" > "$HOST"
echo $$ > "$OUT/obus.pid"
ts(){ date '+%Y-%m-%dT%H:%M:%S'; }
ev(){ echo "$(ts) $*" >> "$EV"; }
pids_gpu(){ nvidia-smi -q -d PIDS 2>/dev/null | awk '/Processes/{f=1} f && $0 ~ /^[ ]+[0-9]+/ {print $3}' | paste -sd'-' -; }
TARGETS(){ pgrep -f "s303_stress\.py|-m vllm|vllm\.entrypoints|vllm_execute" 2>/dev/null; }

ev "START v2 out=$OUT csv=$CSV interval=${IV}s grace=${GRACE}s driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader)"

( while :; do
    LINE=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu,power.draw,clocks.sm,clocks.mem,clocks_throttle_reasons.active --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
    [ -n "$LINE" ] && echo "$(ts),$LINE,$(pids_gpu)" >> "$GPU"
    sleep "$IV"
  done ) &
( while :; do
    L=$(awk '{print $1}' /proc/loadavg); MA=$(awk '/MemAvailable/{print int($2/1024)}' /proc/meminfo)
    N=$(TARGETS | wc -l)
    BEST=$(for p in $(TARGETS); do
       awk -v p="$p" '/VmRSS/{r=int($2/1024)} /Threads/{t=$2} /^State:/{s=$2} END{if(r!="")printf "%d %d %s %s\n", r, t, p, s}' /proc/$p/status 2>/dev/null
    done | sort -rn | sed -n 1p)
    [ -n "$BEST" ] || BEST="0 0 none -"
    echo "$(ts),$L,$MA,$(echo $BEST | awk '{print $1","$2","$3","$4}'),$N" >> "$HOST"
    sleep "$HOSTEV"
  done ) &

do_dump(){
  D="$OUT/dump_$(date +%Y%m%d_%H%M%S)"; mkdir -p "$D"
  { date; uptime; echo "csv=$CSV"; ls -la --time-style=full-iso "$CSV" 2>&1
    echo "--- last 6 windows ---"; tail -6 "$CSV" 2>&1
    echo "--- xid count in dmesg: $(sudo -n dmesg -T 2>/dev/null | grep -icE 'Xid') ---"
  } > "$D/00_head.txt" 2>&1
  ps -eo pid,ppid,stat,etime,rss,pcpu,comm,args --forest > "$D/10_ps_forest.txt" 2>&1
  docker ps -a --no-trunc > "$D/20_docker_ps.txt" 2>&1
  docker stats --no-stream > "$D/21_docker_stats.txt" 2>&1
  sudo -n nvidia-smi -q > "$D/30_nvidia_smi_q.txt" 2>&1
  sudo -n nvidia-smi -q -d PIDS > "$D/31_gpu_pids.txt" 2>&1
  sudo -n nvidia-smi --query-gpu=clocks_event_reasons.active,clocks_event_reasons.hw_thermal_slowdown,clocks_event_reasons.sw_power_cap,clocks_event_reasons.hw_slowdown,clocks_event_reasons.sw_thermal_slowdown --format=csv > "$D/32_throttle.txt" 2>&1
  sudo -n dmesg -T > "$D/40_dmesg.txt" 2>&1
  journalctl -k -n 400 --no-pager > "$D/41_journal_k.txt" 2>&1
  ss -tanp > "$D/50_ss.txt" 2>&1
  free -m > "$D/60_free.txt" 2>&1; df -h > "$D/61_df.txt" 2>&1
  tail -60 "$WL" > "$D/70_obus_watch_tail.txt" 2>&1
  for p in $(TARGETS); do
    PD="$D/proc_$p"; mkdir -p "$PD"
    cp /proc/$p/status "$PD/status.txt" 2>/dev/null
    tr '\0' ' ' < /proc/$p/cmdline > "$PD/cmdline.txt" 2>/dev/null
    { for t in $(ls /proc/$p/task 2>/dev/null); do
        echo "== tid $t =="
        tr '\0' ' ' < /proc/$p/task/$t/stat 2>/dev/null | cut -c1-120; echo
        echo -n "wchan: "; cat /proc/$p/task/$t/wchan 2>/dev/null; echo
        echo -n "syscall: "; cat /proc/$p/task/$t/syscall 2>/dev/null; echo
      done ; } > "$PD/threads.txt" 2>&1
    timeout 20 sudo -n "$PYSPY" dump --pid $p --nonblocking > "$PD/pyspy.txt" 2>&1
    timeout 20 sudo -n "$PYSPY" dump --pid $p --nonblocking --threads --json > "$PD/pyspy.json" 2>&1
  done
  NF=$(find "$D" -type f | wc -l)
  ev "DUMP dir=$D files=$NF targets=$(TARGETS | wc -l)"
  echo "$D"
}

DUMPS=0; LAST=0; MARK=0
while :; do
  NOW=$(date +%s)
  if [ -f "$CSV" ]; then AGE=$(( NOW - $(stat -c %Y "$CSV") )); else AGE=-1; fi
  PROC=$(TARGETS | wc -l)
  STATE=OK
  [ "$AGE" -eq -1 ] && STATE=NOCSV
  if [ "$AGE" -gt "$GRACE" ]; then
    if [ "$PROC" -gt 0 ]; then STATE=HANG; else STATE=GONE; fi
  fi
  if { [ "$STATE" = HANG ] || [ "$STATE" = GONE ]; } && [ "$DUMPS" -lt "$MAXD" ]; then
    if [ "$MARK" -eq 0 ] || [ $((NOW-LAST)) -ge "$COOL" ]; then
      D=$(do_dump); DUMPS=$((DUMPS+1)); LAST=$NOW
      if [ "$MARK" -eq 0 ]; then MARK=$NOW; echo "$(ts) state=$STATE csv_age=${AGE}s proc=$PROC" > "$OUT/FREEZE_AT"; fi
      echo "$D" > "$OUT/FREEZE_LAST_DUMP"
    fi
  fi
  [ "$MARK" -ne 0 ] && [ "$STATE" = OK ] && { ev "RECOVERED after $((NOW-MARK))s"; MARK=0; }
  echo "$(ts) state=$STATE csv_age=${AGE}s proc=$PROC dumps=$DUMPS" >> "$WL"
  sleep 10
done
