#!/usr/bin/env bash
# Run on the env host only; never run this script on the orchestrator.
# STAGE=pre runs one live + one WA task end to end; STAGE=main shards, retries once, then judges/selects/builds.
set -uo pipefail
cd ~/tey-live
O=${TEACHER_OUT_DIR:-runs/recollect-20261220}
mkdir -p "$O"
: "${TEACHER_URL:?set TEACHER_URL to the teacher /v1 URL}"
export PYTHONPATH=src TINY_EYES_MODEL_TOKEN="$(cat ~/.config/tiny-eyes/model_server_token)"
PY=venv/bin/python
M=${TEACHER_TASKS_MANIFEST:-$O/tasks.json}  # e.g. the teacher_tasks.json written by select_teacher_records.py
[ -s "$M" ] || { echo "no task manifest at $M (set TEACHER_TASKS_MANIFEST)" >&2; exit 1; }
run() { TINY_EYES_ACTION_FORMAT=tools TINY_EYES_V2_OBS_HISTORY=full "$PY" scripts/v2/daytoday_bench.py --manifest "$M" \
  --split all --only "$1" --run-name "$2" --model-url "$TEACHER_URL" --model-name teacher --thinking true \
  --record-messages --out-dir "$O" > "$O/$2.log" 2>&1 || echo "[$(date +%T)] $2 exit $?"; }
finish() {  # judge -> select -> build, print counts
  "$PY" -m tiny_eyes.v2_propose judge --teacher-url "$TEACHER_URL" --manifest "$M" --out "$O/judged_$1.jsonl" $O/*daytoday_rc$1-*.jsonl > "$O/judge_$1.out" 2>&1 || return 1
  tail -3 "$O/judge_$1.out"
  "$PY" scripts/v2/select_teacher_records.py --set "r$1:$M:$O/judged_$1.jsonl:$O/*daytoday_rc$1-*.jsonl" --out-dir "$O/sel_$1" || return 1
  "$PY" scripts/v2/build_sft_data.py "$O/sel_$1/rows.jsonl" "$O/sel_$1/teacher_records.jsonl" --live-manifest "$O/sel_$1/teacher_tasks.json" > "$O/build_$1.out" 2>&1 || return 1
  tail -3 "$O/build_$1.out"
  "$PY" -c "import json;r=[json.loads(l) for l in open('$O/sel_$1/rows.jsonl')];print('rows',len(r))"
}
# preflight: the first live and the first WebArena task of the manifest
PRE="$("$PY" -c "import json;t=json.load(open('$M'))['tasks'];w=lambda t:t['site'].startswith('wa-');print(','.join(next(x['id'] for x in t if f(x)) for f in (lambda x:not w(x),w)))")"
if [ "${STAGE:-pre}" = pre ]; then
  echo "[$(date +%T)] pre $PRE"; i=0
  for id in ${PRE//,/ }; do i=$((i+1)); run "$id" rcpre-s$i & done; wait
  finish pre || exit 1; echo "[$(date +%T)] pre done"; exit 0
fi
# main: one shard per live host (polite state is per process), WA tasks in 10 shards -> ~25 browsers
"$PY" - "$M" "$PRE" > "$O/shards.txt" <<'EOF'
import json, sys, collections
pre = set(sys.argv[2].split(","))
tasks = [t for t in json.load(open(sys.argv[1]))["tasks"] if t["id"] not in pre]
live = collections.defaultdict(list)
wa = [t["id"] for t in tasks if t["site"].startswith("wa-")]
for t in tasks:
    if not t["site"].startswith("wa-"):
        live[t["site"]].append(t["id"])
shards = list(live.values()) + [wa[i::10] for i in range(10) if wa[i::10]]
print("\n".join(",".join(s) for s in shards))
EOF
echo "[$(date +%T)] main $(wc -l < "$O/shards.txt") shards"
n=0; while read -r ids; do n=$((n+1)); run "$ids" rcmain-s$n & sleep 2; done < "$O/shards.txt"; wait
# retry once: ids with no record or a runner error, same grouping
"$PY" - "$O" "$O/shards.txt" > "$O/retry.txt" <<'EOF'
import json, sys, glob
ok = set()
for p in glob.glob(f"{sys.argv[1]}/*daytoday_rcmain-*.jsonl"):
    for line in open(p):
        r = json.loads(line)
        if not r.get("error"):
            ok.add(r["task_id"])
for s in open(sys.argv[2]).read().split():
    left = [i for i in s.split(",") if i not in ok]
    if left:
        print(",".join(left))
EOF
echo "[$(date +%T)] retry $(tr ',' '\n' < "$O/retry.txt" | grep -c .) tasks"
n=0; while read -r ids; do n=$((n+1)); run "$ids" rcmain-rt$(date +%m%d%H%M)-$n & sleep 2; done < "$O/retry.txt"; wait
finish main || { echo "[$(date +%T)] judge/select/build failed" >&2; exit 1; }
echo "[$(date +%T)] main done"; touch "$O/done.flag"
