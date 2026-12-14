#!/bin/bash
# relabel_chunks.sh RUN_DIR
#
# The work of a relabelling run (run kind "relabel", started by local_run.sh: page, throttle, pause, autostart).
# Relabels the 4B run's rescored chunks with the engine frozen in RUN_DIR/bin: per position one search of the
# position (value label, no MLH) + one search per legal move (policy labels, MLH), each with the node budget of
# the searched position's piece count, 9-piece database. Database positions are looked up, not searched.
# First the validation set, then the chunks 1..N in order; restartable at any time.
#
# RUN_DIR holds:
#   .args               "TOTAL WORKERS": target in positions (chunks = TOTAL / CHUNK_POS, rounded) and engines
#   relabel.env         settings (optional; shell assignments), read at every start:
#     NODES=2500,2500,1500,750  node budget for >= 17 / 13-16 / 9-12 / <= 8 pieces
#     ALL_MOVES=1               1 = positions with a proven stored result (32 % of the set) get child moves too
#     LABEL_ARGS="--label_finish 300 --children_no_root"   label options of the engine (owner, 2026-12-13): a
#                               search at its node limit finishes the depth in progress (no bound labels), and the
#                               position's value is its best move's score (no search of the position itself)
#                               (their proven value is kept); 0 = they keep their value and get no child moves
#     SRC=DIR                   input chunks data.cN.children.samples (POL1 without moves; default
#                               TrainingData/vrun_moved/chunks: 400 random samples of ~10M positions)
#     VAL=FILE                  validation set (default /mnt/c/TrainingData/vrun/rescore/val.children.samples)
#     TB_PATH=DIR               database (default Training/TableBases/kr_wld9)
#     CHUNK_POS=10000000        nominal positions per chunk (only to turn TOTAL into a chunk count)
#     PART=2500000              positions per part: a stop or reboot loses at most the part in progress
#     PACK=1                    pack each finished chunk (movegen pack, lossless, verified) and remove the raw file
#     MIN_FREE_GB=20            stop when the disk has less free space
#   bin/                MainEngine + movegen, frozen for the whole run
# and gets:
#   out/val.children.samples, out/data.cN.dhz (PACK=1) or out/data.cN.children.samples
#   out/parts/          finished parts of the chunk in progress
#   chunks.tsv          one line per finished file: name, positions, seconds, raw bytes, stored bytes, time
#   pipeline.log, movegen.log, settings.used (labels must not change within a run), current, chunks.target,
#   total.positions, relabel.ready (when the target is reached)
#
# Measured 2026-12-13 (14 workers, this PC idle, 2.5k, ALL_MOVES=1): 399 s per 1M positions (a chunk ~67 min,
# 1B 4.6 days, 4B 18.5 days); ~49 bytes per position raw, ~41 % of that packed.
set -u
W=${1:?usage: relabel_chunks.sh RUN_DIR}; W=$(cd "$W" && pwd) || exit 1
S=$(cd "$(dirname "$0")" && pwd); R=$(cd "$S/../.." && pwd)
log() { echo "$(date '+%F %T') $*" >> "$W/pipeline.log"; echo "$(date '+%F %T') $*"; }
fail() { log "ERROR: $*"; rm -f "$W/current"; exit 1; }
NODES=2500,2500,1500,750; ALL_MOVES=1; LABEL_ARGS="--label_finish 300 --children_no_root"; SRC=$R/TrainingData/vrun_moved/chunks
VAL=/mnt/c/TrainingData/vrun/rescore/val.children.samples; TB_PATH=$R/Training/TableBases/kr_wld9
CHUNK_POS=10000000; PART=2500000; PACK=1; MIN_FREE_GB=20
# shellcheck disable=SC1091
[ -f "$W/relabel.env" ] && . "$W/relabel.env"
read_args() { read -r TOTAL WORKERS < "$W/.args" || fail ".args is missing"; }
read_args
[ -d "$TB_PATH" ] || fail "database folder $TB_PATH is missing"
"$W/bin/MainEngine" --help 2> /dev/null | grep -q nodes_phase || fail "bin/MainEngine does not run here"
for o in $LABEL_ARGS; do case $o in --*) "$W/bin/MainEngine" --help 2> /dev/null | grep -q -- "$o" || fail "bin/MainEngine does not know $o";; esac; done
grep -aq DH_RESCORE_THRESHOLD "$W/bin/movegen" || fail "bin/movegen is too old (no DH_RESCORE_THRESHOLD)"
exec 9> "$W/.lock"; flock -n 9 || fail "another relabel_chunks.sh is running in $W"
SIG="nodes=$NODES all_moves=$ALL_MOVES label_args=$LABEL_ARGS tb=$(basename "$TB_PATH") engine=$("$W/bin/MainEngine" --bench 2> /dev/null | tail -1 | awk '{print $3}')"
if [ -f "$W/settings.used" ]; then
  [ "$(cat "$W/settings.used")" = "$SIG" ] || fail "settings changed during the run (was: $(cat "$W/settings.used"); now: $SIG): labels would be mixed"
else echo "$SIG" > "$W/settings.used"; fi
export DH_ENGINE_ARGS="--tb_path $TB_PATH --tb_pieces 9 --tb_cache 100 $LABEL_ARGS"
if [ "$ALL_MOVES" = 1 ]; then export DH_RESCORE_THRESHOLD=15000; else unset DH_RESCORE_THRESHOLD; fi
mkdir -p "$W/out/parts" "$W/tmp"
touch "$W/chunks.tsv"
pol1_n() { od -An -t u8 -j 4 -N 8 "$1" | tr -d ' '; }
indexed() { cut -f1 "$W/chunks.tsv" | grep -qx "$1"; }
n_chunks() {   # the target as a chunk count, limited to the chunks that exist
  local n=$(( (TOTAL + CHUNK_POS / 2) / CHUNK_POS )) have
  have=$(find "$SRC" -maxdepth 1 -name 'data.c*.children.samples' | wc -l)
  [ "$n" -gt "$have" ] && n=$have
  [ "$n" -lt 1 ] && n=1
  echo "$n"
}
write_total() {   # exact target in positions: validation set + chunks 1..LAST (file headers)
  local t=0 i f
  [ -f "$VAL" ] && t=$(pol1_n "$VAL")
  for i in $(seq 1 "$LAST"); do f=$SRC/data.c$i.children.samples; [ -f "$f" ] && t=$(( t + $(pol1_n "$f") )); done
  echo "$t" > "$W/total.positions"
}

# one_file NAME SRC.children.samples LABEL PACKED: POL1 without moves -> out/NAME.{dhz,children.samples}
one_file() {
  local name=$1 src=$2 label=$3 packed=$4 in="$W/tmp/$1.in" raw="$W/out/$1.children.samples" want parts k
  indexed "$name" && return 0
  local secs_f="$W/out/parts/$name.secs"
  if [ ! -f "$raw" ]; then
    [ -f "$src" ] || fail "$label: input $src is missing"
    want=$(pol1_n "$src")
    if [ ! -f "$in" ] || [ "$(stat -c %s "$in")" != $(( want * 18 )) ]; then
      # POL1 without moves (19 bytes per record) -> 18-byte samples; the stored value stays (proven results are kept)
      python3 - "$src" "$in.tmp" <<'PYEOF' || fail "$label: cannot convert the input"
import sys
with open(sys.argv[1], "rb") as f:
    head, data = f.read(12), bytearray(f.read())
n = int.from_bytes(head[4:12], "little")
assert head[:4] == b"1LOP" and len(data) == 19 * n, "not a POL1 file without moves"
assert data[18::19].count(0) == n, "the input has child moves"
del data[18::19]
with open(sys.argv[2], "wb") as f:
    f.write(data)
PYEOF
      mv "$in.tmp" "$in"
    fi
    parts=$(( (want + PART - 1) / PART ))
    for k in $(seq 1 "$parts"); do
      local p="$W/out/parts/$name.p$k.pol1" pin="$W/tmp/$name.p$k.in" pw got s
      [ -f "$p" ] && continue
      [ "$(df --output=avail -BG "$W" | tail -1 | tr -dc 0-9)" -ge "$MIN_FREE_GB" ] || fail "$label: less than $MIN_FREE_GB GB free on the disk"
      rm -f "$W"/out/parts/*.tmp*
      tail -c +$(( (k - 1) * PART * 18 + 1 )) "$in" | head -c $(( PART * 18 )) > "$pin"
      pw=$(( $(stat -c %s "$pin") / 18 )); s=$(date +%s)
      echo "$label, part $k of $parts" > "$W/current"
      ( cd "$W/bin" && ./movegen rescore "$pin" "$p.tmp" "$WORKERS" "$NODES" ) >> "$W/movegen.log" 2>&1 || fail "$label part $k: movegen failed (start again to retry)"
      got=$(pol1_n "$p.tmp")
      [ "$got" -ge $(( pw * 999 / 1000 )) ] || fail "$label part $k: only $got of $pw positions in the output"
      echo $(( $(date +%s) - s )) >> "$secs_f"
      mv "$p.tmp" "$p"; rm -f "$pin" "$W"/out/parts/*.tmp[0-9]*
      log "$label part $k/$parts: done, $got positions, $(( $(date +%s) - s )) s"
    done
    local list=() sum=0
    for k in $(seq 1 "$parts"); do list+=("$W/out/parts/$name.p$k.pol1"); sum=$(( sum + $(pol1_n "$W/out/parts/$name.p$k.pol1") )); done
    python3 "$S/merge_policy_files.py" "$raw.tmp" "${list[@]}" > /dev/null || fail "$label: joining the parts failed"
    [ "$(pol1_n "$raw.tmp")" = "$sum" ] || fail "$label: joined file has the wrong count"
    mv "$raw.tmp" "$raw"
  fi
  local n bytes stored secs=0
  n=$(pol1_n "$raw"); bytes=$(stat -c %s "$raw"); stored=$bytes
  [ -f "$secs_f" ] && secs=$(awk '{s += $1} END {print s + 0}' "$secs_f")
  if [ "$packed" = 1 ]; then
    echo "$label: packing" > "$W/current"
    rm -f "$W/out/$name.dhz.tmp"
    ( cd "$W/bin" && ./movegen pack "$raw" "$W/out/$name.dhz.tmp" "$WORKERS" ) >> "$W/movegen.log" 2>&1 || fail "$label: packing failed"
    mv "$W/out/$name.dhz.tmp" "$W/out/$name.dhz"; stored=$(stat -c %s "$W/out/$name.dhz")
  fi
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$name" "$n" "$secs" "$bytes" "$stored" "$(date +%s)" >> "$W/chunks.tsv"
  [ "$packed" = 1 ] && rm -f "$raw"
  rm -f "$in" "$W/out/parts/$name".p*.pol1 "$secs_f"
  log "$label: done, $n positions, $secs s$([ "$packed" = 1 ] && echo ", packed to $(( stored / 1000000 )) MB")"
}

rm -f "$W/relabel.ready"
LAST=$(n_chunks); echo "$LAST" > "$W/chunks.target"; write_total
log "start: validation set + chunks 1..$LAST ($SIG, $WORKERS workers)"
[ -f "$VAL" ] && one_file val "$VAL" "validation set" 0
i=1
while :; do
  read_args; n=$(n_chunks)                 # the target may be raised while the run is active (local_run.sh extend)
  [ "$n" != "$LAST" ] && { LAST=$n; echo "$LAST" > "$W/chunks.target"; write_total; log "target is now chunks 1..$LAST"; }
  [ "$i" -gt "$LAST" ] && break
  one_file "data.c$i" "$SRC/data.c$i.children.samples" "chunk $i/$LAST" "$PACK"
  i=$(( i + 1 ))
done
rm -f "$W/current"
DONE=$(awk -F'\t' '{s += $2} END {print s + 0}' "$W/chunks.tsv")
echo "$TOTAL target reached: $DONE positions (validation set + $LAST chunks)" > "$W/relabel.ready"
log "ALL DONE: $DONE positions (validation set + chunks 1..$LAST)"
