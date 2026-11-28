#!/usr/bin/env bash
# Run on your own computer. Copies this folder to a server and starts the pilot there in the background, in its own
# folder (~/paef-mt) and its own Compose projects (paef_mt_a, paef_mt_b). It does not stop, restart, prune or modify
# anything else on the server. Read-only checks run first; the script stops if one fails.
# Usage: bash server_pilot.sh <ssh-host>                     first pilot (runs 1-3)
#        bash server_pilot.sh <ssh-host> continue <first> <last>
#             updates the code in ~/paef-mt, moves runs without ground truth to ~/paef-mt/runs_failed and starts
#             pilot runs <first>..<last>; recorded runs are never overwritten
#        bash server_pilot.sh <ssh-host> main [<first> <last>]
#             as 'continue', for the frozen main campaign (default runs 1-8, about 45 min each)
#        bash server_pilot.sh <ssh-host> status              shows progress
#        bash server_pilot.sh <ssh-host> fetch               copies the finished runs back to ./runs
set -euo pipefail
H="${1:?ssh host}"; CMD="${2:-start}"; D='~/paef-mt'
case "$CMD" in
status)
  ssh "$H" "cd $D 2>/dev/null || exit 0; tail -n 8 \$(ls -t pilot.log main.log 2>/dev/null | head -1) 2>/dev/null; echo '-- runs:'; ls runs 2>/dev/null
    echo '-- paef_mt containers:'; docker ps -a --format '{{.Names}} {{.Status}}' | grep '^paef_mt_' || echo none
    pgrep -f '[r]un_campaign.sh' >/dev/null && echo 'campaign: running' || echo 'campaign: not running'"
  exit 0;;
fetch)
  mkdir -p runs; scp "$H:$D/runs/*.tgz" "$H:$D/runs/SHA256SUMS.runs" runs/ && (cd runs && shasum -a 256 -c SHA256SUMS.runs)
  exit 0;;
start|continue|main) ;;
*) echo "unknown command $CMD"; exit 2;;
esac
FIRST=1; LAST=3; KIND=pilot; MIN=35
[ "$CMD" = continue ] && { FIRST="${3:?first run index}"; LAST="${4:?last run index}"; }
[ "$CMD" = main ] && { KIND=main; MIN=45; FIRST="${3:-1}"; LAST="${4:-8}"; }
echo "== read-only checks on $H"
ssh "$H" "MODE=$CMD bash -s" <<'CHECKS'
set -e
command -v docker >/dev/null || { echo "no docker"; exit 1; }
docker compose version >/dev/null || { echo "no docker compose plugin"; exit 1; }
command -v python3 >/dev/null || { echo "no python3"; exit 1; }
command -v sha256sum >/dev/null || { echo "no sha256sum"; exit 1; }
free -m | awk '/Mem:/{ if ($7 < 2048) { print "less than 2 GB memory available: " $7 " MB"; exit 1 } }'
df -Pm "$HOME" | awk 'NR==2{ if ($4 < 5120) { print "less than 5 GB free disk: " $4 " MB"; exit 1 } }'
if docker ps -a --format '{{.Names}}' | grep -q '^paef_mt_'; then echo "paef_mt containers exist (a run is active or was interrupted)"; exit 1; fi
if pgrep -f '[r]un_campaign.sh' >/dev/null; then echo "a campaign is still running"; exit 1; fi
if [ "$MODE" = start ] && [ -e "$HOME/paef-mt/runs" ]; then echo "~/paef-mt/runs exists: use 'continue'"; exit 1; fi
if [ "$MODE" != start ] && [ ! -d "$HOME/paef-mt" ]; then echo "~/paef-mt not found: use the first form"; exit 1; fi
uptime; free -h | head -2; df -h "$HOME" | tail -1; nproc
echo "running containers (not touched):"; docker ps --format '  {{.Names}}' | head -50
if [ "$MODE" != start ]; then
  echo "runs without ground truth (will be moved to ~/paef-mt/runs_failed):"
  for r in "$HOME"/paef-mt/runs/*/; do [ -d "$r" ] || continue; [ -s "$r/truth/truth.jsonl" ] || echo "  $(basename "$r")"; done
fi
CHECKS
read -r -p "Checks passed. Copy the experiment and start $KIND runs $FIRST..$LAST (about $MIN min each)? [y/N] " ok
[ "$ok" = y ] || exit 0
ssh "$H" "mkdir -p $D"
if [ "$CMD" != start ]; then
  ssh "$H" 'bash -s' <<'MOVE'
set -e
cd "$HOME/paef-mt"
mkdir -p runs_failed
for r in runs/*/; do
  [ -d "$r" ] || continue; n=$(basename "$r")
  if [ ! -s "$r/truth/truth.jsonl" ]; then
    mv "runs/$n" runs_failed/; [ -e "runs/$n.tgz" ] && mv "runs/$n.tgz" runs_failed/
    [ -f runs/SHA256SUMS.runs ] && { grep -v " $n.tgz\$" runs/SHA256SUMS.runs > runs/SHA256SUMS.tmp || true; mv runs/SHA256SUMS.tmp runs/SHA256SUMS.runs; }
    echo "moved $n to runs_failed"
  fi
done
# a directory Docker created inside this folder for a missing bind-mount source in the first pilot
[ -d "$HOME/paef-mt/root" ] && mv "$HOME/paef-mt/root" runs_failed/stray_bind_mount_dir && echo "moved stray bind-mount directory"
true
MOVE
fi
COPYFILE_DISABLE=1 tar --exclude=runs --exclude=runs_failed --exclude=bin -czf - . | ssh "$H" "cd $D && tar xzf - --warning=no-unknown-keyword"
ssh "$H" "cd $D && sha256sum -c SHA256SUMS >/dev/null && echo 'checksums OK' && nohup nice -n 10 bash run_campaign.sh $KIND $FIRST $LAST >> $KIND.log 2>&1 < /dev/null & echo started"
echo "Progress: bash server_pilot.sh $H status;  results: bash server_pilot.sh $H fetch"
