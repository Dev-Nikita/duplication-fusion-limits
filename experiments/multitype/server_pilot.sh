#!/usr/bin/env bash
# Run on your own computer. Copies this folder to a server and starts the pilot there in the background, in its own
# folder (~/paef-mt) and its own Compose projects (paef_mt_a, paef_mt_b). It does not stop, restart, prune or modify
# anything else on the server. Read-only checks run first; the script stops if one fails.
# Usage: bash server_pilot.sh <ssh-host>            e.g.  bash server_pilot.sh myserver
#        bash server_pilot.sh <ssh-host> status     shows progress
#        bash server_pilot.sh <ssh-host> fetch      copies the finished runs back to ./runs
set -euo pipefail
H="${1:?ssh host}"; CMD="${2:-start}"; D='~/paef-mt'
case "$CMD" in
status)
  ssh "$H" "cd $D 2>/dev/null && tail -n 5 pilot.log; ls runs 2>/dev/null; docker ps --filter label=com.docker.compose.project=paef_mt_a --filter label=com.docker.compose.project=paef_mt_b --format '{{.Names}} {{.Status}}'"
  exit 0;;
fetch)
  mkdir -p runs; scp "$H:$D/runs/*.tgz" "$H:$D/runs/SHA256SUMS.runs" runs/ && (cd runs && shasum -a 256 -c SHA256SUMS.runs)
  exit 0;;
esac
echo "== read-only checks on $H"
ssh "$H" 'set -e
  command -v docker >/dev/null || { echo "no docker"; exit 1; }
  docker compose version >/dev/null || { echo "no docker compose plugin"; exit 1; }
  command -v python3 >/dev/null || { echo "no python3"; exit 1; }
  command -v sha256sum >/dev/null || { echo "no sha256sum"; exit 1; }
  free -m | awk "/Mem:/{ if (\$7 < 2048) { print \"less than 2 GB memory available: \" \$7 \" MB\"; exit 1 } }"
  df -Pm "$HOME" | awk "NR==2{ if (\$4 < 5120) { print \"less than 5 GB free disk: \" \$4 \" MB\"; exit 1 } }"
  if docker ps -a --format "{{.Labels}}" | grep -q "com.docker.compose.project=paef_mt_"; then echo "paef_mt containers already exist"; exit 1; fi
  if [ -e "$HOME/paef-mt/runs" ]; then echo "~/paef-mt/runs exists: an earlier run is never overwritten"; exit 1; fi
  uptime; free -h | head -2; df -h "$HOME" | tail -1; nproc
  echo "running containers (not touched):"; docker ps --format "  {{.Names}}" | head -50'
read -r -p "Checks passed. Copy the experiment and start the pilot (3 runs, about 2 h)? [y/N] " ok
[ "$ok" = y ] || exit 0
ssh "$H" "mkdir -p $D"
tar --exclude=runs --exclude=bin -czf - . | ssh "$H" "cd $D && tar xzf -"
ssh "$H" "cd $D && sha256sum -c SHA256SUMS >/dev/null && echo 'checksums OK' && nohup nice -n 10 bash run_campaign.sh pilot 1 3 > pilot.log 2>&1 < /dev/null & echo started"
echo "Progress: bash server_pilot.sh $H status;  results: bash server_pilot.sh $H fetch"
