# K=2 whole-report experiment (Phases A and B)

Phase C (analysis): `tools/whole_report_eval/phasec.py`. The experiment protocol is frozen with the code before the
main campaign.

| Component | Role |
|---|---|
| `cmd/replica` | small HTTP service (fixed CPU work per request) |
| `cmd/faultproxy` | reverse proxy before each replica; delay, HTTP 503, resets, stall; control port for the injector only |
| `cmd/injector` | seeded schedule of classes, faults and structural conditions (nested, mixed, opposing); ground truth to its own volume |
| `cmd/probe` | one source per replica; one raw record per episode, no label |
| `tools/make_reports.py` | raw records -> frozen whole reports (thresholds in `config/thresholds.json`) |
| `cmd/replayer` | Phase B: replay through NATS JetStream, regimes S0-S6, every delivery logged |
| `tools/audit_phaseb.py` | per-run audit (standard library only) |

## Server (pilot)

Isolated Compose projects `paef_mt_a` and `paef_mt_b`: internal networks, no published ports, memory limits,
memory-only JetStream. Nothing else on the host is touched; never `docker system prune`.

From your own computer (read-only checks first, then a confirmation prompt; the pilot runs in the background in
`~/paef-mt` on the server):

```bash
cd experiments/multitype
bash server_pilot.sh <ssh-host>          # checks, copies, starts 3 pilot runs (about 2 h)
bash server_pilot.sh <ssh-host> continue 4 6   # updates the code, moves runs without ground truth to
                                               # runs_failed/, starts pilot runs 4-6
bash server_pilot.sh <ssh-host> main     # frozen main campaign, runs main1-main8 (about 6 h)
bash server_pilot.sh <ssh-host> status   # progress
bash server_pilot.sh <ssh-host> fetch    # copies runs/*.tgz back and verifies their checksums
```

A run stops at the first failed check (missing exit code, empty ground truth, no reports, failed audit).
Then unpack the runs under `experiments/multitype/runs/` and run the gate:

```bash
python3 tools/whole_report_eval/phasec.py gate results/multitype/pilot experiments/multitype/runs/pilot1 experiments/multitype/runs/pilot2 experiments/multitype/runs/pilot3
```

## Main campaign (only after the gate and freezing)

`config/faults_main.json` = the pilot configuration plus at most one documented fix; `design.json` fixes training and
test runs; then `bash run_campaign.sh main 1 8` and `phasec.py eval`.

## Local test without Docker

`bash local_campaign.sh <workdir> 6 40 1.5` builds nothing; it needs `bin/` (`go build -o bin/ ./cmd/...`) and a
`nats-server` binary in `bin/` listening on 127.0.0.1:14222.

## Recorded runs (data of the paper)

`runs/` holds the archives of the main campaign (`main1`-`main8`, design frozen in commit 19cef41: training
`main1`-`main4`, test `main5`-`main8`) and of the pilot (`pilot1`, superseded: its S5 used the replayer before the
fix; `pilot4`-`pilot6`, gate), with `runs/SHA256SUMS.runs`. `runs_failed/` holds `pilot2` and `pilot3`, which lost
their faults and labels to a script error (fixed in cdf0e75). Each archive contains the raw probe records
(`phaseA/`), the ground truth (`truth/`), the frozen originals (`reports.jsonl`, `episodes.csv`), every publication and
delivery of every regime (`phaseB/`), the exit codes, container logs, environment and the audit.

```bash
make multitype     # verify, unpack, independent audit (results/multitype/audit), Phase-C evaluation, pilot gate
python3 -m pytest -q tests/test_multitype_runs.py
```
