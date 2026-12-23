# AttackTrail

**Find hidden cyberattacks in system activity, and tell the story of how they happened.**

Every action on a computer (a process reading a file, launching another program, opening a
network connection) can be recorded and joined into one huge graph, called a
*provenance graph*. Real attacks hide inside millions of normal actions. AttackTrail
learns what normal looks like with a graph neural network, flags the parts of the graph
that don't fit, and stitches them back into a readable attack timeline:

```
81.49.200.166  ──recv──▶  nginx  ──write──▶  /tmp/vUgefal  ──execute──▶  vUgefal  ──send──▶  81.49.200.166
   (outside)            (web server)        (dropped file)               (backdoor)          (phones home)
```

**▶ [Live demo: explore the dashboard in your browser](https://aaratideshmukh.github.io/AttackTrail/)**
(or [jump straight to the biggest attack story, answer key on](https://aaratideshmukh.github.io/AttackTrail/#incident=2&key=1))

[![AttackTrail dashboard: the incident list, the attack graph of incident #2 with the answer key on, and its timeline](docs/dashboard.png)](https://aaratideshmukh.github.io/AttackTrail/#incident=2&key=1)

*The dashboard ([below](#dashboard)): an attack story rebuilt from the detector's alerts.
Dashed red rings are DARPA's answer key, shown only for judging; the detector never sees it.*

## Data

Evaluated on the public **DARPA Transparent Computing Engagement 3** datasets, in which
red teams ran realistic multi-day attacks on monitored hosts (FreeBSD, Linux, Windows) while
every system event was logged. Ground-truth labels for the attack events are what make honest
scoring possible.

### Data notes (CADETS E3, first 1M records)

- Roughly 110k records/s through the streaming parser on a laptop CPU; the first archive
  alone unpacks to ~12 GB (3 files), all three to ~38 GB.
- 90% of records are events. The most common (`READ`, `CLOSE`, `OPEN`, `FCNTL`, `MMAP`,
  `LSEEK`) are dominated by monitoring jobs such as `lsof`, `find` and `vmstat`. That's
  background noise a detector has to learn to ignore.
- CADETS `FileObject` records carry **no path**. Names only appear on events
  (`predicateObjectPath`). Counting *files*, only ~1% ever get a name; counting *actions*,
  **88% of file-touching events hit a named file** (≈100% of reads, opens and executes).
  The unnamed rest are mostly `CREATE_OBJECT` (pipes and sockets) and some `CLOSE`/`WRITE`.

### Full CADETS graph and ground truth

- All 10 log files (~40 GB, 2–13 Apr 2018) → **2.86M nodes, 39.0M edges** in ~10 minutes,
  stored in 89 MB.
- Attack labels come from DARPA's ground-truth report, transcribed as attacker IPs and
  dropped files per attack ([labels/cadets_e3.toml](labels/cadets_e3.toml)). They mark
  **56 malicious nodes (0.002%)** across 4 attacks. The attacker IPs appear only inside
  the report's attack windows, which confirms the UTC conversion.
- Two labelling pitfalls, found by checking against the data and fixed:
  1. a benign daily job uses `/usr/home/user/eraseme`, which shares a base name with an
     attacker file in `/tmp`, so indicators now need full paths and activity inside the
     attack window;
  2. FreeBSD keeps a process's UUID across `exec()`, so the implant `XIM` was showing up
     as `sshd`, so a process is now named after the latest program it ran.

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | Stream DARPA CDM logs into a compact provenance graph | ✅ full CADETS graph built |
| 1b | Ground-truth labels from DARPA's report | ✅ 56 attack nodes, checked against the data |
| 2 | Simple statistical baseline (the number to beat) | ✅ AP 0.0052 (v1); see Results |
| 3 | Graph neural network anomaly detector | ✅ AP 0.052 mean of 3 seeds (10× baseline); see Results |
| 4 | Attack-story reconstruction from flagged nodes and edges | ✅ top 3 incidents are all attack; see Results |
| 5 | Deeper evaluation (other DARPA hosts, published systems, false alarms per day) | ⏳ future work |
| 6 | Dashboard showing the attack graph; Docker; CI | ✅ offline HTML dashboard; see below |

## Results

**Setup.** Detectors learn "normal" only from 2–5 April (9.6M edges, before any attack),
then rank all **2,000,041 nodes** active from 6 April on, **56 of them attack nodes**.
Ties are scored at their *expected* rank, never the lucky one. A random ranking would get
average precision ≈ 0.00003.

### Baseline: rarity scoring (no ML)

| | ROC AUC | Avg. precision | recall@100 | recall@1,000 | recall@10,000 | first alert, attacks 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|
| **Rarity v1** (the bar to beat) | 0.942 | **0.0052** | 1.9% | 19.0% | 48.2% | 1,272 / 250,489 / 1,272 / 1,272 |
| Rarity v2 | 0.954 | 0.0004 | 0.0% | 0.0% | 0.0% | 87,223 / 87,223 / 87,187 / 80,819 |

```
attacktrail baseline data/graphs/cadets --labels labels/cadets_e3.toml --version 1
```

What this shows:

- **AUC alone flatters.** Both versions score ≈0.95 AUC, yet neither puts a single attack
  node in the top 100. With 0.003% positives, average precision and "how many alerts
  before the first hit" are the numbers that matter.
- **"Never seen before" is a useful first filter, not a detector.** In v1, 2,542 nodes tie
  at the maximum score (never-seen action by a never-seen program): 0.13% of nodes, but
  holding 27 of the 56 attack nodes. Inside that tie, attackers can't be told apart
  from harmless novelty (mostly man pages and libraries read for the first time).
- **Attack 2 is nearly invisible to v1:** it is almost all *nginx doing something new*, and
  v1's per-process scale caps that below the newcomer ceiling.
- **v2 fixes that scale, and gets worse.** It puts all processes on one scale, but then
  busy scanners like `find` and `lsof`, which touch new files all day, dominate the top.
  v2 came from looking at v1's test results, so both are reported, and the GNN is compared
  against the stronger **v1**. No more baseline tuning on the test period.

The takeaway for the GNN: rarity of a single action isn't enough. The model needs
**context** (who did it, what came before, what it connects to).

### GNN: predict each action from its context

Two GraphSAGE layers over 15-minute windows learn, from the clean days only, to predict
*what kind of action* (read, write, execute, connect…) happens between two nodes given
their neighbourhoods. An action the model finds surprising is an alert. The design was
fixed before any GNN result was seen; see [`gnn.py`](src/attacktrail/gnn.py).

| | ROC AUC | Avg. precision | recall@10 | recall@100 | recall@1,000 | first alert, attacks 1 / 2 / 3 / 4 |
|---|---|---|---|---|---|---|
| Rarity v1 (baseline) | 0.942 | 0.0052 | 0.2% | 1.9% | 19.0% | 1,272 / 250,489 / 1,272 / 1,272 |
| GNN, seed 0 | 0.977 | 0.0844 | 5.4% | 8.9% | 50.0% | 50 / 144 / 1 / 2 |
| GNN, seed 1 | 0.976 | 0.0344 | 1.8% | 5.4% | 32.1% | 91 / 229 / 162 / 1 |
| GNN, seed 2 | 0.969 | 0.0378 | 3.6% | 3.6% | 41.1% | 182 / 124 / 143 / 1 |
| **GNN, mean of 3 seeds** | **0.974** | **0.052** | **3.6%** | **6.0%** | **41.1%** | every attack within the top 229, all seeds |

```
attacktrail gnn data/graphs/cadets --labels labels/cadets_e3.toml   # ~3 min on a laptop CPU
```

- **Robustness check (3 training seeds, same data, same settings):** seed 0, used for the
  analysis below, turned out to be the luckiest. Across seeds, average precision ranges
  0.034–0.084, **7–16× the baseline (10× on average)**, and ROC AUC is stable
  (0.969–0.977). The result that holds on every seed: **all 4 attacks surface within the
  first 229 alerts** (the baseline needed ~1,272, and ~250,000 for attack 2), and the top
  alert of seeds 1 and 2 is attack 4's implant.
- **The top 3 alerts are all attack:** the dropped file `/tmp/test`, the implant
  `pEja72mA`, and the `sshd` process it tried to inject into. 12 attack nodes are in the
  top 200, including `vUgefal`, `/tmp/XIM` and the exploited `nginx`.
- **Attack 2, the baseline's blind spot (nginx doing something new), is found at #144**
  via the exploited `nginx` process itself (rank 250,489 for the baseline). Which of
  nginx's actions drove that score hasn't been analysed yet; that's the job of stage 4.
- Cheap: 3.6M training edges, 5 epochs, **~2 minutes of CPU training**, no GPU.
- **Still not solved:** precision at the very top is modest (about 1 in 17 of the top 200
  is an attack node), and the median attack node is still deep in the list, because
  benign oddities such as `links` browser sessions and periodic maintenance scripts also
  surprise the model. The analysis in this list (and the attack stories below) is from
  seed 0. Which alerts reach the very top also varies by seed, so the exact ranks above
  are one run's, not a guarantee.

### Attack stories: from alerts to a timeline

[`story.py`](src/attacktrail/story.py) takes the GNN's **top 100 alerts**, links them
through its most surprising actions (top 0.1%), keeps busy "hub" files from gluing
unrelated activity together, and prints each group as a timeline. It uses no labels;
they are only used afterwards to judge the groups.

```
attacktrail story data/graphs/cadets --run runs/gnn --labels labels/cadets_e3.toml
attacktrail story ... --gap-hours 2      # one story per break-in (see below)
```

**Biggest attack story (15 nodes, 12 of them attack nodes, covering attacks 1, 3 and 4)**,
excerpt, compared with DARPA's report:

```
04-06 15:23  nginx     LSEEK      /etc/passwd            exploited web server reads accounts
04-06 15:33  vUgefal   EXECUTE    /tmp/vUgefal           dropped implant starts
04-06 15:33  vUgefal   CONNECT    -> 139.123.0.113:80    calls the attacker's server
04-06 15:43  vUgefal   CONNECT    -> 61.167.39.128:80    network recon ("nrtcp" in the report)
04-12 18:00  nginx     RECVFROM   <- 25.159.96.207       re-exploited
04-12 18:12  nginx     WRITE      /tmp/minions           drops the micro-APT implant
04-12 18:12  minions   EXECUTE    /tmp/minions           runs it
04-12 18:17  nginx     WRITE      /tmp/font              drops another
04-12 18:21  XIM       LSEEK      /etc/passwd            root implant reads accounts
04-13 13:08  nginx     MODIFY_PROCESS  /tmp              back again on day 4
```

**Version 1 had two problems:** a benign 95-node `sendmail` job ranked as incident #1
(incidents were ranked by the *sum* of their alert scores, which favours big groups),
and separate attack days merged into one story through `/tmp`, `/var/log` and
`/etc/passwd`, which every attack touched (each attack used a *different* nginx process).
Two options were added: rank by the **strongest** alert, and split stories at **quiet
gaps** (two suspicious actions only join if they share a node *and* are under 2 hours
apart). These were designed after seeing v1's output on the test period, so all four
combinations are reported, not just the best one:

| Top 100 alerts → | Ranking | Split by time | Incidents | Where the attack incidents rank | Ranked above the first false one |
|---|---|---|---:|---|---:|
| v1 | sum | no | 28 | #2, #3, #16 | 0 |
| **default** | **max** | **no** | 28 | **#1, #2, #3** | **3** |
| | sum | 2 h | 95 | #4, #17, #18, #27, #83 | 0 |
| `--gap-hours 2` | max | 2 h | 95 | #1, #2, #3, #24, #80 | 3 |

- **Ranking by the strongest alert is a clear win:** the top 3 incidents are now all
  attack (the `/tmp/test` runs, the 15-node story above, and the `sshd` that attack 4 tried
  to inject into), and the `sendmail` blob drops out of the top.
- **Splitting by time is a trade-off, so it's opt-in.** It produces one clean story per
  break-in: attack 4's `pEja72mA` story on day 4 (#2), attack 3's `minions`/`font` story
  (#24) and attack 1's `vUgefal` story (#80). But it also splits benign activity into many
  more pieces (95 incidents), pushing attacks 1 and 3 down the list.
- Either way, 17 of the 56 attack nodes end up inside incidents. **Attack 2** appears only
  as context lines, never with its own story.

## Dashboard

```
attacktrail dashboard runs/gnn        # writes runs/gnn/dashboard.html
```

One self-contained HTML file that opens offline in any browser. There is **no server**, it
loads nothing from the internet, and its Content-Security-Policy blocks any outside
requests. It shows the headline numbers, every incident as an interactive graph (hover for
names and surprise scores) with its timeline, the top alerts, training curves and
per-attack ranks. An **answer key** toggle overlays DARPA's ground truth for judging.
`dashboard.html#incident=2&key=1` opens a given incident directly.

The [live demo](https://aaratideshmukh.github.io/AttackTrail/) is the same file (seed 0
run), served by GitHub Pages from [`docs/index.html`](docs/index.html). To refresh it:
`attacktrail dashboard runs/gnn -o docs/index.html`.

Audit logs are attacker-controlled (a file can be named anything, including HTML), so the
page only ever inserts log text as plain text, never as markup. A test checks that a
malicious file name can't break out of the page.

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install "torch<2.16" --index-url https://download.pytorch.org/whl/cpu   # 2.16 breaks torch-geometric 2.8
pip install -e ".[gnn,dev]"
pytest

# Get the data (~1.8 GB) and take a first look
pip install -e ".[data]"
python scripts/download_cadets.py
attacktrail explore "data/raw/cadets/ta1-cadets-e3-official.json*" -n 1000000

# Turn raw DARPA CDM JSON files into a graph (~10 min, 40 GB of logs -> 89 MB)
attacktrail ingest "data/raw/cadets/ta1-cadets-e3-official.json*" -o data/graphs/cadets

# Baseline, GNN, attack stories, dashboard
attacktrail baseline data/graphs/cadets --labels labels/cadets_e3.toml
attacktrail gnn      data/graphs/cadets --labels labels/cadets_e3.toml
attacktrail story    data/graphs/cadets --labels labels/cadets_e3.toml
attacktrail dashboard runs/gnn
```

Or with Docker (CPU only; the container opens no network ports):

```bash
docker build -t attacktrail .
docker run --rm -v "$PWD/data:/data" -v "$PWD/runs:/app/runs" attacktrail \
    gnn /data/graphs/cadets --labels labels/cadets_e3.toml
```

Every push runs lint and the test suite on GitHub Actions ([ci.yml](.github/workflows/ci.yml)).

## Project layout

```
src/attacktrail/
  cdm.py      streaming parser for DARPA CDM JSON (never loads a whole file into memory)
  graph.py    compact provenance graph: node table + edge arrays on disk
  explore.py  quick summary of raw logs: record kinds, event types, busiest processes
  baseline.py rarity baseline: flags behaviour a process has rarely or never shown
  labels.py   marks attack nodes from DARPA's indicators (for scoring only)
  evaluate.py AUC, average precision, recall@K, per-attack first-alert rank (tie-aware)
  features.py hashed token features per node (name, folders, IP range, ports)
  gnn.py      GraphSAGE edge-type predictor: training on clean days, surprise scoring
  story.py    groups alerts into incidents and writes readable timelines
  dashboard.py  self-contained offline HTML dashboard
  cli.py      `attacktrail` command
labels/       attacker IPs, files and time windows per attack
scripts/      data download
docs/         live demo page (GitHub Pages) and dashboard screenshot
tests/        unit tests with a tiny hand-made attack log
data/         raw and processed data (git-ignored)
```

## License

MIT
