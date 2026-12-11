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

> 🚧 Work in progress. Results below are filled in as each stage lands; nothing is claimed until it's measured.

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

## Roadmap

| Stage | What | Status |
|---|---|---|
| 1 | Stream DARPA CDM logs into a compact provenance graph | ✅ parser + tests |
| 2 | Simple statistical baseline (the number to beat) | 🔨 rarity scorer + tests, not yet run on real data |
| 3 | Graph neural network anomaly detector | ⏳ |
| 4 | Attack-story reconstruction from flagged nodes and edges | ⏳ |
| 5 | Evaluation vs. baseline and published systems (precision, recall, false alarms) | ⏳ |
| 6 | API + web dashboard showing the attack graph; Docker; CI | ⏳ |
| 7 | Record a live attack in a sandbox VM and catch it | ⏳ |

## Results

*To be filled in from real runs.*

## Quick start

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (Linux/macOS: source .venv/bin/activate)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[gnn,dev]"
pytest

# Get the data (~1.8 GB) and take a first look
pip install -e ".[data]"
python scripts/download_cadets.py
attacktrail explore "data/raw/cadets/ta1-cadets-e3-official.json*" -n 1000000

# Turn raw DARPA CDM JSON files into a graph
attacktrail ingest "data/raw/cadets/ta1-cadets-e3-official.json*" -o data/graphs/cadets
```

## Project layout

```
src/attacktrail/
  cdm.py      streaming parser for DARPA CDM JSON (never loads a whole file into memory)
  graph.py    compact provenance graph: node table + edge arrays on disk
  explore.py  quick summary of raw logs: record kinds, event types, busiest processes
  baseline.py rarity baseline: flags behaviour a process has rarely or never shown
  cli.py      `attacktrail` command
scripts/      data download
tests/        unit tests with a tiny hand-made attack log
data/         raw and processed data (git-ignored)
```

## License

MIT
