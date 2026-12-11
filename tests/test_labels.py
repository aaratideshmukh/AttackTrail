from pathlib import Path

from attacktrail.cli import main
from attacktrail.graph import load
from attacktrail.labels import label_nodes, load_attacks

ROOT = Path(__file__).parents[1]
FIXTURE = Path(__file__).parent / "fixtures" / "tiny_cadets.json"


def test_cadets_label_file_loads():
    attacks = load_attacks(ROOT / "labels" / "cadets_e3.toml")
    assert len(attacks) == 4
    assert all(a.start_ns < a.end_ns for a in attacks)
    assert "81.49.200.166" in attacks[0].ips


def test_fixture_attack_is_fully_labelled(tmp_path):
    # the fixture mimics attack 3.1, timestamped 2018-04-06 15:36 UTC (inside its window)
    out = tmp_path / "g"
    assert main(["ingest", str(FIXTURE), "-o", str(out)]) == 0
    nodes, edges, _ = load(out)
    bad = label_nodes(nodes, edges, load_attacks(ROOT / "labels" / "cadets_e3.toml"))
    assert set(bad["label"]) == {
        "10.0.6.23:80 -> 81.49.200.166:42110",  # attacker connection (seed)
        "/tmp/vUgefal",  # dropped implant (seed)
        "nginx",  # talked to the attacker and wrote the implant
        "vUgefal",  # ran the implant
    }
    assert set(bad.loc[bad.kind == "process", "reason"]) == {
        "touched an indicator during the attack"
    }
