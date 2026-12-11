"""Ingest a tiny hand-made CADETS-style log modelled on the E3 nginx-backdoor attack:
nginx receives data from an outside IP, drops /tmp/vUgefal, which is then executed
and phones home."""

from pathlib import Path

from attacktrail.cdm import Edge, parse
from attacktrail.cli import main
from attacktrail.graph import ProvenanceGraph, load

FIXTURE = Path(__file__).parent / "fixtures" / "tiny_cadets.json"


def test_parser_skips_broken_lines_and_yields_all_events():
    edges = [x for x in parse([FIXTURE]) if isinstance(x, Edge)]
    assert [e.event_uuid for e in edges] == ["E1", "E2", "E3", "E4"]


def test_edges_follow_information_flow():
    edges = {e.event_uuid: e for e in parse([FIXTURE]) if isinstance(e, Edge)}
    assert (edges["E1"].src, edges["E1"].dst) == ("N1", "P1")  # recv: network -> nginx
    assert (edges["E2"].src, edges["E2"].dst) == ("P1", "F1")  # write: nginx -> file
    assert (edges["E3"].src, edges["E3"].dst) == ("F1", "P2")  # execute: file -> new process
    assert (edges["E4"].src, edges["E4"].dst) == ("P2", "N1")  # send: process -> network


def test_graph_labels_come_from_records_and_event_hints():
    g = ProvenanceGraph.from_cdm([FIXTURE], progress=False)
    label = dict(zip(g.uuids, g.labels))
    kind = dict(zip(g.uuids, g.kinds))
    assert label["P1"] == "nginx"
    assert label["P2"] == "vUgefal"  # only known from the event's exec hint
    assert label["F1"] == "/tmp/vUgefal"  # only known from predicateObjectPath
    assert label["N1"] == "10.0.6.23:80 -> 81.49.200.166:42110"
    assert kind == {"P1": "process", "P2": "process", "F1": "file", "N1": "netflow"}
    assert g.num_edges == 4


def test_process_takes_name_of_latest_program(tmp_path):
    # FreeBSD keeps the process UUID across exec(): sshd that runs /tmp/XIM becomes XIM
    log = tmp_path / "exec.json"
    ev = (
        '{"datum":{"com.bbn.tc.schema.avro.cdm18.Event":{"uuid":"%s","type":"%s",'
        '"subject":{"com.bbn.tc.schema.avro.cdm18.UUID":"P"},'
        '"predicateObject":{"com.bbn.tc.schema.avro.cdm18.UUID":"%s"},'
        '"predicateObjectPath":%s,"timestampNanos":%d,"properties":{"map":{"exec":"sshd"}}}}}\n'
    )
    log.write_text(
        ev % ("E1", "EVENT_READ", "F0", '{"string":"/etc/ssh/sshd_config"}', 1)
        + ev % ("E2", "EVENT_EXECUTE", "F1", '{"string":"/tmp/XIM"}', 2)
    )
    g = ProvenanceGraph.from_cdm([log], progress=False)
    label = dict(zip(g.uuids, g.labels))
    assert label["P"] == "XIM"
    assert label["F1"] == "/tmp/XIM"
    assert g.kinds[g.uuid_to_idx["P"]] == "process"


def test_cli_skips_archives(tmp_path):
    from attacktrail.cli import _expand

    for name in ["logs.json", "logs.json.1", "logs.json.tar.gz", "report.pdf"]:
        (tmp_path / name).write_text("")
    found = _expand([str(tmp_path / "*")])
    assert sorted(f.name for f in found) == ["logs.json", "logs.json.1"]


def test_cli_ingest_round_trip(tmp_path):
    out = tmp_path / "graph"
    assert main(["ingest", str(FIXTURE), "-o", str(out)]) == 0
    nodes, edges, events = load(out)
    assert len(nodes) == 4
    assert len(edges["src"]) == 4
    assert set(events) == {"EVENT_RECVFROM", "EVENT_WRITE", "EVENT_EXECUTE", "EVENT_SENDTO"}
    # timestamps survive and stay in order
    assert list(edges["ts"]) == sorted(edges["ts"])
