"""Streaming parser for DARPA Transparent Computing CDM (Common Data Model) JSON logs.

Each line of a DARPA TC file is one JSON record that wraps exactly one "datum", e.g.

    {"datum": {"com.bbn.tc.schema.avro.cdm18.Event": {...}}, "CDMVersion": "18", ...}

We care about four record kinds:

* Subject        -> a process (node)
* FileObject     -> a file (node)
* NetFlowObject  -> a network connection (node)
* Event          -> an action by a subject on an object (edge), e.g. EVENT_READ

The files are huge (tens of GB), so everything here is a generator: records are read
one line at a time and never all held in memory.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import orjson

NODE_PROCESS = "process"
NODE_FILE = "file"
NODE_NETFLOW = "netflow"
NODE_OTHER = "other"

# Events where information flows from the object INTO the subject (process).
# Everything else is treated as subject -> object. This direction is what lets us
# later trace "where did this data come from / where did it go".
INBOUND_EVENTS = frozenset(
    {
        "EVENT_READ",
        "EVENT_RECVFROM",
        "EVENT_RECVMSG",
        "EVENT_EXECUTE",
        "EVENT_LOADLIBRARY",
        "EVENT_MMAP",
        "EVENT_ACCEPT",
    }
)


@dataclass(slots=True)
class Node:
    uuid: str
    kind: str
    label: str = ""  # human-readable: process name, file path, or "ip:port -> ip:port"
    attrs: dict = field(default_factory=dict)


@dataclass(slots=True)
class Edge:
    src: str
    dst: str
    event: str  # e.g. "EVENT_READ"
    ts: int  # nanoseconds since epoch
    event_uuid: str = ""


def _unwrap(value):
    """CDM uses Avro unions, so optional values look like {"string": "x"} or {"long": 5}."""
    if isinstance(value, dict) and len(value) == 1:
        return next(iter(value.values()))
    return value


def _record_kind(datum: dict) -> tuple[str, dict]:
    """Return ("Event", body) from {"com.bbn.tc.schema.avro.cdm18.Event": body}."""
    (full_name, body), = datum.items()
    return full_name.rsplit(".", 1)[-1], body


def _props(body: dict) -> dict:
    props = body.get("properties") or (body.get("baseObject") or {}).get("properties") or {}
    if isinstance(props, dict) and "map" in props:
        props = props["map"]
    return props if isinstance(props, dict) else {}


def iter_records(paths: Iterable[str | Path]) -> Iterator[tuple[str, dict]]:
    """Yield (kind, body) for every record in the given CDM JSON files, in order."""
    for path in paths:
        with open(path, "rb") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = orjson.loads(line)
                except orjson.JSONDecodeError:
                    continue  # the public dumps contain the odd truncated line
                datum = rec.get("datum")
                if isinstance(datum, dict) and len(datum) == 1:
                    yield _record_kind(datum)


def parse_node(kind: str, body: dict) -> Node | None:
    uuid = body.get("uuid")
    if not uuid:
        return None
    props = _props(body)

    if kind == "Subject":
        name = props.get("name") or _unwrap(body.get("cmdLine")) or props.get("path") or ""
        return Node(uuid, NODE_PROCESS, name, {"pid": body.get("cid")})

    if kind == "FileObject":
        path = props.get("path") or props.get("filename") or ""
        return Node(uuid, NODE_FILE, path, {"file_type": body.get("type")})

    if kind == "NetFlowObject":
        local = f"{_unwrap(body.get('localAddress'))}:{_unwrap(body.get('localPort'))}"
        remote = f"{_unwrap(body.get('remoteAddress'))}:{_unwrap(body.get('remotePort'))}"
        return Node(uuid, NODE_NETFLOW, f"{local} -> {remote}")

    if kind in {"SrcSinkObject", "UnnamedPipeObject", "MemoryObject", "RegistryKeyObject"}:
        return Node(uuid, NODE_OTHER, kind)

    return None


@dataclass(slots=True)
class ProcessName:
    """A process's current program name. Unlike object paths, the LATEST one wins:
    on FreeBSD a process keeps its UUID across exec(), so `sshd` that runs /tmp/XIM
    becomes XIM, and the attack story should call it that."""

    uuid: str
    name: str


def parse_event(body: dict) -> tuple[list[Edge], dict[str, str], list[ProcessName]]:
    """Turn one Event into flow-directed edges.

    Returns the edges, object names the event reveals ({uuid: path}; CADETS often only
    names files inside events, not in the object records), and process names.
    """
    event = body.get("type", "")
    subject = _unwrap(body.get("subject"))
    ts = int(body.get("timestampNanos") or 0)
    uuid = body.get("uuid", "")
    hints: dict[str, str] = {}
    names: list[ProcessName] = []

    if subject:
        exec_name = _props(body).get("exec")
        if exec_name:
            names.append(ProcessName(subject, exec_name))

    edges = []
    for obj_key, path_key in (
        ("predicateObject", "predicateObjectPath"),
        ("predicateObject2", "predicateObject2Path"),
    ):
        obj = _unwrap(body.get(obj_key))
        if not subject or not obj:
            continue
        path = _unwrap(body.get(path_key))
        if path and path != "<unknown>":
            hints[obj] = path
            if event == "EVENT_EXECUTE" and obj_key == "predicateObject":
                names.append(ProcessName(subject, path.rsplit("/", 1)[-1]))
        if event in INBOUND_EVENTS:
            edges.append(Edge(obj, subject, event, ts, uuid))
        else:
            edges.append(Edge(subject, obj, event, ts, uuid))
    return edges, hints, names


def parse(
    paths: Iterable[str | Path],
) -> Iterator[Node | Edge | ProcessName | tuple[str, str]]:
    """Single pass over CDM files yielding Nodes, Edges, ProcessNames and
    (uuid, path) object-name hints."""
    for kind, body in iter_records(paths):
        if kind == "Event":
            edges, hints, names = parse_event(body)
            yield from edges
            yield from hints.items()
            yield from names
        else:
            node = parse_node(kind, body)
            if node is not None:
                yield node
