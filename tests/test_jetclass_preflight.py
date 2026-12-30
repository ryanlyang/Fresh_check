"""Transport tests for a live login shell. The receiver's shell runner is intercepted."""

import base64
import io
import os
import shlex
import socket
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

from jetclass_embedding_distillation import release
from scripts import jetclass_sporc_preflight


def split_receiver():
    text = jetclass_sporc_preflight.preflight_text()
    header, body = text.split(" <<'", 1)
    tag, *lines, end = body.splitlines()
    assert tag == end + "'" and end == "JC_PREFLIGHT_" + release.release_id()
    command = shlex.split(header)
    assert command[:3] == ["python3", "-B", "-c"]
    assert all(len(line) <= 512 for line in lines)
    return command[3], "\r\n".join(lines).encode()


def receive(monkeypatch, code, data, user="ryreu", host="sporcsubmit.rc.rit.edu"):
    calls = []

    def intercept(args, input):
        calls.append((args, input))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(socket, "gethostname", lambda: host)
    monkeypatch.setattr(os, "getuid", lambda: 1001, raising=False)
    pwd = SimpleNamespace(getpwuid=lambda _: SimpleNamespace(pw_name=user))
    monkeypatch.setitem(sys.modules, "pwd", pwd)
    monkeypatch.setattr(sys, "stdin", SimpleNamespace(buffer=io.BytesIO(data)))
    monkeypatch.setattr(subprocess, "run", intercept)
    with pytest.raises(SystemExit) as exit_status:
        exec(compile(code, "preflight-receiver", "exec"), {})
    return exit_status.value.code, calls


def test_existing_session_transfers_exact_archive(monkeypatch, tmp_path):
    code, data = split_receiver()
    status, calls = receive(monkeypatch, code, data)
    assert status == 0 and len(calls) == 1
    args, payload = calls[0]
    assert args == ["bash", "-c", release.remote_command()]
    assert " check --output " in args[2] and "--reviewed" not in args[2]
    with tarfile.open(fileobj=io.BytesIO(payload)) as archive:
        archive.extractall(tmp_path, filter="data")
    release.verify_source(tmp_path, release.closure())


@pytest.mark.parametrize("condition", ("wrong-user", "wrong-host", "short", "changed"))
def test_receiver_fails_before_any_write(monkeypatch, condition):
    code, data = split_receiver()
    user = "other" if condition == "wrong-user" else "ryreu"
    host = "compute-node" if condition == "wrong-host" else "sporcsubmit"
    if condition == "short":
        data = data[4:]
    elif condition == "changed":
        raw = bytearray(base64.b64decode(data))
        raw[len(raw) // 2] ^= 1
        data = base64.b64encode(raw)
    status, calls = receive(monkeypatch, code, data, user, host)
    assert status != 0 and not calls
