import hashlib
import json
from pathlib import Path

import pytest

from src import protocol

REPO = Path(__file__).resolve().parents[2]


def test_open_holdout_refuses_changed_config_or_code(tmp_path):
    fl, gl, started, run = tmp_path / "f.jsonl", tmp_path / "h.jsonl", tmp_path / "pnl.json", tmp_path / "run"
    h = {"config_file_sha256": "a", "section_sha256": "s1"}
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_holdout(run, h, freeze_log=fl, global_log=gl, code="c1")
    protocol.freeze(h, log=fl, started=started, code="c1", txt=None, holdout_log=gl)
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_holdout(run, {**h, "section_sha256": "s2"}, freeze_log=fl, global_log=gl, code="c1")
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_holdout(run, h, freeze_log=fl, global_log=gl, code="c2")
    assert not gl.exists()
    first = protocol.open_holdout(run, h, freeze_log=fl, global_log=gl, code="c1")
    assert first["opening_number"] == 1 and not first["protocol_violation"]
    second = protocol.open_holdout(run, h, freeze_log=fl, global_log=gl, code="c1")
    assert second["protocol_violation"]
    assert len(protocol.read_log(run / "holdout_V1.jsonl")) == 2
    assert protocol.holdout_open(gl)


def test_freeze_rules_after_first_pnl(tmp_path):
    fl, started, gl = tmp_path / "f.jsonl", tmp_path / "pnl.json", tmp_path / "h.jsonl"
    h = {"config_file_sha256": "a", "section_sha256": "s1"}
    kw = dict(log=fl, started=started, txt=None, holdout_log=gl)
    protocol.freeze(h, code="c", **kw)
    protocol.mark_pnl_started(h, "test", started=started, log=fl, code="c")
    with pytest.raises(protocol.HoldoutLocked):                     # config is fixed after the first P&L
        protocol.freeze({**h, "section_sha256": "s2"}, code="c", **kw)
    assert protocol.freeze(h, code="c2", **kw)["after_pnl"]        # a logged code fix, holdout still closed
    protocol.open_holdout(tmp_path / "run", h, freeze_log=fl, global_log=gl, code="c2")
    with pytest.raises(protocol.HoldoutLocked):                     # nothing after the opening
        protocol.freeze(h, code="c3", **kw)


def test_reserve_closed_in_step_a():
    with pytest.raises(protocol.HoldoutLocked):
        protocol.open_reserve()


def test_other_stages_unchanged():
    rec = json.loads((Path(__file__).parent / "data" / "other_stage_hashes.json").read_text(encoding="utf-8"))["files"]
    changed = [f for f, d in rec.items()
               if not (REPO / f).exists() or hashlib.sha256((REPO / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest() != d]
    assert not changed, changed[:10]
