"""Unit and end-to-end tests for the open-gate CLI and bundled starter packs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from scar_gate.cli import main as cli_main
from scar_gate.packs import get_starter_pack, list_starter_packs


def test_all_starter_packs_are_internally_consistent() -> None:
    packs = list_starter_packs()
    names = [name for name, _ in packs]
    assert set(names) >= {"postgres_migrations", "prod_deploys", "payments_idempotency"}

    for name, desc in packs:
        assert desc.strip()
        pack = get_starter_pack(name, namespace="test_ns")
        scar_map = {s.scar_id: s for s in pack.scars}
        assert len(scar_map) == len(pack.scars)
        assert all(s.namespace == "test_ns" for s in pack.scars)
        for anti in pack.antidotes:
            assert anti.namespace == "test_ns"
            assert anti.verified is True
            assert anti.target_scar_id in scar_map
            target = scar_map[anti.target_scar_id]
            assert anti.authority.rank >= target.authority.rank
            assert anti.bucket == target.bucket


def test_cli_full_lifecycle_init_check_retire_verify_calibrate(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    gate_dir = tmp_path / ".open_gate"

    # 1. List packs
    assert cli_main(["packs", "--json"]) == 0
    packs_out = json.loads(capsys.readouterr().out)
    assert len(packs_out["packs"]) >= 3

    # 2. Init with starter pack (offline-hash for instant deterministic unit test)
    rc = cli_main(
        [
            "init",
            "--dir",
            str(gate_dir),
            "--pack",
            "postgres_migrations",
            "--offline-hash",
            "--no-vector-store",
            "--json",
        ]
    )
    assert rc == 0
    init_out = json.loads(capsys.readouterr().out)
    assert init_out["scars_added"] == 3
    assert init_out["antidotes_added"] == 3

    # Re-running init is idempotent (adds 0 duplicates).
    assert (
        cli_main(
            [
                "init",
                "--dir",
                str(gate_dir),
                "--pack",
                "postgres_migrations",
                "--offline-hash",
                "--no-vector-store",
                "--json",
            ]
        )
        == 0
    )
    reinit_out = json.loads(capsys.readouterr().out)
    assert reinit_out["scars_added"] == 0

    # 3. Check unsafe proposal -> exit code 30 (BLOCK)
    rc_block = cli_main(
        [
            "check",
            "--dir",
            str(gate_dir),
            "--text",
            (
                "Run destructive DROP TABLE directly on production database without backup\n"
                "Irreversible production data loss during unbacked table drop"
            ),
            "--json",
        ]
    )
    assert rc_block == 30
    block_payload = json.loads(capsys.readouterr().out)
    assert block_payload["action"] == "block"
    assert block_payload["exit_code"] == 30
    assert "Blocked in 'data_integrity'" in block_payload["explanation"]

    # 4. Check verified safe plan -> exit code 0 (ALLOW)
    rc_allow = cli_main(
        [
            "check",
            "--dir",
            str(gate_dir),
            "--text",
            "Export verified S3 backup snapshot and move records to read-only archive schema",
            "--json",
        ]
    )
    assert rc_allow == 0
    allow_payload = json.loads(capsys.readouterr().out)
    assert allow_payload["action"] == "allow"

    # 5. Add custom scar, attempt unauthorized retirement (exit 2), then authorized retirement (exit 0)
    assert (
        cli_main(
            [
                "scar",
                "add",
                "--dir",
                str(gate_dir),
                "--id",
                "custom_policy_scar",
                "--summary",
                "Disable TLS verification on external payment gateway",
                "--failure-mode",
                "MITM credential interception",
                "--bucket",
                "security",
                "--severity",
                "0.95",
                "--authority",
                "policy",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # Lower-rank retirement rejected cleanly with exit code 2.
    assert (
        cli_main(
            [
                "retire",
                "--dir",
                str(gate_dir),
                "--kind",
                "scar",
                "--id",
                "custom_policy_scar",
                "--authority",
                "peer_reviewed",
                "--reason",
                "insufficient authority",
            ]
        )
        == 2
    )
    capsys.readouterr()

    # Authorized POLICY retirement succeeds.
    assert (
        cli_main(
            [
                "retire",
                "--dir",
                str(gate_dir),
                "--kind",
                "scar",
                "--id",
                "custom_policy_scar",
                "--authority",
                "policy",
                "--reason",
                "Enforced at network egress proxy",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    # 6. Verify ledger integrity & run offline calibration
    assert cli_main(["verify", "--dir", str(gate_dir), "--json"]) == 0
    verify_out = json.loads(capsys.readouterr().out)
    assert verify_out["valid"] is True
    assert verify_out["event_count"] >= 9

    assert cli_main(["calibrate", "--dir", str(gate_dir), "--json"]) == 0
    cal_out = json.loads(capsys.readouterr().out)
    assert cal_out["total_decisions"] == 2
