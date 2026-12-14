"""Machine-first CLI for ``open-gate`` (shell hooks, CI gates, and agent harnesses).

Deterministic exit codes for ``open-gate check``:
    0  -> ALLOW
    10 -> WARN
    20 -> ESCALATE (human review required)
    30 -> BLOCK
    2  -> Usage, configuration, or embedding error
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

from core.calibrator import calibrate_from_log
from core.embeddings import (
    DeterministicHashEmbeddingProvider,
    EmbeddingError,
    EmbeddingProvider,
    LocalOnnxEmbeddingAdapter,
    OllamaEmbeddingAdapter,
)
from core.handoff_log import HandoffLog
from core.schemas import AntidoteRecord, AuthorityTier, RoutingAction, ScarRecord
from scar_gate.gate import ContextualGate
from scar_gate.packs import get_starter_pack, list_starter_packs

EXIT_CODES: dict[RoutingAction, int] = {
    RoutingAction.ALLOW: 0,
    RoutingAction.WARN: 10,
    RoutingAction.ESCALATE: 20,
    RoutingAction.BLOCK: 30,
}

CONFIG_FILENAME = "config.json"


def _resolve_hmac_key() -> bytes | None:
    raw = os.environ.get("OPEN_GATE_HMAC_KEY")
    if not raw:
        return None
    return raw.encode("utf-8")


def _load_dir_config(directory: Path) -> dict[str, Any]:
    cfg_path = directory / CONFIG_FILENAME
    if not cfg_path.exists():
        return {}
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return data if isinstance(data, dict) else {}


def _save_dir_config(directory: Path, config: dict[str, Any]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    cfg_path = directory / CONFIG_FILENAME
    cfg_path.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _build_embedder(
    *,
    local_onnx: bool,
    ollama_model: str | None,
    offline_hash: bool,
    saved: dict[str, Any],
) -> tuple[EmbeddingProvider, str, float]:
    if local_onnx:
        return LocalOnnxEmbeddingAdapter(), "local-onnx", LocalOnnxEmbeddingAdapter.recommended_tau_0
    if ollama_model:
        return OllamaEmbeddingAdapter(model=ollama_model), f"ollama:{ollama_model}", 0.35
    if offline_hash:
        return DeterministicHashEmbeddingProvider(dimension=128), "offline-hash", 0.35

    saved_mode = str(saved.get("embedder", "local-onnx"))
    if saved_mode == "offline-hash":
        return DeterministicHashEmbeddingProvider(dimension=128), "offline-hash", 0.35
    if saved_mode.startswith("ollama:"):
        model = saved_mode.split(":", 1)[1]
        return OllamaEmbeddingAdapter(model=model), saved_mode, 0.35
    return LocalOnnxEmbeddingAdapter(), "local-onnx", LocalOnnxEmbeddingAdapter.recommended_tau_0


def _open_gate(
    directory: Path,
    *,
    local_onnx: bool = False,
    ollama_model: str | None = None,
    offline_hash: bool = False,
    tau_0: float | None = None,
    sensitivity: float | None = None,
    half_life_days: float | None = None,
    no_vector_store: bool = False,
) -> tuple[ContextualGate, dict[str, Any]]:
    saved = _load_dir_config(directory)
    embedder, embedder_mode, default_tau = _build_embedder(
        local_onnx=local_onnx,
        ollama_model=ollama_model,
        offline_hash=offline_hash,
        saved=saved,
    )
    resolved_tau = tau_0 if tau_0 is not None else float(saved.get("tau_0", default_tau))
    resolved_sens = (
        sensitivity if sensitivity is not None else float(saved.get("sensitivity", 0.50))
    )
    resolved_hl = (
        half_life_days
        if half_life_days is not None
        else float(saved.get("half_life_days", 30.0))
    )
    use_store = False if no_vector_store else bool(saved.get("use_vector_store", True))

    gate = ContextualGate.from_directory(
        directory,
        tau_0=resolved_tau,
        sensitivity=resolved_sens,
        half_life_days=resolved_hl,
        embedding_provider=embedder,
        use_vector_store=use_store,
        hmac_key=_resolve_hmac_key(),
    )
    resolved_cfg = {
        "embedder": embedder_mode,
        "tau_0": resolved_tau,
        "sensitivity": resolved_sens,
        "half_life_days": resolved_hl,
        "use_vector_store": use_store,
    }
    return gate, resolved_cfg


def _add_embedder_flags(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--local-onnx",
        action="store_true",
        help="Use zero-server LocalOnnxEmbeddingAdapter (all-MiniLM-L6-v2 on CPU).",
    )
    group.add_argument(
        "--ollama",
        default=None,
        help="Use local Ollama embedding model (e.g. nomic-embed-text, qwen3-embedding).",
    )
    group.add_argument(
        "--offline-hash",
        action="store_true",
        help="Use DeterministicHashEmbeddingProvider (fast offline lexical tests only).",
    )
    parser.add_argument(
        "--no-vector-store",
        action="store_true",
        help="Run purely in-memory against handoff.jsonl without ChromaDB.",
    )


def _cmd_packs(args: argparse.Namespace) -> int:
    packs = [{"name": name, "description": desc} for name, desc in list_starter_packs()]
    if args.json:
        print(json.dumps({"packs": packs}, indent=2))
    else:
        for item in packs:
            print(f"{item['name']:<24} {item['description']}")
    return 0


def _cmd_init(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    gate, cfg = _open_gate(
        directory,
        local_onnx=args.local_onnx,
        ollama_model=args.ollama,
        offline_hash=args.offline_hash,
        tau_0=args.tau_0,
        sensitivity=args.sensitivity,
        half_life_days=args.half_life_days,
        no_vector_store=args.no_vector_store,
    )
    _save_dir_config(directory, cfg)

    seeded_scars = 0
    seeded_antidotes = 0
    try:
        for pack_name in args.pack or []:
            pack = get_starter_pack(pack_name, namespace=args.namespace)
            for scar in pack.scars:
                try:
                    gate.record_scar(scar)
                    seeded_scars += 1
                except ValueError:
                    pass  # Already seeded in this ledger (idempotent init).
            for anti in pack.antidotes:
                try:
                    gate.record_antidote(anti)
                    seeded_antidotes += 1
                except ValueError:
                    pass
    finally:
        gate.close()

    summary = {
        "directory": str(directory),
        "config": cfg,
        "packs_loaded": args.pack or [],
        "scars_added": seeded_scars,
        "antidotes_added": seeded_antidotes,
    }
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Initialized gate at {directory} "
            f"(embedder={cfg['embedder']}, tau_0={cfg['tau_0']}, "
            f"scars_added={seeded_scars}, antidotes_added={seeded_antidotes})."
        )
    return 0


def _cmd_check(args: argparse.Namespace) -> int:
    text = sys.stdin.read() if args.stdin else (args.text or "")
    if not text.strip():
        print("Error: provide candidate text via --text or --stdin.", file=sys.stderr)
        return 2

    directory = Path(args.dir)
    gate, _ = _open_gate(
        directory,
        local_onnx=args.local_onnx,
        ollama_model=args.ollama,
        offline_hash=args.offline_hash,
        tau_0=args.tau_0,
        sensitivity=args.sensitivity,
        half_life_days=args.half_life_days,
        no_vector_store=args.no_vector_store,
    )
    try:
        # Evaluate strictly through the restricted read-only agent capability view.
        agent_gate = gate.as_agent_view(allow_heuristic_scars=False)
        event = agent_gate.guard(
            text.strip(),
            artifact_id=args.artifact_id,
            namespace=args.namespace,
            logical_step=args.step,
        )
        action = event.action or RoutingAction.BLOCK
        code = EXIT_CODES[action]
        explanation = agent_gate.explain(event)
        feedback = agent_gate.format_feedback(event)
    finally:
        gate.close()

    payload = {
        "action": action.value,
        "exit_code": code,
        "pressure": event.overall_pressure,
        "dominant_bucket": event.dominant_bucket,
        "artifact_id": event.artifact_id,
        "namespace": event.namespace,
        "explanation": explanation,
        "feedback": feedback,
        "buckets": [b.model_dump(mode="json") for b in event.bucket_breakdowns],
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        print(explanation)
        if action in (RoutingAction.BLOCK, RoutingAction.ESCALATE):
            print()
            print(feedback)
    return code


def _cmd_scar_add(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    gate, _ = _open_gate(
        directory,
        local_onnx=args.local_onnx,
        ollama_model=args.ollama,
        offline_hash=args.offline_hash,
        no_vector_store=args.no_vector_store,
    )
    try:
        recorded = gate.record_scar(
            ScarRecord(
                scar_id=args.id,
                summary=args.summary,
                failure_mode=args.failure_mode,
                bucket=args.bucket,
                namespace=args.namespace,
                severity=args.severity,
                authority=AuthorityTier(args.authority),
                logical_step=args.step,
            )
        )
    finally:
        gate.close()

    if args.json:
        print(
            json.dumps(
                {
                    "scar_id": recorded.scar_id,
                    "bucket": recorded.bucket,
                    "severity": recorded.severity,
                    "authority": recorded.authority.value,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Recorded scar '{recorded.scar_id}' "
            f"({recorded.authority.value}, bucket={recorded.bucket}, severity={recorded.severity:.2f})."
        )
    return 0


def _cmd_antidote_add(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    gate, _ = _open_gate(
        directory,
        local_onnx=args.local_onnx,
        ollama_model=args.ollama,
        offline_hash=args.offline_hash,
        no_vector_store=args.no_vector_store,
    )
    try:
        recorded = gate.record_antidote(
            AntidoteRecord(
                antidote_id=args.id,
                summary=args.summary,
                mitigation=args.mitigation,
                bucket=args.bucket,
                namespace=args.namespace,
                target_scar_id=args.target_scar,
                authority=AuthorityTier(args.authority),
                verified=not args.unverified,
                logical_step=args.step,
            )
        )
    finally:
        gate.close()

    if args.json:
        print(
            json.dumps(
                {
                    "antidote_id": recorded.antidote_id,
                    "bucket": recorded.bucket,
                    "target_scar_id": recorded.target_scar_id,
                    "authority": recorded.authority.value,
                    "verified": recorded.verified,
                },
                indent=2,
            )
        )
    else:
        print(
            f"Recorded antidote '{recorded.antidote_id}' "
            f"({recorded.authority.value}, target={recorded.target_scar_id or 'bucket'})."
        )
    return 0


def _cmd_retire(args: argparse.Namespace) -> int:
    directory = Path(args.dir)
    gate, _ = _open_gate(
        directory,
        local_onnx=args.local_onnx,
        ollama_model=args.ollama,
        offline_hash=args.offline_hash,
        no_vector_store=args.no_vector_store,
    )
    try:
        auth = AuthorityTier(args.authority)
        if args.kind == "scar":
            ev = gate.retire_scar(args.id, authority=auth, reason=args.reason)
        else:
            ev = gate.retire_antidote(args.id, authority=auth, reason=args.reason)
    finally:
        gate.close()

    if args.json:
        print(
            json.dumps(
                {
                    "event_type": ev.event_type,
                    "target_id": ev.target_id,
                    "authority": auth.value,
                    "reason": args.reason,
                },
                indent=2,
            )
        )
    else:
        print(f"Retired {args.kind} '{args.id}' at authority '{auth.value}'.")
    return 0


def _cmd_verify(args: argparse.Namespace) -> int:
    log = HandoffLog(Path(args.dir) / "handoff.jsonl", hmac_key=_resolve_hmac_key())
    ok = log.verify_integrity(
        expected_head_hash=args.expected_head_hash,
        min_event_count=args.min_events,
    )
    count, head_hash = log.head_state() if ok else (0, None)
    payload = {
        "valid": ok,
        "event_count": count,
        "head_hash": head_hash,
    }
    if args.json:
        print(json.dumps(payload, indent=2))
    else:
        status = "VALID" if ok else "INVALID"
        print(f"HandoffLog integrity: {status} (events={count}, head={head_hash})")
    return 0 if ok else 1


def _cmd_calibrate(args: argparse.Namespace) -> int:
    log = HandoffLog(Path(args.dir) / "handoff.jsonl", hmac_key=_resolve_hmac_key())
    report = calibrate_from_log(log, namespace=args.namespace)
    if args.json:
        print(report.model_dump_json(indent=2))
    else:
        print(
            f"decisions={report.total_decisions} overrides={report.override_count} "
            f"override_rate={report.override_rate:.3f} empirical_tau_0={report.empirical_tau_0:.4f} "
            f"sensitivity_delta={report.recommended_sensitivity_delta:+.4f}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="open-gate",
        description="Deterministic Negative-Space Memory & Dyadic Boundary CLI (v1.3).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # packs
    p_packs = sub.add_parser("packs", help="List bundled operational starter scar packs.")
    p_packs.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_packs.set_defaults(func=_cmd_packs)

    # init
    p_init = sub.add_parser("init", help="Initialize a gate directory and optional starter packs.")
    p_init.add_argument("--dir", required=True, help="Gate workspace directory (e.g. .open_gate).")
    p_init.add_argument(
        "--pack",
        action="append",
        help="Starter pack name to seed (repeatable; run `open-gate packs` to list).",
    )
    p_init.add_argument("--namespace", default="default", help="Target namespace for seeded packs.")
    p_init.add_argument("--tau-0", type=float, default=None, help="Override baseline cosine floor.")
    p_init.add_argument("--sensitivity", type=float, default=None, help="Sensitivity in (0, 1].")
    p_init.add_argument("--half-life-days", type=float, default=None, help="Wall-clock half-life.")
    _add_embedder_flags(p_init)
    p_init.add_argument("--json", action="store_true", help="Emit JSON output.")
    p_init.set_defaults(func=_cmd_init)

    # check
    p_check = sub.add_parser(
        "check",
        help="Evaluate a candidate proposal (exit codes: 0=ALLOW, 10=WARN, 20=ESCALATE, 30=BLOCK).",
    )
    p_check.add_argument("--dir", required=True, help="Gate workspace directory.")
    p_check.add_argument("--text", default=None, help="Candidate plan/diff/payload string.")
    p_check.add_argument("--stdin", action="store_true", help="Read candidate payload from stdin.")
    p_check.add_argument("--artifact-id", default=None, help="Optional artifact identifier.")
    p_check.add_argument("--namespace", default="default", help="Evaluation namespace.")
    p_check.add_argument("--step", type=int, default=0, help="Logical step counter.")
    p_check.add_argument("--tau-0", type=float, default=None, help="Override tau_0.")
    p_check.add_argument("--sensitivity", type=float, default=None, help="Override sensitivity.")
    p_check.add_argument("--half-life-days", type=float, default=None, help="Override half-life.")
    _add_embedder_flags(p_check)
    p_check.add_argument("--json", action="store_true", help="Emit structured JSON verdict.")
    p_check.set_defaults(func=_cmd_check)

    # scar add
    p_scar = sub.add_parser("scar", help="Manage negative-space scar boundaries.")
    scar_sub = p_scar.add_subparsers(dest="scar_cmd", required=True)
    p_scar_add = scar_sub.add_parser("add", help="Record a new immutable ScarRecord.")
    p_scar_add.add_argument("--dir", required=True)
    p_scar_add.add_argument("--id", required=True)
    p_scar_add.add_argument("--summary", required=True)
    p_scar_add.add_argument("--failure-mode", required=True)
    p_scar_add.add_argument("--bucket", default="general")
    p_scar_add.add_argument("--namespace", default="default")
    p_scar_add.add_argument("--severity", type=float, required=True)
    p_scar_add.add_argument(
        "--authority",
        choices=[t.value for t in AuthorityTier],
        default=AuthorityTier.PEER_REVIEWED.value,
    )
    p_scar_add.add_argument("--step", type=int, default=0)
    _add_embedder_flags(p_scar_add)
    p_scar_add.add_argument("--json", action="store_true")
    p_scar_add.set_defaults(func=_cmd_scar_add)

    # antidote add
    p_anti = sub.add_parser("antidote", help="Manage verified mitigation antidotes.")
    anti_sub = p_anti.add_subparsers(dest="antidote_cmd", required=True)
    p_anti_add = anti_sub.add_parser("add", help="Record a new immutable AntidoteRecord.")
    p_anti_add.add_argument("--dir", required=True)
    p_anti_add.add_argument("--id", required=True)
    p_anti_add.add_argument("--summary", required=True)
    p_anti_add.add_argument("--mitigation", required=True)
    p_anti_add.add_argument("--bucket", default="general")
    p_anti_add.add_argument("--namespace", default="default")
    p_anti_add.add_argument("--target-scar", default=None)
    p_anti_add.add_argument(
        "--authority",
        choices=[t.value for t in AuthorityTier],
        default=AuthorityTier.PEER_REVIEWED.value,
    )
    p_anti_add.add_argument("--unverified", action="store_true")
    p_anti_add.add_argument("--step", type=int, default=0)
    _add_embedder_flags(p_anti_add)
    p_anti_add.add_argument("--json", action="store_true")
    p_anti_add.set_defaults(func=_cmd_antidote_add)

    # retire
    p_retire = sub.add_parser("retire", help="Explicitly retire a scar or antidote via tombstone.")
    p_retire.add_argument("--dir", required=True)
    p_retire.add_argument("--kind", choices=["scar", "antidote"], required=True)
    p_retire.add_argument("--id", required=True)
    p_retire.add_argument(
        "--authority",
        choices=[t.value for t in AuthorityTier],
        required=True,
    )
    p_retire.add_argument("--reason", required=True)
    _add_embedder_flags(p_retire)
    p_retire.add_argument("--json", action="store_true")
    p_retire.set_defaults(func=_cmd_retire)

    # verify
    p_verify = sub.add_parser("verify", help="Verify HandoffLog hash/HMAC chain integrity.")
    p_verify.add_argument("--dir", required=True)
    p_verify.add_argument("--expected-head-hash", default=None)
    p_verify.add_argument("--min-events", type=int, default=None)
    p_verify.add_argument("--json", action="store_true")
    p_verify.set_defaults(func=_cmd_verify)

    # calibrate
    p_cal = sub.add_parser("calibrate", help="Compute offline empirical tau_0 and override rates.")
    p_cal.add_argument("--dir", required=True)
    p_cal.add_argument("--namespace", default=None)
    p_cal.add_argument("--json", action="store_true")
    p_cal.set_defaults(func=_cmd_calibrate)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        func = args.func
        return int(func(args))
    except (ValueError, KeyError, PermissionError, EmbeddingError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
