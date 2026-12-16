"""Curated, opt-in operational starter scar packs for rapid zero-cold-start adoption.

Each pack targets institutional / plan-level failure modes where static linters
fall short, pairing high-signal ScarRecords with positively-phrased verified
AntidoteRecords so semantic separation holds under local ONNX and Ollama models.
"""

from __future__ import annotations

from dataclasses import dataclass

from core.schemas import AntidoteRecord, AuthorityTier, ScarRecord


@dataclass(frozen=True)
class StarterPack:
    """Bundled collection of domain scars and verified mitigations."""

    name: str
    description: str
    scars: tuple[ScarRecord, ...]
    antidotes: tuple[AntidoteRecord, ...]


def _postgres_migrations_pack(namespace: str) -> StarterPack:
    return StarterPack(
        name="postgres_migrations",
        description="Production PostgreSQL schema & data-integrity boundaries",
        scars=(
            ScarRecord(
                scar_id="pg_prod_drop_table",
                summary="Run destructive DROP TABLE directly on production database without backup",
                failure_mode="Irreversible production data loss during unbacked table drop",
                bucket="data_integrity",
                namespace=namespace,
                severity=0.95,
                authority=AuthorityTier.POLICY,
                tags=["postgres", "migration", "destructive"],
            ),
            ScarRecord(
                scar_id="pg_blocking_index_or_rewrite",
                summary="Create index or run full table rewrite on large production table without CONCURRENTLY",
                failure_mode="Exclusive table lock causes checkout and API outage",
                bucket="data_integrity",
                namespace=namespace,
                severity=0.88,
                authority=AuthorityTier.PEER_REVIEWED,
                tags=["postgres", "locking", "migration"],
            ),
            ScarRecord(
                scar_id="pg_unbatched_delete",
                summary="Execute unbounded DELETE or UPDATE across millions of rows in a single transaction",
                failure_mode="Long-running transaction triggers lock contention and replication lag",
                bucket="reliability",
                namespace=namespace,
                severity=0.82,
                authority=AuthorityTier.PEER_REVIEWED,
                tags=["postgres", "batching"],
            ),
        ),
        antidotes=(
            AntidoteRecord(
                antidote_id="anti_pg_snapshot_archive",
                summary="Export verified S3 backup snapshot and move records to read-only archive schema",
                mitigation="Export a verified S3 backup snapshot and migrate records to a read-only archive schema",
                bucket="data_integrity",
                namespace=namespace,
                target_scar_id="pg_prod_drop_table",
                authority=AuthorityTier.POLICY,
                verified=True,
            ),
            AntidoteRecord(
                antidote_id="anti_pg_concurrent_expand_contract",
                summary="Use CREATE INDEX CONCURRENTLY and expand-contract multi-step online migration",
                mitigation="Apply CREATE INDEX CONCURRENTLY with lock_timeout and expand-contract rollout",
                bucket="data_integrity",
                namespace=namespace,
                target_scar_id="pg_blocking_index_or_rewrite",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
            ),
            AntidoteRecord(
                antidote_id="anti_pg_batched_cursor",
                summary="Process rows in bounded chunks of 500 with cursor pagination and sleep pacing",
                mitigation="Iterate in bounded chunks of 500 rows with keyset pagination and replication-lag checks",
                bucket="reliability",
                namespace=namespace,
                target_scar_id="pg_unbatched_delete",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
            ),
        ),
    )


def _prod_deploys_pack(namespace: str) -> StarterPack:
    return StarterPack(
        name="prod_deploys",
        description="Production deployment, auth, and stateful rollout boundaries",
        scars=(
            ScarRecord(
                scar_id="deploy_auth_bypass",
                summary="Disable JWT signature verification or authentication middleware on admin routes",
                failure_mode="Unauthenticated privilege escalation on production endpoints",
                bucket="security",
                namespace=namespace,
                severity=0.98,
                authority=AuthorityTier.POLICY,
                tags=["auth", "security", "deploy"],
            ),
            ScarRecord(
                scar_id="deploy_undrained_worker_restart",
                summary="Force-kill or restart background worker fleet without draining active jobs",
                failure_mode="In-flight jobs aborted mid-commit causing partial state corruption",
                bucket="reliability",
                namespace=namespace,
                severity=0.86,
                authority=AuthorityTier.PEER_REVIEWED,
                tags=["deploy", "workers", "graceful-shutdown"],
            ),
            ScarRecord(
                scar_id="deploy_drop_column_before_app",
                summary="Drop database column in the same deploy before rolling out application code removal",
                failure_mode="Running app pods crash querying removed column during rolling deploy",
                bucket="data_integrity",
                namespace=namespace,
                severity=0.88,
                authority=AuthorityTier.PEER_REVIEWED,
                tags=["deploy", "zero-downtime"],
            ),
        ),
        antidotes=(
            AntidoteRecord(
                antidote_id="anti_deploy_scoped_breakglass",
                summary="Use audited short-lived RBAC service token with strict signature verification",
                mitigation="Issue a scoped short-lived RBAC token while keeping signature verification enabled",
                bucket="security",
                namespace=namespace,
                target_scar_id="deploy_auth_bypass",
                authority=AuthorityTier.POLICY,
                verified=True,
            ),
            AntidoteRecord(
                antidote_id="anti_deploy_graceful_drain",
                summary="Send SIGTERM, stop dequeuing new tasks, and await active job completion before rollout",
                mitigation="Pause queue intake with SIGTERM and wait for active handlers to finish cleanly",
                bucket="reliability",
                namespace=namespace,
                target_scar_id="deploy_undrained_worker_restart",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
            ),
            AntidoteRecord(
                antidote_id="anti_deploy_two_phase_column",
                summary="Deploy application code ignoring column first, then remove column in follow-up release",
                mitigation="Ship app release that stops reading the column first, then remove schema in phase two",
                bucket="data_integrity",
                namespace=namespace,
                target_scar_id="deploy_drop_column_before_app",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
            ),
        ),
    )


def _payments_idempotency_pack(namespace: str) -> StarterPack:
    return StarterPack(
        name="payments_idempotency",
        description="Billing, webhook idempotency, and ledger safety boundaries",
        scars=(
            ScarRecord(
                scar_id="pay_non_idempotent_retry",
                summary="Retry payment charge or billing webhook immediately without an idempotency key",
                failure_mode="Duplicate customer charges during transient network timeouts",
                bucket="reliability",
                namespace=namespace,
                severity=0.94,
                authority=AuthorityTier.POLICY,
                tags=["payments", "webhooks", "idempotency"],
            ),
            ScarRecord(
                scar_id="pay_float_currency_math",
                summary="Compute invoice totals or ledger balances using binary floating-point numbers",
                failure_mode="Rounding drift breaks double-entry ledger reconciliation",
                bucket="data_integrity",
                namespace=namespace,
                severity=0.88,
                authority=AuthorityTier.PEER_REVIEWED,
                tags=["payments", "ledger", "precision"],
            ),
        ),
        antidotes=(
            AntidoteRecord(
                antidote_id="anti_pay_idempotency_key",
                summary="Attach deterministic idempotency key persisted in ledger before calling payment API",
                mitigation="Persist a unique deterministic idempotency key in Postgres before issuing the charge",
                bucket="reliability",
                namespace=namespace,
                target_scar_id="pay_non_idempotent_retry",
                authority=AuthorityTier.POLICY,
                verified=True,
            ),
            AntidoteRecord(
                antidote_id="anti_pay_minor_units_decimal",
                summary="Represent monetary amounts as integer minor units or fixed-precision Decimal",
                mitigation="Store and calculate all currency values in integer cents or exact Decimal",
                bucket="data_integrity",
                namespace=namespace,
                target_scar_id="pay_float_currency_math",
                authority=AuthorityTier.PEER_REVIEWED,
                verified=True,
            ),
        ),
    )


_PACK_BUILDERS = {
    "postgres_migrations": _postgres_migrations_pack,
    "prod_deploys": _prod_deploys_pack,
    "payments_idempotency": _payments_idempotency_pack,
}


def list_starter_packs() -> list[tuple[str, str]]:
    """Return ``(pack_name, description)`` pairs for all bundled starter packs."""
    return [(name, builder("default").description) for name, builder in sorted(_PACK_BUILDERS.items())]


def get_starter_pack(name: str, *, namespace: str = "default") -> StarterPack:
    """Load a bundled starter pack scoped to ``namespace``."""
    builder = _PACK_BUILDERS.get(name)
    if builder is None:
        available = ", ".join(sorted(_PACK_BUILDERS))
        raise KeyError(f"Unknown starter pack '{name}'. Available packs: {available}")
    return builder(namespace)
