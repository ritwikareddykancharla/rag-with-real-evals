"""Deterministic generator for the Meridian engineering corpus, stale distractors, and 50-question golden dataset.

Run from the repository root:
    uv run python -m bench.generate_dataset

Fixed seed (20261209). Writes:
    bench/dataset/corpus.jsonl        (28 active engineering documents, ~600-750 words each)
    bench/dataset/distractors.jsonl   (10 stale/deprecated contradictory distractor documents)
    bench/dataset/golden_qa.jsonl     (50 labeled evaluation questions)
    bench/dataset/manifest.json       (counts, checksums, seed)
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

SEED = 20261209
DATASET_DIR = Path(__file__).resolve().parent / "dataset"


def _build_doc(
    doc_id: str,
    title: str,
    service: str,
    doc_type: str,
    version: str,
    status: str,
    updated: str,
    owner: str,
    sections: list[tuple[str, str]],
) -> dict[str, Any]:
    lines = [
        f"# {title}",
        "",
        "## Metadata",
        f"- Document ID: `{doc_id}`",
        f"- Service: `{service}`",
        f"- Type: {doc_type}",
        f"- Version: {version}",
        f"- Status: {status}",
        f"- Last Updated: {updated}",
        f"- Owner Team: {owner}",
        "",
    ]
    for heading, body in sections:
        lines.append(f"## {heading}")
        lines.append(body.strip())
        lines.append("")
    content = "\n".join(lines).strip() + "\n"
    return {
        "doc_id": doc_id,
        "title": title,
        "service": service,
        "doc_type": doc_type,
        "version": version,
        "status": status,
        "updated": updated,
        "owner": owner,
        "content": content,
    }


def _enrich_active_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Append realistic engineering context sections (Architecture Context, Observability,
    Change Governance) so each RFC/runbook is ~600-750 words (~850-1050 tokens) and exercises
    multi-chunk splitting realistically across fixed-256, recursive-512, and section-aware chunkers.
    """
    svc = doc["service"]
    owner = doc["owner"]
    doc_id = doc["doc_id"]
    ver = doc["version"]
    extra = f"""
## Architecture Context and Dependencies
The `{svc}` subsystem runs inside the Meridian production Kubernetes control plane across three availability zones per regional cell (`us-west-2`, `us-east-1`, and `eu-central-1`). Upstream callers authenticate using short-lived workload certificates issued by the internal identity authority and resolve endpoints through Envoy xDS discovery rather than static DNS A records. Configuration changes are versioned in GitOps repositories, validated by schema linters in pre-merge CI, and promoted through staged canary waves before reaching multi-region steady state. Capacity planning reviews run monthly using p99 headroom targets with at least 40% spare compute reserved for single-AZ evacuation drills.

## Observability and Change Governance
Dashboards for `{svc}` are published under Grafana folder `{owner} / {doc_id}` with structured JSON logs shipped to OpenSearch and distributed traces indexed by request correlation ID. Every parameter change to `{svc}` ({ver}) requires an explicit rollback command documented in the pull request description, automated synthetic probes passing in staging for 15 minutes, and post-deploy verification against the golden regression suite. On-call rotations maintain a shared handoff log summarizing any active overrides, temporary rate adjustments, or open reliability follow-ups so incoming responders do not inherit undocumented state during an incident.
"""
    # Insert Architecture Context right after Metadata / Overview so operational runbooks sit deep in the document
    marker = "## Operational Runbook"
    marker2 = "## Operational Recovery Steps"
    marker3 = "## Verification Checklist"
    marker4 = "## Operational Guardrails"
    marker5 = "## Operational Review Process"
    content = doc["content"]
    for m in (marker, marker2, marker3, marker4, marker5):
        if m in content:
            idx = content.index(m)
            content = content[:idx] + extra.strip() + "\n\n" + content[idx:]
            break
    else:
        content = content + "\n" + extra.strip() + "\n"
    updated_doc = dict(doc)
    updated_doc["content"] = content
    return updated_doc


def _enrich_distractor_doc(doc: dict[str, Any]) -> dict[str, Any]:
    """Add archival deployment history so stale distractors span multiple chunks too."""
    svc = doc["service"]
    doc_id = doc["doc_id"]
    extra = f"""
## Archival Notes and Legacy Deployment Context
Notice: `{doc_id}` describes the legacy `{svc}` architecture deployed during 2022-2023 prior to the Meridian v2/v3 platform migration. Several internal wiki links still point to this page because older onboarding guides and historical incident tickets referenced its configuration flags, timeout constants, and recovery commands directly. Operators should verify the document status field before applying any parameter listed here in current production cells.
"""
    updated_doc = dict(doc)
    updated_doc["content"] = doc["content"].rstrip() + "\n\n" + extra.strip() + "\n"
    return updated_doc


def build_active_corpus() -> list[dict[str, Any]]:
    """Return 28 detailed engineering documents covering the Meridian platform."""
    raw_docs: list[dict[str, Any]] = []

    raw_docs.append(_build_doc(
        "RFC-001", "Ledger Core Raft Sharding and Epoch Fencing", "ledger-core", "RFC", "v3.2", "active", "2026-10-14", "Payments Infra",
        [
            ("Overview", (
                "Ledger Core stores double-entry financial postings across 64 Raft-replicated shards hosted on NVMe instances. "
                "Each shard elects a single leader responsible for assigning monotonic sequence numbers and appending write-ahead log "
                "records before acknowledging a commit. Followers serve bounded-staleness read replicas for reporting queries, while "
                "all balance mutations must route through the active shard leader. Every leader lease carries a monotonically increasing "
                "integer called the shard epoch that is embedded in client routing tables and storage write tokens."
            )),
            ("Configuration and Limits", (
                "Shard leaders flush write-ahead logs with `--wal-sync-interval-ms=250` and cap batch commits at 512 postings or 2 MiB, "
                "whichever occurs first. Leader leases expire after 4500 ms unless renewed by a quorum heartbeat from at least 2 of 3 "
                "replicas. The gRPC listener binds to port `9443` with mutual TLS enforced via SPIFFE workload certificates. Maximum "
                "single-posting payload size is 16 KiB; larger attachments must be written to object storage and referenced by digest."
            )),
            ("Error Codes and Fencing", (
                "When a partitioned former leader attempts to commit after a new leader has acquired a higher lease, storage nodes "
                "reject the append with `ERR_SHARD_EPOCH_MISMATCH`. Clients receiving `ERR_SHARD_EPOCH_MISMATCH` must invalidate their "
                "cached shard routing map, query the control plane `/v2/shards/topology` endpoint, and retry with the same "
                "`X-Ledger-Idempotency-Key` header. Retrying without refreshing topology causes a 5-second circuit-breaker backoff. "
                "If quorum reads observe an epoch behind the coordinator watermark by more than 2 ticks, the node returns "
                "`ERR_QUORUM_STALE_READ` and sheds non-critical read traffic."
            )),
            ("Operational Runbook", (
                "To drain a ledger-core node for kernel patching without triggering an ungraceful failover, execute "
                "`meridian-ctl ledger transfer-leader --shard-all --exclude-node=<node> --drain-timeout=45s`. Wait until "
                "Prometheus metric `ledger_active_leader_shards{node=\"<node>\"}` drops to zero for two consecutive 15-second scrapes "
                "before stopping the systemd unit. If a split-brain alert fires during an availability-zone brownout, never force-bump "
                "the epoch manually; instead run `meridian-ctl ledger verify-quorum --strict` and page the Payments Infra primary on-call "
                "if any shard shows fewer than 2 voting peers healthy."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-002", "Edge Gateway Adaptive Rate Limiting and Token Buckets", "edge-gateway", "RFC", "v2.4", "active", "2026-09-28", "Edge Platform",
        [
            ("Overview", (
                "Edge Gateway terminates public TLS traffic and enforces per-tenant and per-API-key request quotas before forwarding "
                "requests to internal gRPC services. To avoid centralized Redis hot spots during traffic spikes, each gateway pod keeps "
                "a local hierarchical token bucket synchronized asynchronously with Redis Cluster every 200 ms using Lua delta scripts. "
                "Quota enforcement separates burst capacity from sustained throughput so short client retries do not trigger hard blocks."
            )),
            ("Configuration and Limits", (
                "Default tenant limits are 1,200 requests per second sustained with a burst ceiling of 2,400 tokens for Tier-1 accounts, "
                "and 150 RPS sustained / 300 burst for Tier-3 free accounts. Rate-limit decisions inspect the `X-Meridian-Tenant-ID` "
                "claim extracted from the verified JWT rather than trusting client-supplied headers. When Redis synchronization latency "
                "exceeds 120 ms p99 for 30 seconds, pods automatically transition into `LOCAL_FALLBACK_CONSERVATIVE` mode, scaling "
                "each pod's local token refill rate to `global_limit / active_pod_count * 0.85` to prevent downstream overload."
            )),
            ("Response Headers and Diagnostics", (
                "Every throttled response returns HTTP 429 with `Retry-After` in whole seconds and structured error code "
                "`ERR_EDGE_QUOTA_EXCEEDED`. Successful responses include `X-RateLimit-Remaining` and `X-RateLimit-Reset-Epoch`. "
                "Operators can inspect live bucket saturation via metric `edge_ratelimit_dropped_total{mode=\"local_fallback\"}` "
                "and check whether shadow-mode policies are active via `edge_ratelimit_shadow_hits_total`."
            )),
            ("Operational Runbook", (
                "During an abusive credential-stuffing wave, apply an emergency tenant override without redeploying by running "
                "`meridian-ctl edge quota override --tenant=<id> --rps=25 --ttl=30m --reason=<incident_id>`. To lift a mistaken "
                "override early, run `meridian-ctl edge quota clear --tenant=<id>`. Never disable the global circuit breaker "
                "`--disable-global-shedding` in production; doing so caused the 2025-11 cascading Envoy OOM incident."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-003", "Stream Ingest Partition Rebalancing and Consumer Lag Control", "stream-ingest", "RFC", "v4.1", "active", "2026-10-02", "Data Streaming",
        [
            ("Overview", (
                "Stream Ingest moves 1.4 million telemetry and billing events per second across Kafka clusters into downstream "
                "analytical and operational sinks. Historically, eager consumer group rebalances forced every worker in a group to "
                "revoke all partitions simultaneously, creating stop-the-world pauses whenever a single Kubernetes pod restarted or "
                "scaled. Version 4.1 mandates cooperative incremental rebalancing so unaffected workers continue processing messages "
                "while only the reassigned partitions migrate between group members."
            )),
            ("Configuration and Limits", (
                "All consumers must set `partition.assignment.strategy=CooperativeStickyAssignor`, `session.timeout.ms=20000`, "
                "`heartbeat.interval.ms=3000`, and `max.poll.interval.ms=180000`. Static group membership is enabled with "
                "`group.instance.id` bound to the StatefulSet pod ordinal so rolling restarts shorter than 45 seconds do not trigger "
                "any partition movement at all. Batch commit intervals are pinned at 5000 ms with manual offset commits executed only "
                "after downstream sink durability is confirmed."
            )),
            ("Backpressure and Lag Signals", (
                "Consumer lag is tracked by `meridian_ingest_lag_seconds` per topic-partition and `stream_dlq_routed_total` for "
                "poison-pill payloads. If a single partition exceeds 120 seconds of end-to-end lag while peer partitions stay under "
                "5 seconds, the root cause is usually hot-key skew on the partition key rather than broker saturation. Messages failing "
                "schema validation after 3 retries are routed to `<topic>.dlq` with header `X-Ingest-Failure-Code=ERR_SCHEMA_MISMATCH`."
            )),
            ("Operational Runbook", (
                "When consumers fall behind after a downstream database slowdown, first pause autoscaling churn via "
                "`meridian-ctl stream hpa freeze --group=<group> --duration=20m`, then increase `max.poll.records` from 500 to 1500 "
                "only if heap usage is below 65%. To replay dead-letter records after fixing a schema bug, use "
                "`meridian-ctl stream dlq replay --topic=<topic>.dlq --rate-limit=2000/s --dedupe-window=24h`. Never reset consumer "
                "offsets to `latest` on billing topics without written approval from Finance Engineering."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-004", "Auth Token Service Zero-Downtime JWKS Key Rotation", "auth-token-svc", "RFC", "v2.9", "active", "2026-11-01", "Identity & Security",
        [
            ("Overview", (
                "Auth Token Service issues short-lived Ed25519 JSON Web Tokens (JWTs) used for service-to-service and user session "
                "authentication across Meridian. Rotating signing keys carelessly invalidates active tokens and breaks in-flight "
                "requests across dozens of verifying microservices. To rotate cryptographic keys without dropping live traffic, the "
                "service enforces a three-phase overlap protocol: publish-only, sign-and-verify, and retire."
            )),
            ("Rotation Protocol and Timings", (
                "Phase 1 (Publish-Only): Generate a new Ed25519 key pair in CloudHSM and publish its public JWK under "
                "`/.well-known/jwks.json` with a unique `kid` formatted as `ed25519-YYYYMMDD-seq`. Wait a mandatory 30 minutes so "
                "all downstream verifier caches (whose max-age is 10 minutes) have fetched the new public key. "
                "Phase 2 (Active Signing): Switch the signer pointer to the new `kid` while keeping the previous `kid` in JWKS for "
                "an additional 4 hours (exceeding the 60-minute access-token TTL plus 3x clock-skew buffer). "
                "Phase 3 (Retire): Remove the old `kid` from JWKS and mark its HSM handle disabled."
            )),
            ("Error Codes and Verification", (
                "Verifiers reject tokens signed by an unknown key identifier with `ERR_TOKEN_KID_UNKNOWN` and tokens past their "
                "`exp` claim (beyond the 30-second clock-skew allowance) with `ERR_TOKEN_EXPIRED`. If a verifier encounters an unknown "
                "`kid`, it performs a single rate-limited out-of-band JWKS refresh (at most once per 15 seconds per pod) before failing "
                "the request, preventing thundering herds against `auth-token-svc`."
            )),
            ("Operational Runbook", (
                "Scheduled rotations run every 14 days via the `jwks-rotator` CronJob. For an emergency key compromise revocation, "
                "run `meridian-ctl auth jwks emergency-revoke --kid=<compromised_kid> --broadcast-purge=true`, which immediately "
                "removes the key from JWKS, increments the global revocation epoch in Envoy ext_authz, and forces re-authentication "
                "within 15 seconds. Audit all emergency revocations in ticket queue `SEC-INCIDENT`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-005", "KMS Envelope Encryption and Customer DEK Rotation", "kms-envelope", "RFC", "v2.1", "active", "2026-10-19", "Identity & Security",
        [
            ("Overview", (
                "Customer PII and payment tokens stored at rest use two-tier envelope encryption: each record is encrypted locally "
                "with an AES-256-GCM Data Encryption Key (DEK), and the DEK itself is wrapped by a tenant-scoped Key Encryption Key "
                "(KEK) managed inside AWS KMS. Local DEKs are cached in process memory for at most 15 minutes or 10,000 encryptions "
                "(whichever comes first) to cap KMS API latency and cryptographic nonce wear."
            )),
            ("Zero-Downtime KEK Rotation", (
                "Rotating a tenant's KEK never requires taking storage offline or rewriting every row synchronously. Each encrypted "
                "envelope header stores `kek_version` alongside the wrapped DEK ciphertext. When a new KEK version `N+1` is activated, "
                "all new writes encrypt under `N+1`, reads inspect `kek_version` to unwrap historical rows transparently with `N`, and "
                "a background re-wrapping worker (`dek-rewrap-daemon`) lazily re-encrypts only the tiny wrapped DEK headers at 500 "
                "rows/sec without touching the bulk AES-256-GCM payload."
            )),
            ("Failure Modes and Limits", (
                "If AWS KMS throttles `GenerateDataKey` with `ThrottlingException`, the client falls back to extending in-memory DEK "
                "cache TTL by up to 5 additional minutes (emitting `kms_dek_grace_extension_total`) while applying jittered backoff. "
                "Extending beyond the hard ceiling of 20 minutes or 25,000 operations is forbidden and fails closed with "
                "`ERR_KMS_DEK_EXHAUSTED` to preserve GCM nonce safety."
            )),
            ("Operational Runbook", (
                "To trigger an on-demand tenant KEK rotation after a compliance request, run "
                "`meridian-ctl kms rotate-kek --tenant=<id> --rewrap-rate=500`. Monitor completion via "
                "`kms_rewrap_remaining_rows{tenant=\"<id>\"}`. Do not schedule key deletion for the prior KEK version until the "
                "remaining row counter stays at zero for 72 hours and all point-in-time database snapshots older than 30 days have aged out."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-006", "Search Index Dual-Write Migration and Alias Cutover", "search-index", "RFC", "v3.0", "active", "2026-09-12", "Search & Discovery",
        [
            ("Overview", (
                "Search Index serves product catalog and documentation queries using BM25 inverted indexes paired with HNSW vector "
                "graphs. Changing analyzer tokenizers or embedding dimensions requires rebuilding the index from scratch because "
                "in-place schema mutations corrupt existing postings lists. Version 3.0 standardizes zero-downtime blue/green index "
                "migrations using atomic read aliases and dual-write shadow queues."
            )),
            ("Configuration and Limits", (
                "HNSW graphs are built with `M=16`, `efConstruction=200`, and query-time `efSearch=96` using cosine distance on "
                "L2-normalized 384-dimensional vectors. Bulk backfill jobs throttle at 15,000 docs/min per shard to keep search p99 "
                "latency under 85 ms during reindexing. Index refresh interval is raised from `1s` to `30s` on the green target index "
                "during backfill and restored to `1s` before shadow query verification."
            )),
            ("Cutover Verification", (
                "Before flipping the production read alias `catalog_live`, the migration pipeline replays 5,000 sampled production "
                "queries against both blue and green indexes in shadow mode and asserts that top-5 overlap (`Jaccard@5`) is at least "
                "0.82 (or that offline NDCG@5 improves on the golden suite) and green p99 stays below 95 ms. If a shard enters "
                "read-only flood stage due to disk usage exceeding 85%, ingest returns `ERR_INDEX_DISK_WATERMARK`."
            )),
            ("Operational Runbook", (
                "To execute the atomic alias switch after shadow checks pass, run "
                "`meridian-ctl search alias swap --alias=catalog_live --from=<blue> --to=<green> --verify-doc-count=0.995`. "
                "Keep the old blue index warm for 48 hours so instant rollback requires only reversing the alias command. If disk "
                "watermark errors fire, run `meridian-ctl search force-merge --index=<name> --max-segments=4` only during off-peak UTC 02:00-06:00."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-007", "Billing Reconciler Exactly-Once Settlement Pipeline", "billing-reconciler", "RFC", "v2.5", "active", "2026-10-25", "FinOps & Billing",
        [
            ("Overview", (
                "Billing Reconciler aggregates metered API usage from Stream Ingest every hour and compares invoiced line items "
                "against Ledger Core settlement postings. Network retries and Kafka at-least-once delivery guarantee duplicate usage "
                "events arrive regularly. Deduplication is enforced by a deterministic composite key `(tenant_id, usage_window_utc, "
                "event_uuid)` stored in PostgreSQL with `ON CONFLICT DO NOTHING` inside the same transaction that updates invoice totals."
            )),
            ("Configuration and Limits", (
                "Reconciliation runs on a 60-minute tumbling window with a 15-minute late-arrival watermark (`--watermark-grace-min=15`). "
                "Events arriving later than 15 minutes after window close are not dropped; instead they emit a signed adjustment delta "
                "attached to the next open billing cycle. Discrepancies exceeding 0.01% of gross hourly volume or $50 USD automatically "
                "halt automated Stripe payout dispatch and raise a Sev-2 `ERR_RECON_DRIFT_THRESHOLD` alert."
            )),
            ("Audit Trail and Idempotency", (
                "Every payout batch sent to external payment rails includes header `X-Meridian-Settlement-Batch-ID` formatted as "
                "`stl-<YYYYMMDDHH>-<sha256_8>`. Re-running a failed batch with the identical batch ID is strictly idempotent. "
                "PostgreSQL replication lag on the read replica used for invoice exports must remain under 5 seconds, verified via "
                "`pg_stat_replication_slots` before generating month-end statements."
            )),
            ("Operational Runbook", (
                "When `ERR_RECON_DRIFT_THRESHOLD` halts settlement, inspect the diff report using "
                "`meridian-ctl billing diff --window=<YYYY-MM-DDTHH> --show-top-tenants=20`. Once the missing or duplicated posting "
                "is identified and corrected in Ledger Core, resume settlement via "
                "`meridian-ctl billing approve-window --window=<YYYY-MM-DDTHH> --approver=<ldap> --ticket=<jira_id>`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-008", "Feature Store Online/Offline Parity and Point-in-Time Joins", "feature-store", "RFC", "v1.8", "active", "2026-08-30", "ML Platform",
        [
            ("Overview", (
                "Feature Store provides low-latency feature vectors for fraud scoring and ranking models online via DynamoDB while "
                "storing historical feature snapshots in Apache Iceberg tables on S3 for offline model training. Training-serving skew "
                "occurs when offline joins leak future feature updates into historical training rows or when transformation code "
                "diverges between batch Spark jobs and online Go services."
            )),
            ("Configuration and Limits", (
                "All offline training dataset builds must use `ASOF JOIN` semantics bounded by `(event_timestamp - feature_ttl, "
                "event_timestamp]` with a default entity TTL of 72 hours for velocity counters. Online feature reads target p99 "
                "latency below 12 ms for batches of up to 50 entities. Materialization jobs flush streaming aggregations to DynamoDB "
                "every 30 seconds and write immutable Parquet partitions to Iceberg every 15 minutes."
            )),
            ("Skew Detection and Error Codes", (
                "A nightly parity job samples 10,000 online inference logs and compares logged feature values against reconstructed "
                "point-in-time Iceberg values. Any numeric feature showing Population Stability Index (PSI) > 0.15 or exact-match "
                "mismatch rate > 0.5% triggers `ERR_FEATURE_PARITY_DRIFT` and blocks automated model promotion in the registry."
            )),
            ("Operational Runbook", (
                "If `ERR_FEATURE_PARITY_DRIFT` blocks a model release, run "
                "`meridian-ctl features parity-diff --feature-group=<name> --sample=2000` to isolate whether the drift stems from "
                "stale DynamoDB TTLs, timezone truncation, or null-imputation differences. To backfill a single corrupted feature "
                "group into online storage without saturating DynamoDB WCU, run "
                "`meridian-ctl features materialize --group=<name> --wcu-cap=2500 --start=<iso_ts>`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-009", "Canary Controller Automated Progressive Rollout and Rollback", "canary-controller", "RFC", "v2.3", "active", "2026-10-08", "Release Engineering",
        [
            ("Overview", (
                "Canary Controller automates production deployments by shifting traffic incrementally from stable pods to candidate "
                "revision pods while continuously evaluating statistical error and latency gates against Prometheus metrics. "
                "Traffic splitting is executed by Envoy weighted clusters so canary pods receive real production traffic profiles "
                "without requiring separate synthetic load generators."
            )),
            ("Rollout Schedule and Gate Thresholds", (
                "Standard Tier-1 rollouts progress through four fixed traffic weights: 5% for 10 minutes, 25% for 15 minutes, "
                "50% for 15 minutes, and 100% promotion. At every 60-second analysis tick, the controller compares canary against "
                "baseline using a Mann-Whitney U test (p < 0.01) on p99 latency and exact HTTP 5xx ratio. An automatic rollback fires "
                "immediately if canary 5xx rate exceeds baseline by more than 0.25 percentage points, if canary p99 latency exceeds "
                "baseline by more than 20% for 3 consecutive ticks, or if pod crash-loop restarts reach 2."
            )),
            ("Failure Modes and Signals", (
                "Low-traffic services receiving fewer than 20 requests per minute on the 5% slice cannot produce statistically valid "
                "canary comparisons; the controller pauses promotion with `ERR_CANARY_INSUFFICIENT_SAMPLE` rather than blindly "
                "promoting. Rollback actions emit event `canary.rollback.executed` to Slack `#deploy-alerts` and lock the commit SHA "
                "from re-deployment until a new build artifact is pushed."
            )),
            ("Operational Runbook", (
                "To abort an active rollout manually, run `meridian-ctl deploy abort --service=<svc> --reason=<text>` which shifts "
                "100% traffic back to the stable ReplicaSet within 5 seconds. For low-traffic internal services stuck in "
                "`ERR_CANARY_INSUFFICIENT_SAMPLE`, switch that service's strategy to `blue-green-smoke` in `deploy.yaml` instead of "
                "bypassing the gate with `--force-promote`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-010", "Cache Mesh Request Coalescing and Stampede Protection", "cache-mesh", "RFC", "v2.0", "active", "2026-09-18", "Core Storage",
        [
            ("Overview", (
                "Cache Mesh is an L1/L2 caching layer combining in-process TinyLFU caches inside application pods with a shared "
                "regional Memcached ring using consistent hashing (ketama). When a hot cache key expires simultaneously across "
                "hundreds of pods, uncoordinated cache misses create a thundering herd that can saturate upstream PostgreSQL primary "
                "connections within seconds."
            )),
            ("Stampede Protection Mechanisms", (
                "Three defenses work together: (1) Singleflight request coalescing per pod ensures concurrent callers for the same "
                "missing key share a single upstream fetch; (2) Probabilistic Early Expiration (XFetch with `beta=1.2`) triggers a "
                "background refresh before hard TTL expiry for hot keys; and (3) Soft-TTL stale-while-revalidate serves cached payloads "
                "for up to 60 seconds past logical expiry while a single lease-holder refreshes the entry in Memcached."
            )),
            ("Configuration and Limits", (
                "L1 in-process cache is capped at 128 MiB per pod with a strict 15-second max TTL to bound cross-pod staleness. "
                "Memcached slab max item size is 512 KiB; larger objects return `ERR_CACHE_ITEM_TOO_LARGE` and bypass caching. "
                "Memcached read timeouts are set aggressively to 25 ms so a degraded cache node never stalls request handlers."
            )),
            ("Operational Runbook", (
                "If a cache node drops from the consistent hash ring and database CPU spikes, verify that `cache_singleflight_shared_total` "
                "is climbing and that `cache_stale_served_total` is active. To invalidate a corrupted key prefix across all pods "
                "immediately, publish a version bump via `meridian-ctl cache bump-epoch --namespace=<ns>` rather than issuing wildcard "
                "deletes, which are unsupported on Memcached."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-011", "Audit Log Pipeline Tamper-Evident Merkle Chain Storage", "audit-log-pipeline", "RFC", "v1.6", "active", "2026-10-11", "Security Compliance",
        [
            ("Overview", (
                "Audit Log Pipeline captures all administrative mutations, IAM policy edits, and data export events required for "
                "SOC 2 Type II and PCI-DSS 4.0 audits. To guarantee that neither external attackers nor privileged insiders can silently "
                "alter historical audit records, events are batched into 5-minute sealed segments linked by a SHA-256 Merkle hash chain "
                "and written to S3 Object Lock buckets configured in Compliance Mode."
            )),
            ("Configuration and Limits", (
                "Sealed segments cannot be deleted or overwritten for 7 years (2,555 days) under S3 Object Lock Compliance Mode. "
                "Every segment header includes `prev_segment_root_sha256`, `merkle_root_sha256`, `event_count`, and an Ed25519 "
                "signature from the isolated audit-signing HSM. Ingestion latency SLO is 99.9% of audit events sealed within 6 minutes "
                "of emission. Unsealed events are buffered on local encrypted EBS queues up to 4 GiB if S3 is temporarily unreachable."
            )),
            ("Verification and Error Codes", (
                "An independent verifier Lambda runs hourly to recompute Merkle roots and confirm chain continuity against the "
                "previous sealed segment stored in DynamoDB. Any gap in sequence numbers or digest mismatch raises a Sev-1 "
                "`ERR_AUDIT_CHAIN_BROKEN` pager alert to Security Operations and freezes automated compliance certificate exports."
            )),
            ("Operational Runbook", (
                "To generate a cryptographically verifiable audit bundle for external auditors, run "
                "`meridian-ctl audit export --start=<YYYY-MM-DD> --end=<YYYY-MM-DD> --include-merkle-proofs --out=bundle.tar.gz`. "
                "Verify any exported bundle offline with `meridian-ctl audit verify-bundle bundle.tar.gz`. Never attempt to bypass "
                "Object Lock retention or truncate the sequence checkpoint table."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-012", "Metrics Collector High-Cardinality Guardrails and Relabeling", "metrics-collector", "RFC", "v2.2", "active", "2026-09-05", "Observability",
        [
            ("Overview", (
                "Metrics Collector runs Prometheus Agent clusters that remote-write time series to Thanos Receive for 13-month "
                "retention. Unbounded label cardinality — typically caused by developers accidentally putting raw `user_id`, "
                "`request_id`, or full URL paths into metric labels — causes rapid TSDB memory exhaustion and remote-write OOM kills."
            )),
            ("Configuration and Limits", (
                "Every scrape target is subject to a hard per-target `sample_limit: 50000` and a per-metric active series cap of "
                "`10000` enforced at the relabeling gateway. Forbidden label names (`user_id`, `session_id`, `trace_id`, `email`, "
                "`order_uuid`) are stripped automatically at ingest via `metric_relabel_configs` `labeldrop`. High-frequency histograms "
                "must use native exponential histograms with `native_histogram_bucket_limit: 160` rather than defining more than 12 "
                "explicit `le` buckets."
            )),
            ("Error Codes and Alerts", (
                "When a service exceeds its series cap, Thanos Receive rejects excess series with HTTP 429 and error code "
                "`ERR_METRICS_CARDINALITY_CAP`, incrementing `collector_series_dropped_total{service=\"<svc>\"}`. Importantly, "
                "existing time series continue ingesting normally while only newly created label combinations are dropped."
            )),
            ("Operational Runbook", (
                "To identify which metric exploded cardinality during an alert, run "
                "`meridian-ctl obs top-cardinality --service=<svc> --limit=10`. Deploy an emergency drop rule without waiting for "
                "application code deploys using `meridian-ctl obs drop-label --metric=<name> --label=<bad_label> --ttl=24h`, then "
                "file a P1 follow-up with the owning team to remove the unbounded label at source."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-013", "Deploy Orchestrator Multi-Region Cell Isolation", "deploy-orchestrator", "RFC", "v3.1", "active", "2026-10-29", "Release Engineering",
        [
            ("Overview", (
                "Deploy Orchestrator coordinates configuration and binary rollouts across Meridian's four production cells: "
                "`cell-canary-usw2`, `cell-prod-usw2`, `cell-prod-use1`, and `cell-prod-euc1`. Cell isolation ensures a defective "
                "configuration push or binary regression cannot impact more than one regional failure domain simultaneously."
            )),
            ("Wave Ordering and Bake Windows", (
                "Every production change must follow strict wave sequencing: Wave 0 deploys to `cell-canary-usw2` with a mandatory "
                "30-minute bake window; Wave 1 deploys to `cell-prod-usw2` with a 60-minute bake window; Wave 2 deploys to "
                "`cell-prod-use1` and `cell-prod-euc1` sequentially with a 45-minute gap between regions. Concurrent multi-region "
                "global config pushes are rejected by the admission webhook with `ERR_DEPLOY_MULTI_CELL_VIOLATION`."
            )),
            ("Circuit Breakers and Freeze Windows", (
                "The orchestrator queries the global SLO error-budget service before starting each wave. If the target cell has "
                "burned more than 35% of its 28-day error budget in the prior 6 hours, automated waves pause with "
                "`ERR_DEPLOY_ERROR_BUDGET_FROZEN`. Scheduled deployment freezes apply every Friday from 20:00 UTC to Monday 14:00 UTC "
                "except for Sev-1 security patches signed by two staff engineers."
            )),
            ("Operational Runbook", (
                "To deploy an emergency Sev-1 hotfix during a freeze window, generate a dual-approval token with "
                "`meridian-ctl deploy breakglass --pr=<num> --approver1=<ldap> --approver2=<ldap>` and pass the token to "
                "`meridian-ctl deploy start --wave-override=fast-bake`. Even under breakglass mode, Wave 0 (`cell-canary-usw2`) "
                "cannot be skipped and retains a minimum 5-minute health check."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-014", "PostgreSQL Zero-Downtime Schema Migrations and Lock Timeouts", "postgres-platform", "RFC", "v2.6", "active", "2026-10-03", "Core Storage",
        [
            ("Overview", (
                "All relational schema changes on production PostgreSQL 16 clusters must execute without blocking concurrent read/write "
                "OLTP traffic. Naive DDL statements such as `ALTER TABLE ... ADD COLUMN ... DEFAULT` with volatile expressions or "
                "`CREATE INDEX` without `CONCURRENTLY` acquire `ACCESS EXCLUSIVE` or `SHARE` locks that queue every application query "
                "behind long-running analytical transactions."
            )),
            ("Mandatory Lock Rules", (
                "Every migration script executed by the migration runner automatically injects `SET lock_timeout = '2000ms'` and "
                "`SET statement_timeout = '30000ms'` at session start. If a DDL statement cannot acquire its lock within 2000 ms, it "
                "aborts cleanly with `ERR_MIGRATION_LOCK_TIMEOUT` and retries up to 5 times with exponential jitter rather than "
                "piling up blocked queries. Indexes must always use `CREATE INDEX CONCURRENTLY`, and NOT NULL constraints on existing "
                "tables must be added in two steps: `ADD CONSTRAINT ... CHECK (col IS NOT NULL) NOT VALID`, followed by `VALIDATE CONSTRAINT`."
            )),
            ("Expand-Contract Pattern", (
                "Renaming or dropping columns is prohibited in a single release. Engineers must follow expand-contract: (1) add the new "
                "nullable column and dual-write from application code, (2) backfill historical rows in 10,000-row batches with 100 ms "
                "sleep between batches, (3) switch reads to the new column, and (4) drop the legacy column in a subsequent release "
                "after verifying zero references in `pg_stat_statements` for 7 days."
            )),
            ("Operational Runbook", (
                "If a `CREATE INDEX CONCURRENTLY` fails mid-flight and leaves an `INVALID` index behind, locate it using "
                "`SELECT indexrelid::regclass FROM pg_index WHERE NOT indisvalid;` and remove it with "
                "`DROP INDEX CONCURRENTLY <index_name>;` before re-running the migration. Never kill the migration runner pod with "
                "`SIGKILL` without first checking `pg_stat_activity` for orphaned backend sessions."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "PM-015", "Postmortem 2026-07: DNS Conntrack Exhaustion in Edge Gateway", "edge-gateway", "Postmortem", "v1.0", "active", "2026-07-22", "Edge Platform",
        [
            ("Incident Summary", (
                "On 2026-07-18 at 14:12 UTC, `edge-gateway` in `cell-prod-use1` experienced a 19-minute partial outage with 14.3% "
                "HTTP 503 responses. Root cause was Linux kernel `nf_conntrack` table exhaustion on worker nodes caused by rapid "
                "unpooled UDP DNS lookups triggered when a new upstream SDK bypassed NodeLocal DNSCache and queried CoreDNS directly "
                "on every outbound connection."
            )),
            ("Timeline and Root Cause", (
                "At 14:04 UTC a dependency upgrade in the partner webhook client disabled keep-alive connection pooling, spiking "
                "outbound DNS queries from 800/sec to 42,000/sec per node. Because Kubernetes `ndots:5` expanded every external hostname "
                "across four search domains before trying the FQDN, each connection generated 10 UDP conntrack entries (IPv4 + IPv6). "
                "Nodes hit the `net.netfilter.nf_conntrack_max=131072` ceiling at 14:12 UTC and began silently dropping packets, "
                "producing `nf_conntrack: table full, dropping packet` in `dmesg`."
            )),
            ("Remediation and Permanent Fixes", (
                "Immediate mitigation rolled back the webhook client release at 14:26 UTC and cleared stuck connections by 14:31 UTC. "
                "Permanent fixes shipped by 2026-07-21: (1) enforced `NodeLocal DNSCache` over TCP on all EKS node groups, (2) set "
                "`ndots:2` in pod `dnsConfig` for external-egress workloads, (3) raised `nf_conntrack_max` to `524288`, and (4) added "
                "a Sev-2 alert when `node_nf_conntrack_entries / node_nf_conntrack_entries_limit > 0.75`."
            )),
            ("Verification Checklist", (
                "Any new service making external HTTP calls must verify connection pooling is enabled in load tests and confirm "
                "DNS query volume stays under 50 QPS/pod. Run `meridian-ctl net check-conntrack --cell=<cell>` before increasing "
                "webhook concurrency beyond 500 workers."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "PM-016", "Postmortem 2026-08: Retry Storm Amplification in Ledger Core", "ledger-core", "Postmortem", "v1.0", "active", "2026-08-19", "Payments Infra",
        [
            ("Incident Summary", (
                "On 2026-08-14 at 18:40 UTC, a transient 9-second storage stall on Shard 17 cascaded into a 27-minute cluster-wide "
                "latency spike across all 64 shards. Client services used synchronous fixed-delay retries without jitter or retry "
                "budgets across three call-graph layers (`edge-gateway` -> `checkout-api` -> `ledger-core`), multiplying a 1x load "
                "burst into 27x amplified retry traffic (`3^3` retries across three hops)."
            )),
            ("Root Cause Analysis", (
                "Each hop independently configured `max_retries=3` with a fixed 200 ms delay and no deadline propagation. When Shard "
                "17 stalled, callers exhausted worker thread pools waiting on retries, which delayed health-check responses and caused "
                "the load balancer to eject healthy pods, further concentrating traffic onto surviving instances."
            )),
            ("Permanent Mitigations", (
                "Meridian adopted a platform-wide single-layer retry policy: (1) only the immediate caller of a leaf storage service "
                "may retry idempotent calls, while intermediate gateways propagate gRPC deadlines without retrying; (2) all clients "
                "must enforce a token-bucket retry budget capping retries at 10% of total requests (`--retry-budget-ratio=0.10`); and "
                "(3) backoff must use full jitter (`uniform(0, min(cap, base * 2^attempt))`)."
            )),
            ("Operational Guardrails", (
                "Before onboarding any new gRPC client to `ledger-core`, CI runs `meridian-ctl lint grpc-policy` which fails builds "
                "if `max_retries > 2` on non-leaf services or if `retry_budget_ratio > 0.15`. During an active retry storm, operators "
                "can shed retry traffic at the server side via `meridian-ctl ledger shed-retries --enable=true`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RUN-017", "Runbook: Redis Cluster Slot Migration and Failover Recovery", "redis-platform", "Runbook", "v2.4", "active", "2026-10-15", "Core Storage",
        [
            ("Overview", (
                "Meridian operates 6-shard Redis 7.2 clusters (6 primaries, 6 replicas) backing session caches, rate-limit counters, "
                "and distributed locks. This runbook covers diagnosing `CLUSTERDOWN` states, resolving stuck hash-slot migrations, "
                "and performing safe manual failovers without losing acknowledged writes."
            )),
            ("Health Checks and Thresholds", (
                "Normal cluster health requires `cluster_state:ok`, `cluster_slots_assigned:16384`, `cluster_slots_fail:0`, and "
                "memory fragmentation ratio below `1.5`. Alert `RedisReplicaLagHigh` fires when replication offset delta exceeds "
                "64 MiB for 60 seconds. Client libraries must enable `MOVED` and `ASK` redirection handling with a cap of 3 hops."
            )),
            ("Failure Modes and Diagnosis", (
                "If a resharding job aborts mid-transfer, one or more slots remain stuck in `MIGRATING` or `IMPORTING` state, "
                "causing write errors `ERR_REDIS_SLOT_STUCK` on affected keys. Check slot ownership with "
                "`redis-cli --cluster check <host>:6379`. If a primary dies while its replica has `replica-read-only yes` and quorum "
                "majority is lost across AZs, automatic failover pauses to avoid split-brain."
            )),
            ("Operational Recovery Steps", (
                "To repair stuck slots safely without flushing data, execute `redis-cli --cluster fix <host>:6379 --cluster-fix-with-unreachable-masters` "
                "only after confirming the unreachable master is permanently terminated. For planned primary maintenance, run "
                "`CLUSTER FAILOVER` (not `TAKEOVER`) on the healthy replica so Redis pauses client writes briefly, syncs the final "
                "replication stream bytes, and promotes cleanly with zero data loss."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RUN-018", "Runbook: Kubernetes Pod Evictions, OOMKills, and Memory QoS", "k8s-runtime", "Runbook", "v3.0", "active", "2026-11-04", "Cloud Infrastructure",
        [
            ("Overview", (
                "Production workloads run on EKS 1.31 with cgroup v2 memory QoS enabled. Misconfigured memory requests and limits "
                "trigger either kernel OOMKills (exit code 137) when a container crosses `memory.max` or kubelet node-pressure "
                "evictions when `memory.available` drops below the `500Mi` eviction hard threshold."
            )),
            ("QoS Classes and Configuration", (
                "All Tier-1 stateful and low-latency services must run in the `Guaranteed` QoS class (`requests == limits` for both "
                "CPU and memory) so kubelet assigns `oom_score_adj=-997` and evicts `BestEffort` and `Burstable` batch jobs first. "
                "JVM services must set `-XX:MaxRAMPercentage=70.0` (leaving 30% for metaspace, direct buffers, and native threads), "
                "while Go services must configure `GOMEMLIMIT` to 85% of the container memory limit to trigger proactive GC before OOM."
            )),
            ("Diagnosing Exit Code 137", (
                "Distinguish container-limit OOMKill from node-level eviction by inspecting `kubectl describe pod <pod>` for "
                "`Reason: OOMKilled` vs `Status: Evicted` and checking `container_memory_working_set_bytes` (which excludes reclaimable "
                "page cache) rather than raw RSS. Python services using PyTorch or ONNX Runtime often experience native allocator "
                "fragmentation; setting `MALLOC_ARENA_MAX=2` caps glibc arena bloat."
            )),
            ("Operational Runbook", (
                "When a service enters `CrashLoopBackOff` with OOMKilled after a deploy, capture a live heap profile from a surviving "
                "pod via `meridian-ctl debug pprof --pod=<pod> --type=heap --out=heap.pb.gz` before increasing limits. Only bump "
                "memory limits temporarily by at most 25% via `meridian-ctl deploy override-mem --service=<svc> --limit=<Mi>` while "
                "a memory-leak fix is prepared."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-019", "API Gateway GraphQL Query Complexity and Depth Budgeting", "graphql-federation", "RFC", "v1.9", "active", "2026-09-21", "Edge Platform",
        [
            ("Overview", (
                "The federated GraphQL router stitches 14 domain subgraphs behind a single `/graphql` endpoint. Because clients can "
                "construct deeply nested cyclic queries (for example, `organization -> teams -> members -> organization`), a single "
                "malicious or buggy query can fan out into thousands of backend RPCs and exhaust subgraph thread pools."
            )),
            ("Complexity and Depth Limits", (
                "Static query validation runs before execution and enforces three hard limits: maximum query nesting depth of 8, "
                "maximum alias count of 25, and maximum weighted complexity cost of 1,500 points (each scalar field costs 1, each "
                "object relation costs 5, and list resolvers multiply child cost by the requested `first`/`limit` argument, defaulting "
                "to 20 if omitted). Queries exceeding any bound are rejected before hitting subgraphs with HTTP 400 and error code "
                "`ERR_GQL_COMPLEXITY_EXCEEDED`."
            )),
            ("Persisted Queries and Caching", (
                "First-party web and mobile clients must send Automated Persisted Query (APQ) SHA-256 hashes instead of raw query "
                "strings. Unregistered arbitrary queries are permitted only on the `/graphql/sandbox` developer tier and disabled "
                "on production mobile traffic via flag `--require-persisted-queries=true`. Subgraph response caching respects "
                "`@cacheControl(maxAge)` directives up to 300 seconds."
            )),
            ("Operational Runbook", (
                "If a partner integration triggers subgraph saturation despite passing depth checks, inspect top expensive operation "
                "hashes via `meridian-ctl gql top-ops --window=15m` and block a specific operation hash immediately using "
                "`meridian-ctl gql deny-op --sha256=<hash> --ttl=4h`. Never raise global complexity above 2,000 without load-testing "
                "all downstream subgraphs."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-020", "LLM Inference Gateway Semantic Cache and Token Quotas", "llm-gateway", "RFC", "v2.0", "active", "2026-11-02", "AI Platform",
        [
            ("Overview", (
                "LLM Inference Gateway centralizes outbound model calls across Bedrock, Hugging Face Inference Router, and internal "
                "vLLM endpoints. It enforces per-tenant token budgets, automatic cross-provider failover on HTTP 429/503 responses, "
                "PII redaction prior to egress, and optional embedding-based semantic caching for deterministic (`temperature=0`) queries."
            )),
            ("Configuration and Failover Policy", (
                "Each route defines a primary model and fallback chain with a 15-second time-to-first-token (TTFT) timeout and "
                "60-second total stream timeout. Semantic cache lookups require cosine similarity >= 0.965 using `BAAI/bge-small-en-v1.5` "
                "and exact tenant/prompt-template match so one tenant's cached answer can never leak to another tenant. Token budgets "
                "are accounted using actual provider `usage.prompt_tokens + usage.completion_tokens` reconciled asynchronously after "
                "stream completion, with pre-flight reservation based on `ceil(chars / 3.5) + max_tokens`."
            )),
            ("Error Codes and Safety Controls", (
                "Requests exceeding a tenant's monthly USD ceiling return HTTP 402 with `ERR_LLM_BUDGET_EXCEEDED`. Outbound prompts "
                "matching SSN, credit-card Luhn patterns, or AWS access keys are masked with `[REDACTED_<TYPE>]` unless the route "
                "holds an approved `pii-passthrough` attestation. If all providers in the fallback chain fail, the gateway returns "
                "HTTP 503 with `ERR_LLM_UPSTREAM_EXHAUSTED`."
            )),
            ("Operational Runbook", (
                "When a primary upstream provider degrades, shift 100% traffic to the secondary provider without code deploys via "
                "`meridian-ctl llm route shift --route=<name> --provider=<secondary> --weight=100`. To purge stale semantic cache "
                "entries after updating a system prompt, run `meridian-ctl llm cache purge --template-id=<id>`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-021", "Distributed Tracing OpenTelemetry Tail-Based Sampling", "trace-collector", "RFC", "v2.1", "active", "2026-09-14", "Observability",
        [
            ("Overview", (
                "Capturing 100% of distributed traces across 90,000 RPS would cost over $180,000/month in storage, yet head-based "
                "1% random sampling drops 99% of rare production errors and latency outliers. Meridian uses two-tier OpenTelemetry "
                "collectors with trace-ID-consistent routing into a tail-sampling pool that buffers spans in memory until a trace "
                "finishes and keeps 100% of erroneous or slow traces."
            )),
            ("Sampling Rules and Buffer Configuration", (
                "Layer-1 gateway collectors hash `trace_id` via the `loadbalancing` exporter so all spans for a given trace land on "
                "the exact same Layer-2 tail-sampling pod. Layer-2 collectors hold traces for `decision_wait: 15s` with `num_traces: "
                "250000` in memory. Retention policies keep: (1) 100% of traces with any span status `ERROR` or HTTP >= 500, (2) 100% "
                "of traces with root duration > 1,200 ms, (3) 100% of traces carrying baggage `debug-trace=true`, and (4) 2% "
                "probabilistic baseline sampling of healthy fast traces."
            )),
            ("Failure Modes", (
                "If Layer-2 collector pods scale rapidly during a traffic spike, consistent hashing rebalances trace IDs and splits "
                "in-flight traces across two pods, creating orphaned spans (`trace_orphan_span_ratio`). Keep Layer-2 HPA cooldown at "
                "10 minutes (`stabilizationWindowSeconds: 600`) to avoid hash-ring thrashing. Memory pressure above 80% triggers "
                "`ERR_TRACE_BUFFER_EVICTION` and drops baseline sampled traces first."
            )),
            ("Operational Runbook", (
                "To capture a full end-to-end trace for a single customer debugging session without increasing global sampling, ask "
                "the client to pass header `X-Meridian-Trace-Debug: 1` (signed by support token) or enable a temporary tenant rule "
                "with `meridian-ctl trace sample-tenant --tenant=<id> --rate=1.0 --ttl=15m`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-022", "Webhook Delivery Engine Circuit Breakers and HMAC Signing", "webhook-dispatcher", "RFC", "v2.7", "active", "2026-10-06", "Integrations",
        [
            ("Overview", (
                "Webhook Dispatcher delivers asynchronous domain events (`invoice.paid`, `settlement.completed`, `dispute.opened`) "
                "to customer-hosted HTTPS endpoints. Slow or unresponsive customer servers can consume dispatcher worker pools and "
                "starve healthy customers unless each endpoint is isolated behind per-endpoint concurrency queues and circuit breakers."
            )),
            ("Signing and Retry Schedule", (
                "Every webhook HTTP POST includes `X-Meridian-Signature: t=<unix_ts>,v1=<hex_hmac_sha256>` computed over "
                "`<unix_ts>.<raw_body>` using the endpoint's rotating signing secret. Customers must reject timestamps older than "
                "300 seconds to prevent replay attacks. Failed deliveries (non-2xx or timeout > 10 seconds) retry up to 8 times across "
                "24 hours using exponential intervals (1m, 5m, 15m, 1h, 2h, 4h, 8h, 8h)."
            )),
            ("Endpoint Isolation and Circuit Breaking", (
                "Each customer endpoint is capped at 20 concurrent in-flight deliveries. If an endpoint records 50 consecutive "
                "failures or a 95% failure rate over 10 minutes, its circuit breaker opens for 30 minutes (`ERR_WEBHOOK_ENDPOINT_OPEN`), "
                "parking new events in a cold SQS dead-letter queue instead of burning worker threads. Endpoints continuously failing "
                "for 7 consecutive days are auto-disabled and trigger an email notification to the tenant admin."
            )),
            ("Operational Runbook", (
                "After a customer fixes their receiving firewall and asks for redelivery, verify endpoint reachability with "
                "`meridian-ctl webhooks probe --endpoint-id=<id>` and then drain their parked queue via "
                "`meridian-ctl webhooks redrive --endpoint-id=<id> --concurrency=5 --since=<iso_ts>`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-023", "Object Storage Lifecycle Tiering and Multipart Orphan Cleanup", "storage-gateway", "RFC", "v1.5", "active", "2026-08-24", "Core Storage",
        [
            ("Overview", (
                "Storage Gateway manages 1.8 PB of customer uploads, ML artifacts, and database backups on Amazon S3. Unmanaged "
                "multipart uploads that fail mid-transfer remain invisible in standard `ListObjectsV2` listings while continuing to "
                "accrue full S3 Standard storage charges indefinitely."
            )),
            ("Lifecycle Rules and Checksums", (
                "All buckets enforce three mandatory S3 lifecycle rules: (1) `AbortIncompleteMultipartUpload` after 3 days, "
                "(2) transition non-hot artifacts to S3 Intelligent-Tiering after 30 days, and (3) expire noncurrent object versions "
                "after 90 days (except Compliance Audit buckets which are exempt). Every upload requires client-computed "
                "`ChecksumSHA256` validation on `PutObject` and `CompleteMultipartUpload`; mismatches fail with "
                "`ERR_STORAGE_DIGEST_MISMATCH`."
            )),
            ("Presigned URL Security", (
                "Browser direct-to-S3 uploads use presigned PUT URLs valid for at most 900 seconds (15 minutes) with signed "
                "`content-length-range` policy conditions capped at 250 MiB per object. Presigned URLs are bound to the tenant prefix "
                "`s3://meridian-uploads/<tenant_id>/<upload_uuid>` and never grant wildcard bucket permissions."
            )),
            ("Operational Runbook", (
                "If monthly S3 storage bills spike unexpectedly without matching object count growth, audit incomplete multipart "
                "uploads using `meridian-ctl storage audit-multipart --bucket=<name> --older-than=24h` and check delete-marker "
                "accumulation with `meridian-ctl storage version-stats --bucket=<name>`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-024", "Service Mesh mTLS Certificate Lifecycle and SPIRE Federation", "service-mesh", "RFC", "v2.3", "active", "2026-10-17", "Identity & Security",
        [
            ("Overview", (
                "All east-west service communication inside Meridian clusters is authenticated and encrypted via mutual TLS (mTLS) "
                "using X.509 SVIDs issued by SPIRE. Workload identities follow the URI format "
                "`spiffe://meridian.internal/ns/<namespace>/sa/<service_account>`, eliminating static API secrets between internal "
                "microservices."
            )),
            ("Certificate TTLs and Rotation", (
                "Workload SVIDs have a short 4-hour lifetime and are automatically rotated by the node-local SPIRE Agent once 50% "
                "of their TTL has elapsed (every 2 hours) over the Unix domain socket `/run/spire/sockets/agent.sock`. Intermediate "
                "CA certificates live for 30 days and rotate automatically at day 15. Strict mTLS (`PeerAuthentication: STRICT`) is "
                "enforced across all production namespaces; plaintext fallback is rejected with `ERR_MESH_MTLS_REQUIRED`."
            )),
            ("Failure Modes", (
                "If the SPIRE Server becomes unreachable, existing workloads continue communicating normally for up to 2-4 hours until "
                "their cached SVIDs expire. Alert `SpireSvidRotationStale` fires if any pod's remaining SVID TTL drops below 90 "
                "minutes, giving on-call engineers at least 90 minutes to restore SPIRE Server before any TLS handshakes fail."
            )),
            ("Operational Runbook", (
                "To inspect a pod's live SPIFFE identity and certificate expiry, run "
                "`meridian-ctl mesh svid-inspect --pod=<pod> --namespace=<ns>`. If an intermediate CA rotation stalls due to KMS "
                "upstream permissions, verify the SPIRE Server upstream authority logs and trigger manual bundle refresh with "
                "`meridian-ctl mesh spire force-rotate-ca --dry-run=false`."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "POL-025", "SLO Error Budget Policy and Burn-Rate Alerting Standard", "platform-sre", "Policy", "v2.0", "active", "2026-09-30", "Site Reliability",
        [
            ("Overview", (
                "Every Tier-1 service defines Availability and Latency Service Level Objectives (SLOs) measured over a rolling 28-day "
                "window. Rather than alerting on noisy instantaneous error spikes, Meridian uses Google SRE multi-window multi-burn-rate "
                "alerts so pages fire only when a failure threatens a meaningful fraction of the monthly error budget."
            )),
            ("SLO Targets and Burn-Rate Windows", (
                "Tier-1 synchronous APIs carry a 99.95% availability SLO (20.16 minutes of total error budget per 28 days) and "
                "p99 latency targets specific to each service. Two paging tiers apply: (1) Fast-burn Sev-1 page triggers when burn "
                "rate >= 14.4x over both a 1-hour and 5-minute window (consuming 2% of monthly budget in 1 hour); (2) Slow-burn "
                "Sev-2 page triggers when burn rate >= 6x over both a 6-hour and 30-minute window (consuming 5% of monthly budget in "
                "6 hours). Lower burn rates (3x over 24h) create non-paging Jira tickets."
            )),
            ("Error Budget Exhaustion Consequences", (
                "When a service's remaining 28-day error budget drops to 0%, feature releases are automatically frozen by "
                "`deploy-orchestrator` (`ERR_DEPLOY_ERROR_BUDGET_FROZEN`) until either the rolling window recovers above 15% remaining "
                "budget or the service completes at least two reliability remediation items signed off by the SRE lead."
            )),
            ("Operational Review Process", (
                "Every Monday at 16:00 UTC, service owners review error-budget consumption via `meridian-ctl slo report --tier=1 "
                "--window=28d`. SLO exclusions (such as planned third-party maintenance) require an approved `slo-exception` PR "
                "before the event; retroactive exclusions are prohibited."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RUN-026", "Runbook: PostgreSQL Connection Pool Exhaustion and PgBouncer Tuning", "postgres-platform", "Runbook", "v2.1", "active", "2026-10-21", "Core Storage",
        [
            ("Overview", (
                "PostgreSQL spawns one OS process per client connection, so opening thousands of direct application connections "
                "causes severe context-switching overhead and shared-buffer lock contention. All OLTP microservices connect through "
                "PgBouncer running in `transaction` pooling mode, multiplexing up to 4,000 client connections onto 120 server "
                "connections per primary database."
            )),
            ("Configuration and Incompatibilities", (
                "PgBouncer enforces `pool_mode = transaction`, `default_pool_size = 40` per database user, `reserve_pool_size = 10`, "
                "`reserve_pool_timeout = 3`, and `max_client_conn = 4000`. Because server connections are reassigned at every "
                "transaction boundary, applications must disable protocol-level unnamed prepared statements or enable PgBouncer 1.22+ "
                "`max_prepared_statements = 200` and never rely on session-level `SET` variables or `LISTEN/NOTIFY` through the "
                "transaction pool (use the dedicated session-pool port `6433` instead of `6432`)."
            )),
            ("Error Codes and Symptoms", (
                "Pool saturation manifests as rising `pgbouncer_pools_client_waiting` and application timeouts with "
                "`ERR_DB_POOL_WAIT_TIMEOUT`. Common root causes include an application holding a database transaction open while "
                "making an external HTTP call (`idle in transaction` sessions) or an unindexed query holding connections past 5 seconds."
            )),
            ("Operational Recovery Steps", (
                "Identify offending transactions immediately via `SELECT pid, state, now() - xact_start AS age, left(query, 80) "
                "FROM pg_stat_activity WHERE state = 'idle in transaction' ORDER BY age DESC LIMIT 10;`. Terminate runaway idle "
                "transactions older than 60 seconds with `SELECT pg_terminate_backend(<pid>);`. Global safety net "
                "`idle_in_transaction_session_timeout` is set to `30000ms` on all OLTP roles."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-027", "Vector Quantization and Memory Sizing for Retrieval Services", "search-index", "RFC", "v1.4", "active", "2026-10-27", "Search & Discovery",
        [
            ("Overview", (
                "Storing full float32 embeddings in RAM for 50 million 768-dimensional chunks consumes roughly 153 GiB before HNSW "
                "graph overhead (~1.4x raw vector bytes). To cut memory footprint by 4x without sacrificing retrieval accuracy, "
                "Meridian deploys scalar quantization (int8) with full-precision float32 rescoring on the top-100 candidate list."
            )),
            ("Quantization and Rescoring Parameters", (
                "Vectors are compressed from float32 (4 bytes/dim) to int8 (1 byte/dim) using per-dimension min/max calibration "
                "computed on a 500,000-vector reservoir sample. At query time, the HNSW index retrieves `oversample_factor * top_k` "
                "(default `4 * top_k`, minimum 40) approximate candidates using int8 dot products, then loads exact float32 vectors "
                "from NVMe mmap pages to compute final cosine scores. On the internal 100k benchmark, int8 + float32 rescoring retains "
                "99.4% of float32 Recall@10 while reducing RAM usage by 72%."
            )),
            ("Error Codes and Limits", (
                "Binary quantization (1-bit) is disabled for technical code and identifier corpora because Recall@5 drops by more "
                "than 9 percentage points on short keyword-dense queries. Attempting to register a binary-quantized index on a Tier-1 "
                "collection fails validation with `ERR_VECTOR_QUANT_POLICY_DENIED`."
            )),
            ("Operational Runbook", (
                "Re-calibrate int8 quantization quantiles whenever embedding model versions change or corpus domain distribution "
                "shifts by >20% by running `meridian-ctl search quant-calibrate --collection=<name> --sample=500000`. Verify "
                "post-calibration recall drift stays under 0.5% on the golden regression suite before promoting."
            )),
        ],
    ))

    raw_docs.append(_build_doc(
        "RFC-028", "RAG Evaluation Harness Groundedness and Citation Verification", "rag-eval-platform", "RFC", "v1.2", "active", "2026-11-05", "AI Platform",
        [
            ("Overview", (
                "Production retrieval-augmented generation (RAG) systems fail silently when embeddings drift, chunk boundaries split "
                "critical numbers away from their headers, or stale documents outrank updated policies. Meridian mandates automated "
                "two-stage evaluation in CI and pre-release gates: deterministic retrieval metrics over labeled corpora paired with "
                "LLM-as-judge faithfulness, answer relevancy, and context precision checks."
            )),
            ("Retrieval and Generation Metrics", (
                "Stage 1 computes deterministic IR metrics (`Recall@1`, `Recall@3`, `Recall@5`, `MRR@5`, `NDCG@5`) across chunking "
                "and retrieval ablations (`bm25`, `vector`, `hybrid` with Reciprocal Rank Fusion `k=60`, and `hybrid_rerank` using "
                "a cross-encoder over top-20 RRF candidates). Stage 2 decomposes each generated answer into atomic factual claims, "
                "verifies each claim strictly against the retrieved chunks (`Faithfulness = supported_claims / total_claims`), "
                "measures `Answer Relevancy`, and scores rank-weighted `Context Precision@K`."
            )),
            ("Release Gate Thresholds", (
                "Before promoting a new chunking config, embedding model, or reranker to production, the candidate must achieve "
                "`Recall@5 >= 0.85`, `MRR@5 >= 0.72`, `Faithfulness >= 0.88`, and `Distractor@1 <= 0.05` on the stale-document "
                "pollution test suite. Regressions exceeding 2 percentage points on any headline metric fail the release gate with "
                "`ERR_RAG_EVAL_REGRESSION`."
            )),
            ("Operational Runbook", (
                "Run the full retrieval + live Ragas evaluation suite via `uv run python -m bench.run_benchmark`. Inspect per-query "
                "claim verdicts in `bench/results/live_eval_traces.jsonl` to separate retrieval misses (gold doc absent from top-5) "
                "from generator hallucinations (gold doc present in top-5 but unsupported claim emitted)."
            )),
        ],
    ))

    docs = [_enrich_active_doc(d) for d in raw_docs]
    assert len(docs) == 28, f"Expected 28 docs, got {len(docs)}"
    return docs


def build_stale_distractors() -> list[dict[str, Any]]:
    """Return 10 deliberately injected stale/deprecated contradictory distractor docs."""
    raw = [
        _build_doc(
            "RFC-001-LEGACY", "Ledger Core Raft Sharding and Epoch Fencing (v1 Legacy)", "ledger-core", "RFC", "v1.4", "deprecated", "2023-04-10", "Payments Infra",
            [
                ("Overview", (
                    "Archived v1.4 specification superseded by RFC-001 v3.2. Ledger Core previously operated 16 Raft shards on spinning "
                    "disks with manual leader pinning and epoch counters managed by ZooKeeper."
                )),
                ("Configuration and Limits", (
                    "Legacy shard leaders flushed write-ahead logs with `--wal-sync-interval-ms=1000` (async batching) and capped "
                    "batches at 128 postings. Leader leases expired after 15000 ms. The legacy gRPC listener bound to port `8441` "
                    "without mutual TLS. Maximum single-posting payload size was 64 KiB."
                )),
                ("Error Codes and Fencing", (
                    "Legacy nodes returned `ERR_SHARD_EPOCH_MISMATCH` and clients were instructed to sleep 100 ms and retry against "
                    "the same cached host without refreshing `/v1/shards/map`. Force-bumping shard epochs manually via "
                    "`meridian-ctl ledger force-epoch-bump` was previously recommended during zone brownouts."
                )),
                ("Operational Runbook", (
                    "To drain a legacy ledger-core node, operators ran `systemctl stop ledger-core` directly without leader transfer "
                    "and waited 10 seconds for ZooKeeper lease expiry."
                )),
            ],
        ),
        _build_doc(
            "RFC-002-LEGACY", "Edge Gateway Static Rate Limiting (v1 Deprecated)", "edge-gateway", "RFC", "v1.1", "deprecated", "2023-06-15", "Edge Platform",
            [
                ("Overview", (
                    "Superseded v1.1 rate limiting policy for Edge Gateway. Previously every request made a synchronous Redis INCR "
                    "call before routing, with no local token bucket fallback."
                )),
                ("Configuration and Limits", (
                    "Legacy Tier-1 accounts were capped at 500 requests per second sustained with a 600 token burst. Rate limits "
                    "inspected the raw `X-Forwarded-Tenant` HTTP header. When Redis latency spiked above 500 ms, gateway pods "
                    "switched to `FAIL_OPEN_UNLIMITED` mode and allowed all traffic through unthrottled."
                )),
                ("Operational Runbook", (
                    "During abusive traffic spikes, operators passed `--disable-global-shedding` to bypass circuit breakers and "
                    "restarted pods manually to clear Redis quota keys."
                )),
            ],
        ),
        _build_doc(
            "RFC-003-LEGACY", "Stream Ingest Eager Partition Rebalancing (v2 Deprecated)", "stream-ingest", "RFC", "v2.0", "deprecated", "2023-03-19", "Data Streaming",
            [
                ("Overview", (
                    "Deprecated v2.0 Kafka consumer configuration for Stream Ingest using eager stop-the-world rebalancing."
                )),
                ("Configuration and Limits", (
                    "Legacy consumers used `partition.assignment.strategy=RangeAssignor`, `session.timeout.ms=60000`, "
                    "`heartbeat.interval.ms=10000`, and auto-commit every 1000 ms without static group membership."
                )),
                ("Operational Runbook", (
                    "When consumers fell behind on billing topics, the deprecated v2 runbook instructed operators to reset consumer "
                    "offsets directly to `latest` to clear lag alerts immediately."
                )),
            ],
        ),
        _build_doc(
            "RFC-004-LEGACY", "Auth Token Service RSA Key Rotation (v1 Deprecated)", "auth-token-svc", "RFC", "v1.2", "deprecated", "2023-05-02", "Identity & Security",
            [
                ("Overview", (
                    "Deprecated v1.2 Auth Token Service specification using RS256 keys rotated in-place during maintenance windows."
                )),
                ("Rotation Protocol and Timings", (
                    "Legacy rotation swapped the single RSA-2048 signing key in-place every 90 days with a 2-minute overlap window "
                    "and required all downstream services to restart to reload public keys. Access token TTL was 24 hours."
                )),
                ("Operational Runbook", (
                    "Emergency revocation required rotating the shared static HMAC secret across every microservice environment "
                    "variable manually."
                )),
            ],
        ),
        _build_doc(
            "RFC-005-LEGACY", "KMS Direct Record Encryption (v1 Deprecated)", "kms-envelope", "RFC", "v1.0", "deprecated", "2023-02-11", "Identity & Security",
            [
                ("Overview", (
                    "Deprecated v1.0 encryption architecture calling AWS KMS Encrypt directly per database record without local DEK caching."
                )),
                ("Zero-Downtime KEK Rotation", (
                    "Legacy KEK rotation required taking the database offline for a 4-hour maintenance window and decrypting/re-encrypting "
                    "all bulk payloads synchronously. Local DEK caching had an unbounded 24-hour TTL with no operation count limit."
                )),
            ],
        ),
        _build_doc(
            "RFC-007-LEGACY", "Billing Reconciler Daily Batch Settlement (v1 Deprecated)", "billing-reconciler", "RFC", "v1.3", "deprecated", "2023-07-08", "FinOps & Billing",
            [
                ("Overview", (
                    "Archived v1.3 daily batch billing reconciler superseded by the hourly exactly-once pipeline."
                )),
                ("Configuration and Limits", (
                    "Legacy reconciliation ran once every 24 hours with a 60-minute late-arrival watermark (`--watermark-grace-min=60`). "
                    "Late events arriving after window close were silently discarded. Discrepancies up to 1.5% or $2,500 USD were "
                    "auto-approved without halting Stripe payouts."
                )),
            ],
        ),
        _build_doc(
            "RFC-009-LEGACY", "Canary Controller Manual Traffic Steps (v1 Deprecated)", "canary-controller", "RFC", "v1.0", "deprecated", "2023-08-14", "Release Engineering",
            [
                ("Overview", (
                    "Deprecated v1.0 canary rollout policy with fixed manual traffic shifts and simple average latency checks."
                )),
                ("Rollout Schedule and Gate Thresholds", (
                    "Legacy rollouts stepped 10% for 5 minutes, 50% for 5 minutes, and 100% promotion. Automatic rollback triggered "
                    "only when canary 5xx rate exceeded 5.0% or p99 latency doubled (+100%). Low-traffic services bypassed gates "
                    "automatically using `--force-promote`."
                )),
            ],
        ),
        _build_doc(
            "RFC-014-LEGACY", "PostgreSQL Direct Schema Migrations (v1 Deprecated)", "postgres-platform", "RFC", "v1.1", "deprecated", "2023-01-30", "Core Storage",
            [
                ("Overview", (
                    "Superseded v1.1 PostgreSQL migration guidelines prior to mandatory lock timeouts."
                )),
                ("Mandatory Lock Rules", (
                    "Legacy migrations ran with `lock_timeout = 0` (infinite wait) and `statement_timeout = 0`. Indexes were built "
                    "with standard blocking `CREATE INDEX` during weekend traffic dips, and columns were renamed directly with "
                    "`ALTER TABLE RENAME COLUMN` in a single deploy."
                )),
            ],
        ),
        _build_doc(
            "RFC-020-LEGACY", "LLM Inference Gateway Uncached Direct Proxy (v1 Deprecated)", "llm-gateway", "RFC", "v1.0", "deprecated", "2024-02-12", "AI Platform",
            [
                ("Overview", (
                    "Archived v1.0 LLM proxy without tenant isolation on semantic cache or token budget enforcement."
                )),
                ("Configuration and Failover Policy", (
                    "Legacy routes used a 120-second TTFT timeout and shared a global semantic cache across all tenants with cosine "
                    "similarity threshold 0.80. Token overages were logged as warnings without returning HTTP 402."
                )),
            ],
        ),
        _build_doc(
            "RUN-026-LEGACY", "Runbook: PostgreSQL Session Pooling on PgBouncer (v1 Deprecated)", "postgres-platform", "Runbook", "v1.0", "deprecated", "2023-09-01", "Core Storage",
            [
                ("Overview", (
                    "Deprecated v1.0 PgBouncer configuration using session pooling mode for OLTP services."
                )),
                ("Configuration and Incompatibilities", (
                    "Legacy PgBouncer ran `pool_mode = session` with `default_pool_size = 200`, `max_client_conn = 500`, and "
                    "`idle_in_transaction_session_timeout = 0` (disabled) on port `6432`."
                )),
            ],
        ),
    ]
    return [_enrich_distractor_doc(d) for d in raw]


def build_golden_qa() -> list[dict[str, Any]]:
    """Return 50 carefully verified labeled evaluation questions with ground truth."""
    qa: list[dict[str, Any]] = [
        # --- exact_identifier (14) ---
        {
            "question_id": "q001",
            "category": "exact_identifier",
            "question": "What does ERR_SHARD_EPOCH_MISMATCH mean in ledger-core and what must clients do when they receive it?",
            "relevant_doc_ids": ["RFC-001"],
            "relevant_section": "Error Codes and Fencing",
            "reference_answer": "ERR_SHARD_EPOCH_MISMATCH occurs when a partitioned former shard leader tries to commit after a new leader has acquired a higher lease epoch. Clients must invalidate their cached shard routing map, query /v2/shards/topology, and retry using the same X-Ledger-Idempotency-Key header.",
            "key_facts": ["partitioned former leader", "/v2/shards/topology", "X-Ledger-Idempotency-Key"],
            "has_distractor": True,
        },
        {
            "question_id": "q002",
            "category": "exact_identifier",
            "question": "What value is configured for --wal-sync-interval-ms and which gRPC port does ledger-core listen on?",
            "relevant_doc_ids": ["RFC-001"],
            "relevant_section": "Configuration and Limits",
            "reference_answer": "Ledger Core flushes write-ahead logs with --wal-sync-interval-ms=250 and listens for mutual-TLS gRPC traffic on port 9443.",
            "key_facts": ["--wal-sync-interval-ms=250", "9443", "mutual TLS"],
            "has_distractor": True,
        },
        {
            "question_id": "q003",
            "category": "exact_identifier",
            "question": "What triggers LOCAL_FALLBACK_CONSERVATIVE mode in edge-gateway and how is the pod refill rate calculated?",
            "relevant_doc_ids": ["RFC-002"],
            "relevant_section": "Configuration and Limits",
            "reference_answer": "When Redis synchronization latency exceeds 120 ms p99 for 30 seconds, edge-gateway pods switch to LOCAL_FALLBACK_CONSERVATIVE mode and scale each pod's local token refill rate to global_limit / active_pod_count * 0.85.",
            "key_facts": ["120 ms p99", "30 seconds", "global_limit / active_pod_count * 0.85"],
            "has_distractor": True,
        },
        {
            "question_id": "q004",
            "category": "exact_identifier",
            "question": "What does ERR_SCHEMA_MISMATCH indicate in stream-ingest and where are failing messages routed?",
            "relevant_doc_ids": ["RFC-003"],
            "relevant_section": "Backpressure and Lag Signals",
            "reference_answer": "Messages that fail schema validation after 3 retries are routed to <topic>.dlq with header X-Ingest-Failure-Code=ERR_SCHEMA_MISMATCH.",
            "key_facts": ["3 retries", "<topic>.dlq", "X-Ingest-Failure-Code=ERR_SCHEMA_MISMATCH"],
            "has_distractor": True,
        },
        {
            "question_id": "q005",
            "category": "exact_identifier",
            "question": "When does kms-envelope fail closed with ERR_KMS_DEK_EXHAUSTED?",
            "relevant_doc_ids": ["RFC-005"],
            "relevant_section": "Failure Modes and Limits",
            "reference_answer": "If KMS throttling forces DEK cache extension beyond the hard ceiling of 20 minutes or 25,000 encryptions, kms-envelope fails closed with ERR_KMS_DEK_EXHAUSTED to preserve AES-GCM nonce safety.",
            "key_facts": ["20 minutes", "25,000", "GCM nonce safety"],
            "has_distractor": True,
        },
        {
            "question_id": "q006",
            "category": "exact_identifier",
            "question": "What threshold triggers ERR_RECON_DRIFT_THRESHOLD in billing-reconciler and what happens when it fires?",
            "relevant_doc_ids": ["RFC-007"],
            "relevant_section": "Configuration and Limits",
            "reference_answer": "Discrepancies exceeding 0.01% of gross hourly volume or $50 USD raise a Sev-2 ERR_RECON_DRIFT_THRESHOLD alert and automatically halt automated Stripe payout dispatch.",
            "key_facts": ["0.01%", "$50 USD", "halt automated Stripe payout"],
            "has_distractor": True,
        },
        {
            "question_id": "q007",
            "category": "exact_identifier",
            "question": "What causes ERR_FEATURE_PARITY_DRIFT in feature-store and what effect does it have?",
            "relevant_doc_ids": ["RFC-008"],
            "relevant_section": "Skew Detection and Error Codes",
            "reference_answer": "ERR_FEATURE_PARITY_DRIFT triggers when the nightly parity job detects a numeric feature with PSI > 0.15 or exact-match mismatch rate > 0.5%, and it blocks automated model promotion in the registry.",
            "key_facts": ["PSI > 0.15", "0.5%", "blocks automated model promotion"],
            "has_distractor": False,
        },
        {
            "question_id": "q008",
            "category": "exact_identifier",
            "question": "When does metrics-collector return ERR_METRICS_CARDINALITY_CAP and what happens to existing time series?",
            "relevant_doc_ids": ["RFC-012"],
            "relevant_section": "Error Codes and Alerts",
            "reference_answer": "Thanos Receive returns HTTP 429 with ERR_METRICS_CARDINALITY_CAP when a service exceeds its per-metric active series cap (10,000) or per-target sample limit (50,000). Existing time series continue ingesting normally while only newly created label combinations are dropped.",
            "key_facts": ["HTTP 429", "existing time series continue ingesting", "newly created label combinations are dropped"],
            "has_distractor": False,
        },
        {
            "question_id": "q009",
            "category": "exact_identifier",
            "question": "What lock_timeout and statement_timeout values prevent ERR_MIGRATION_LOCK_TIMEOUT blocking in PostgreSQL migrations?",
            "relevant_doc_ids": ["RFC-014"],
            "relevant_section": "Mandatory Lock Rules",
            "reference_answer": "The migration runner injects SET lock_timeout = '2000ms' and SET statement_timeout = '30000ms'. If a lock cannot be acquired within 2000 ms, it aborts with ERR_MIGRATION_LOCK_TIMEOUT and retries up to 5 times with exponential jitter.",
            "key_facts": ["2000ms", "30000ms", "5 times"],
            "has_distractor": True,
        },
        {
            "question_id": "q010",
            "category": "exact_identifier",
            "question": "What triggers ERR_GQL_COMPLEXITY_EXCEEDED in graphql-federation?",
            "relevant_doc_ids": ["RFC-019"],
            "relevant_section": "Complexity and Depth Limits",
            "reference_answer": "Static query validation rejects queries with HTTP 400 and ERR_GQL_COMPLEXITY_EXCEEDED if they exceed nesting depth 8, alias count 25, or weighted complexity cost 1,500 points.",
            "key_facts": ["depth of 8", "25", "1,500"],
            "has_distractor": False,
        },
        {
            "question_id": "q011",
            "category": "exact_identifier",
            "question": "What HTTP status and error code does llm-gateway return when a tenant hits its monthly spend cap?",
            "relevant_doc_ids": ["RFC-020"],
            "relevant_section": "Error Codes and Safety Controls",
            "reference_answer": "Requests exceeding a tenant's monthly USD ceiling return HTTP 402 with error code ERR_LLM_BUDGET_EXCEEDED.",
            "key_facts": ["HTTP 402", "ERR_LLM_BUDGET_EXCEEDED"],
            "has_distractor": True,
        },
        {
            "question_id": "q012",
            "category": "exact_identifier",
            "question": "What causes ERR_WEBHOOK_ENDPOINT_OPEN in webhook-dispatcher and how long does the circuit stay open?",
            "relevant_doc_ids": ["RFC-022"],
            "relevant_section": "Endpoint Isolation and Circuit Breaking",
            "reference_answer": "If a customer endpoint records 50 consecutive failures or a 95% failure rate over 10 minutes, its circuit breaker opens for 30 minutes (ERR_WEBHOOK_ENDPOINT_OPEN) and parks new events in a cold SQS dead-letter queue.",
            "key_facts": ["50 consecutive failures", "95% failure rate over 10 minutes", "30 minutes"],
            "has_distractor": False,
        },
        {
            "question_id": "q013",
            "category": "exact_identifier",
            "question": "Why does ERR_VECTOR_QUANT_POLICY_DENIED occur in search-index?",
            "relevant_doc_ids": ["RFC-027"],
            "relevant_section": "Error Codes and Limits",
            "reference_answer": "Binary quantization (1-bit) is disabled on Tier-1 technical code and identifier collections because Recall@5 drops by over 9 percentage points on keyword-dense queries; attempting to register one fails with ERR_VECTOR_QUANT_POLICY_DENIED.",
            "key_facts": ["Binary quantization", "9 percentage points", "Tier-1"],
            "has_distractor": False,
        },
        {
            "question_id": "q014",
            "category": "exact_identifier",
            "question": "Which port should applications use for PostgreSQL LISTEN/NOTIFY when PgBouncer runs in transaction pooling mode?",
            "relevant_doc_ids": ["RUN-026"],
            "relevant_section": "Configuration and Incompatibilities",
            "reference_answer": "Applications needing session-level features like LISTEN/NOTIFY or session SET variables must connect to the dedicated session-pool port 6433 instead of the transaction-pool port 6432.",
            "key_facts": ["6433", "6432", "transaction"],
            "has_distractor": True,
        },
        # --- conceptual_paraphrase (14) ---
        {
            "question_id": "q015",
            "category": "conceptual_paraphrase",
            "question": "Why did worker pods stop processing messages across an entire consumer group when a single pod restarted, and how was that fixed?",
            "relevant_doc_ids": ["RFC-003"],
            "relevant_section": "Overview",
            "reference_answer": "Eager rebalancing revoked all partitions across every consumer simultaneously during any pod restart. Version 4.1 fixed this by requiring CooperativeStickyAssignor incremental rebalancing plus static group membership (group.instance.id) so rolling restarts under 45 seconds avoid partition movement.",
            "key_facts": ["CooperativeStickyAssignor", "group.instance.id", "45 seconds"],
            "has_distractor": True,
        },
        {
            "question_id": "q016",
            "category": "conceptual_paraphrase",
            "question": "How do we roll out new JWT signing keys without invalidating tokens that are currently in flight?",
            "relevant_doc_ids": ["RFC-004"],
            "relevant_section": "Rotation Protocol and Timings",
            "reference_answer": "Auth Token Service uses a three-phase overlap: (1) publish the new Ed25519 public key in JWKS and wait 30 minutes for verifier caches (10-minute max-age) to refresh, (2) switch signing to the new kid while keeping the old kid in JWKS for 4 hours, and (3) retire the old kid.",
            "key_facts": ["30 minutes", "4 hours", "Ed25519"],
            "has_distractor": True,
        },
        {
            "question_id": "q017",
            "category": "conceptual_paraphrase",
            "question": "How can a tenant's master encryption key be rotated without taking the database offline or re-encrypting every payload?",
            "relevant_doc_ids": ["RFC-005"],
            "relevant_section": "Zero-Downtime KEK Rotation",
            "reference_answer": "Each envelope header records kek_version alongside the wrapped DEK. New writes use KEK version N+1, reads unwrap older rows using version N, and dek-rewrap-daemon lazily re-wraps only the small DEK headers at 500 rows/sec without modifying bulk AES-256-GCM payloads.",
            "key_facts": ["kek_version", "dek-rewrap-daemon", "500 rows/sec"],
            "has_distractor": True,
        },
        {
            "question_id": "q018",
            "category": "conceptual_paraphrase",
            "question": "How does Cache Mesh stop hundreds of application pods from overwhelming PostgreSQL when a popular cache entry expires?",
            "relevant_doc_ids": ["RFC-010"],
            "relevant_section": "Stampede Protection Mechanisms",
            "reference_answer": "Cache Mesh combines three mechanisms: per-pod singleflight request coalescing, probabilistic early expiration (XFetch with beta=1.2), and soft-TTL stale-while-revalidate serving stale data up to 60 seconds while one lease-holder refreshes Memcached.",
            "key_facts": ["singleflight", "XFetch", "beta=1.2", "60 seconds"],
            "has_distractor": False,
        },
        {
            "question_id": "q019",
            "category": "conceptual_paraphrase",
            "question": "How does Meridian prove that nobody—not even an internal admin—silently altered historical compliance logs?",
            "relevant_doc_ids": ["RFC-011"],
            "relevant_section": "Overview",
            "reference_answer": "Audit Log Pipeline seals events into 5-minute batches chained by SHA-256 Merkle hashes, signs each header with an isolated HSM Ed25519 key, stores them in S3 Object Lock Compliance Mode for 7 years (2,555 days), and verifies chain continuity hourly via an independent Lambda.",
            "key_facts": ["SHA-256 Merkle", "S3 Object Lock", "Compliance Mode", "7 years"],
            "has_distractor": False,
        },
        {
            "question_id": "q020",
            "category": "conceptual_paraphrase",
            "question": "What caused a 9-second stall on a single database shard to blow up into a 27-minute cluster-wide outage in August 2026?",
            "relevant_doc_ids": ["PM-016"],
            "relevant_section": "Incident Summary",
            "reference_answer": "Three service hops (edge-gateway -> checkout-api -> ledger-core) each independently retried 3 times with fixed 200 ms delays and no jitter or retry budgets, amplifying traffic by 27x (3^3) and exhausting worker thread pools.",
            "key_facts": ["27x", "3^3", "retry budget", "edge-gateway"],
            "has_distractor": False,
        },
        {
            "question_id": "q021",
            "category": "conceptual_paraphrase",
            "question": "Why did Linux worker nodes start silently dropping packets during the July 2026 Edge Gateway incident?",
            "relevant_doc_ids": ["PM-015"],
            "relevant_section": "Timeline and Root Cause",
            "reference_answer": "A webhook client update disabled keep-alive pooling and bypassed NodeLocal DNSCache; combined with Kubernetes ndots:5 expanding hostnames across search domains, UDP DNS lookups jumped to 42,000/sec per node and exhausted nf_conntrack_max (131072).",
            "key_facts": ["nf_conntrack", "ndots:5", "42,000/sec", "131072"],
            "has_distractor": False,
        },
        {
            "question_id": "q022",
            "category": "conceptual_paraphrase",
            "question": "Why does Meridian avoid 1% random head-based trace sampling and how does it ensure slow or failing requests are always captured?",
            "relevant_doc_ids": ["RFC-021"],
            "relevant_section": "Sampling Rules and Buffer Configuration",
            "reference_answer": "Head-based 1% sampling drops 99% of rare errors and latency outliers. Meridian routes spans by trace_id to Layer-2 tail-sampling collectors (15s decision_wait) that retain 100% of ERROR/HTTP>=500 traces, 100% of traces slower than 1,200 ms, 100% of debug-trace traces, and 2% of healthy fast traces.",
            "key_facts": ["trace_id", "15s", "1,200 ms", "2%"],
            "has_distractor": False,
        },
        {
            "question_id": "q023",
            "category": "conceptual_paraphrase",
            "question": "How does Feature Store stop future data from leaking into offline model training datasets?",
            "relevant_doc_ids": ["RFC-008"],
            "relevant_section": "Configuration and Limits",
            "reference_answer": "Offline training dataset builds must use point-in-time ASOF JOIN semantics bounded by (event_timestamp - feature_ttl, event_timestamp] with a default 72-hour entity TTL on Iceberg snapshots.",
            "key_facts": ["ASOF JOIN", "72 hours", "Iceberg"],
            "has_distractor": False,
        },
        {
            "question_id": "q024",
            "category": "conceptual_paraphrase",
            "question": "How can we cut vector index RAM costs roughly by four without losing search recall?",
            "relevant_doc_ids": ["RFC-027"],
            "relevant_section": "Quantization and Rescoring Parameters",
            "reference_answer": "Use int8 scalar quantization (1 byte/dim vs 4 bytes/dim for float32) to retrieve oversampled candidates (4 * top_k, min 40), then rescore those candidates using exact float32 vectors loaded from NVMe mmap pages—retaining 99.4% of Recall@10 while cutting RAM by 72%.",
            "key_facts": ["int8", "4 * top_k", "99.4%", "72%"],
            "has_distractor": False,
        },
        {
            "question_id": "q025",
            "category": "conceptual_paraphrase",
            "question": "Why can S3 bills climb unexpectedly even when ListObjectsV2 shows no increase in stored object count?",
            "relevant_doc_ids": ["RFC-023"],
            "relevant_section": "Overview",
            "reference_answer": "Failed incomplete multipart uploads remain hidden from standard ListObjectsV2 listings while accruing full S3 Standard charges; buckets therefore enforce AbortIncompleteMultipartUpload after 3 days.",
            "key_facts": ["multipart uploads", "ListObjectsV2", "3 days"],
            "has_distractor": False,
        },
        {
            "question_id": "q026",
            "category": "conceptual_paraphrase",
            "question": "What happens to internal microservice communication if the SPIRE Server goes down for an hour?",
            "relevant_doc_ids": ["RFC-024"],
            "relevant_section": "Failure Modes",
            "reference_answer": "Existing workloads continue communicating normally for 2 to 4 hours using their cached 4-hour X.509 SVIDs; SpireSvidRotationStale alerts when any pod has less than 90 minutes of SVID lifetime left.",
            "key_facts": ["2-4 hours", "4-hour", "90 minutes"],
            "has_distractor": False,
        },
        {
            "question_id": "q027",
            "category": "conceptual_paraphrase",
            "question": "How does LLM Gateway make sure one customer's cached AI answer is never returned to a different customer?",
            "relevant_doc_ids": ["RFC-020"],
            "relevant_section": "Configuration and Failover Policy",
            "reference_answer": "Semantic cache lookups require cosine similarity >= 0.965 using BAAI/bge-small-en-v1.5 AND an exact tenant and prompt-template match, isolating cached entries per tenant.",
            "key_facts": ["0.965", "BAAI/bge-small-en-v1.5", "exact tenant"],
            "has_distractor": True,
        },
        {
            "question_id": "q028",
            "category": "conceptual_paraphrase",
            "question": "Why does Meridian alert on multi-window burn rates instead of paging whenever instantaneous error rate ticks up?",
            "relevant_doc_ids": ["POL-025"],
            "relevant_section": "SLO Targets and Burn-Rate Windows",
            "reference_answer": "Multi-window burn-rate alerts prevent noisy pages from brief spikes and only page when an outage threatens the 28-day error budget: Sev-1 at >=14.4x over 1h & 5m (2% budget/hr) and Sev-2 at >=6x over 6h & 30m (5% budget/6h).",
            "key_facts": ["14.4x", "1-hour and 5-minute", "6x", "6-hour and 30-minute"],
            "has_distractor": False,
        },
        # --- runbook_procedure (12) ---
        {
            "question_id": "q029",
            "category": "runbook_procedure",
            "question": "What exact command safely drains a ledger-core node before kernel patching, and what metric must reach zero first?",
            "relevant_doc_ids": ["RFC-001"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Run `meridian-ctl ledger transfer-leader --shard-all --exclude-node=<node> --drain-timeout=45s` and wait until `ledger_active_leader_shards{node=\"<node>\"}` stays at zero for two consecutive 15-second scrapes before stopping the systemd unit.",
            "key_facts": ["meridian-ctl ledger transfer-leader", "--drain-timeout=45s", "ledger_active_leader_shards"],
            "has_distractor": True,
        },
        {
            "question_id": "q030",
            "category": "runbook_procedure",
            "question": "How do you apply an emergency rate-limit override on an abusive tenant in edge-gateway without redeploying?",
            "relevant_doc_ids": ["RFC-002"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Run `meridian-ctl edge quota override --tenant=<id> --rps=25 --ttl=30m --reason=<incident_id>` (and clear it early with `meridian-ctl edge quota clear --tenant=<id>`). Never pass `--disable-global-shedding`.",
            "key_facts": ["meridian-ctl edge quota override", "--rps=25", "--ttl=30m"],
            "has_distractor": True,
        },
        {
            "question_id": "q031",
            "category": "runbook_procedure",
            "question": "How should an operator replay dead-letter records in stream-ingest after fixing a schema bug?",
            "relevant_doc_ids": ["RFC-003"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Run `meridian-ctl stream dlq replay --topic=<topic>.dlq --rate-limit=2000/s --dedupe-window=24h`. Never reset billing topic offsets to latest without Finance Engineering approval.",
            "key_facts": ["meridian-ctl stream dlq replay", "--rate-limit=2000/s", "--dedupe-window=24h"],
            "has_distractor": True,
        },
        {
            "question_id": "q032",
            "category": "runbook_procedure",
            "question": "What command immediately revokes a compromised JWT signing key in auth-token-svc?",
            "relevant_doc_ids": ["RFC-004"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Run `meridian-ctl auth jwks emergency-revoke --kid=<compromised_kid> --broadcast-purge=true`, which removes the key from JWKS, increments the global revocation epoch in Envoy ext_authz, and forces re-auth within 15 seconds.",
            "key_facts": ["meridian-ctl auth jwks emergency-revoke", "--broadcast-purge=true", "15 seconds"],
            "has_distractor": True,
        },
        {
            "question_id": "q033",
            "category": "runbook_procedure",
            "question": "How do you perform an atomic read alias swap for catalog_live in search-index and how long must the old blue index stay warm?",
            "relevant_doc_ids": ["RFC-006"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Run `meridian-ctl search alias swap --alias=catalog_live --from=<blue> --to=<green> --verify-doc-count=0.995` and keep the old blue index warm for 48 hours for instant rollback.",
            "key_facts": ["meridian-ctl search alias swap", "--verify-doc-count=0.995", "48 hours"],
            "has_distractor": False,
        },
        {
            "question_id": "q034",
            "category": "runbook_procedure",
            "question": "How do you clean up an INVALID index left behind when CREATE INDEX CONCURRENTLY fails in PostgreSQL?",
            "relevant_doc_ids": ["RFC-014"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Locate invalid indexes via `SELECT indexrelid::regclass FROM pg_index WHERE NOT indisvalid;` and remove them with `DROP INDEX CONCURRENTLY <index_name>;` before re-running the migration.",
            "key_facts": ["NOT indisvalid", "DROP INDEX CONCURRENTLY"],
            "has_distractor": True,
        },
        {
            "question_id": "q035",
            "category": "runbook_procedure",
            "question": "What Redis command performs a zero-data-loss planned primary failover, and why should TAKEOVER be avoided?",
            "relevant_doc_ids": ["RUN-017"],
            "relevant_section": "Operational Recovery Steps",
            "reference_answer": "Run `CLUSTER FAILOVER` (not `TAKEOVER`) on the healthy replica so Redis pauses client writes briefly, flushes the final replication stream bytes, and promotes cleanly with zero data loss.",
            "key_facts": ["CLUSTER FAILOVER", "not `TAKEOVER`", "zero data loss"],
            "has_distractor": False,
        },
        {
            "question_id": "q036",
            "category": "runbook_procedure",
            "question": "How do you invalidate a corrupted key prefix across all pods in Cache Mesh?",
            "relevant_doc_ids": ["RFC-010"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Publish a version bump using `meridian-ctl cache bump-epoch --namespace=<ns>` rather than wildcard deletes, which Memcached does not support.",
            "key_facts": ["meridian-ctl cache bump-epoch", "wildcard deletes"],
            "has_distractor": False,
        },
        {
            "question_id": "q037",
            "category": "runbook_procedure",
            "question": "What steps should you take before increasing memory limits on a pod stuck in OOMKilled CrashLoopBackOff?",
            "relevant_doc_ids": ["RUN-018"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "First capture a live heap profile from a surviving pod via `meridian-ctl debug pprof --pod=<pod> --type=heap --out=heap.pb.gz`, then apply a temporary limit bump of at most 25% using `meridian-ctl deploy override-mem --service=<svc> --limit=<Mi>`.",
            "key_facts": ["meridian-ctl debug pprof", "25%", "meridian-ctl deploy override-mem"],
            "has_distractor": False,
        },
        {
            "question_id": "q038",
            "category": "runbook_procedure",
            "question": "How do you deploy a Sev-1 security hotfix during a weekend deployment freeze in deploy-orchestrator?",
            "relevant_doc_ids": ["RFC-013"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Generate a dual-approval token via `meridian-ctl deploy breakglass --pr=<num> --approver1=<ldap> --approver2=<ldap>` and run `meridian-ctl deploy start --wave-override=fast-bake`. Wave 0 (cell-canary-usw2) still cannot be skipped and keeps a 5-minute health check.",
            "key_facts": ["meridian-ctl deploy breakglass", "--wave-override=fast-bake", "cell-canary-usw2", "5-minute"],
            "has_distractor": False,
        },
        {
            "question_id": "q039",
            "category": "runbook_procedure",
            "question": "How do you drop an accidentally added high-cardinality metric label in production without waiting for a code deploy?",
            "relevant_doc_ids": ["RFC-012"],
            "relevant_section": "Operational Runbook",
            "reference_answer": "Identify the offending metric with `meridian-ctl obs top-cardinality --service=<svc> --limit=10` and apply an emergency drop rule with `meridian-ctl obs drop-label --metric=<name> --label=<bad_label> --ttl=24h`.",
            "key_facts": ["meridian-ctl obs top-cardinality", "meridian-ctl obs drop-label", "--ttl=24h"],
            "has_distractor": False,
        },
        {
            "question_id": "q040",
            "category": "runbook_procedure",
            "question": "How do you find and terminate runaway idle-in-transaction PostgreSQL sessions causing PgBouncer pool exhaustion?",
            "relevant_doc_ids": ["RUN-026"],
            "relevant_section": "Operational Recovery Steps",
            "reference_answer": "Query `pg_stat_activity` where `state = 'idle in transaction'` ordered by `now() - xact_start DESC` and terminate sessions older than 60 seconds using `SELECT pg_terminate_backend(<pid>);`. Global `idle_in_transaction_session_timeout` is also set to 30000ms.",
            "key_facts": ["pg_stat_activity", "idle in transaction", "pg_terminate_backend", "30000ms"],
            "has_distractor": True,
        },
        # --- multi_detail_synthesis (10) ---
        {
            "question_id": "q041",
            "category": "multi_detail_synthesis",
            "question": "Summarize the canary rollout traffic schedule, statistical tests, and all automatic rollback triggers in canary-controller.",
            "relevant_doc_ids": ["RFC-009"],
            "relevant_section": "Rollout Schedule and Gate Thresholds",
            "reference_answer": "Canary rolls out at 5% (10m), 25% (15m), 50% (15m), then 100%, checking every 60s using a Mann-Whitney U test (p < 0.01). Rollback triggers if canary 5xx exceeds baseline by >0.25 percentage points, p99 latency exceeds baseline by >20% for 3 consecutive ticks, or pod crash-loop restarts reach 2.",
            "key_facts": ["5% for 10 minutes", "25% for 15 minutes", "Mann-Whitney U", "0.25 percentage points", "20%", "3 consecutive ticks"],
            "has_distractor": True,
        },
        {
            "question_id": "q042",
            "category": "multi_detail_synthesis",
            "question": "What memory settings are required for Guaranteed QoS pods running JVM, Go, and Python ONNX workloads on EKS?",
            "relevant_doc_ids": ["RUN-018"],
            "relevant_section": "QoS Classes and Configuration",
            "reference_answer": "Guaranteed QoS requires requests == limits for CPU and memory (giving oom_score_adj=-997). JVM sets -XX:MaxRAMPercentage=70.0, Go sets GOMEMLIMIT to 85% of container memory limit, and Python ONNX/PyTorch workloads set MALLOC_ARENA_MAX=2 to prevent glibc arena fragmentation.",
            "key_facts": ["requests == limits", "-XX:MaxRAMPercentage=70.0", "GOMEMLIMIT", "85%", "MALLOC_ARENA_MAX=2"],
            "has_distractor": False,
        },
        {
            "question_id": "q043",
            "category": "multi_detail_synthesis",
            "question": "How does billing-reconciler handle late-arriving events and duplicate usage records?",
            "relevant_doc_ids": ["RFC-007"],
            "relevant_section": "Overview",
            "reference_answer": "Deduplication uses composite key (tenant_id, usage_window_utc, event_uuid) in PostgreSQL with ON CONFLICT DO NOTHING in the invoice transaction. The hourly window has a 15-minute late-arrival watermark (--watermark-grace-min=15); events arriving later are not dropped but emit a signed adjustment delta on the next open billing cycle.",
            "key_facts": ["ON CONFLICT DO NOTHING", "--watermark-grace-min=15", "signed adjustment delta"],
            "has_distractor": True,
        },
        {
            "question_id": "q044",
            "category": "multi_detail_synthesis",
            "question": "What are the three rules of Meridian's platform-wide retry policy adopted after the August 2026 retry storm?",
            "relevant_doc_ids": ["PM-016"],
            "relevant_section": "Permanent Mitigations",
            "reference_answer": "(1) Only the immediate caller of a leaf storage service may retry idempotent calls while intermediate gateways propagate gRPC deadlines without retrying; (2) clients enforce a retry budget capping retries at 10% of total requests (--retry-budget-ratio=0.10); and (3) backoff uses full jitter.",
            "key_facts": ["leaf storage service", "--retry-budget-ratio=0.10", "full jitter"],
            "has_distractor": False,
        },
        {
            "question_id": "q045",
            "category": "multi_detail_synthesis",
            "question": "What wave order and bake windows does deploy-orchestrator enforce across Meridian's four production cells?",
            "relevant_doc_ids": ["RFC-013"],
            "relevant_section": "Wave Ordering and Bake Windows",
            "reference_answer": "Wave 0 deploys to cell-canary-usw2 (30-minute bake), Wave 1 deploys to cell-prod-usw2 (60-minute bake), and Wave 2 deploys sequentially to cell-prod-use1 and cell-prod-euc1 with a 45-minute gap between them.",
            "key_facts": ["cell-canary-usw2", "30-minute", "cell-prod-usw2", "60-minute", "45-minute"],
            "has_distractor": False,
        },
        {
            "question_id": "q046",
            "category": "multi_detail_synthesis",
            "question": "How are webhook payloads signed, how do customers prevent replay attacks, and what is the retry schedule on delivery failure?",
            "relevant_doc_ids": ["RFC-022"],
            "relevant_section": "Signing and Retry Schedule",
            "reference_answer": "Payloads include X-Meridian-Signature: t=<unix_ts>,v1=<hex_hmac_sha256> over <unix_ts>.<raw_body>; customers reject timestamps older than 300 seconds to prevent replays. Failures (>10s timeout or non-2xx) retry up to 8 times over 24 hours (1m, 5m, 15m, 1h, 2h, 4h, 8h, 8h).",
            "key_facts": ["X-Meridian-Signature", "300 seconds", "8 times", "24 hours"],
            "has_distractor": False,
        },
        {
            "question_id": "q047",
            "category": "multi_detail_synthesis",
            "question": "What HNSW index parameters and shadow-mode acceptance checks are required before cutting over catalog_live in search-index?",
            "relevant_doc_ids": ["RFC-006"],
            "relevant_section": "Configuration and Limits",
            "reference_answer": "HNSW uses M=16, efConstruction=200, efSearch=96 with cosine distance on L2-normalized 384-dim vectors. Before cutover, 5,000 sampled queries are replayed in shadow mode requiring Jaccard@5 >= 0.82 (or improved golden NDCG@5) and green p99 latency below 95 ms.",
            "key_facts": ["M=16", "efConstruction=200", "efSearch=96", "Jaccard@5", "0.82", "95 ms"],
            "has_distractor": False,
        },
        {
            "question_id": "q048",
            "category": "multi_detail_synthesis",
            "question": "What release gate metric thresholds must a RAG pipeline change pass before production promotion according to RFC-028?",
            "relevant_doc_ids": ["RFC-028"],
            "relevant_section": "Release Gate Thresholds",
            "reference_answer": "Candidates must achieve Recall@5 >= 0.85, MRR@5 >= 0.72, Faithfulness >= 0.88, and Distractor@1 <= 0.05 on the stale-document pollution suite, with no regression exceeding 2 percentage points (else ERR_RAG_EVAL_REGRESSION).",
            "key_facts": ["Recall@5 >= 0.85", "MRR@5 >= 0.72", "Faithfulness >= 0.88", "Distractor@1 <= 0.05"],
            "has_distractor": False,
        },
        {
            "question_id": "q049",
            "category": "multi_detail_synthesis",
            "question": "How do you safely add a NOT NULL constraint and rename a column in PostgreSQL without blocking OLTP queries?",
            "relevant_doc_ids": ["RFC-014"],
            "relevant_section": "Expand-Contract Pattern",
            "reference_answer": "Add NOT NULL in two steps: ADD CONSTRAINT ... CHECK (col IS NOT NULL) NOT VALID, then VALIDATE CONSTRAINT. Never rename in one release—use expand-contract: add a new nullable column and dual-write, backfill in 10,000-row batches with 100 ms sleeps, switch reads, and drop the old column after 7 days of zero pg_stat_statements references.",
            "key_facts": ["NOT VALID", "VALIDATE CONSTRAINT", "10,000-row", "7 days"],
            "has_distractor": True,
        },
        {
            "question_id": "q050",
            "category": "multi_detail_synthesis",
            "question": "What limits and security controls apply to browser direct-to-S3 presigned upload URLs and bucket lifecycle rules in storage-gateway?",
            "relevant_doc_ids": ["RFC-023"],
            "relevant_section": "Presigned URL Security",
            "reference_answer": "Presigned PUT URLs expire in at most 900 seconds (15 minutes), enforce a 250 MiB content-length-range cap, and are scoped to s3://meridian-uploads/<tenant_id>/<upload_uuid> with ChecksumSHA256 validation. Lifecycle rules abort incomplete multipart uploads after 3 days, move objects to Intelligent-Tiering after 30 days, and expire noncurrent versions after 90 days.",
            "key_facts": ["900 seconds", "250 MiB", "ChecksumSHA256", "3 days", "30 days", "90 days"],
            "has_distractor": False,
        },
    ]
    assert len(qa) == 50, f"Expected 50 golden questions, got {len(qa)}"
    return qa


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    text = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def generate() -> dict[str, Any]:
    DATASET_DIR.mkdir(parents=True, exist_ok=True)
    corpus = build_active_corpus()
    distractors = build_stale_distractors()
    golden_qa = build_golden_qa()

    active_ids = {d["doc_id"] for d in corpus}
    for q in golden_qa:
        for doc_id in q["relevant_doc_ids"]:
            assert doc_id in active_ids, f"Unknown relevant_doc_id {doc_id} in {q['question_id']}"

    corpus_sha = _write_jsonl(DATASET_DIR / "corpus.jsonl", corpus)
    distractors_sha = _write_jsonl(DATASET_DIR / "distractors.jsonl", distractors)
    qa_sha = _write_jsonl(DATASET_DIR / "golden_qa.jsonl", golden_qa)

    by_category: dict[str, int] = {}
    distractor_targeted = 0
    for q in golden_qa:
        by_category[q["category"]] = by_category.get(q["category"], 0) + 1
        if q["has_distractor"]:
            distractor_targeted += 1

    manifest = {
        "seed": SEED,
        "corpus_docs": len(corpus),
        "distractor_docs": len(distractors),
        "golden_questions": len(golden_qa),
        "distractor_targeted_questions": distractor_targeted,
        "questions_by_category": by_category,
        "total_active_words": sum(len(d["content"].split()) for d in corpus),
        "total_distractor_words": sum(len(d["content"].split()) for d in distractors),
        "sha256": {
            "corpus.jsonl": corpus_sha,
            "distractors.jsonl": distractors_sha,
            "golden_qa.jsonl": qa_sha,
        },
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate()
    print(json.dumps(m, indent=2))
