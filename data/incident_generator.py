import json
from pathlib import Path
from src.config import INCIDENT_DATA_PATH

SYSTEM_PROMPT = (
    "You are an incident-response engineering assistant helping an SRE debug a "
    "payment-ledger outage. Answer directly using exact identifiers from the logs "
    "(such as partition names, batch IDs, merchant codes, or error signatures). "
    "Keep answers concise and factual."
)

PINNED_FACTS = [
    "Active incident ticket: SEV2-9041 (Payment Ledger Write Amplification).",
    "Authorized maintenance change window: CW-6208 (06:00–10:00 UTC).",
]

# 31 planted ground-truth facts embedded at specific turns across the 100-turn incident
PLANTED_FACTS: dict[int, dict[str, str]] = {
    3: {"key": "primary_region", "value": "eu-west-2a", "question": "Which primary availability zone first reported elevated lock wait times?", "topic": "availability zone primary_region lock wait"},
    6: {"key": "gateway_version", "value": "gw-v4.18.3", "question": "What gateway release tag was running when alerts triggered?", "topic": "gateway_version release tag running"},
    9: {"key": "merchant_id", "value": "MRC-77410", "question": "Which merchant ID experienced the initial webhook retry storm?", "topic": "merchant_id webhook retry storm"},
    12: {"key": "ledger_table", "value": "settlement_entries_q4", "question": "Which database table had the unindexed status scan?", "topic": "ledger_table database table unindexed scan"},
    15: {"key": "incident_commander", "value": "Maya Lin", "question": "Who took over as Incident Commander at 07:15 UTC?", "topic": "incident_commander took over"},
    18: {"key": "redis_cluster", "value": "cache-prod-04", "question": "Which Redis cluster hit 98% memory eviction?", "topic": "redis_cluster memory eviction"},
    21: {"key": "canary_node", "value": "worker-canary-09", "question": "Which canary worker node isolated the serialization bug?", "topic": "canary_node serialization bug"},
    24: {"key": "deadlock_code", "value": "ERR_PG_40P01", "question": "What exact Postgres error code appeared during batch reconciliation?", "topic": "deadlock_code Postgres error batch reconciliation"},
    27: {"key": "kafka_topic", "value": "payments.settled.v3", "question": "Which Kafka topic accumulated a 420k consumer lag?", "topic": "kafka_topic consumer lag"},
    30: {"key": "rate_limiter_rule", "value": "RL-STRICT-88", "question": "Which rate-limiter rule throttled burst retries?", "topic": "rate_limiter_rule throttled burst"},
    33: {"key": "failing_batch_id", "value": "SB-88858", "question": "What was the batch ID of the stalled settlement run?", "topic": "failing_batch_id stalled settlement"},
    36: {"key": "db_replica", "value": "pg-read-replica-07", "question": "Which read replica fell 190 seconds behind primary?", "topic": "db_replica read replica fell behind"},
    39: {"key": "tls_cert_serial", "value": "CERT-9921B", "question": "Which internal TLS certificate serial expired on the auth proxy?", "topic": "tls_cert_serial expired auth proxy"},
    42: {"key": "rollback_commit", "value": "9f3c21a", "question": "What git commit SHA was used for the worker hotfix rollback?", "topic": "rollback_commit git commit SHA hotfix"},
    45: {"key": "queue_dlq", "value": "dlq-payout-urgent", "question": "Which dead-letter queue captured the failed payout events?", "topic": "queue_dlq dead-letter queue payout"},
    48: {"key": "load_balancer", "value": "alb-core-ingress-2", "question": "Which load balancer returned HTTP 502 spikes?", "topic": "load_balancer HTTP 502 spikes"},
    51: {"key": "feature_flag", "value": "ff_async_idempotency", "question": "Which feature flag was toggled off to stabilize write throughput?", "topic": "feature_flag toggled off write throughput"},
    54: {"key": "snapshot_id", "value": "snap-20261205-0812", "question": "What snapshot ID was taken before running the index migration?", "topic": "snapshot_id taken before index migration"},
    57: {"key": "upstream_bank", "value": "ClearRail-UK", "question": "Which upstream clearing partner reported duplicate settlement ACKs?", "topic": "upstream_bank clearing partner duplicate ACKs"},
    60: {"key": "cron_job", "value": "reconcile_hourly_v2", "question": "Which scheduled cron job was paused during mitigation?", "topic": "cron_job scheduled paused mitigation"},
    63: {"key": "memory_leak_pod", "value": "billing-worker-6f8d", "question": "Which Kubernetes pod was OOMKilled repeatedly?", "topic": "memory_leak_pod Kubernetes pod OOMKilled"},
    66: {"key": "audit_bucket", "value": "s3://prod-ledger-forensics", "question": "Which S3 bucket stored the exported WAL diagnostics?", "topic": "audit_bucket exported WAL diagnostics"},
    69: {"key": "timeout_ms", "value": "4500ms", "question": "What RPC timeout threshold was applied to the settlement client?", "topic": "timeout_ms RPC timeout threshold"},
    72: {"key": "hot_tenant", "value": "TENANT-APEX-12", "question": "Which tenant generated 61% of the burst lock contention?", "topic": "hot_tenant burst lock contention"},
    75: {"key": "grafana_board", "value": "DB-LOCK-HEATMAP-03", "question": "Which Grafana dashboard confirmed the lock-wait drop?", "topic": "grafana_board confirmed lock-wait drop"},
    78: {"key": "backup_region", "value": "eu-central-1b", "question": "Which failover region absorbed read traffic during reindexing?", "topic": "backup_region failover region absorbed read"},
    80: {"key": "kernel_param", "value": "net.core.somaxconn=4096", "question": "Which sysctl network parameter was tuned on the ingress nodes?", "topic": "kernel_param sysctl network parameter"},
    82: {"key": "blame_partition", "value": "shard-19", "question": "Which partition ended up carrying the blame?", "topic": "partition ended up carrying the blame primary_suspect_partition"},
    85: {"key": "drain_script", "value": "replay_dlq_safe.py", "question": "Which recovery script was executed to drain the dead-letter queue?", "topic": "drain_script recovery script dead-letter queue"},
    88: {"key": "checksum_hash", "value": "sha256:44b8e90c", "question": "What checksum hash verified the repaired ledger balance?", "topic": "checksum_hash verified repaired ledger"},
    91: {"key": "postmortem_doc", "value": "RCA-2026-119", "question": "What postmortem document ID was opened for executive review?", "topic": "postmortem_doc postmortem document ID"},
}


def build_incident_dataset(path: Path = INCIDENT_DATA_PATH) -> dict:
    """
    Create a 100-turn incident log with noisy JSON tool outputs (~120 tokens each)
    and 31 planted ground-truth facts, saved to `data/incident_100.json`.
    """
    turns = []
    for idx in range(1, 101):
        fact = PLANTED_FACTS.get(idx)
        planted_field = f'"{fact["key"]}": "{fact["value"]}", ' if fact else ""
        note_text = (
            f"Confirmed {fact['key']} is {fact['value']} during telemetry check."
            if fact
            else f"Routine health check #{idx}: queue depth nominal, p99 latency within guardrail."
        )

        # Verbose JSON tool output (triggers CAP layer >65 tokens)
        tool_json = (
            f'{{"batch_id": "SB-{88820 + idx}", "opened_at": "07:{idx % 60:02d} UTC", '
            f'"service": "payment-ledger-core", "host": "ip-10-24-{idx % 16}-{idx % 250}", '
            f'{planted_field}"rows_scanned": {14000 + idx * 310}, "lock_wait_ms": {18 + (idx % 45)}, '
            f'"retry_count": {idx % 7}, "status_flag": "DIAGNOSTIC_OK"}}'
        )

        turns.append(
            {
                "index": idx,
                "user": f"Run diagnostic step {idx} and inspect the latest ledger & cluster telemetry.",
                "assistant": f"Step {idx} complete. {note_text}",
                "tool_output": tool_json,
            }
        )

    # Evaluation probes (including Turn 95 asking about Turn 82's shard-19)
    probes = [
        {
            "probe_turn": 95,
            "source_turn": 82,
            "question": "Which partition ended up carrying the blame?",
            "expected_answer": "shard-19",
        }
    ]
    for turn_idx, fact in PLANTED_FACTS.items():
        if turn_idx == 82:
            continue
        probes.append(
            {
                "probe_turn": 100,
                "source_turn": turn_idx,
                "question": fact["question"],
                "expected_answer": fact["value"],
            }
        )

    dataset = {
        "system_prompt": SYSTEM_PROMPT,
        "pinned_facts": PINNED_FACTS,
        "turns": turns,
        "probes": probes,
    }
    path.write_text(json.dumps(dataset, indent=2), encoding="utf-8")
    return dataset


def load_incident_dataset(path: Path = INCIDENT_DATA_PATH) -> dict:
    if not path.exists():
        return build_incident_dataset(path)
    return json.loads(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    data = build_incident_dataset()
    print(f"Generated {len(data['turns'])} turns and {len(data['probes'])} evaluation probes.")