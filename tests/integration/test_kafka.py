"""Kafka round trip against a real broker (Redpanda in CI).

    docker run -d -p 9092:9092 redpandadata/redpanda:v24.2.7 redpanda start --overprovisioned \
        --smp 1 --kafka-addr 0.0.0.0:9092 --advertise-kafka-addr localhost:9092
    ACCESSRAG_IT_KAFKA=localhost:9092 pytest tests/integration -q
"""

import os
import threading
import uuid

import pytest

from accessrag.bus import KafkaBus, KafkaConsumerLoop
from accessrag.models import DocumentEvent

BOOTSTRAP = os.getenv("ACCESSRAG_IT_KAFKA")
pytestmark = pytest.mark.skipif(not BOOTSTRAP, reason="set ACCESSRAG_IT_KAFKA to a Kafka bootstrap address")


def test_events_for_one_document_arrive_in_order_and_offsets_commit():
    topic = f"it-{uuid.uuid4().hex[:8]}"
    group = f"g-{uuid.uuid4().hex[:8]}"
    bus = KafkaBus(BOOTSTRAP)
    sent = []
    for i, kind in enumerate(["upsert", "upsert", "delete"]):
        ev = DocumentEvent(event_id=f"e{i}", type=kind, tenant="acme", doc_id="leave",
                           s3_key="k" if kind == "upsert" else None, filename="a.md" if kind == "upsert" else None)
        bus.publish(topic, ev)
        sent.append(ev.event_id)
    bus.flush()

    got: list[str] = []
    loop = KafkaConsumerLoop(BOOTSTRAP, group, topic)

    def handle(ev):
        got.append(ev.event_id)
        if len(got) == 3:
            loop.running = False

    t = threading.Thread(target=loop.run, args=(handle,))
    t.start()
    t.join(timeout=60)
    assert got == sent

    # same group again: offsets were committed, nothing is redelivered
    again: list[str] = []
    loop2 = KafkaConsumerLoop(BOOTSTRAP, group, topic)
    timer = threading.Timer(8, lambda: setattr(loop2, "running", False))
    timer.start()
    loop2.run(lambda ev: again.append(ev.event_id))
    assert again == []
