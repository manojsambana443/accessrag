"""Event bus. Kafka in every real environment, an in-memory bus for unit tests.

Producer settings: acks=all + idempotence, so a broker failover can't duplicate or drop an
event on the producer side. Consumer settings: auto commit off, offsets are committed only
after the event's effect is committed in Postgres (at-least-once, made safe by the
processed_events table).
"""

import json
import logging
from collections import deque
from collections.abc import Callable
from typing import Protocol

from accessrag.models import DocumentEvent

log = logging.getLogger(__name__)


class EventBus(Protocol):
    def publish(self, topic: str, event: DocumentEvent) -> None: ...
    def flush(self, timeout: float = 10.0) -> None: ...


def event_key(e: DocumentEvent) -> str:
    return f"{e.tenant}:{e.doc_id}"


class KafkaBus:
    def __init__(self, bootstrap: str):
        from confluent_kafka import Producer

        self.producer = Producer({
            "bootstrap.servers": bootstrap,
            "acks": "all",
            "enable.idempotence": True,
            "linger.ms": 5,
            "compression.type": "lz4",
        })

    def publish(self, topic: str, event: DocumentEvent) -> None:
        def on_delivery(err, msg):
            if err is not None:
                log.error("kafka delivery failed", extra={"ctx": {"event_id": event.event_id, "error": str(err)}})

        self.producer.produce(topic, key=event_key(event), value=event.model_dump_json().encode(),
                              on_delivery=on_delivery)
        self.producer.poll(0)

    def flush(self, timeout: float = 10.0) -> None:
        remaining = self.producer.flush(timeout)
        if remaining:
            raise RuntimeError(f"{remaining} kafka messages not delivered")


class KafkaConsumerLoop:
    def __init__(self, bootstrap: str, group_id: str, topic: str):
        from confluent_kafka import Consumer

        self.consumer = Consumer({
            "bootstrap.servers": bootstrap,
            "group.id": group_id,
            "enable.auto.commit": False,
            "auto.offset.reset": "earliest",
            "max.poll.interval.ms": 600000,
        })
        self.consumer.subscribe([topic])
        self.running = True

    def run(self, handle: Callable[[DocumentEvent], None]) -> None:
        while self.running:
            msg = self.consumer.poll(1.0)
            if msg is None:
                continue
            if msg.error():
                log.error("kafka error", extra={"ctx": {"error": str(msg.error())}})
                continue
            try:
                event = DocumentEvent.model_validate(json.loads(msg.value()))
            except Exception:
                log.exception("undecodable event, skipping")
                self.consumer.commit(message=msg, asynchronous=False)
                continue
            handle(event)  # retries and DLQ are handled inside, it never raises for a bad document
            self.consumer.commit(message=msg, asynchronous=False)
        self.consumer.close()


class InMemoryBus:
    def __init__(self):
        self.topics: dict[str, deque[DocumentEvent]] = {}

    def publish(self, topic: str, event: DocumentEvent) -> None:
        self.topics.setdefault(topic, deque()).append(event)

    def flush(self, timeout: float = 10.0) -> None:
        pass

    def drain(self, topic: str) -> list[DocumentEvent]:
        q = self.topics.get(topic, deque())
        out = list(q)
        q.clear()
        return out
