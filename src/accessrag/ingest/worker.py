"""Kafka consumer that runs the ingest pipeline.

Run several replicas with the same group id: Kafka spreads partitions across them, and
because events are keyed by tenant:doc_id, all events for one document stay in order on
one consumer.
"""

import logging
import signal

from prometheus_client import start_http_server

from accessrag.bus import KafkaConsumerLoop
from accessrag.config import get_settings
from accessrag.deps import get_bus, get_cache, get_objects, get_store
from accessrag.embeddings import build_embedder
from accessrag.ingest.pipeline import IngestPipeline
from accessrag.logsetup import setup_logging

log = logging.getLogger(__name__)


def main() -> None:
    s = get_settings()
    setup_logging(s.log_level)
    start_http_server(9100)
    store = get_store()
    store.migrate()
    pipeline = IngestPipeline(
        store=store,
        objects=get_objects(),
        embedder=build_embedder(s.embedder, s.embedding_model, s.embedding_dim),
        bus=get_bus(),
        dlq_topic=s.kafka_dlq_topic,
        cache=get_cache(),
        chunk_size=s.chunk_size_words,
        chunk_overlap=s.chunk_overlap_words,
        max_attempts=s.ingest_max_attempts,
    )
    loop = KafkaConsumerLoop(s.kafka_bootstrap, s.kafka_group_id, s.kafka_topic)

    def stop(*_):
        log.info("shutdown requested")
        loop.running = False

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    log.info("ingest worker started", extra={"ctx": {"topic": s.kafka_topic, "group": s.kafka_group_id}})
    loop.run(pipeline.handle)


if __name__ == "__main__":
    main()
