"""Apply database migrations. Runs as a Helm pre-upgrade hook / init container."""

from accessrag.config import get_settings
from accessrag.vectorstore import VectorStore

if __name__ == "__main__":
    VectorStore(get_settings().database_url, min_size=1, max_size=1).migrate()
    print("migrations applied")
