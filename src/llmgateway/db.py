import sqlite3
from pathlib import Path


def connect(path: str | Path) -> sqlite3.Connection:
    """Open the gateway database. One file holds the cache, the keys and the request log.

    WAL lets readers (GET /stats, the CLI) run while the server writes, and lets several
    uvicorn workers share the file. synchronous=NORMAL skips the fsync on every commit; a
    power cut can lose the last few log rows but not corrupt the file.
    """
    path = Path(path)
    if path.parent != Path():
        path.parent.mkdir(parents=True, exist_ok=True)
    # The app creates its connection before uvicorn starts its loop, possibly on another
    # thread. Every use after that is on the event loop thread, one at a time.
    db = sqlite3.connect(path, check_same_thread=False)
    db.execute("PRAGMA journal_mode=WAL")
    db.execute("PRAGMA synchronous=NORMAL")
    db.execute("PRAGMA busy_timeout=5000")
    return db
