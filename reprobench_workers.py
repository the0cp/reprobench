"""Local workflow ownership and liveness on Linux."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import os
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Event, Thread


@contextmanager
def worker_lease(job: Path):
    # Keep one stable inode. Process exit releases flock even after SIGKILL.
    # A delayed heartbeat alone must never authorize a second experiment.
    with (job / ".worker.lock").open("a+b") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield False
            return

        stopped = Event()

        def heartbeat():
            while not stopped.wait(2):
                os.utime(lease.fileno())

        os.utime(lease.fileno())
        thread = Thread(target=heartbeat, daemon=True)
        thread.start()
        try:
            yield True
        finally:
            stopped.set()
            thread.join()


def worker_status(job: Path) -> dict:
    path = job / ".worker.lock"
    if not path.exists():
        return {"status": "untracked"}
    with path.open("rb") as lease:
        try:
            fcntl.flock(lease, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            status = "active"
        else:
            status = "lost"
        timestamp = datetime.fromtimestamp(os.fstat(lease.fileno()).st_mtime, timezone.utc)
    return {"status": status, "last_heartbeat_utc": timestamp.isoformat()}


@contextmanager
def command_guard():
    # Only the runner has the write end of this pipe. Its death closes the
    # pipe even when SIGKILL prevents the runner's own timeout cleanup.
    with subprocess.Popen(
        [sys.executable, "-I", "-S", "-B", __file__, "--guard"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        env={"PATH": os.defpath, "LC_ALL": "C"}, bufsize=0, start_new_session=True,
    ) as guard:
        with guard.stdin:
            directory = guard.stdout.readline().strip()
            if not directory:
                raise OSError("Could not initialize the command guard.")
            yield Path(os.fsdecode(directory)), guard.stdin


if __name__ == "__main__" and sys.argv[1:] == ["--guard"]:
    with TemporaryDirectory(prefix="reprobench-") as directory:
        print(directory, flush=True)
        group = 0
        for line in sys.stdin.buffer:
            group = int(line)
        if group > 0:
            try:
                os.killpg(group, signal.SIGKILL)
            except ProcessLookupError:
                pass  # The command had already exited.
