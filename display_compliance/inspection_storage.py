"""Local inspection ledger/cache using existing OS locks and atomic-file writes.

Budget claims and results for a batch share one locked atomic JSON ledger. A
processing claim is never retried automatically after a crash; its reservation
remains held. This is a single shared-filesystem deployment, not a distributed
quota service. Independent batches have independently authorized allowances.
"""
import json
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path

from .storage import _atomic_write_bytes, _baseline_directory, _baseline_lock


class InspectionStorage:
    def __init__(self, baseline_storage):
        self.baselines = baseline_storage
        self.root = Path(baseline_storage.root) / ".inspections"

    def directory(self, batch_id):
        return _baseline_directory(self.root / "batches", batch_id)

    def lock(self, batch_id):
        _baseline_directory(self.root / "batches", batch_id)
        return _baseline_lock(self.root, batch_id)

    def start_lock(self, baseline_id, side_id):
        key = sha256(f"{baseline_id}\0{side_id}".encode()).hexdigest()
        return _baseline_lock(self.root, f"active-{key}")

    def owner_path(self, baseline_id, side_id):
        key = sha256(f"{baseline_id}\0{side_id}".encode()).hexdigest()
        return self.root / "owners" / f"{key}.json"

    def owner(self, baseline_id, side_id):
        try:
            return json.loads(self.owner_path(baseline_id, side_id).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None

    def assign_owner(self, batch):
        # Caller holds the side lock. Never derive ownership from a deadline.
        _atomic_write_bytes(self.owner_path(batch["baseline_id"], batch["side_id"]),
                            json.dumps(dict(batch_id=batch["batch_id"], token=batch["ownership_token"])).encode())

    def owns(self, batch, token):
        return bool(token) and batch.get("ownership_token") == token and self.owner(
            batch["baseline_id"], batch["side_id"]
        ) == dict(batch_id=batch["batch_id"], token=token)

    @contextmanager
    def execution_lock(self, batch_id):
        saved = self.load(batch_id)
        # All nested acquisition is side -> batch, never batch -> side.
        with self.start_lock(saved["baseline_id"], saved["side_id"]):
            with self.lock(batch_id):
                yield

    def load(self, batch_id):
        return json.loads((self.directory(batch_id)/"batch.json").read_text(encoding="utf-8"))

    def write(self, batch):
        _atomic_write_bytes(self.directory(batch["batch_id"])/"batch.json",
                            json.dumps(batch, allow_nan=False, ensure_ascii=False, indent=2).encode())

    def image_path(self, batch_id, upload_id):
        return _baseline_directory(self.directory(batch_id)/"uploads", upload_id)/"image.png"

    def cache_path(self, key):
        if len(key) != 64 or any(c not in "0123456789abcdef" for c in key):
            raise ValueError("Invalid inspection cache key.")
        return _baseline_directory(self.root/"cache", key)/"result.json"

    def cached(self, key):
        try:
            return json.loads(self.cache_path(key).read_text(encoding="utf-8"))
        except (FileNotFoundError, ValueError):
            return None

    def cache(self, key, result):
        _atomic_write_bytes(self.cache_path(key), json.dumps(result, allow_nan=False).encode())

    def batches(self, baseline_id, side_id):
        result = []
        for file in self.root.glob("batches/*/batch.json"):
            try:
                batch = json.loads(file.read_text(encoding="utf-8"))
                if batch["baseline_id"] == baseline_id and batch["side_id"] == side_id:
                    result.append(batch)
            except (OSError, ValueError, KeyError):
                continue
        return sorted(result, key=lambda b: b["created_at"], reverse=True)
