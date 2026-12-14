"""Ownership regressions: local stubs only; no provider clients or paid calls."""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone, timedelta
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from test_display_compliance_inspection import setup, Stub, create, photo
from display_compliance import inspection_service as service
from display_compliance import inspection_page as page


def expire(store, batch):
    with store.lock(batch["batch_id"]):
        saved = store.load(batch["batch_id"])
        saved["worker_deadline"] = (datetime.now(timezone.utc)-timedelta(seconds=1)).isoformat()
        store.write(saved)


def test_audit_probe_expired_active_worker_cannot_wake_or_be_replaced(setup):
    store, baseline, settings = setup
    provider = Stub()
    old = create(store, baseline, settings, provider, [("one.png", photo("red")), ("two.png", photo("green"))])
    service.process_next(store, old["batch_id"], settings, provider)
    saved = store.load(old["batch_id"])
    saved["worker_state"] = "active"
    store.write(saved)
    expire(store, old)
    before = store.load(old["batch_id"])
    with pytest.raises(ValueError, match="already active"):
        create(store, baseline, settings, provider, [("new.png", photo("blue"))])
    assert service.process_next(store, old["batch_id"], settings, provider, ownership_token=old["ownership_token"]) is None
    assert store.load(old["batch_id"]) == before
    assert len(provider.calls) == 1


def test_safe_unstarted_transfer_fences_expired_and_stale_tokens(setup):
    store, baseline, settings = setup
    provider = Stub()
    old = create(store, baseline, settings, provider)
    expire(store, old)
    before = store.load(old["batch_id"])
    assert service.process_next(store, old["batch_id"], settings, provider) is None
    new = create(store, baseline, settings, provider, [("new.png", photo("blue"))])
    owner = store.owner(baseline.baseline_id, old["side_id"])
    assert service.process_next(store, old["batch_id"], settings, provider, ownership_token=old["ownership_token"]) is None
    assert service.process_next(store, new["batch_id"], settings, provider, ownership_token=old["ownership_token"]) is None
    assert not page._start(store, old["batch_id"], settings, provider)
    assert store.load(old["batch_id"]) == before
    assert store.load(new["batch_id"])["items"][0]["reservation_microusd"] == 0
    assert store.owner(baseline.baseline_id, old["side_id"]) == owner
    assert not provider.calls


def attempt_replacement_in_process(store, baseline):
    script = '''
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from test_display_compliance_inspection import Stub, create
from display_compliance.storage import LocalBaselineStorage
from display_compliance.inspection_storage import InspectionStorage
from display_compliance.inspection_provider import InspectionSettings, MODEL, PRICING_VERSION
store = InspectionStorage(LocalBaselineStorage(Path(sys.argv[2])))
baseline = store.baselines.load_baseline(sys.argv[3])
settings = InspectionSettings(enabled=True, api_key="stub-only", model=MODEL, pricing_version=PRICING_VERSION)
try:
    create(store, baseline, settings, Stub())
except ValueError:
    print("blocked")
else:
    raise AssertionError("conflicting replacement admitted")
'''
    result = subprocess.run([sys.executable, "-B", "-c", script, str(Path(__file__).parent),
                             str(store.baselines.root), baseline.baseline_id], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "blocked"


@pytest.mark.parametrize("pause_at", ["submission_boundary", "in_provider"])
def test_expiry_cannot_bypass_submission_including_other_process(setup, monkeypatch, pause_at):
    store, baseline, settings = setup
    entered, release = threading.Event(), threading.Event()
    provider = Stub()
    original = service.inspect_image

    def pause():
        entered.set()
        assert release.wait(15)

    if pause_at == "submission_boundary":
        def inspect(**kwargs):
            pause()  # Durable submission transition happened; provider not entered.
            return original(**kwargs)
        monkeypatch.setattr(service, "inspect_image", inspect)
    else:
        compare = provider.compare
        def inspect(request):
            pause()
            return compare(request)
        monkeypatch.setattr(provider, "compare", inspect)
    old = create(store, baseline, settings, provider)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.run_batch, store, old["batch_id"], settings, provider)
        try:
            assert entered.wait(10)
            if pause_at == "in_provider":
                service.stop_batch(store, old["batch_id"])
            expire(store, old)
            saved = store.load(old["batch_id"])
            assert saved["items"][0]["submission_state"] == "may_be_in_flight"
            assert saved["items"][0]["accounted_microusd"] > 0
            if pause_at == "submission_boundary":
                assert not provider.calls
            with pytest.raises(ValueError, match="already active"):
                create(store, baseline, settings, provider)
            with pytest.raises(ValueError, match="uncertain"):
                service.resume_batch(store, old["batch_id"])
            attempt_replacement_in_process(store, baseline)
        finally:
            release.set()
        future.result(10)
    settled = store.load(old["batch_id"])
    assert settled["items"][0]["status"] == "match"
    assert settled["items"][0]["request_count"] == 1
    assert len(provider.calls) == 1


def test_late_result_settles_only_original_attempt_even_if_owner_changed(setup, monkeypatch):
    # Defensive settlement test: normal APIs forbid transfer during this interval.
    store, baseline, settings = setup
    provider = Stub()
    entered, release = threading.Event(), threading.Event()
    original = service.inspect_image
    def delayed(**kwargs):
        entered.set()
        assert release.wait(10)
        return original(**kwargs)
    monkeypatch.setattr(service, "inspect_image", delayed)
    old = create(store, baseline, settings, provider, [("one.png", photo("red")), ("two.png", photo("blue"))])
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(service.run_batch, store, old["batch_id"], settings, provider)
        try:
            assert entered.wait(5)
            with store.start_lock(baseline.baseline_id, old["side_id"]):
                replacement = dict(old, batch_id="replacement", ownership_token="different")
                store.assign_owner(replacement)
            owner = store.owner(baseline.baseline_id, old["side_id"])
        finally:
            release.set()
        future.result(10)
    saved = store.load(old["batch_id"])
    assert [i["status"] for i in saved["items"]] == ["match", "pending"]
    assert saved["items"][0]["estimated_cost_microusd"] is not None
    assert store.owner(baseline.baseline_id, old["side_id"]) == owner
    assert len(provider.calls) == 1


def test_duplicate_start_stop_resume_rotates_token_and_completed_allows_new(setup, monkeypatch):
    store, baseline, settings = setup
    provider = Stub()
    callbacks = []
    class HeldThread:
        def __init__(self, *, target, **kwargs):
            self.target = target
        def start(self):
            callbacks.append(self.target)
    monkeypatch.setattr(page.threading, "Thread", HeldThread)
    old = create(store, baseline, settings, provider)
    assert page._start(store, old["batch_id"], settings, provider)
    assert not page._start(store, old["batch_id"], settings, provider)
    service.stop_batch(store, old["batch_id"])
    with pytest.raises(ValueError, match="uncertain"):
        service.resume_batch(store, old["batch_id"])
    callbacks.pop()()  # Worker observes stop and acknowledges idle.
    resumed = service.resume_batch(store, old["batch_id"])
    assert resumed["ownership_token"] != old["ownership_token"]
    assert service.process_next(store, old["batch_id"], settings, provider, ownership_token=old["ownership_token"]) is None
    assert page._start(store, old["batch_id"], settings, provider)
    callbacks.pop()()
    assert store.load(old["batch_id"])["status"] == "completed"
    new = create(store, baseline, settings, provider)
    assert new["ownership_token"] != resumed["ownership_token"]


def test_expiry_before_reservation_prevents_submission(setup, monkeypatch):
    store, baseline, settings = setup
    provider = Stub()
    old = create(store, baseline, settings, provider)
    original = service.prepare_inspection_image
    def prepare(*args, **kwargs):
        expire(store, old)
        return original(*args, **kwargs)
    monkeypatch.setattr(service, "prepare_inspection_image", prepare)
    result = service.process_next(store, old["batch_id"], settings, provider)
    assert result["error_category"] == "ownership_expired"
    assert result["reservation_microusd"] == result["request_count"] == 0
    assert not provider.calls


def test_superseded_token_before_reservation_cannot_reserve_or_submit(setup, monkeypatch):
    store, baseline, settings = setup
    provider = Stub()
    old = create(store, baseline, settings, provider)
    original = service.prepare_inspection_image
    def prepare(*args, **kwargs):
        with store.start_lock(baseline.baseline_id, old["side_id"]):
            store.assign_owner(dict(old, ownership_token="superseded"))
        return original(*args, **kwargs)
    monkeypatch.setattr(service, "prepare_inspection_image", prepare)
    result = service.process_next(store, old["batch_id"], settings, provider)
    assert result["error_category"] == "ownership_expired"
    assert result["reservation_microusd"] == result["request_count"] == 0
    assert not provider.calls


def test_shared_filesystem_side_lock_is_exclusive_and_other_side_independent(setup):
    store, baseline, settings = setup
    script = '''
import sys
from pathlib import Path
from display_compliance import storage
from display_compliance.inspection_storage import InspectionStorage
storage.LOCK_TIMEOUT_SECONDS = 0
store = InspectionStorage(storage.LocalBaselineStorage(Path(sys.argv[1])))
try:
    with store.start_lock(sys.argv[2], sys.argv[3]):
        print("acquired")
except storage.BaselineLockTimeoutError:
    print("blocked")
'''
    def probe(side):
        result = subprocess.run([sys.executable, "-B", "-c", script, str(store.baselines.root),
                                 baseline.baseline_id, side], capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, result.stderr
        return result.stdout.strip()
    with store.start_lock(baseline.baseline_id, baseline.sides[0].side_id):
        assert probe(baseline.sides[0].side_id) == "blocked"
        assert probe("independent-side") == "acquired"


@pytest.mark.parametrize("status", ["worker_interrupted", "stopped", "completed"])
def test_terminal_status_never_releases_unknown_processing_claim(setup, status):
    store, baseline, settings = setup
    provider = Stub()
    old = create(store, baseline, settings, provider)
    saved = store.load(old["batch_id"])
    saved.update(status=status, worker_state="idle")
    saved["items"][0].update(status="processing", attempt_id="original", usage_unknown=True,
                              reservation_microusd=318000, accounted_microusd=318000)
    store.write(saved)
    expire(store, old)
    before = store.load(old["batch_id"])
    with pytest.raises(ValueError, match="already active"):
        create(store, baseline, settings, provider)
    assert service.process_next(store, old["batch_id"], settings, provider) is None
    assert store.load(old["batch_id"]) == before
    assert not provider.calls


def test_thread_start_failure_safely_allows_deliberate_replacement(setup, monkeypatch):
    store, baseline, settings = setup
    provider = Stub()
    class FailedThread:
        def __init__(self, **kwargs):
            pass
        def start(self):
            raise RuntimeError("stub thread startup failure")
    monkeypatch.setattr(page.threading, "Thread", FailedThread)
    old = create(store, baseline, settings, provider)
    with pytest.raises(RuntimeError, match="startup failure"):
        page._start(store, old["batch_id"], settings, provider)
    saved = store.load(old["batch_id"])
    assert saved["worker_state"] == "idle" and saved["status"] == "worker_interrupted"
    assert not page._workers
    new = create(store, baseline, settings, provider)
    assert new["ownership_token"] != old["ownership_token"]
    assert not provider.calls
