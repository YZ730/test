import threading
import time


class NpuTaskDropped(RuntimeError):
    pass


class NpuTaskGate:
    """Single-process gate around Ascend NPU inference calls."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stats_lock = threading.Lock()
        self._busy = False
        self._active_task = ""
        self._last_task = ""
        self._total_tasks = 0
        self._completed_tasks = 0
        self._dropped_tasks = 0
        self._timeout_tasks = 0
        self._failed_tasks = 0
        self._total_wait_ms = 0.0
        self._max_wait_ms = 0.0
        self._total_run_ms = 0.0
        self._max_concurrent = 0
        self._current_concurrent = 0
        self._last_error = ""

    def infer(self, session, inputs, task_name="npu", timeout=None, drop_if_busy=False):
        started_wait = time.perf_counter()
        acquired = False
        if drop_if_busy:
            acquired = self._lock.acquire(blocking=False)
            if not acquired:
                self._record_drop(task_name)
                raise NpuTaskDropped("npu_busy:%s" % task_name)
        else:
            if timeout is None:
                acquired = self._lock.acquire()
            else:
                acquired = self._lock.acquire(timeout=max(0.0, float(timeout)))
            if not acquired:
                self._record_timeout(task_name)
                raise TimeoutError("npu_wait_timeout:%s" % task_name)

        wait_ms = (time.perf_counter() - started_wait) * 1000.0
        run_started = time.perf_counter()
        with self._stats_lock:
            self._busy = True
            self._active_task = task_name
            self._last_task = task_name
            self._total_tasks += 1
            self._total_wait_ms += wait_ms
            self._max_wait_ms = max(self._max_wait_ms, wait_ms)
            self._current_concurrent += 1
            self._max_concurrent = max(self._max_concurrent, self._current_concurrent)
        try:
            result = session.infer(inputs)
            with self._stats_lock:
                self._completed_tasks += 1
                self._last_error = ""
            return result
        except Exception as exc:
            with self._stats_lock:
                self._failed_tasks += 1
                self._last_error = "%s:%s" % (exc.__class__.__name__, exc)
            raise
        finally:
            run_ms = (time.perf_counter() - run_started) * 1000.0
            with self._stats_lock:
                self._total_run_ms += run_ms
                self._current_concurrent = max(0, self._current_concurrent - 1)
                self._busy = self._current_concurrent > 0
                self._active_task = self._active_task if self._busy else ""
            self._lock.release()

    def _record_drop(self, task_name):
        with self._stats_lock:
            self._dropped_tasks += 1
            self._last_task = task_name
            self._last_error = "dropped_busy"

    def _record_timeout(self, task_name):
        with self._stats_lock:
            self._timeout_tasks += 1
            self._last_task = task_name
            self._last_error = "wait_timeout"

    def snapshot(self):
        with self._stats_lock:
            total = self._total_tasks
            completed = self._completed_tasks
            return {
                "busy": bool(self._busy),
                "active_task": self._active_task,
                "last_task": self._last_task,
                "total_tasks": int(total),
                "completed_tasks": int(completed),
                "dropped_tasks": int(self._dropped_tasks),
                "timeout_tasks": int(self._timeout_tasks),
                "failed_tasks": int(self._failed_tasks),
                "avg_wait_ms": round(self._total_wait_ms / total, 3) if total else 0.0,
                "max_wait_ms": round(self._max_wait_ms, 3),
                "avg_run_ms": round(self._total_run_ms / completed, 3) if completed else 0.0,
                "max_concurrent": int(self._max_concurrent),
                "last_error": self._last_error,
            }


_GLOBAL_GATE = NpuTaskGate()


def get_npu_gate(cfg=None):
    if cfg is not None:
        cfg["_npu_gate"] = _GLOBAL_GATE
    return _GLOBAL_GATE


def npu_infer(session, inputs, cfg=None, task_name="npu", timeout=None, drop_if_busy=False):
    return get_npu_gate(cfg).infer(
        session,
        inputs,
        task_name=task_name,
        timeout=timeout,
        drop_if_busy=drop_if_busy,
    )
