import os

import pytest

from thesis.utils.cpus import keep_cpus_free

linux = pytest.mark.skipif(not hasattr(os, "sched_setaffinity"), reason="no CPU affinity on this OS")


def test_nothing_to_free():
    assert keep_cpus_free(None) is None
    assert keep_cpus_free([]) is None


@linux
def test_frees_the_cpu_for_every_thread():
    import threading

    before = os.sched_getaffinity(0)
    if len(before) < 2:
        pytest.skip("needs two CPUs")
    first = min(before)
    stop = threading.Event()
    t = threading.Thread(target=stop.wait)
    t.start()
    try:
        assert keep_cpus_free([first]) == before - {first}
        assert os.sched_getaffinity(t.native_id) == before - {first}
        assert keep_cpus_free(sorted(before)) is None
    finally:
        stop.set()
        t.join()
        os.sched_setaffinity(0, before)
