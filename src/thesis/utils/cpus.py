"""Keep CPUs free of this process's threads.

On a Raspberry Pi 5 every USB interrupt is handled by CPU 0. When recording threads (the
video encoders above all) also run there, the USB transfers of a 1280x720 ZED stream are
serviced late, its frames arrive incomplete and the kernel drops them: the camera falls
from 30 to about 15 fps while the recording loop itself keeps time. Leaving CPU 0 to the
interrupts brings it back to 30 (measured 2026-12-14).
"""
import os


def keep_cpus_free(cpus):
    """Pin this process to every CPU it may use except `cpus`: each thread running now,
    and so every thread started afterwards. Returns the CPUs it now runs on, or None when
    nothing changed (nothing to free, no affinity support, or no CPU would be left)."""
    if not cpus or not hasattr(os, "sched_setaffinity"):
        return None
    allowed = os.sched_getaffinity(0) - {int(c) for c in cpus}
    if not allowed:
        return None
    try:
        tids = [int(t) for t in os.listdir("/proc/self/task")]
    except OSError:
        tids = [0]
    for tid in tids:
        try:
            os.sched_setaffinity(tid, allowed)
        except OSError:
            pass
    return allowed
