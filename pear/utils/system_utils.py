import ctypes
import os
import signal
import socket

_PR_SET_PDEATHSIG = 1  # prctl option (linux/prctl.h): the signal a child gets when its parent dies


def die_with_parent() -> None:
    """``preexec_fn`` for child processes: SIGKILL the child when the process that spawned it disappears."""
    ctypes.CDLL("libc.so.6", use_errno=True).prctl(_PR_SET_PDEATHSIG, signal.SIGKILL)


def host_pid() -> str:
    """This process as a run's per-process files name it, ``<host>-<pid>``: the hosts of a launch share the run
    directory, and two of them may give one pid to their processes."""
    return f"{socket.gethostname()}-{os.getpid()}"
