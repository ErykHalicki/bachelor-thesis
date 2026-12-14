"""Run model-written Python in a child process with a persistent namespace.

An LLM agent harness hands code strings to `Sandbox.run`. The code runs in a
`multiprocessing` "spawn" child whose namespace survives across calls, like a
notebook kernel. The parent injects *handlers*: named callables that execute in
the parent (they drive a robot) and are exposed in the child as plain functions
(`"done"` -> `done(...)`) or as methods on proxy objects (`"arm.ik"` ->
`arm.ik(...)`). A handler call pickles its arguments to the parent, runs the
handler in the thread that called `run()`, and pickles the return value back;
if the handler raises, the child raises `HandlerError` at the model's call site.

The child is started lazily on the first `run()`. On a timeout or a child crash
it is killed and a fresh one starts on the next `run()`, so the namespace is
lost. Isolation is for crashes, hangs and timeouts only, NOT security: the
child runs with the user's full permissions and can do anything they can.
"""

from __future__ import annotations

import ast
import builtins
import inspect
import io
import linecache
import multiprocessing as mp
import signal
import sys
import threading
import time
import traceback
import weakref
from dataclasses import dataclass
from multiprocessing.reduction import ForkingPickler
from typing import Any, Callable

_FILENAME = "<agent>"


@dataclass
class RunResult:
    """Outcome of one `Sandbox.run`: captured output, traceback or None, and whether it timed out."""

    output: str
    error: str | None
    timed_out: bool


class HandlerError(Exception):
    """Raised in the child when a parent handler failed; message is "<ExcType>: <message>"."""


HandlerError.__module__ = "builtins"  # tracebacks print "HandlerError: ..." without the package path


class _ChildDied(Exception):
    pass


def _truncate(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = limit // 2
    tail = limit - head
    cut = len(text) - limit
    return f"{text[:head]}\n... [{cut} chars truncated] ...\n{text[len(text) - tail:]}"


# Child side


class _Proxy:
    def __init__(self, name: str, methods: dict[str, Callable]):
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_methods", methods)
        self.__dict__.update(methods)

    def __repr__(self) -> str:
        return f"<{self._name}: {', '.join(sorted(self._methods))}>"

    def __dir__(self) -> list[str]:
        return sorted(self._methods)


def _make_call(conn, name: str, doc: str) -> Callable:
    def call(*args, **kwargs):
        conn.send(("call", name, args, kwargs))
        kind, payload = conn.recv()
        if kind == "raise":
            raise HandlerError(payload) from None
        return payload

    call.__name__ = name.rsplit(".", 1)[-1]
    call.__qualname__ = name
    call.__doc__ = doc
    return call


def _format_error(exc: BaseException) -> str:
    te = traceback.TracebackException(type(exc), exc, exc.__traceback__)
    te.stack = traceback.StackSummary.from_list([f for f in te.stack if f.filename not in (__file__, ast.__file__)])
    return "".join(te.format())


def _execute(code: str, ns: dict, max_chars: int) -> tuple[str, str | None]:
    """Exec `code` in `ns`, echoing a trailing expression's repr like a notebook cell."""
    buf = io.StringIO()
    saved = sys.stdout, sys.stderr
    sys.stdout = sys.stderr = buf
    error = None
    try:
        linecache.cache[_FILENAME] = (len(code), None, code.splitlines(True), _FILENAME)
        tree = ast.parse(code, _FILENAME, "exec")
        last = None
        if tree.body and isinstance(tree.body[-1], ast.Expr):
            last = ast.Expression(tree.body.pop().value)
        exec(compile(tree, _FILENAME, "exec"), ns)
        if last is not None:
            value = eval(compile(last, _FILENAME, "eval"), ns)
            if value is not None:
                buf.write(repr(value) + "\n")
    except BaseException as e:  # SystemExit and KeyboardInterrupt are reported, not fatal
        error = _format_error(e)
    finally:
        sys.stdout, sys.stderr = saved
    return _truncate(buf.getvalue(), max_chars), error


def _child_main(conn, specs: dict[str, str], preamble: str, max_chars: int) -> None:
    """Child entry point: build the namespace, run the preamble, then serve exec requests."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    ns: dict[str, Any] = {"__name__": "__agent__", "__builtins__": builtins, "HandlerError": HandlerError}
    objects: dict[str, dict[str, Callable]] = {}
    for name, doc in specs.items():
        if "." in name:
            obj, method = name.split(".", 1)
            objects.setdefault(obj, {})[method] = _make_call(conn, name, doc)
        else:
            ns[name] = _make_call(conn, name, doc)
    for obj, methods in objects.items():
        ns[obj] = _Proxy(obj, methods)
    out, err = _execute(preamble, ns, max_chars) if preamble else ("", None)
    conn.send(("ready", out, err))
    while True:
        try:
            msg = conn.recv()
        except EOFError:
            return
        if msg[0] != "exec":
            return
        conn.send(("result", *_execute(msg[1], ns, max_chars)))


# Parent side


def _stop_child(proc, conn) -> None:
    try:
        if proc.is_alive():
            proc.terminate()
            proc.join(2.0)
            if proc.is_alive():
                proc.kill()
                proc.join(2.0)
    finally:
        conn.close()


def _describe(name: str, fn: Callable) -> str:
    try:
        sig = str(inspect.signature(fn))
    except (TypeError, ValueError):
        sig = "(...)"
    doc = inspect.getdoc(fn) or ""
    return f"{name}{sig}\n\n{doc}".rstrip()


class Sandbox:
    """A persistent Python namespace in a child process, with parent-side handlers.

    The child starts lazily on the first `run()` and restarts lazily after a
    timeout, a crash or `reset()`. `run()` holds a lock, so calls are serialized.
    """

    def __init__(self, handlers: dict[str, Callable[..., Any]], preamble: str = "", timeout_s: float = 120.0,
                 max_output_chars: int = 20000):
        bare = {n for n in handlers if "." not in n}
        for name in handlers:
            parts = name.split(".")
            if len(parts) > 2 or not all(p.isidentifier() for p in parts):
                raise ValueError(f"handler name {name!r} must be 'name' or 'obj.method'")
            if len(parts) == 2 and parts[0] in bare:
                raise ValueError(f"handler {name!r} clashes with bare handler {parts[0]!r}")
        self.handlers = dict(handlers)
        self.preamble = preamble
        self.timeout_s = timeout_s
        self.max_output_chars = max_output_chars
        self._specs = {n: _describe(n, fn) for n, fn in handlers.items()}
        self._lock = threading.Lock()
        self._interrupted = threading.Event()
        self._proc = None
        self._conn = None
        self._finalizer = None

    def _start(self) -> None:
        ctx = mp.get_context("spawn")
        self._conn, child_conn = ctx.Pipe()
        self._proc = ctx.Process(target=_child_main, daemon=True,
                                 args=(child_conn, self._specs, self.preamble, self.max_output_chars))
        self._proc.start()
        child_conn.close()
        self._finalizer = weakref.finalize(self, _stop_child, self._proc, self._conn)
        if not self._conn.poll(max(60.0, self.timeout_s)):
            self._kill()
            raise RuntimeError("sandbox child did not start in time")
        try:
            _, out, err = self._conn.recv()
        except (EOFError, OSError):
            self._kill()
            raise RuntimeError("sandbox child died during startup") from None
        if err is not None:
            self._kill()
            raise RuntimeError(f"sandbox preamble failed:\n{out}{err}")

    def _kill(self) -> None:
        if self._finalizer is not None:
            self._finalizer()
        self._proc = self._conn = self._finalizer = None

    def _send(self, obj) -> None:
        try:
            self._conn.send_bytes(ForkingPickler.dumps(obj))
        except OSError:
            raise _ChildDied from None

    def _dispatch(self, name: str, args: tuple, kwargs: dict) -> None:
        try:
            value = self.handlers[name](*args, **kwargs)
        except Exception as e:
            self._send(("raise", f"{type(e).__name__}: {e}"))
            return
        try:
            payload = ForkingPickler.dumps(("ret", value))
        except Exception as e:
            self._send(("raise", f"handler {name!r} returned an unpicklable value: {type(e).__name__}: {e}"))
            return
        try:
            self._conn.send_bytes(payload)
        except OSError:
            raise _ChildDied from None

    def run(self, code: str, timeout_s: float | None = None) -> RunResult:
        """Run `code` in the persistent namespace; a wall-clock limit covers handler time too."""
        limit = self.timeout_s if timeout_s is None else timeout_s
        with self._lock:
            self._interrupted.clear()
            if self._proc is None:
                self._start()
            deadline = time.monotonic() + limit
            try:
                self._send(("exec", code))
                while True:
                    remaining = deadline - time.monotonic()
                    if self._interrupted.is_set():
                        self._kill()
                        return RunResult("", "Interrupted: the call was stopped from outside; "
                                             "the process was killed and the namespace was reset.", True)
                    if remaining <= 0:
                        self._kill()
                        return RunResult("", f"TimeoutError: code exceeded the {limit:g} s limit; "
                                             "the process was killed and the namespace was reset.", True)
                    if not self._conn.poll(min(remaining, 0.2)):
                        continue
                    try:
                        msg = self._conn.recv()
                    except (EOFError, OSError):
                        raise _ChildDied from None
                    except Exception as e:  # handler args that the parent cannot unpickle
                        self._send(("raise", f"could not pass arguments to the handler: {type(e).__name__}: {e}"))
                        continue
                    if msg[0] == "result":
                        return RunResult(msg[1], msg[2], False)
                    self._dispatch(*msg[1:])
            except _ChildDied:
                self._proc.join(1.0)
                code_ = self._proc.exitcode
                self._kill()
                return RunResult("", f"ChildProcessError: the process died (exit code {code_}); "
                                     "the namespace was reset.", False)
            except BaseException:
                self._kill()
                raise

    def interrupt(self) -> None:
        """Kill the call `run()` is running, from another thread: it returns within a fraction
        of a second (once a handler it is inside returns), with the namespace reset. No effect
        when nothing runs."""
        self._interrupted.set()

    def reset(self) -> None:
        """Discard the namespace; the next `run()` starts a fresh child and re-runs the preamble."""
        with self._lock:
            self._kill()

    def close(self) -> None:
        """Stop the child. Idempotent; also runs on garbage collection and at interpreter exit."""
        self._kill()
