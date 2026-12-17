"""The remote link: one server process on any box hosts sessions of registered kinds (a
policy, a robot, a teleoperator, a stereo matcher), and clients open them over the network
(`scripts/serve.py` <-> `Session`: experiments/eval/chunking.py `RemoteDriver`,
envs/remote.py `RemoteRobot` and `RemoteTeleoperator`).

The server is config-free: a client's OPEN names the kind and carries the config of the
thing to build (the wandb run to serve, a robot config, a teleoperator config), so one
`serve.py` per box serves any of them, one session per kind at a time.

Messages are LeRobot's transport envelopes (`lerobot.transport.protocol`): a typed,
versioned header (message type, instance/session/request ids, an episode generation)
around a MessagePack body of plain values, NumPy arrays and explicitly RGB images, which
cross as JPEG. The codec bounds every allocation and executes nothing on decode, unlike
the pickle framing it replaced, so a server can face a network it does not fully trust.

The transport is one TCP connection carrying 4-byte big-endian length-prefixed frames,
strictly request/reply. `Link.query` has the shape of `lerobot.transport.ZenohTransport
.query`, so the Zenoh transport can stand in without touching either end's logic.

Message flow (`MessageType`):
    DESCRIBE    -> DESCRIPTOR   server identity and status, no session needed
    OPEN        -> ACCEPTED     `kind` plus that kind's config; replies with what was built
    OBSERVATION -> ACTION       a policy session: one conditioning window in, a chunk out
    CONTROL     -> ACK          `{method, args}` calls the session; `op: close` ends it
    any         -> ERROR        `code` is an `ErrorCode`, `message` is diagnostic text
"""

import importlib
import socket
import struct
import threading
import traceback
import uuid

import numpy as np
from lerobot.transport.protocol import (
    CodecLimits,
    Envelope,
    ErrorCode,
    MessageType,
    ProtocolError,
    RGBImage,
    decode_message,
    encode_message,
    validate_reply,
)

__all__ = [
    "CodecLimits",
    "Envelope",
    "ErrorCode",
    "Link",
    "MessageType",
    "ProtocolError",
    "RGBImage",
    "Server",
    "Session",
    "connect",
    "listen",
    "new_id",
    "recv",
    "send",
]

# Large enough for a few multi-camera JPEG windows, small enough to refuse a desynced stream.
# Strings get 1 MiB, not the codec's 16 KiB: the agent's system prompt and a model's reply
# (reasoning, code) are single strings and outgrow 16 KiB.
LIMITS = CodecLimits(max_payload_bytes=64 << 20, max_decoded_bytes=256 << 20, max_string_bytes=1 << 20)
_CHUNK = 4 << 20


def new_id() -> str:
    """A fresh instance, session or request id (a valid envelope key segment)."""
    return uuid.uuid4().hex


def _to_numpy(value):
    """Codec hook: torch tensors cross the wire as NumPy arrays."""
    if hasattr(value, "detach") and hasattr(value, "cpu"):
        return value.detach().cpu().numpy()
    return value


def encode(envelope: Envelope) -> bytes:
    return encode_message(envelope, LIMITS, tensor_converter=_to_numpy)


def decode(payload: bytes) -> Envelope:
    return decode_message(payload, LIMITS)


def connect(address, timeout=None):
    """`host:port` -> a connected TCP socket with Nagle off. A control loop may be waiting
    on this round trip, so small requests must never sit in a coalescing buffer.
    """
    host, _, port = address.rpartition(":")
    sock = socket.create_connection((host or "localhost", int(port)), timeout=timeout)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    return sock


def listen(host, port, backlog=4):
    """A bound, listening server socket that survives an immediate restart."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.bind((host, port))
    sock.listen(backlog)
    return sock


def send_bytes(sock, payload: bytes) -> None:
    sock.sendall(struct.pack(">I", len(payload)) + payload)


def recv_bytes(sock) -> bytes:
    length = struct.unpack(">I", _recvall(sock, 4))[0]
    if length > LIMITS.max_payload_bytes:
        raise ConnectionError(f"framed message of {length} bytes exceeds the cap")
    return _recvall(sock, length)


def send(sock, envelope: Envelope) -> None:
    send_bytes(sock, encode(envelope))


def recv(sock) -> Envelope:
    return decode(recv_bytes(sock))


def _recvall(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(min(n - len(buf), _CHUNK))
        if not chunk:
            raise ConnectionError("connection closed by peer")
        buf.extend(chunk)
    return bytes(buf)


class Link:
    """The client end: one connection, one request in flight at a time."""

    def __init__(self, address, timeout=None):
        self.address = address
        self.sock = connect(address, timeout=timeout)

    def query(self, key, payload: bytes, timeout=None) -> list[bytes]:
        """Send one encoded request, return its reply payloads (always one over TCP).
        `key` is unused here; it exists so a Zenoh transport fits the same call."""
        if timeout is not None:
            self.sock.settimeout(timeout)
        send_bytes(self.sock, payload)
        return [recv_bytes(self.sock)]

    def request(self, envelope: Envelope, expected: MessageType, timeout=None, *,
                check_session=True) -> Envelope:
        """Send `envelope` and return its correlated reply, raising the server's ERROR as a
        `ProtocolError`. `check_session=False` for the handshake, whose reply carries the
        session id the server just assigned."""
        (payload,) = self.query("", encode(envelope), timeout)
        reply = decode(payload)
        validate_reply(reply, envelope, expected, check_instance=False,
                       check_session=check_session)
        return reply

    def close(self):
        self.sock.close()


def rgb(frame, quality):
    """An (H, W, 3) uint8 camera frame marked for JPEG transport."""
    return RGBImage(np.ascontiguousarray(frame, dtype=np.uint8), "jpeg", int(quality))


def jpeg(value, quality):
    """`value` with every (H, W, 3) uint8 array in it marked for JPEG transport; raw when
    `quality` is None."""
    if quality is None:
        return value
    if isinstance(value, np.ndarray) and value.dtype == np.uint8 and value.ndim == 3 and value.shape[-1] == 3:
        return rgb(value, quality)
    if isinstance(value, dict):
        return {k: jpeg(v, quality) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [jpeg(v, quality) for v in value]
    return value


PROTOCOL = "thesis-remote/1"


class ObjectSession:
    """A session serving one object: CONTROL `{method, args}` calls its public method, or
    reads its attribute when it is not callable. Camera frames in replies go as JPEG."""

    label = ""
    accepted = {}

    def __init__(self, obj, quality=None):
        self.obj, self.quality = obj, quality

    def call(self, method, args):
        if method.startswith("_"):
            raise ProtocolError(ErrorCode.UNSUPPORTED, f"{method!r} is not served")
        attr = getattr(self.obj, method)
        return jpeg(attr(*args) if callable(attr) else attr, self.quality)

    def close(self):
        pass


def _resolve(factory):
    """A session factory, or its `module:attr` path imported on first use (so a box that
    never serves a policy never imports torch)."""
    if isinstance(factory, str):
        module, _, attr = factory.partition(":")
        return getattr(importlib.import_module(module), attr)
    return factory


class Server:
    """Hosts sessions: `kinds` maps a kind to `factory(body, options) -> session`, where a
    session has `accepted` (dict for the ACCEPTED reply), `label`, `call(method, args)`,
    optionally `observe(body)` (OBSERVATION -> ACTION), and `close()`. One session per
    kind at a time: a second client asking for a busy kind is refused as BUSY, while
    DESCRIBE always answers. A client that drops its connection closes its session."""

    def __init__(self, kinds, options=None):
        self.kinds = dict(kinds)
        self.options = dict(options or {})
        self.instance_id = new_id()
        self.slots = {kind: threading.Lock() for kind in self.kinds}
        self.sessions = {}

    def describe(self):
        return {"protocol": PROTOCOL, "instance_id": self.instance_id, "kinds": sorted(self.kinds),
                "busy": bool(self.sessions), "sessions": dict(self.sessions),
                **{k: str(v) for k, v in self.options.items()}}

    def _open(self, request):
        body = dict(request.body)
        kind = body.pop("kind", None)
        if kind not in self.kinds:
            raise ProtocolError(ErrorCode.UNSUPPORTED, f"no session kind {kind!r}: serving {sorted(self.kinds)}")
        if not self.slots[kind].acquire(blocking=False):
            raise ProtocolError(ErrorCode.BUSY, f"serving another client ({self.sessions.get(kind)}); stop it first")
        try:
            session = _resolve(self.kinds[kind])(body, self.options)
        except BaseException:
            self.slots[kind].release()
            raise
        self.sessions[kind] = session.label or kind
        print(f"session opened: {kind} {session.label}", flush=True)
        return kind, session

    def serve_client(self, conn):
        """One connection until it closes or ends its session. Errors go back to the
        client as ERROR envelopes; a bad request never costs the server."""
        kind, session, session_id = None, None, ""
        try:
            while True:
                try:
                    request = recv(conn)
                except ProtocolError as err:
                    print(f"undecodable request: {err}", flush=True)
                    return
                except (ConnectionError, EOFError, OSError):
                    return
                closing = False
                try:
                    message = request.message_type
                    if message is MessageType.DESCRIBE:
                        reply = request.reply(MessageType.DESCRIPTOR, self.describe())
                    elif message is MessageType.OPEN:
                        if session is not None:
                            raise ProtocolError(ErrorCode.BUSY, "this connection already has a session")
                        kind, session = self._open(request)
                        session_id = new_id()
                        reply = Envelope(MessageType.ACCEPTED, self.instance_id, session_id, request.generation,
                                         request.request_id, {**session.accepted, "instance_id": self.instance_id,
                                                              "session_id": session_id})
                    elif session is None or request.session_id != session_id:
                        raise ProtocolError(ErrorCode.STALE, "no open session with that id: OPEN one first")
                    elif message is MessageType.OBSERVATION and hasattr(session, "observe"):
                        reply = request.reply(MessageType.ACTION, session.observe(request.body))
                    elif message is MessageType.CONTROL and request.body.get("op") == "close":
                        reply, closing = request.reply(MessageType.ACK, {}), True
                    elif message is MessageType.CONTROL and "method" in request.body:
                        result = session.call(request.body["method"], list(request.body.get("args") or []))
                        reply = request.reply(MessageType.ACK, {"result": result})
                    else:
                        raise ProtocolError(ErrorCode.UNSUPPORTED, f"unsupported request {str(message)!r}")
                except ProtocolError as err:
                    print(f"refused {str(request.message_type)}: {err}", flush=True)
                    reply = request.error(err.code, str(err), details=err.details)
                except Exception:
                    traceback.print_exc()
                    reply = request.error(ErrorCode.EXECUTION, traceback.format_exc())
                send(conn, reply)
                if closing:
                    return
        finally:
            if session is not None:
                try:
                    session.close()
                finally:
                    self.sessions.pop(kind, None)
                    self.slots[kind].release()
                    print(f"session closed: {kind}", flush=True)


def serve(server, host="0.0.0.0", port=8080, ready=None, stop=None):
    """Accept clients until `stop` (a threading.Event) is set, each on its own thread."""
    sock = listen(host, port)
    sock.settimeout(0.2)
    if ready is not None:
        ready.set()

    def handle(conn, addr):
        print(f"client connected: {addr[0]}:{addr[1]}", flush=True)
        try:
            server.serve_client(conn)
        finally:
            conn.close()
            print(f"client disconnected: {addr[0]}:{addr[1]}", flush=True)

    try:
        while stop is None or not stop.is_set():
            try:
                conn, addr = sock.accept()
            except TimeoutError:
                continue
            conn.settimeout(None)
            conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            threading.Thread(target=handle, args=(conn, addr), daemon=True).start()
    finally:
        sock.close()


def status(address):
    """A running server's DESCRIPTOR body."""
    link = Link(address, timeout=10)
    try:
        request = Envelope(MessageType.DESCRIBE, request_id=new_id())
        return link.request(request, MessageType.DESCRIPTOR, 10, check_session=False).body
    finally:
        link.close()


class Session:
    """The client end of one session, opened on construction: `info` is the ACCEPTED body.
    Thread-safe. A timeout or dropped link closes the link (a late reply would desync it),
    so every later request raises ConnectionError until a new Session is opened."""

    def __init__(self, address, kind, body, timeout=10.0):
        self.address, self.timeout = address, timeout
        self.instance_id = self.session_id = ""
        self.generation = 0
        self.lock = threading.Lock()
        self.link = Link(address, timeout=timeout)
        self.info = self.request(MessageType.OPEN, MessageType.ACCEPTED, {"kind": kind, **body})
        self.instance_id, self.session_id = self.info["instance_id"], self.info["session_id"]

    @property
    def alive(self):
        return self.link is not None

    def request(self, message, expected, body, timeout=None):
        """One request, its checked reply's body. `timeout` seconds, default the session's."""
        with self.lock:
            if self.link is None:
                raise ConnectionError(f"link to {self.address} is closed")
            envelope = Envelope(message, self.instance_id, self.session_id, self.generation, new_id(), body)
            try:
                reply = self.link.request(envelope, expected, timeout or self.timeout,
                                          check_session=message is not MessageType.OPEN)
            except (OSError, ConnectionError):
                self._drop()
                raise
            return reply.body

    def call(self, method, *args, timeout=None):
        """Call `method(*args)` on the served object (or read the attribute)."""
        return self.request(MessageType.CONTROL, MessageType.ACK, {"method": method, "args": list(args)},
                            timeout)["result"]

    def _drop(self):
        if self.link is not None:
            self.link.close()
            self.link = None

    def close(self):
        try:
            if self.link is not None and self.session_id:
                self.request(MessageType.CONTROL, MessageType.ACK, {"op": "close"}, timeout=5.0)
        except Exception:  # noqa: BLE001 - closing is best effort; the server cleans up on drop
            pass
        with self.lock:
            self._drop()
