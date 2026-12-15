"""Open-vocabulary instance segmentation by text prompt (SAM3), for the agent harness's
arm.segment() and arm.locate().

`Segmenter()(image, "red cup")` returns every instance the text names in an RGB frame, best
first: [{"score", "box": [x0, y0, x1, y1] px, "mask": HxW bool}]. SAM3 (transformers'
Sam3Model, weights facebook/sam3) loads on first use, fp16 on CUDA, from the Hugging Face cache
only: fetch the gated weights once with `hf download facebook/sam3` (~3.5 GB). On an RTX 2060
it takes ~2 GB and ~0.4 s a frame.

Like utils/stereo.py's matcher it can run on another machine: `make_segmenter({"server":
host:port, ...})` gives a `RemoteSegmenter`, the same call, served by `scripts/serve.py`
(session kind `segment`, `SegmenterSession`). The frame crosses as JPEG and the masks come
back bit-packed, so a reply with a few instances is tens of kB.
"""

import numpy as np

DEFAULT_MODEL = "facebook/sam3"


class Segmenter:
    """SAM3 on this machine. `threshold` is the default score an instance must reach,
    `mask_threshold` binarizes its mask, `max_instances` caps how many come back."""

    def __init__(self, model=DEFAULT_MODEL, device="auto", threshold=0.4, mask_threshold=0.5, max_instances=20,
                 local_files_only=True):
        self.model_id, self.device_name = str(model), device
        self.local_files_only = bool(local_files_only)
        self.threshold, self.mask_threshold = float(threshold), float(mask_threshold)
        self.max_instances = int(max_instances)
        self.model = None

    def _load(self):
        import torch
        from transformers import Sam3Model, Sam3Processor

        if self.device_name == "auto":
            self.device = ("cuda" if torch.cuda.is_available()
                           else "mps" if torch.backends.mps.is_available() else "cpu")
        else:
            self.device = str(self.device_name)
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        try:
            self.processor = Sam3Processor.from_pretrained(self.model_id, local_files_only=self.local_files_only)
            model = Sam3Model.from_pretrained(self.model_id, dtype=self.dtype, local_files_only=self.local_files_only)
        except OSError as err:
            raise FileNotFoundError(f"SAM3 weights {self.model_id} are not in this machine's Hugging Face cache; "
                                    f"fetch them once with `hf download {self.model_id}`") from err
        self.model = model.to(self.device).eval()

    def __call__(self, image, text, threshold=None):
        import torch
        from PIL import Image

        if self.model is None:
            self._load()
        inputs = self.processor(images=Image.fromarray(np.asarray(image, np.uint8)), text=str(text),
                                return_tensors="pt").to(self.device)
        inputs["pixel_values"] = inputs["pixel_values"].to(self.dtype)
        with torch.inference_mode():
            outputs = self.model(**inputs)
        result = self.processor.post_process_instance_segmentation(
            outputs, threshold=self.threshold if threshold is None else float(threshold),
            mask_threshold=self.mask_threshold, target_sizes=inputs["original_sizes"].tolist())[0]
        scores = result["scores"].float().cpu().numpy()
        boxes = result["boxes"].float().cpu().numpy()
        masks = result["masks"].bool().cpu().numpy()
        order = np.argsort(-scores)[: self.max_instances]
        return [{"score": float(scores[i]), "box": [float(v) for v in boxes[i]], "mask": masks[i]} for i in order]

    def warmup(self, size=(672, 376)):
        """Load the model and run one pass, so the first real call doesn't pay for it."""
        w, h = size
        self(np.zeros((h, w, 3), np.uint8), "object")
        return self.device


def pack(instances, shape):
    """Instances -> wire arrays: scores (n,), boxes (n, 4), masks bit-packed by row (n, h, ceil(w/8));
    empty lists for none (the codec refuses zero-size arrays)."""
    h, w = shape
    if not instances:
        return {"scores": [], "boxes": [], "masks": [], "shape": [int(h), int(w)]}
    masks = np.stack([np.asarray(i["mask"], bool).reshape(h, w) for i in instances])
    return {"scores": np.array([i["score"] for i in instances], np.float32),
            "boxes": np.array([i["box"] for i in instances], np.float32).reshape(-1, 4),
            "masks": np.packbits(masks, axis=-1), "shape": [int(h), int(w)]}


def unpack(reply):
    h, w = reply["shape"]
    if len(reply["scores"]) == 0:
        return []
    masks = np.unpackbits(np.asarray(reply["masks"], np.uint8), axis=-1, count=w).astype(bool)
    return [{"score": float(s), "box": [float(v) for v in b], "mask": m}
            for s, b, m in zip(reply["scores"], reply["boxes"], masks)]


class SegmenterSession:
    """Server side of a remote segmenter (`scripts/serve.py`, kind `segment`): builds the
    client's Segmenter here; the server's `--device` stands in for `auto`."""

    def __init__(self, body, options):
        from thesis.utils.wire import ObjectSession

        kw = dict(body.get("options") or {})
        if kw.get("device", "auto") == "auto" and options.get("device"):
            kw["device"] = options["device"]
        self.segmenter = Segmenter(**kw)
        self.session = ObjectSession(self)
        self.label = self.segmenter.model_id
        self.accepted = {"model": self.segmenter.model_id}

    def segment(self, image, text, threshold=None):
        image = np.asarray(image, np.uint8)
        return pack(self.segmenter(image, text, threshold), image.shape[:2])

    def warmup(self, size):
        return str(self.segmenter.warmup(tuple(size)))

    def call(self, method, args):
        return self.session.call(method, args)

    def close(self):
        self.segmenter = None


class RemoteSegmenter:
    """A Segmenter served from another machine; same call as a local one. The frame crosses
    as JPEG at `jpeg_quality` (None for raw). A dropped link is reopened once per call."""

    def __init__(self, server, jpeg_quality=95, timeout_s=30.0, warmup_timeout_s=600.0, **options):
        self.server, self.options = str(server), options
        self.jpeg_quality = None if jpeg_quality is None else int(jpeg_quality)
        self.timeout_s, self.warmup_timeout_s = float(timeout_s), float(warmup_timeout_s)
        self.device = f"remote {self.server}"
        self.session = None

    def _session(self):
        from thesis.utils.wire import Session

        if self.session is None or not self.session.alive:
            self.session = Session(self.server, "segment", {"options": self.options}, timeout=self.timeout_s)
        return self.session

    def _call(self, method, *args, timeout):
        try:
            return self._session().call(method, *args, timeout=timeout)
        except (ConnectionError, OSError):
            self.session = None
            return self._session().call(method, *args, timeout=timeout)

    def __call__(self, image, text, threshold=None):
        from thesis.utils.wire import jpeg

        image = jpeg(np.ascontiguousarray(image, np.uint8), self.jpeg_quality)
        return unpack(self._call("segment", image, str(text), threshold, timeout=self.warmup_timeout_s))

    def warmup(self, size=(672, 376)):
        self.device = f"{self._call('warmup', list(size), timeout=self.warmup_timeout_s)} on {self.server}"
        return self.device

    def close(self):
        if self.session is not None:
            self.session.close()
            self.session = None


def make_segmenter(spec):
    """`agent.segment` ({server: host:port or null, model, threshold, ...}) -> a segmenter;
    `warmup` is the caller's."""
    spec = {k: v for k, v in dict(spec).items() if k != "warmup"}
    server = spec.pop("server", None)
    return RemoteSegmenter(server, **spec) if server else Segmenter(**spec)
