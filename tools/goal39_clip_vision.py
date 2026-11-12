"""Offline OpenAI CLIP ViT-B/32 visual projection for an outcome-blind diagnostic."""

from collections import OrderedDict
from hashlib import file_digest
from io import BytesIO
from itertools import islice
import json
from math import prod
from pathlib import Path
from struct import unpack

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn.functional import normalize
from torchvision.transforms import CenterCrop, Compose, InterpolationMode, Normalize, Resize, ToTensor


MODEL_REVISION = "a6f597a30f7b82c51704746581f9a4e41421e878"
MODEL_SHA256 = "e6d1bd7789aa45192b3bf90570a789b478bae1b74ebcce7eddd908e83a2b7c31"
WEIGHTS_SHA256 = MODEL_SHA256
MODEL_BYTES = 605143284
MODEL_CARD = f"https://huggingface.co/timm/vit_base_patch32_clip_224.openai/tree/{MODEL_REVISION}"
PUBLIC_WEIGHTS = f"https://huggingface.co/timm/vit_base_patch32_clip_224.openai/blob/{MODEL_REVISION}/open_clip_model.safetensors"
OPENAI_REFERENCE = "https://github.com/openai/CLIP/tree/main/clip"
IMAGE_SIZE = 224
WIDTH = 768
DIMENSION = 512
BLOCKS = 12
HEADS = 12


def default_weights():
    return (Path.home() / ".cache/huggingface/hub/models--timm--vit_base_patch32_clip_224.openai"
            / "snapshots" / MODEL_REVISION / "open_clip_model.safetensors")


def _rgb(image):
    return image.convert("RGB")


_TRANSFORM = Compose([
    Resize(IMAGE_SIZE, interpolation=InterpolationMode.BICUBIC),
    CenterCrop(IMAGE_SIZE),
    _rgb,
    ToTensor(),
    Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)),
])


def preprocess(payload):
    """Apply the OpenAI CLIP reference Pillow preprocessing to exact JPEG bytes."""
    with Image.open(BytesIO(payload)) as image:
        if image.format != "JPEG":
            raise ValueError("Expected original JPEG bytes")
        return _TRANSFORM(image)


class _QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.MultiheadAttention(WIDTH, HEADS)
        self.ln_1 = nn.LayerNorm(WIDTH)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(WIDTH, 4 * WIDTH)),
            ("gelu", _QuickGELU()),
            ("c_proj", nn.Linear(4 * WIDTH, WIDTH)),
        ]))
        self.ln_2 = nn.LayerNorm(WIDTH)

    def forward(self, x):
        qkv = self.ln_1(x)
        x = x + self.attn(qkv, qkv, qkv, need_weights=False)[0]
        return x + self.mlp(self.ln_2(x))


class _VisionTower(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, WIDTH, 32, stride=32, bias=False)
        self.class_embedding = nn.Parameter(torch.empty(WIDTH))
        self.positional_embedding = nn.Parameter(torch.empty(50, WIDTH))
        self.ln_pre = nn.LayerNorm(WIDTH)
        self.transformer = nn.Module()
        self.transformer.resblocks = nn.Sequential(*(_Block() for _ in range(BLOCKS)))
        self.ln_post = nn.LayerNorm(WIDTH)
        self.proj = nn.Parameter(torch.empty(WIDTH, DIMENSION))

    def forward(self, x):
        patches = self.conv1(x).flatten(2).transpose(1, 2)
        cls = self.class_embedding.reshape(1, 1, WIDTH).expand(x.shape[0], -1, -1)
        tokens = self.ln_pre(torch.cat((cls, patches), dim=1) + self.positional_embedding)
        encoded = self.transformer.resblocks(tokens.transpose(0, 1))
        return self.ln_post(encoded[0]) @ self.proj


def _state_from_verified_file(path, expected):
    if path.stat().st_size != MODEL_BYTES:
        raise ValueError("Cached public CLIP checkpoint has an unexpected length")
    with path.open("rb") as stream:
        if file_digest(stream, "sha256").hexdigest() != MODEL_SHA256:
            raise ValueError("Cached public CLIP checkpoint differs from the pinned SHA256")
    state = {}
    with path.open("rb") as stream:
        size = unpack("<Q", stream.read(8))[0]
        if not 0 < size <= 1024**2:
            raise ValueError("Unexpected safetensors header length")
        header = json.loads(stream.read(size))
        start = 8 + size
        visual = {key[7:]: value for key, value in header.items() if key.startswith("visual.")}
        if visual.keys() != expected.keys():
            raise ValueError("Checkpoint vision tower is incomplete or incompatible")
        for key, tensor in expected.items():
            spec = visual[key]
            left, right = spec["data_offsets"]
            if (tuple(spec["shape"]) != tuple(tensor.shape) or spec["dtype"] != "F32"
                    or not 0 <= left <= right <= MODEL_BYTES - start
                    or right - left != 4 * prod(tensor.shape)):
                raise ValueError(f"Unexpected checkpoint tensor dimensions: {key}")
            stream.seek(start + left)
            data = np.frombuffer(stream.read(right - left), dtype="<f4").copy()
            state[key] = torch.from_numpy(data.reshape(tuple(tensor.shape)))
    return state


def load_encoder(path=None):
    """Open only the pinned local checkpoint, retain no text-tower parameters."""
    path = default_weights() if path is None else Path(path)
    with torch.device("meta"):
        encoder = _VisionTower()
    encoder.load_state_dict(_state_from_verified_file(path, encoder.state_dict()), strict=True, assign=True)
    return encoder.eval().requires_grad_(False)


@torch.inference_mode()
def embed_batch(encoder, payloads):
    images = torch.stack([preprocess(payload) for payload in payloads])
    projected = encoder(images)
    if projected.shape != (len(images), DIMENSION) or not torch.isfinite(projected).all():
        raise ValueError("Invalid CLIP projection")
    if not torch.all(torch.linalg.vector_norm(projected, dim=1) > 0):
        raise ValueError("Degenerate CLIP projection")
    return normalize(projected, dim=1).numpy()


def encode(payloads, checkpoint=None, *, batch_size=8, threads=2):
    """Return one unit-normalized 512D visual embedding per supplied JPEG."""
    if batch_size < 1 or threads < 1:
        raise ValueError("Batch size and thread count must be positive")
    encoder = load_encoder(checkpoint)
    batches = []
    remaining = iter(payloads)
    prior_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(threads)
        while batch := list(islice(remaining, batch_size)):
            batches.append(embed_batch(encoder, batch))
    finally:
        torch.set_num_threads(prior_threads)
    if not batches:
        raise ValueError("No original JPEGs to encode")
    return np.concatenate(batches)
