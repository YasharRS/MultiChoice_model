"""Object-mask corruption for new TRAIN augmentations; never rewrites stimuli."""
from dataclasses import asdict,dataclass
import hashlib
import numpy as np

@dataclass(frozen=True)
class GrayNoise:
    level:float
    mode:str="cumulative"
    seed:int=42
    gray:int=127
    jpeg_quality:int=95

    def __post_init__(self):
        if self.mode not in ("independent","cumulative") or not 0<=self.level<=1:raise ValueError("Unknown corruption mode/fraction")
        if self.seed<0 or not 0<=self.gray<=255 or not 1<=self.jpeg_quality<=100:raise ValueError("Invalid noise configuration")

def stable_seed(source_id,spec):
    if not source_id or "\\" in source_id or ":" in source_id or source_id.startswith("/"):raise ValueError("Use a canonical source ID, not a machine path")
    level="shared-prefix" if spec.mode=="cumulative" else format(spec.level,".8f")
    value=f"{spec.seed}|{source_id}|{spec.mode}|{level}"
    return int.from_bytes(hashlib.blake2b(value.encode(),digest_size=8).digest(),"little")

def corrupt(image,mask,source_id,spec):
    """Return gray pixels, selected-mask and audit metadata before JPEG encoding.

    Selection count differs from changed-pixel count when an original pixel was
    already gray. A mask is mandatory; no guessed/full-frame mask is substituted.
    """
    from PIL import Image
    rgb=np.asarray(image.convert("RGB") if isinstance(image,Image.Image) else image)
    m=np.asarray(mask)
    if rgb.dtype!=np.uint8 or rgb.ndim!=3 or rgb.shape[2]!=3 or m.shape!=rgb.shape[:2]:raise ValueError("Image/mask geometry or pixel type differs")
    if not np.isfinite(m).all():raise ValueError("Nonfinite foreground mask")
    visible=m>0;coordinates=np.flatnonzero(visible)
    if not len(coordinates):raise ValueError("Foreground mask is empty")
    seed=stable_seed(source_id,spec);order=np.random.default_rng(seed).permutation(len(coordinates))
    count=int(np.floor(len(coordinates)*spec.level));selected=np.zeros(m.shape,dtype=bool)
    selected.flat[coordinates[order[:count]]]=True
    gray=np.asarray(Image.fromarray(rgb).convert("L")).copy()
    before=gray.copy();gray[~visible]=spec.gray;gray[selected]=spec.gray
    audit=dict(spec=asdict(spec),source_id=source_id,derived_seed=seed,visible_pixels=len(coordinates),selected_pixels=count,
               changed_foreground_pixels=int(np.sum(selected&(before!=spec.gray))),
               mask_sha256=hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest(),
               grayscale="Pillow RGB to L",noise_units="fraction of alpha-positive foreground pixels",
               image_space_background=spec.gray,legacy_absolute_path_seed=False)
    return gray,selected,audit

def encode_jpeg(gray,quality=95):
    from PIL import Image
    import io
    if np.asarray(gray).dtype!=np.uint8 or np.asarray(gray).ndim!=2:raise ValueError("Expected uint8 grayscale pixels")
    stream=io.BytesIO();Image.fromarray(gray).save(stream,format="JPEG",quality=quality)
    return stream.getvalue()
