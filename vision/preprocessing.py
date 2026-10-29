"""Reference preprocessing and a named gray-background ablation."""
import torch
from torch.nn import functional as F
from torchvision import transforms
from SpykeTorch import functional as sf, utils

PROFILES = ("v31_reference", "gray_background")
SPYKETORCH_COMMIT = "aa302c77cb61de6ec64e40927313137a9855ec6a"


def safe_latency(image, timesteps=30):
    """Preserve pinned encoding for ordinary inputs; guard empty/sparse inputs.

    Sparse positive entries are placed, strongest first, one per leading bin.
    Remaining bins retain cumulative flags. No extra event is invented.
    """
    if image.ndim != 4 or image.shape[0] != 1 or timesteps < 1:
        raise ValueError("Expected (1,C,H,W) and positive number of bins")
    if not bool(torch.isfinite(image).all()) or bool((image < 0).any()):
        raise ValueError("Latency input must be finite and nonnegative")
    count = int(torch.count_nonzero(image))
    if count >= timesteps:
        return utils.Intensity2Latency(timesteps)(image).sign().byte()
    result = torch.zeros((timesteps,) + tuple(image.shape[1:]), dtype=torch.uint8,
                         device=image.device)
    if count:
        flat = image.flatten()
        idx = torch.argsort(flat, descending=True, stable=True)[:count]
        view = result.reshape(timesteps, -1)
        for t, position in enumerate(idx):
            view[t:, position] = 1
    return result


class S1Transform:
    def __init__(self, profile="v31_reference", timesteps=30):
        if profile not in PROFILES:
            raise ValueError(f"Unknown preprocessing profile: {profile}")
        self.profile, self.timesteps = profile, timesteps
        self.to_tensor = transforms.ToTensor()
        kernels = [utils.DoGKernel(7, 1, 2), utils.DoGKernel(7, 2, 1)]
        self.filter = utils.Filter(kernels, padding=6 if profile == PROFILES[0] else 0,
                                   thresholds=50)

    def dog(self, image):
        image = self.to_tensor(image.convert("L")) * 255
        image = image.unsqueeze(0)
        if self.profile == "gray_background":
            # Image-space background, NOT spike-space padding.
            image = F.pad(image, (6, 6, 6, 6), value=127)
        return self.filter(image)

    def __call__(self, image):
        return safe_latency(sf.local_normalization(self.dog(image), 8), self.timesteps)

    def metadata(self):
        return dict(profile=self.profile, timesteps=self.timesteps, grayscale=True,
                    intensity_scale=255, dog_kernel=7, dog_sigmas=[[1, 2], [2, 1]],
                    dog_threshold=50, dog_padding=6, local_normalization=8,
                    image_padding_value=0 if self.profile == PROFILES[0] else 127,
                    spike_padding_value=0, encoder_commit=SPYKETORCH_COMMIT,
                    sparse_policy="one_positive_entry_per_leading_bin",
                    time_units="ordered_latency_bins_not_ms")
