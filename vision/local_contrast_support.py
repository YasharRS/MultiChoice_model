"""A fixed local-support gate for the original DoG first-spike encoder."""

WINDOW = 5
MIN_CONTRAST = 12
MIN_NEIGHBORS = 4


def supported_contrast(image):
    """Keep a sample only where a local neighborhood has contrast support.

    The mask uses the current JPEG's grayscale values. The original 127 gray
    background is the reference level. No filled pixels or oracle masks enter.
    """
    import torch
    from torch.nn.functional import avg_pool2d

    if image.ndim != 4 or image.shape[0:2] != (1, 1) or not torch.is_floating_point(image):
        raise ValueError("Expected one grayscale float image in the pinned DoG input geometry")
    contrast = (image - 127.).abs()
    visible = (contrast >= MIN_CONTRAST).to(image.dtype)
    neighbors = avg_pool2d(visible, WINDOW, stride=1, padding=WINDOW // 2, divisor_override=1)
    return torch.where(neighbors >= MIN_NEIGHBORS, image, torch.full_like(image, 127.))


class SupportFilteredS1:
    """Preserve the pinned two channels, normalization, threshold and 30 bins."""

    def __init__(self, transform):
        if transform.profile != "gray_background" or transform.timesteps != 30:
            raise ValueError("Use the original gray-background S1 transform")
        self.transform = transform

    def paired(self, image):
        from torch import count_nonzero
        original = self.transform.to_tensor(image.convert("L")).unsqueeze(0) * 255.
        supported = supported_contrast(original)
        contrast = (original - 127.).abs() >= MIN_CONTRAST
        return self.encode(supported), int(count_nonzero(contrast)), int(count_nonzero(contrast & (supported == 127.)))

    def encode(self, supported):
        from torch.nn.functional import pad
        from SpykeTorch.functional import local_normalization
        from vision.preprocessing import safe_latency

        filtered = self.transform.filter(pad(supported, (6, 6, 6, 6), value=127.))
        return safe_latency(local_normalization(filtered, 8), self.transform.timesteps)
