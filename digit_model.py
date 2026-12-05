"""Shared 28-by-28 Python classifier used by the simulator and server."""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

CLASSES = 10
STEPS = 32
THRESHOLD = 128
BATCH_SIZE = 256
DEFAULT_MODEL = Path(__file__).resolve().with_name("python_digits_0_9.npz")


def center_digit(path, light_on_dark):
    with Image.open(path) as image:
        gray = ImageOps.exif_transpose(image).convert("L")
    ink = gray if light_on_dark else ImageOps.invert(gray)
    if ink.getextrema()[0] == ink.getextrema()[1]:
        raise ValueError(f"{path} has no brightness variation")
    ink = ImageOps.autocontrast(ink)
    ink = ink.point([0 if level < 64 else level for level in range(256)])
    bounds = ink.getbbox()
    if bounds is None:
        raise ValueError(f"{path} has no visible stroke")
    digit = ink.crop(bounds)
    scale = 20 / max(digit.size)
    size = tuple(max(1, round(length * scale)) for length in digit.size)
    digit = digit.resize(size, Image.Resampling.LANCZOS)
    canvas = Image.new("L", (28, 28))
    canvas.paste(digit, ((28 - size[0]) // 2, (28 - size[1]) // 2))
    return canvas


def encode_input_spikes(pixels):
    potential = np.zeros_like(pixels, dtype=np.int16)
    spikes = np.empty((STEPS, *pixels.shape), dtype=bool)
    for tick in range(STEPS):
        integrated = np.maximum(potential - 1, 0) + pixels
        fired = integrated >= 256
        spikes[tick] = fired
        potential = integrated - 256 * fired
    return spikes


def output_spike_counts(input_spikes, weights, bias, shift):
    # Widen before summing up to 784 signed weights.
    weights = weights.astype(np.int32, copy=False)
    potential = np.zeros((input_spikes.shape[1], CLASSES), dtype=np.int32)
    counts = np.zeros_like(potential)
    for spikes in input_spikes:
        score = spikes @ weights + bias
        current = np.clip(THRESHOLD // 2 + (score >> shift), 1, 255)
        integrated = np.maximum(potential - 1, 0) + current
        fired = integrated >= THRESHOLD
        potential = integrated - fired * THRESHOLD
        counts += fired
    return counts


def predict_counts(pixels, weights, bias, shift):
    return np.concatenate([
        output_spike_counts(encode_input_spikes(pixels[start:start + BATCH_SIZE]),
                            weights, bias, shift)
        for start in range(0, len(pixels), BATCH_SIZE)
    ])


def read_model(path):
    with np.load(path) as saved:
        weights = saved["weights"]
        bias = saved["bias"]
        shift = int(saved["shift"])
        dataset = saved["dataset"].item()
    if weights.shape != (784, CLASSES) or bias.shape != (CLASSES,) or shift < 0:
        raise ValueError("Expected a 28-by-28, ten-output model")
    return (weights, bias, shift), dataset
