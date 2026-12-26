"""Bit-plane analysis for identifying hidden image patterns."""

from __future__ import annotations

import shutil
import tempfile
import warnings
from pathlib import Path

import numpy as np
from PIL import Image

from app.analyzers.base import AnalyzerContext, AnalyzerResult, BaseAnalyzer
from app.analyzers.registry import register_analyzer

PREVIEW_LIMIT = 4096
CHANNELS = ("red", "green", "blue", "alpha")
SEEDS = (42, 137, 256, 1024)


def is_16bit_grayscale(image: Image.Image) -> bool:
    return image.mode.startswith("I;16") or image.mode == "I"


def normalize_image(image: Image.Image) -> Image.Image:
    """Normalize an image into 8-bit RGBA."""
    if is_16bit_grayscale(image):
        values = np.clip(np.asarray(image), 0, 65535)
        upper_bytes = (values >> 8).astype(np.uint8)
        return Image.fromarray(upper_bytes).convert("RGBA")

    return image.convert("RGBA")


def extract_plane(channel: np.ndarray, bit: int) -> np.ndarray:
    """Extract a binary plane from one colour channel."""
    if not 0 <= bit <= 7:
        raise ValueError("Bit index must be between 0 and 7")

    return (channel >> bit) & 1


def binary_image(bits: np.ndarray) -> Image.Image:
    """Pack binary pixels into a 1-bit image."""
    height, width = bits.shape
    packed = np.packbits(bits, axis=1)

    return Image.frombytes(
        "1",
        (width, height),
        packed.tobytes(),
    )


def save_result(
    image: Image.Image,
    directory: Path,
    filename: str,
    files: list[str],
) -> None:
    """Save a lossless original and a preview when needed."""

    image.save(
        directory / filename,
        format="PNG",
        compress_level=1,
    )
    files.append(f"{directory.name}/{filename}")

    if max(image.size) > PREVIEW_LIMIT:
        image.thumbnail(
            (PREVIEW_LIMIT, PREVIEW_LIMIT),
            Image.Resampling.NEAREST,
        )

        preview = f"{Path(filename).stem}_preview.png"

        image.save(
            directory / preview,
            format="PNG",
            compress_level=1,
        )

        files.append(f"{directory.name}/{preview}")


def save_channel_planes(
    channel: np.ndarray,
    name: str,
    directory: Path,
    files: list[str],
) -> None:
    """Generate and save one plane at a time."""

    channel = np.ascontiguousarray(channel)

    for bit in range(8):
        with binary_image(extract_plane(channel, bit)) as plane:
            save_result(
                plane,
                directory,
                f"{name}_bit_{bit}.png",
                files,
            )


def decompose(
    image: Image.Image,
    directory: Path,
) -> list[str]:
    """Generate all bit planes and colour visualizations."""

    files: list[str] = []

    with normalize_image(image) as rgba:
        pixels = np.asarray(rgba)

        # Generate 32 RGBA bit planes.
        for index, name in enumerate(CHANNELS):
            save_channel_planes(
                pixels[:, :, index],
                name,
                directory,
                files,
            )

        # Combined RGB least significant bit visualization.
        lsb = (pixels[:, :, :3] & 1) * 255

        with Image.fromarray(lsb) as output:
            save_result(
                output,
                directory,
                "combined_lsb.png",
                files,
            )

        del lsb, pixels

        # Generate four deterministic colour remaps.
        with rgba.convert("RGB") as rgb:
            for seed in SEEDS:
                rng = np.random.default_rng(seed)

                lookup = [
                    int(value)
                    for _ in range(3)
                    for value in rng.permutation(256)
                ]

                with rgb.point(lookup) as output:
                    save_result(
                        output,
                        directory,
                        f"random_palette_{seed}.png",
                        files,
                    )

    # Preserve additional low-order bits of 16-bit grayscale.
    if is_16bit_grayscale(image):
        values = np.clip(np.asarray(image), 0, 65535)
        low_bytes = (values & 255).astype(np.uint8)

        save_channel_planes(
            low_bytes,
            "native16_low",
            directory,
            files,
        )

    return files


@register_analyzer
class BitPlaneAnalyzer(BaseAnalyzer):
    """Visualize individual colour-channel bit planes."""

    name = "bitplanes"
    label = "Bit-Plane Decomposition"
    supported_mimes = frozenset({"image/*"})
    timeout = 120.0

    def run(self, ctx: AnalyzerContext) -> AnalyzerResult:
        directory: Path | None = None

        try:
            with warnings.catch_warnings():
                warnings.simplefilter(
                    "error",
                    Image.DecompressionBombWarning,
                )

                with Image.open(ctx.file_path) as image:
                    width, height = image.size
                    source_mode = image.mode
                    native_16bit = is_16bit_grayscale(image)

                    ctx.result_dir.mkdir(
                        parents=True,
                        exist_ok=True,
                    )

                    directory = Path(
                        tempfile.mkdtemp(
                            prefix="bitplanes-",
                            dir=ctx.result_dir,
                        )
                    )

                    files = decompose(image, directory)

            return AnalyzerResult(
                status="nothing",
                summary=(
                    "Generated 32 RGBA bit planes, "
                    "RGB LSB and 4 palette remaps"
                ),
                files=files,
                meta={
                    "width": width,
                    "height": height,
                    "source_mode": source_mode,
                    "bit_planes": 32,
                    "native_low_planes": 8 if native_16bit else 0,
                    "palette_seeds": list(SEEDS),
                    "preview_limit": PREVIEW_LIMIT,
                    "generated_files": len(files),
                },
            )

        except (
            OSError,
            ValueError,
            Image.DecompressionBombError,
            Image.DecompressionBombWarning,
        ):
            if directory is not None:
                shutil.rmtree(directory, ignore_errors=True)

            return AnalyzerResult(
                status="error",
                summary="Unable to decompose the image safely",
            )