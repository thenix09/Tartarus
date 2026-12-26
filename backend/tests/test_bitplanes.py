from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app.analyzers import bitplanes
from app.analyzers.base import AnalyzerContext
from app.analyzers.bitplanes import BitPlaneAnalyzer, extract_plane


def analyze(path: Path, result_dir: Path):
    context = AnalyzerContext(
        file_path=path,
        result_dir=result_dir,
        mime="image/png",
    )
    return BitPlaneAnalyzer().run(context)


def artifacts(result, directory):
    return {
        Path(name).name: directory / name
        for name in result.files
    }


def test_extract_plane():
    channel = np.array([[0, 1, 128, 255]], dtype=np.uint8)

    np.testing.assert_array_equal(
        extract_plane(channel, 0),
        [[0, 1, 0, 1]],
    )

    np.testing.assert_array_equal(
        extract_plane(channel, 7),
        [[0, 0, 1, 1]],
    )


@pytest.mark.parametrize("bit", [-1, 8])
def test_invalid_bit(bit):
    with pytest.raises(ValueError):
        extract_plane(np.zeros((2, 2), dtype=np.uint8), bit)


def test_all_32_planes(tmp_path):
    pixels = np.array(
        [
            [[0, 1, 128, 255], [255, 128, 1, 0], [2, 4, 8, 16]],
            [[16, 32, 64, 128], [85, 170, 123, 45], [7, 8, 9, 10]],
        ],
        dtype=np.uint8,
    )

    source = tmp_path / "source.png"
    output = tmp_path / "results"

    Image.fromarray(pixels).save(source)

    result = analyze(source, output)
    files = artifacts(result, output)

    assert result.status == "nothing"
    assert len(result.files) == 37

    for index, channel in enumerate(bitplanes.CHANNELS):
        for bit in range(8):
            path = files[f"{channel}_bit_{bit}.png"]

            with Image.open(path) as plane:
                assert plane.mode == "1"
                assert plane.size == (3, 2)

                expected = ((pixels[:, :, index] >> bit) & 1) * 255

                np.testing.assert_array_equal(
                    np.asarray(plane.convert("L")),
                    expected,
                )

    with Image.open(files["combined_lsb.png"]) as lsb:
        np.testing.assert_array_equal(
            np.asarray(lsb),
            (pixels[:, :, :3] & 1) * 255,
        )


def test_palette_determinism(tmp_path):
    source = tmp_path / "source.png"

    pixels = np.random.default_rng(123).integers(
        0, 256, size=(16, 16, 3), dtype=np.uint8
    )
    Image.fromarray(pixels).save(source)

    first = analyze(source, tmp_path / "first")
    second = analyze(source, tmp_path / "second")

    first_files = artifacts(first, tmp_path / "first")
    second_files = artifacts(second, tmp_path / "second")

    for seed in bitplanes.SEEDS:
        name = f"random_palette_{seed}.png"

        assert first_files[name].read_bytes() == (
            second_files[name].read_bytes()
        )

    assert len({
        first_files[f"random_palette_{seed}.png"].read_bytes()
        for seed in bitplanes.SEEDS
    }) == 4


@pytest.mark.parametrize("mode", ["L", "P", "RGB", "RGBA"])
def test_supported_modes(tmp_path, mode):
    source = tmp_path / "source.png"
    Image.new(mode, (8, 8)).save(source)

    result = analyze(source, tmp_path / "results")

    assert result.status == "nothing"
    assert len(result.files) == 37


def test_16bit_grayscale(tmp_path):
    values = np.array(
        [[0, 257, 65535, 65280]],
        dtype=np.uint16,
    )

    source = tmp_path / "16bit.png"
    output = tmp_path / "results"

    Image.fromarray(values).save(source)

    result = analyze(source, output)
    files = artifacts(result, output)

    assert result.status == "nothing"
    assert len(result.files) == 45
    assert result.meta["native_low_planes"] == 8

    with Image.open(files["native16_low_bit_0.png"]) as plane:
        np.testing.assert_array_equal(
            np.asarray(plane.convert("L")),
            [[0, 255, 255, 0]],
        )


def test_preview_preserves_original(tmp_path, monkeypatch):
    monkeypatch.setattr(bitplanes, "PREVIEW_LIMIT", 4)

    source = tmp_path / "large.png"
    output = tmp_path / "results"

    Image.new("RGB", (10, 8), (123, 45, 67)).save(source)

    result = analyze(source, output)
    files = artifacts(result, output)

    assert len(result.files) == 74

    with Image.open(files["red_bit_0.png"]) as original:
        assert original.size == (10, 8)

    with Image.open(files["red_bit_0_preview.png"]) as preview:
        assert max(preview.size) <= 4


def test_invalid_image(tmp_path):
    source = tmp_path / "invalid.png"
    source.write_bytes(b"not a valid image")

    result = analyze(source, tmp_path / "results")

    assert result.status == "error"
    assert result.files == []

def test_palette_transparency(tmp_path):
    source = tmp_path / "transparent.png"
    output = tmp_path / "results"

    image = Image.new("P", (2, 1))
    image.putdata([0, 1])
    image.save(source, transparency=0)

    result = analyze(source, output)
    files = artifacts(result, output)

    with Image.open(files["alpha_bit_7.png"]) as plane:
        np.testing.assert_array_equal(
            np.asarray(plane.convert("L")),
            [[0, 255]],
        )


def test_registry_integration():
    from app.analyzers.registry import get_default_registry

    names = {
        analyzer.name
        for analyzer in get_default_registry().all()
    }

    assert "bitplanes" in names


def test_cleanup_on_failure(tmp_path, monkeypatch):
    source = tmp_path / "source.png"
    output = tmp_path / "results"

    Image.new("RGB", (8, 8)).save(source)

    def fail(*args, **kwargs):
        raise OSError("Simulated write failure")

    monkeypatch.setattr(bitplanes, "save_result", fail)

    result = analyze(source, output)

    assert result.status == "error"
    assert result.files == []
    assert not list(output.iterdir())


def test_source_image_unchanged(tmp_path):
    source = tmp_path / "original.png"
    Image.new("RGB", (8, 8), (123, 45, 67)).save(source)

    original = source.read_bytes()
    result = analyze(source, tmp_path / "results")

    assert result.status == "nothing"
    assert source.read_bytes() == original
