"""Windows SmolVLM color discrimination smoke test. No network access."""
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory


def solid(path, bgr):
    # BMP rows of 32 pixels are already aligned to four bytes.
    pixels = bytes(bgr)*32*32
    header = struct.pack("<2sIHHI", b"BM", 54+len(pixels), 0, 0, 54)
    info = struct.pack("<IiiHHIIiiII", 40, 32, 32, 1, 24, 0, len(pixels), 0, 0, 0, 0)
    path.write_bytes(header+info+pixels)


def main(exe, folder):
    root = Path(folder)
    args = [exe, "--experimental-cpu", "-m", str(root/"SmolVLM-256M-Instruct-Q8_0.gguf"),
            "--mmproj", str(root/"mmproj-SmolVLM-256M-Instruct-f16.gguf"),
            "-p", "What color is this image?", "-n", "12", "--image"]
    with TemporaryDirectory(dir=Path.cwd()) as tmp:
        image = Path(tmp)/"sample.bmp"
        for label, color in [("red", (0, 0, 255)), ("blue", (255, 0, 0))]:
            solid(image, color)
            result = subprocess.run(args+[str(image)], text=True, capture_output=True, timeout=180)
            assert result.returncode == 0, result.stderr
            print(label, result.stdout.strip())
            assert label in result.stdout.lower()
        image.write_bytes(b"invalid")
        result = subprocess.run(args+[str(image)], text=True, capture_output=True, timeout=60)
        assert result.returncode != 0 and "cannot decode" in result.stderr


if __name__ == "__main__":
    main(*sys.argv[1:])
