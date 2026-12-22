from __future__ import annotations

import io
import json
import os
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).resolve().parent
RAMP = " .:-+*01#%@"
MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_COLUMNS = 300
MAX_ROWS = 600
MIN_IMAGE_COLUMNS = 40
MAX_IMAGE_PIXELS = 40_000_000
CELL_WIDTH = 8
CELL_HEIGHT = 14
SUPPORTED_FORMATS = {"PNG", "JPEG", "WEBP", "MPO"}
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


class InvalidFile(ValueError):
    pass


def identify_image(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "PNG"
    if data.startswith(b"\xff\xd8\xff"):
        return "JPEG"
    if len(data) >= 12 and data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "WEBP"
    return None


def parse_shro(text: str) -> dict:
    text = text.removeprefix("\ufeff")
    lines = re.split(r"\r\n|\n|\r", text)
    if text.endswith(("\n", "\r")) and lines and lines[-1] == "":
        lines.pop()
    if len(lines) < 3 or lines[0] != "SHRO 1":
        raise InvalidFile('Invalid SHRO file: the first line must be "SHRO 1".')

    header = re.fullmatch(r"cols=(\d+) rows=(\d+) mode=(color|matrix|white)", lines[1])
    if header is None:
        raise InvalidFile("Invalid SHRO file: expected cols, rows, and a supported mode.")
    cols, rows = int(header.group(1)), int(header.group(2))
    mode = header.group(3)
    if not 1 <= cols <= MAX_COLUMNS or not 1 <= rows <= MAX_ROWS:
        raise InvalidFile("Invalid SHRO file: columns must be 1–300 and rows must be 1–600.")
    if lines[2] != "---":
        raise InvalidFile("Invalid SHRO file: missing character-grid separator.")

    colors_at = 3 + rows
    expected = colors_at + (rows + 1 if mode == "color" else 0)
    if len(lines) != expected:
        raise InvalidFile("Invalid SHRO file: grid row count does not match its header.")

    chars = lines[3:colors_at]
    for index, line in enumerate(chars, start=1):
        if len(line) != cols:
            raise InvalidFile(f"Invalid SHRO file: character row {index} must contain exactly {cols} characters.")
        if any(char not in RAMP for char in line):
            raise InvalidFile(f"Invalid SHRO file: unsupported character in row {index}.")

    if mode == "color":
        if lines[colors_at] != "---":
            raise InvalidFile("Invalid SHRO file: missing color-grid separator.")
        for index, line in enumerate(lines[colors_at + 1 :], start=1):
            colors = line.split(" ")
            if len(colors) != cols or any(re.fullmatch(r"[0-9a-fA-F]{6}", color) is None for color in colors):
                raise InvalidFile(
                    f"Invalid SHRO file: color row {index} must contain {cols} six-digit hex colors."
                )

    return {"cols": cols, "rows": rows, "chars": chars}


def convert_image(data: bytes, columns: int) -> dict:
    try:
        with Image.open(io.BytesIO(data)) as source:
            if source.format not in SUPPORTED_FORMATS:
                raise InvalidFile("Unsupported image format. Use PNG, JPG, or WEBP.")
            if source.width * source.height > MAX_IMAGE_PIXELS:
                raise InvalidFile("This image has too many pixels to process safely.")
            image = ImageOps.exif_transpose(source).convert("RGBA")
    except InvalidFile:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
        raise InvalidFile("The image is damaged or could not be decoded.") from exc

    original_width, original_height = image.size
    if original_width < 1 or original_height < 1:
        raise InvalidFile("The image has invalid dimensions.")

    rows_per_column = original_height / original_width * CELL_WIDTH / CELL_HEIGHT
    cols = min(columns, MAX_COLUMNS)
    rows = max(1, round(cols * rows_per_column))
    if rows > MAX_ROWS:
        rows = MAX_ROWS
        cols = max(1, min(cols, int(rows / rows_per_column)))

    resized = image.resize((cols, rows), Image.Resampling.LANCZOS)
    black = Image.new("RGBA", resized.size, (0, 0, 0, 255))
    grayscale = Image.alpha_composite(black, resized).convert("L")
    grayscale = ImageOps.autocontrast(grayscale, cutoff=1)
    pixels = grayscale.tobytes()
    chars = []
    for row in range(rows):
        line = []
        for col in range(cols):
            brightness = pixels[row * cols + col]
            ramp_index = round(brightness / 255 * (len(RAMP) - 1))
            line.append(RAMP[ramp_index])
        chars.append("".join(line))

    return {
        "kind": "image",
        "original_width": original_width,
        "original_height": original_height,
        "artwork": {"cols": cols, "rows": rows, "chars": chars},
    }


class ViewerHandler(BaseHTTPRequestHandler):
    server_version = "SHROViewer/1.0"

    def _send_json(self, status: int, body: dict) -> None:
        payload = json.dumps(body, ensure_ascii=True).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(payload)

    def _is_same_origin_request(self) -> bool:
        origin = self.headers.get("Origin")
        if origin is None:
            return True
        try:
            host = urlsplit(f"//{self.headers.get('Host', '')}")
            parsed_origin = urlsplit(origin)
            if (
                not host.hostname
                or not parsed_origin.hostname
                or parsed_origin.scheme not in {"http", "https"}
                or parsed_origin.hostname.lower() != host.hostname.lower()
            ):
                return False
            default_port = 443 if parsed_origin.scheme == "https" else 80
            host_port = host.port or default_port
            origin_port = parsed_origin.port or default_port
            return host_port == origin_port
        except ValueError:
            return False

    def do_GET(self) -> None:
        if urlsplit(self.path).path not in {"/", "/index.html"}:
            self._send_json(404, {"error": "Not found."})
            return
        try:
            content = (ROOT / "index.html").read_bytes()
        except OSError:
            self._send_json(500, {"error": "The viewer page could not be read."})
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(content)

    def do_POST(self) -> None:
        if urlsplit(self.path).path != "/api/convert":
            self._send_json(404, {"error": "Not found."})
            return
        if not self._is_same_origin_request():
            self._send_json(403, {"error": "Requests must come from this SHRO Viewer."})
            return

        try:
            length = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self._send_json(400, {"error": "A valid Content-Length header is required."})
            return
        if length < 1:
            self._send_json(400, {"error": "The uploaded file is empty."})
            return
        if length > MAX_UPLOAD_BYTES:
            self._send_json(
                413,
                {
                    "error": (
                        "This file is larger than the 20 MB limit."
                    )
                },
            )
            return

        data = self.rfile.read(length)
        if len(data) != length:
            self._send_json(400, {"error": "The uploaded file was incomplete."})
            return

        query = parse_qs(urlsplit(self.path).query)
        try:
            columns = int(query.get("columns", ["120"])[0])
        except ValueError:
            self._send_json(400, {"error": "Detail must be a whole number from 40 to 300."})
            return
        if not MIN_IMAGE_COLUMNS <= columns <= MAX_COLUMNS:
            self._send_json(400, {"error": "Detail must be a whole number from 40 to 300."})
            return

        try:
            image_format = identify_image(data)
            if image_format is not None:
                result = convert_image(data, columns)
            else:
                try:
                    text = data.decode("utf-8", errors="strict")
                except UnicodeDecodeError as exc:
                    raise InvalidFile("This file is not a supported image or valid UTF-8 SHRO text.") from exc
                result = {"kind": "shro", "artwork": parse_shro(text)}
            self._send_json(200, result)
        except InvalidFile as exc:
            self._send_json(400, {"error": str(exc)})
        except (OSError, ValueError) as exc:
            self._send_json(400, {"error": f"Could not process this file: {exc}"})

    def log_message(self, format_string: str, *args) -> None:
        print(f"{self.client_address[0]} - {format_string % args}")


def main() -> None:
    host = os.environ.get("HOST") or ("0.0.0.0" if "PORT" in os.environ else "127.0.0.1")
    try:
        port = int(os.environ.get("PORT", "8000"))
    except ValueError as exc:
        raise ValueError("PORT must be a valid port number.") from exc
    if not 1 <= port <= 65535:
        raise ValueError("PORT must be between 1 and 65535.")

    address = (host, port)
    server = ThreadingHTTPServer(address, ViewerHandler)
    print(f"SHRO Viewer listening on {host}:{port}")
    if host in {"127.0.0.1", "localhost"}:
        print(f"Open http://{host}:{port} in your browser. Press Ctrl+C to stop.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping SHRO Viewer.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
