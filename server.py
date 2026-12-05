"""Serve the digit verifier from the computer running the classifier."""
import argparse
import base64
import binascii
import hmac
import io
import json
import os
import secrets
import socket
import sys
import tempfile
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

import numpy as np
from PIL import Image, UnidentifiedImageError

from digit_model import DEFAULT_MODEL, center_digit, predict_counts, read_model

ROOT = Path(__file__).resolve().parent
LIMIT = 20 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 30_000_000


SHARPENING = {"off": 0.0, "mild": 0.25, "strong": 0.5}


def sharpen_pixels(pixels, strength):
    if strength == 0:
        return pixels
    grid = pixels.reshape(28, 28).astype(np.float32)
    padded = np.pad(grid, 1, mode="edge")
    neighbors = (padded[:-2, 1:-1] + padded[2:, 1:-1]
                 + padded[1:-1, :-2] + padded[1:-1, 2:]) / 4
    sharpened = grid + strength * (grid - neighbors)
    return np.clip(np.rint(sharpened), 0, 255).astype(np.int32).ravel()


def preview_url(image):
    preview = io.BytesIO()
    image.save(preview, format="PNG")
    return "data:image/png;base64," + base64.b64encode(preview.getvalue()).decode("ascii")


class Handler(BaseHTTPRequestHandler):
    def send_data(self, status, data, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def send_json(self, status, data):
        self.send_data(status, json.dumps(data).encode(), "application/json")

    def do_GET(self):
        if urlsplit(self.path).path == "/":
            page = (ROOT / "index.html").read_bytes()
            if self.server.key is None:
                page = page.replace(b'name="pairing-required" content="yes"',
                                    b'name="pairing-required" content="no"', 1)
            self.send_data(200, page, "text/html; charset=utf-8")
        else:
            self.send_json(404, {"error": "Page not found."})

    def do_POST(self):
        route = urlsplit(self.path)
        if route.path != "/classify":
            self.send_json(404, {"error": "Page not found."})
            return
        if self.server.key is not None and not hmac.compare_digest(
            self.headers.get("X-Digit-Key", "").encode(), self.server.key.encode()
        ):
            self.send_json(403, {"error": "Open the full phone URL printed on the computer."})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= LIMIT:
            self.send_json(400, {"error": "Choose a photo under 20 MB."})
            return
        query = parse_qs(route.query)
        sharpening = query.get("sharpening", ["off"])[0]
        if sharpening not in SHARPENING:
            self.send_json(400, {"error": "Choose Off, Mild, or Strong sharpening."})
            return
        expected = query.get("expected", [""])[0]
        if expected not in ("", *map(str, range(10))):
            self.send_json(400, {"error": "Expected digit must be between 0 and 9."})
            return
        try:
            self.connection.settimeout(30)
            photo = self.rfile.read(length)
            if len(photo) != length:
                raise ValueError("Photo transfer ended early.")
            with Image.open(io.BytesIO(photo), formats=("JPEG", "PNG", "WEBP")) as source:
                image_format = source.format.lower()
                if source.width * source.height > Image.MAX_IMAGE_PIXELS:
                    raise ValueError("Choose a photo under 30 megapixels.")
            canvas = center_digit(io.BytesIO(photo), query.get("light") == ["1"])
            raw_pixels = np.asarray(canvas, dtype=np.int32).ravel()
        except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError, binascii.Error):
            self.send_json(422, {"error": "Use a clear JPEG, PNG, or WebP photo under 30 megapixels with a visible digit. For HEIC, try the phone camera in the page or choose JPEG."})
            return

        pixels = sharpen_pixels(raw_pixels, SHARPENING[sharpening])
        counts = predict_counts(pixels[None, :], *self.server.model)[0]
        prediction = int(counts.argmax())
        result = {
            "id": uuid.uuid4().hex,
            "prediction": prediction,
            "spikes": counts.tolist(),
            "tie": bool(np.count_nonzero(counts == counts[prediction]) > 1),
            "expected": int(expected) if expected else None,
            "match": prediction == int(expected) if expected else None,
            "pixels": pixels.tolist(),
            "sharpening": sharpening,
            "input_width": canvas.width,
            "input_height": canvas.height,
        }
        classifier_input = Image.fromarray(pixels.astype(np.uint8).reshape(28, 28))
        try:
            with tempfile.TemporaryDirectory(dir=self.server.output) as directory:
                capture = Path(directory) / result["id"]
                capture.mkdir()
                (capture / f"original.{image_format}").write_bytes(photo)
                canvas.save(capture / "input_28x28_raw.png")
                classifier_input.save(capture / "input_28x28.png")
                (capture / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
                (capture / "verification_vector.txt").write_text(
                    " ".join(map(str, [*pixels, *counts, prediction])) + "\n", encoding="ascii"
                )
                capture.rename(self.server.output / result["id"])
        except OSError:
            self.send_json(500, {"error": "The computer could not save the capture. Check the output folder."})
            return
        result["preview"] = preview_url(classifier_input)
        result["raw_preview"] = preview_url(canvas)
        self.send_json(200, result)


def print_phone_qr(url):
    try:
        from qrcode import QRCode
    except ModuleNotFoundError:
        print(f'Install qrcode to display a QR code: "{sys.executable}" -m pip install qrcode', flush=True)
        return

    qr = QRCode()
    qr.add_data(url)
    qr.make(fit=True)
    print("Scan with your phone camera to open this URL.", flush=True)
    if sys.stdout.isatty():
        qr.print_ascii(tty=True)
    else:
        # Encode the complete diagram before writing, so legacy consoles can fall back cleanly.
        diagram = io.StringIO()
        qr.print_ascii(out=diagram, invert=True)
        try:
            print(diagram.getvalue(), end="", flush=True)
        except UnicodeEncodeError:
            print("Open the phone URL above to connect.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0" if os.environ.get("PORT") else "127.0.0.1")
    parser.add_argument("--port", type=int, default=os.environ.get("PORT", 8765))
    parser.add_argument("--output", type=Path, default=ROOT / "captures")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = parser.parse_args()
    try:
        model, _ = read_model(args.model)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(f"Could not load model: {exc}")
    args.output.mkdir(parents=True, exist_ok=True)
    with ThreadingHTTPServer((args.host, args.port), Handler) as server:
        public_url = os.environ.get("RENDER_EXTERNAL_URL")
        server.key = None if public_url else secrets.token_urlsafe(18)
        server.model = model
        server.output = args.output.resolve()
        if public_url:
            print(f"Open {public_url} on your phone.", flush=True)
        else:
            hosts = ["127.0.0.1"] if args.host == "0.0.0.0" else [args.host]
            if args.host == "0.0.0.0":
                try:
                    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                        route.connect(("192.0.2.1", 80))
                        address = route.getsockname()[0]
                    if address not in hosts:
                        hosts.append(address)
                except OSError:
                    pass
            for index, host in enumerate(hosts):
                note = "This is for computer" if index == 0 else "this url is for your phone"
                url = f"http://{host}:{server.server_port}/#{server.key}"
                print(f"Open {url}  ({note})", flush=True)
                if index > 0:
                    print_phone_qr(url)
        print(f"Saving photos to {server.output}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
