#!/usr/bin/env python3
"""Smoke test for a built GlyphToon binary: start it, then open / scan / render / save a page several times."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request

from PIL import Image, ImageDraw, ImageFont


def make_page(path):
    im = Image.new("RGB", (600, 500), "white")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.load_default(size=40)
    except TypeError:
        font = ImageFont.load_default()
    d.ellipse((60, 60, 420, 240), outline="black", width=3)
    d.text((110, 120), "HELLO WORLD", font=font, fill="black")
    d.text((100, 330), "WHO ARE YOU?", font=font, fill="black")
    im.save(path)


def call(base, path, data=None, headers=None, timeout=600):
    req = urllib.request.Request(base + path, data=data, headers=headers or {}, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exe", required=True)
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--port", type=int, default=8799)
    args = ap.parse_args()

    home = tempfile.mkdtemp(prefix="gt-smoke-")
    page = os.path.join(home, "page.png")
    make_page(page)
    seed = os.environ.get("GLYPHTOON_SEED_MODELS")  # optional: reuse already-downloaded models
    if seed and os.path.isdir(seed):
        shutil.copytree(seed, os.path.join(home, "models"))
    env = dict(os.environ, GLYPHTOON_HOME=home)
    proc = subprocess.Popen([os.path.abspath(args.exe), "--port", str(args.port), "--no-browser"], env=env)
    base = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(60):
            try:
                if call(base, "/api/settings", timeout=2)[0] == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            sys.exit("server did not start")
        code, body = call(base, "/api/fonts")
        fonts = json.loads(body)
        assert code == 200 and fonts, "no fonts found on this machine"
        fid = fonts[0]["id"]
        raw = open(page, "rb").read()
        for cycle in range(args.cycles):
            code, body = call(base, "/api/open", raw, {"X-Filename": "page.png"})
            assert code == 200, body
            pid = json.loads(body)["id"]
            code, body = call(base, f"/api/scan/{pid}", b"{}")
            assert code == 200, f"scan failed: {body[:300]}"
            blocks = json.loads(body)["blocks"]
            assert blocks, "scan found no text"
            req = json.dumps({"font_id": fid, "settings": {}, "blocks": [{"id": b["id"], "text": "TEST", "enabled": True} for b in blocks]}).encode()
            for fmt in ("png", "jpg"):
                code, body = call(base, f"/api/render/{pid}?fmt={fmt}", req)
                assert code == 200 and len(body) > 1000, f"render {fmt} failed: {body[:200]}"
            code, body = call(base, f"/api/render/{pid}?fmt=psd", req)
            assert code == 200 and body[:4] == b"8BPS", "psd export failed"
            code, body = call(base, f"/api/save/{pid}?fmt=png", req)
            assert code == 200 and os.path.isfile(json.loads(body)["path"]), body
            assert call(base, "/api/close_page", json.dumps({"id": pid}).encode())[0] == 200
            print(f"cycle {cycle + 1}/{args.cycles} ok ({len(blocks)} bubbles)")
        print("smoke test passed")
    finally:
        proc.terminate()
        try:
            proc.wait(10)
        except Exception:
            proc.kill()
        shutil.rmtree(home, ignore_errors=True)


if __name__ == "__main__":
    main()
