#!/usr/bin/env python3
"""
Mesure le temps d’un POST /ocr/captcha sur une image locale, en mode complet (fast=false).

Exemple :
  python tools/bench_one_captcha.py --url http://127.0.0.1:9889 --image _test_captcha/Captcha/RLJW.jpg --repeat 2
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main() -> int:
    p = argparse.ArgumentParser(description="Benchmark POST /ocr/captcha sur un fichier.")
    p.add_argument("--url", default="http://127.0.0.1:9889", help="Base du service (sans slash final)")
    p.add_argument("--image", required=True, type=Path, help="Chemin JPG/PNG")
    p.add_argument("--repeat", type=int, default=2, help="Nombre de requêtes successives")
    p.add_argument("--fast", action="store_true", help="Utiliser ?fast=true au lieu du mode complet")
    args = p.parse_args()
    img = args.image.resolve()
    if not img.is_file():
        print(f"Fichier introuvable: {img}", file=sys.stderr)
        return 1

    base = args.url.rstrip("/")
    q = "fast=true" if args.fast else "fast=false"
    url = f"{base}/ocr/captcha?{q}"
    times: list[float] = []
    last_key = ""
    for i in range(args.repeat):
        t0 = time.perf_counter()
        r = subprocess.run(
            [
                "curl.exe",
                "-sS",
                "--max-time",
                "600",
                "-X",
                "POST",
                url,
                "-F",
                f"file=@{img}",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        elapsed = time.perf_counter() - t0
        times.append(elapsed)
        if r.returncode != 0:
            print(f"curl erreur {r.returncode}: {r.stderr[:500]}", file=sys.stderr)
            return r.returncode or 1
        try:
            data = json.loads(r.stdout)
        except json.JSONDecodeError:
            print(r.stdout[:2000], file=sys.stderr)
            return 1
        last_key = str(data.get("captcha_match_key", ""))
        print(
            f"run {i + 1}/{args.repeat}: {elapsed:.2f}s | "
            f"captcha_text={data.get('captcha_text')!r} match_key={last_key!r} "
            f"pipeline={data.get('crop', {}).get('pipeline')}"
        )
    print(f"temps: min={min(times):.2f}s max={max(times):.2f}s moy={sum(times)/len(times):.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
