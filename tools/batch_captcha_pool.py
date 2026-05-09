"""
Test batch du pipeline /ocr/captcha sur un dossier de JPG (nom fichier = texte attendu).

Usage (depuis le dossier ocr-service, après pip install -r requirements.txt) :

    python tools/batch_captcha_pool.py
    python tools/batch_captcha_pool.py --http-base http://127.0.0.1:9888 --workers 4 --fast

Chaque ligne de résultat inclut le temps de traitement (secondes) pour cette image.
En mode --http-base, les images sont traitées en parallèle (plusieurs requêtes au service).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

# Répertoire racine du service
_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

os.chdir(_ROOT)

_print_lock = threading.Lock()


def _captcha_match_key(s: str) -> str:
    return "".join(re.findall(r"[A-Za-z0-9]", s or "")).casefold()


def _run_http_one(
    p: Path,
    *,
    http_base: str,
    fast: bool,
    timeout_sec: int,
) -> tuple[str, bool, float, str, str, str, str]:
    """
    Retourne (filename, match, elapsed_s, expected, got, roi, pipe) ou ERR dans got.
    """
    t0 = time.perf_counter()
    expected = re.sub(r"[^A-Za-z0-9]", "", p.stem)
    exp_key = _captcha_match_key(expected)
    url = f"{http_base.rstrip('/')}/ocr/captcha" + ("?fast=true" if fast else "")
    win = os.name == "nt"
    curl = "curl.exe" if win else "curl"
    cmd = [
        curl,
        "-s",
        "--max-time",
        str(timeout_sec),
        "-X",
        "POST",
        url,
        "-F",
        f"file=@{p.resolve()}",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec + 30,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.perf_counter() - t0
        return (p.name, False, elapsed, expected, "", "?", "?", "TIMEOUT")
    elapsed = time.perf_counter() - t0
    raw = (proc.stdout or "").strip()
    if proc.returncode != 0 or not raw:
        err = (proc.stderr or "")[:200]
        return (p.name, False, elapsed, expected, f"ERR_HTTP_{proc.returncode}", "?", "?", err)
    try:
        j = json.loads(raw)
    except json.JSONDecodeError as exc:
        return (p.name, False, elapsed, expected, "ERR_JSON", "?", "?", str(exc)[:120])
    got = re.sub(r"[^A-Za-z0-9]", "", str(j.get("captcha_text") or ""))
    got_key = str(j.get("captcha_match_key") or "") or _captcha_match_key(got)
    match = got_key == exp_key
    crop = j.get("crop") or {}
    method = str(crop.get("roi_method", "?"))
    pipe = str(crop.get("pipeline", "?"))
    return (p.name, match, elapsed, expected, got, method, pipe, "")


def run_http_parallel(args: argparse.Namespace, _d: Path, jpgs: list[Path]) -> int:
    workers = max(1, min(int(args.workers), len(jpgs)))
    print(
        f"Mode HTTP parallèle : {len(jpgs)} image(s), {workers} worker(s), base={args.http_base!r}, fast={args.fast}",
        flush=True,
    )
    wall0 = time.perf_counter()
    ok = 0
    rows: list[tuple[str, bool, float, str, str, str, str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                _run_http_one,
                p,
                http_base=args.http_base.strip(),
                fast=bool(args.fast),
                timeout_sec=int(args.http_timeout),
            ): p
            for p in jpgs
        }
        for fut in as_completed(futs):
            row = fut.result()
            rows.append(row)
            name, match, elapsed, expected, got, roi, pipe, err = row
            if match:
                ok += 1
            with _print_lock:
                if got.startswith("ERR") or err == "TIMEOUT":
                    print(f"{name}\tKO\t{elapsed:.3f}s\t{expected}\t{got}\t{err}", flush=True)
                else:
                    print(
                        f"{name}\t{'OK' if match else 'KO'}\t{elapsed:.3f}s\t"
                        f"expected={expected}\tgot={got}\troi={roi}\tpipe={pipe}",
                        flush=True,
                    )
    wall = time.perf_counter() - wall0
    sum_img = sum(r[2] for r in rows)
    avg = sum_img / len(rows) if rows else 0.0
    print(
        f"\nRésumé: {ok}/{len(jpgs)} OK — mur {wall:.3f}s (chevauchement), "
        f"somme durées images {sum_img:.3f}s, moyenne {avg:.3f}s / image",
        flush=True,
    )
    return 0 if ok == len(jpgs) else 1


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dir",
        type=Path,
        default=_ROOT / "_test_captcha" / "Captcha",
        help="Dossier contenant les *.jpg",
    )
    parser.add_argument(
        "--fast",
        action="store_true",
        help="Mode rapide (même logique que ?fast=true / OCR_CAPTCHA_FAST).",
    )
    parser.add_argument(
        "--http-base",
        type=str,
        default="",
        help="Ex. http://127.0.0.1:9888 — requêtes HTTP en parallèle (pas de Paddle dans ce processus).",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=3,
        help="Nombre de requêtes simultanées (mode --http-base).",
    )
    parser.add_argument(
        "--http-timeout",
        type=int,
        default=300,
        help="Timeout curl par image (secondes).",
    )
    args = parser.parse_args()
    d: Path = args.dir
    if not d.is_dir():
        print(f"Dossier introuvable: {d}", file=sys.stderr)
        return 2

    jpgs = sorted(d.glob("*.jpg"))
    if not jpgs:
        print(f"Aucun JPG dans {d}", file=sys.stderr)
        return 1

    if args.http_base.strip():
        return run_http_parallel(args, d, jpgs)

    from paddleocr import PaddleOCR

    import app as app_mod

    app_mod._ocr_engine = PaddleOCR(**app_mod._build_paddle_kwargs())
    print("PaddleOCR (page) initialisé.", flush=True)

    from fastapi import UploadFile

    ok = 0
    total_s = 0.0
    n_done = 0
    for p in jpgs:
        expected = re.sub(r"[^A-Za-z0-9]", "", p.stem)
        with open(p, "rb") as f:
            data = f.read()
        uf = UploadFile(filename=p.name, file=io.BytesIO(data))
        t0 = time.perf_counter()
        try:
            r = app_mod.run_captcha_mtcaptcha_pipeline(uf, fast=args.fast)
        except Exception as exc:  # noqa: BLE001
            elapsed = time.perf_counter() - t0
            total_s += elapsed
            n_done += 1
            print(f"{p.name}\tERR\t{elapsed:.3f}s\t{exc}", flush=True)
            continue
        elapsed = time.perf_counter() - t0
        total_s += elapsed
        n_done += 1
        got = re.sub(r"[^A-Za-z0-9]", "", r.get("captcha_text") or "")
        exp_key = app_mod.captcha_match_key(expected)
        got_key = r.get("captcha_match_key") or app_mod.captcha_match_key(got)
        match = exp_key == got_key
        if match:
            ok += 1
        crop = r.get("crop") or {}
        method = crop.get("roi_method", "?")
        pipe = crop.get("pipeline", "?")
        print(
            f"{p.name}\t{'OK' if match else 'KO'}\t{elapsed:.3f}s\texpected={expected}\tgot={got}\troi={method}\tpipe={pipe}",
            flush=True,
        )

    avg = total_s / n_done if n_done else 0.0
    print(
        f"\nRésumé: {ok}/{len(jpgs)} OK — temps total {total_s:.3f}s "
        f"({n_done} image(s) traitée(s), moyenne {avg:.3f}s / image)",
        flush=True,
    )
    return 0 if ok == len(jpgs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
