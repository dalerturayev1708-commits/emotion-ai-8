"""Pre-generate Uzbek voice files for every phrase in reactions/phrases.json.

Uses Meta's open MMS-TTS Uzbek model (facebook/mms-tts-uzb-script_cyrillic,
licence CC-BY-NC 4.0 - fine for a university / non-commercial project).
The model reads Cyrillic Uzbek, so the Latin phrases are transliterated first.
Runs fully offline after the first model download (~145 MB), on CPU.

Setup (once, from the project root - a separate venv keeps PyTorch away
from the TensorFlow environment):

    python -m venv .venv-tts
    .venv-tts\\Scripts\\python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
    .venv-tts\\Scripts\\python -m pip install -r requirements-tts.txt

Generate / refresh (only new or edited phrases are synthesised):

    .venv-tts\\Scripts\\python reactions\\tools\\generate_voice.py

Output: reactions/audio/<class>_<hash>.wav + reactions/audio/manifest.json
(keyed by a hash of the phrase text, so an edited phrase never plays stale audio).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PHRASES = ROOT / "phrases.json"
AUDIO = ROOT / "audio"
MANIFEST = AUDIO / "manifest.json"
MODEL_ID = "facebook/mms-tts-uzb-script_cyrillic"

# English / slang words inside the Uzbek lines -> how an Uzbek speaker says them.
PRONOUNCE = {
    "ai": "ey-ay",
    "top": "top",
    "boss": "bos",
    "system": "sistem",
    "idle": "aydl",
    "mode": "mod",
    "activated": "aktiveyted",
    "charisma": "xarizma",
    "twist": "tvist",
    "hmm": "hmm",
    "vau": "vau",
}

APOS = "'ʻʼ’‘`"
DIGRAPHS = [("o'", "ў"), ("g'", "ғ"), ("sh", "ш"), ("ch", "ч"), ("yo", "ё"), ("yu", "ю"), ("ya", "я"), ("ye", "е")]
SINGLE = {
    "a": "а", "b": "б", "d": "д", "e": "е", "f": "ф", "g": "г", "h": "ҳ", "i": "и", "j": "ж", "k": "к",
    "l": "л", "m": "м", "n": "н", "o": "о", "p": "п", "q": "қ", "r": "р", "s": "с", "t": "т", "u": "у",
    "v": "в", "x": "х", "y": "й", "z": "з", "c": "с", "w": "в",
}


def text_hash(text: str) -> str:
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]


def latin_to_cyrillic(text: str) -> str:
    """Uzbek Latin -> Cyrillic (official 1995 alphabet mapping, simplified)."""
    s = text.lower()
    for a in APOS:
        s = s.replace(a, "'")
    out = []
    for w in re.findall(r"[a-z']+|[^a-z']+", s):
        if not re.match(r"[a-z]", w):
            out.append(w.replace("'", ""))
            continue
        core = w.lstrip("'")  # quotes around a word are not tutuq belgisi
        if core.endswith("'") and core[-2:-1] not in ("o", "g"):
            core = core.rstrip("'")
        out.append(_word(PRONOUNCE.get(core, core)))
    return "".join(out)


def _word(w: str) -> str:
    res, i = [], 0
    while i < len(w):
        two = w[i : i + 2]
        hit = next((c for d, c in DIGRAPHS if two == d), None)
        # "yo'q": the o belongs to o' (ў), so y is just й.
        if hit is not None and two[0] == "y" and w[i + 2 : i + 3] == "'" and two[1] in "og":
            hit = None
        if hit is not None:
            # "ye" only becomes е at the word start; elsewhere e is е anyway, y is й.
            res.append(hit)
            i += 2
            continue
        ch = w[i]
        if ch == "e" and i == 0:
            res.append("э")
        elif ch == "'":
            res.append("ъ")  # tutuq belgisi (ma'yus, san'at, ta'sir)
        else:
            res.append(SINGLE.get(ch, ch))
        i += 1
    return "".join(res)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--force", action="store_true", help="re-synthesise every phrase")
    ap.add_argument("--show", action="store_true", help="only print the transliteration, no audio")
    args = ap.parse_args()

    phrases = {k: v for k, v in json.loads(PHRASES.read_text(encoding="utf-8")).items() if not k.startswith("_")}
    if args.show:
        for cls, lines in phrases.items():
            for t in lines:
                print(f"[{cls}] {t}\n        -> {latin_to_cyrillic(t)}")
        return 0

    import numpy as np
    import scipy.io.wavfile
    import torch
    from transformers import AutoTokenizer, VitsModel

    AUDIO.mkdir(parents=True, exist_ok=True)
    old = json.loads(MANIFEST.read_text(encoding="utf-8")) if MANIFEST.exists() else {}
    old_items = old.get("items", {})

    print(f"Loading {MODEL_ID} ...")
    tok = AutoTokenizer.from_pretrained(MODEL_ID)
    model = VitsModel.from_pretrained(MODEL_ID).eval()
    vocab = set(tok.get_vocab())
    torch.manual_seed(7)

    items, made, kept = {}, 0, 0
    for cls, lines in phrases.items():
        for text in lines:
            h = text_hash(text)
            fname = f"{cls}_{h}.wav"
            prev = old_items.get(h)
            if prev and not args.force and (AUDIO / prev["file"]).exists():
                items[h] = {**prev, "class": cls, "text": text}
                kept += 1
                continue
            cyr = latin_to_cyrillic(text)
            unknown = sorted({c for c in cyr if c not in vocab and c.strip() and c.isalpha()})
            if unknown:
                print(f"  ! characters the model does not know: {unknown}  in: {cyr}")
            t0 = time.time()
            inputs = tok(cyr, return_tensors="pt")
            with torch.no_grad():
                wav = model(**inputs).waveform[0].numpy()
            peak = float(np.abs(wav).max()) or 1.0
            pcm = (wav / peak * 0.9 * 32767).astype(np.int16)
            sr = int(model.config.sampling_rate)
            scipy.io.wavfile.write(AUDIO / fname, sr, pcm)
            items[h] = {"class": cls, "text": text, "spoken": cyr, "file": fname, "duration": round(len(pcm) / sr, 2)}
            made += 1
            print(f"  [{cls}] {text}  ->  {fname} ({len(pcm) / sr:.1f}s, {time.time() - t0:.1f}s)")

    # Remove audio of phrases that no longer exist.
    live = {v["file"] for v in items.values()}
    removed = 0
    for f in AUDIO.glob("*.wav"):
        if f.name not in live:
            f.unlink()
            removed += 1

    manifest = {
        "engine": "Meta MMS-TTS (VITS), offline pre-generated",
        "model": MODEL_ID,
        "language": "uz (O'zbek, read from Cyrillic transliteration)",
        "license": "CC-BY-NC-4.0 (non-commercial use)",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "items": items,
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Done: {made} generated, {kept} unchanged, {removed} stale removed -> {MANIFEST}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
