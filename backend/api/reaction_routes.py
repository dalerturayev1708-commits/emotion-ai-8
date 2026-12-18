"""AI Mood Reactions: Uzbek phrases, reaction GIFs and pre-generated voice files.

Everything lives in the project's reactions/ folder and is re-read on every
request (it is tiny), so adding a GIF or editing a phrase needs no restart.
"""
from __future__ import annotations

import hashlib
import json
import logging

from urllib.parse import quote

from fastapi import APIRouter, HTTPException
from fastapi.responses import FileResponse

from utils.config import CLASS_KEYS, REACTIONS_DIR

router = APIRouter(prefix="/api/reactions", tags=["reactions"])
log = logging.getLogger("emotion.reactions")

MEDIA_TYPES = {
    ".gif": "image/gif",
    ".webp": "image/webp",
    ".png": "image/png",
    ".apng": "image/apng",
    ".mp4": "video/mp4",
    ".m4v": "video/mp4",
    ".mov": "video/mp4",  # H.264 .mov files play in Chrome/Edge, but not when announced as video/quicktime
    ".webm": "video/webm",
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".ogg": "audio/ogg",
}
VIDEO_EXT = {".mp4", ".m4v", ".mov", ".webm"}  # most "GIFs" from Tenor/Telegram are really silent videos
GIF_EXT = {".gif", ".webp", ".png", ".apng"} | VIDEO_EXT
BUILTIN_PREFIX = "emotionbot_"  # our own robot GIFs: used only while a class has no files added by the user


def text_hash(text: str) -> str:
    # Must match reactions/tools/generate_voice.py
    return hashlib.sha1(text.strip().encode("utf-8")).hexdigest()[:10]


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        log.warning("Cannot read %s: %s", path, exc)
        return None


def _media_url(rel: str) -> str:
    return f"/api/reactions/media/{quote(rel)}"  # file names may contain spaces, # or %


@router.get("")
def reactions():
    phrases = _read_json(REACTIONS_DIR / "phrases.json") or {}
    manifest = _read_json(REACTIONS_DIR / "audio" / "manifest.json") or {}
    audio_items = manifest.get("items", {})
    gif_root = REACTIONS_DIR / "gifs"

    classes = {}
    n_audio = n_lines = n_gifs = 0
    for key in CLASS_KEYS:
        lines = []
        for text in phrases.get(key, []) or []:
            if not isinstance(text, str) or not text.strip():
                continue
            item = audio_items.get(text_hash(text))
            audio = None
            # Only use audio generated for exactly this text (stale files are ignored).
            if item and item.get("text", "").strip() == text.strip() and (REACTIONS_DIR / "audio" / item["file"]).is_file():
                audio = {"url": _media_url(f"audio/{item['file']}"), "duration": item.get("duration")}
                n_audio += 1
            lines.append({"id": text_hash(text), "text": text, "audio": audio})
            n_lines += 1
        folder = gif_root / key
        gifs = []
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.is_file() and f.suffix.lower() in GIF_EXT:
                    st = f.stat()
                    gifs.append(
                        {
                            "name": f.name,
                            "url": _media_url(f"gifs/{key}/{f.name}") + f"?v={int(st.st_mtime)}",
                            "bytes": st.st_size,
                            "video": f.suffix.lower() in VIDEO_EXT,
                        }
                    )
        gifs = [g for g in gifs if not g["name"].startswith(BUILTIN_PREFIX)] or gifs
        n_gifs += len(gifs)
        classes[key] = {"phrases": lines, "gifs": gifs}

    return {
        "classes": classes,
        "voice": {
            "available": n_audio > 0,
            "engine": manifest.get("engine"),
            "model": manifest.get("model"),
            "language": manifest.get("language"),
            "license": manifest.get("license"),
            "generated": manifest.get("generated"),
            "phrases_with_audio": n_audio,
        },
        "totals": {"phrases": n_lines, "gifs": n_gifs, "audio": n_audio},
        "folder": str(REACTIONS_DIR),
    }


@router.get("/media/{rel:path}")
def media(rel: str):
    path = (REACTIONS_DIR / rel).resolve()
    allowed = (REACTIONS_DIR / "gifs").resolve(), (REACTIONS_DIR / "audio").resolve()
    if not any(root in path.parents for root in allowed) or not path.is_file():
        raise HTTPException(404, "Not found")
    media_type = MEDIA_TYPES.get(path.suffix.lower())
    if media_type is None:
        raise HTTPException(404, "Not found")
    return FileResponse(path, media_type=media_type, headers={"Cache-Control": "max-age=86400"})
