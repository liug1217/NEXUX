"""頭像上傳：只接受真正的 PNG／JPEG／WebP（看檔案內容，不看副檔名），重新編碼成 256×256 WebP。

- 大小上限 5 MB、像素上限 4,000 萬（防止解壓縮炸彈）。
- 不接受 SVG、GIF、HEIC 等其他格式；不保留原檔、不保留 EXIF。
- 檔名由伺服器隨機產生，使用者無法指定任何路徑。
"""
from __future__ import annotations

import io
import re
import secrets
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from .db import DATA_DIR

AVATAR_DIR = DATA_DIR / "avatars"
MAX_BYTES = 5 * 1024 * 1024
ALLOWED = {"PNG", "JPEG", "WEBP"}
NAME_RE = re.compile(r"^[0-9a-f]{32}\.webp$")
Image.MAX_IMAGE_PIXELS = 40_000_000


class AvatarError(ValueError):
    pass


def save_avatar(data: bytes) -> str:
    if not data:
        raise AvatarError("沒有收到圖片")
    if len(data) > MAX_BYTES:
        raise AvatarError("圖片超過 5 MB")
    try:
        with Image.open(io.BytesIO(data)) as probe:
            fmt = probe.format
            probe.verify()                     # 檢查檔案結構是否完整
        if fmt not in ALLOWED:
            raise AvatarError(f"不支援的圖片格式（{fmt or '未知'}），只接受 PNG、JPEG、WebP")
        with Image.open(io.BytesIO(data)) as img:
            img = ImageOps.exif_transpose(img).convert("RGB")
            img = ImageOps.fit(img, (256, 256), Image.Resampling.LANCZOS)
            AVATAR_DIR.mkdir(parents=True, exist_ok=True)
            name = secrets.token_hex(16) + ".webp"
            img.save(AVATAR_DIR / name, "WEBP", quality=88, method=4)   # 重新編碼：不保留原始位元組與中繼資料
            return name
    except AvatarError:
        raise
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError, SyntaxError) as e:
        raise AvatarError("無法辨識的圖片檔案") from e


def avatar_path(name: str) -> Path | None:
    if not name or not NAME_RE.match(name):
        return None
    p = AVATAR_DIR / name
    return p if p.is_file() else None


def delete_avatar(name: str | None) -> None:
    p = avatar_path(name or "")
    if p:
        p.unlink(missing_ok=True)
