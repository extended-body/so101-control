"""Text in the typeface of the window."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT_PATH = Path(__file__).parent / "fonts" / "ChakraPetch-SemiBold.ttf"
FONT_SIZE_PX = 26
FONT = ImageFont.truetype(str(FONT_PATH), FONT_SIZE_PX)


@lru_cache(maxsize=64)
def renderText(text: str) -> np.ndarray:
    """White letters on black. Every text is equally high."""
    image = Image.new("L", (max(1, round(FONT.getlength(text))), sum(FONT.getmetrics())))
    ImageDraw.Draw(image).text((0, 0), text, fill=255, font=FONT)
    return np.asarray(image)
