"""Regenerate the two bundled monochrome atlases using Debian DejaVu 2.37."""
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

root = Path(__file__).resolve().parents[1] / "fonts"
chars = "".join(map(chr, range(32, 127))) + "→—•�"
for width, height, size, baseline, face in [
    (8, 16, 13, 12, "DejaVuSansMono"),
    (16, 32, 26, 25, "DejaVuSansMono-Bold"),
]:
    font = ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{face}.ttf", size)
    atlas = bytearray()
    for char in chars:
        image = Image.new("L", (width, height))
        ImageDraw.Draw(image).text((0, baseline), char, font=font, fill=255, anchor="ls")
        for y in range(height):
            bits = 0
            for x in range(width):
                bits = bits * 2 + (image.getpixel((x, y)) >= 92)
            atlas.extend(bits.to_bytes(width // 8, "big"))
    (root / f"{width}x{height}.fnt").write_bytes(atlas)
