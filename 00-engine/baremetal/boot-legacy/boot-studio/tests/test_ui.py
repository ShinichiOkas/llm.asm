import ctypes as C
import struct
import subprocess
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LIB = C.CDLL(str(ROOT / "build/libtest.so"))
I, U, Q, P = C.c_int32, C.c_uint32, C.c_uint64, C.c_void_p


class Surface(C.Structure):
    _fields_ = [("pixels", P), ("bytes", Q), ("width", U), ("height", U),
                ("pitch", U), ("format", U)]


class TextBox(C.Structure):
    _fields_ = [(name, U) for name in
                ("x", "y", "cols", "rows", "scale", "ink", "col", "row",
                 "active", "paper", "scroll", "reserved")]


class Buffer:
    def __init__(self, width=48, height=64, fmt=0):
        self.pitch = width*4 + 11
        size = self.pitch * height
        self.storage = (C.c_ubyte * (size + 32))(*([0x55] * (size + 32)))
        self.view = Surface(C.addressof(self.storage)+16, size, width, height, self.pitch, fmt)
        self.ptr = C.byref(self.view)

    def pixel(self, x, y):
        offset = 16 + y*self.pitch + 4*x
        return bytes(self.storage[offset:offset+4])

    def guards(self, case):
        case.assertEqual(bytes(self.storage[:16] + self.storage[-16:]), b"\x55"*32)
        for y in range(self.view.height):
            end = 16 + y*self.pitch + self.view.width*4
            case.assertEqual(bytes(self.storage[end:end+11]), b"\x55"*11)

    def rect(self, x, y, w, h, color):
        LIB.fb_rect(self.ptr, x, y, w, h, color)

    def text(self, data, box=None):
        if box is None:
            box = TextBox(0, 0, 6, 4, 1, 0xffffff)
        count = LIB.fb_text(self.ptr, C.byref(box), data, len(data))
        return box, count


LIB.fb_validate.argtypes = [P]
LIB.fb_rect.argtypes = LIB.fb_badge.argtypes = LIB.fb_glyph.argtypes = [P, I, I, I, I, U]
LIB.fb_meter.argtypes = [P, I, I, I, I, P]
LIB.fb_text.argtypes = [P, P, C.c_char_p, Q]
LIB.fb_text.restype = Q
LIB.fbdev_view.argtypes = [P, P, Q, P, P]
LIB.dumb_create.argtypes = [P, I, U, U, P]
LIB.demo_draw.argtypes = [P, U, U]


class Geometry(unittest.TestCase):
    def test_visible_last_pixel_is_sufficient(self):
        b = Buffer()
        b.view.bytes -= 11
        self.assertEqual(LIB.fb_validate(b.ptr), 0)
        b.view.bytes -= 1
        self.assertLess(LIB.fb_validate(b.ptr), 0)

    def test_invalid_formats_and_geometry(self):
        for field, value in (("width", 0), ("height", 0), ("width", 32768),
                             ("pitch", 7), ("format", 2), ("pixels", None)):
            b = Buffer()
            setattr(b.view, field, value)
            with self.subTest(field=field):
                self.assertLess(LIB.fb_validate(b.ptr), 0)

    def test_color_order_pitch_and_guards(self):
        for fmt, expected in [(0, "56341200"), (1, "12345600")]:
            b = Buffer(fmt=fmt)
            b.rect(-3, -7, 5, 10, 0x123456)
            self.assertEqual(b.pixel(1, 2), bytes.fromhex(expected))
            self.assertEqual(b.pixel(2, 2), b"\x55"*4)
            self.assertEqual(b.pixel(1, 3), b"\x55"*4)
            b.guards(self)

    def test_extreme_rectangles(self):
        b = Buffer()
        b.rect(2**31-1, 0, 32, 32, 255)
        b.rect(-2**31, 0, 2**31-1, 32, 255)
        b.rect(0, 0, -1, 4, 255)
        self.assertEqual(set(b.storage), {0x55})

    def test_clipped_rounded_badge(self):
        b = Buffer()
        b.rect(0, 0, 48, 64, 0)
        LIB.fb_badge(b.ptr, 0, 0, 32, 20, 0xffffff)
        self.assertEqual(b.pixel(0, 0), bytes(4))
        self.assertEqual(b.pixel(16, 0), b"\xff\xff\xff\x00")
        corner = {b.pixel(x, y)[0] for y in range(8) for x in range(8)}
        self.assertGreater(len(corner), 3)
        LIB.fb_badge(b.ptr, -6, 59, 28, 36, 0xcc8855)
        b.guards(self)

    def test_meter_saturates_and_handles_zero_capacity(self):
        b = Buffer()
        for value, maximum, count in [(8, 10, 8), (88, 10, 10), (0, 10, 0), (5, 0, 0)]:
            meter = (U * 4)(value, maximum, 0, 0xffffff)
            LIB.fb_meter(b.ptr, 0, 0, 10, 2, meter)
            self.assertEqual(sum(b.pixel(x, 0)[0] == 255 for x in range(10)), count)
        b.guards(self)


class Typography(unittest.TestCase):
    def test_glyphs_match_both_embedded_atlases(self):
        for scale in (1, 2):
            b = Buffer()
            glyph = ord("g")-32
            LIB.fb_glyph(b.ptr, 1, 2, glyph, scale, 0xabcdef)
            width, height = scale*8, scale*16
            atlas = (ROOT / f"fonts/{width}x{height}.fnt").read_bytes()
            for y in range(height):
                start = (glyph*height+y)*scale
                row = int.from_bytes(atlas[start:start+scale], "big")
                for x in range(width):
                    color = "efcdab00" if row & (1 << (width-1-x)) else "55555555"
                    self.assertEqual(b.pixel(1+x, 2+y), bytes.fromhex(color))
            b.guards(self)

    def test_clipped_glyph(self):
        b = Buffer()
        LIB.fb_glyph(b.ptr, -5, -18, 37, 2, 0xffffff)
        LIB.fb_glyph(b.ptr, 45, 60, 37, 1, 0xffffff)
        b.guards(self)

    def test_unicode_fallback_wraps_one_cell_per_scalar(self):
        b = Buffer()
        data = "a→—•😀xq".encode()
        box, consumed = b.text(data)
        self.assertEqual((box.col, box.row, consumed), (1, 1, len(data)))
        expected = Buffer()
        LIB.fb_glyph(expected.ptr, 32, 0, 98, 1, 0xffffff)
        self.assertEqual([b.pixel(x, y) for y in range(16) for x in range(32, 40)],
                         [expected.pixel(x, y) for y in range(16) for x in range(32, 40)])

    def test_bad_utf8_and_controls(self):
        b = Buffer()
        box, _ = b.text(b"\xc0\x80\xed\xa0\x80")
        self.assertEqual(box.col, 5)
        b.text(b"\rA\tB\nC", box)
        self.assertEqual((box.col, box.row), (1, 1))

    def test_partial_escape_and_scalar_can_resume(self):
        b = Buffer()
        box, count = b.text(b"A\x1b[3")
        self.assertEqual((count, box.col), (1, 1))
        _, count = b.text(b"\x1b[32m\xe2\x86", box)
        self.assertEqual((count, box.col), (5, 1))
        _, count = b.text("→".encode(), box)
        self.assertEqual((count, box.col), (3, 2))
        colors = {b.pixel(x, y) for y in range(16) for x in range(8, 16)}
        self.assertIn(bytes.fromhex("a4dc8a00"), colors)

    def test_ansi_reset_and_unknown_csi(self):
        b = Buffer()
        box, _ = b.text(b"\x1b[1;31mA\x1b[2K\x1b[39mB")
        self.assertEqual((box.col, box.active), (2, 0))
        self.assertIn(bytes.fromhex("5e81de00"), {b.pixel(x,y) for x in range(8) for y in range(16)})
        self.assertIn(bytes.fromhex("ffffff00"), {b.pixel(x,y) for x in range(8,16) for y in range(16)})

    def test_fixed_viewport_stops_before_first_unpainted_byte(self):
        b = Buffer()
        box = TextBox(0, 0, 2, 1, 1, 0)
        _, consumed = b.text("ab→".encode(), box)
        self.assertEqual(consumed, 2)

    def test_scrolling_keeps_latest_rows_and_neighbors(self):
        b = Buffer()
        ref = Buffer()
        for buf in (b, ref):
            buf.rect(3, 7, 16, 32, 0x123456)
        box = TextBox(3, 7, 2, 2, 1, 0xffffff, paper=0x123456, scroll=1)
        b.text(b"ab\ncd\ne", box)
        ref.text(b"cd\ne", TextBox(3, 7, 2, 2, 1, 0xffffff))
        self.assertEqual(bytes(b.storage), bytes(ref.storage))
        b.guards(self)


class Linux(unittest.TestCase):
    def fbdev(self, fmt, xoffset=2, pitch=40):
        b = Buffer(8, 6, fmt)
        fix = C.create_string_buffer(80)
        var = C.create_string_buffer(160)
        struct.pack_into("<I", fix, 36, 2)
        struct.pack_into("<I", fix, 48, pitch)
        struct.pack_into("<8I", var, 0, 6, 4, 10, 6, xoffset, 1, 32, 0)
        fields = [16, 8, 0, 8, 8, 0, 0, 8, 0] if fmt == 0 else [0, 8, 0, 8, 8, 0, 16, 8, 0]
        struct.pack_into("<9I", var, 32, *fields)
        return b, fix, var

    def test_panned_fbdev_both_formats(self):
        for fmt in (0, 1):
            b, fix, var = self.fbdev(fmt)
            ptr = b.view.pixels
            self.assertEqual(LIB.fbdev_view(b.ptr, ptr, b.view.bytes, fix, var), 0)
            self.assertEqual((b.view.pixels, b.view.format, b.view.pitch), (ptr+48, fmt, 40))

    def test_fbdev_rejects_row_overrun_and_wrong_channels(self):
        b, fix, var = self.fbdev(0, xoffset=5)
        self.assertLess(LIB.fbdev_view(b.ptr, b.view.pixels, b.view.bytes, fix, var), 0)
        b, fix, var = self.fbdev(1)
        struct.pack_into("<I", var, 48, 6)
        self.assertLess(LIB.fbdev_view(b.ptr, b.view.pixels, b.view.bytes, fix, var), 0)

    def test_failed_dumb_allocation_has_no_handle(self):
        b = Buffer()
        handle = U(777)
        self.assertLess(LIB.dumb_create(b.ptr, -1, 64, 64, C.byref(handle)), 0)
        self.assertEqual(handle.value, 0)

    def test_static_demo_pixel_parity(self):
        data = subprocess.check_output([ROOT / "build/boot_ui_demo", "--raw"])
        self.assertEqual(len(data), 1024*768*4)
        image = C.create_string_buffer(len(data))
        surface = Surface(C.addressof(image), len(data), 1024, 768, 4096, 0)
        LIB.demo_draw(C.byref(surface), 239, 2)
        self.assertEqual(data, image.raw)

    def test_demo_cli_errors(self):
        for args in ([], ["--ra"], ["--drm"], ["--drm", "/nonexistent/studio"]):
            result = subprocess.run([ROOT / "build/boot_ui_demo", *args], capture_output=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertTrue(result.stderr)

    def test_static_elf_stack_and_dependencies(self):
        exe = ROOT / "build/boot_ui_demo"
        headers = subprocess.check_output(["readelf", "-lW", exe], text=True)
        stack, = [line for line in headers.splitlines() if "GNU_STACK" in line]
        self.assertEqual(stack.split()[-2], "RW")
        self.assertNotIn("INTERP", headers)
        self.assertNotIn("DYNAMIC", headers)
        self.assertNotIn("NEEDED", subprocess.check_output(["readelf", "-d", exe], text=True))
