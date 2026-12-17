#!/usr/bin/env python3
"""Offline test suite for Pure-NASM Standard-C compiler & safe VM (os/tiny_c.inc)."""
import os
import subprocess
import sys
import tempfile
from pathlib import Path

BIN = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("build/test_tiny_c")


def run_c(code: str, keys: str = "", ticks: int = 0):
    with tempfile.NamedTemporaryFile("w", suffix=".c", delete=False) as fp:
        fp.write(code)
        path = fp.name
    try:
        cmd = [str(BIN), path]
        if keys or ticks:
            cmd.append(keys)
        if ticks:
            cmd.append(str(ticks))
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        return p.returncode, p.stdout, p.stderr
    finally:
        os.unlink(path)


def main_ret(out: str) -> int:
    for ln in out.splitlines():
        if ln.startswith("MAIN_RET="):
            return int(ln.split("=", 1)[1])
    raise AssertionError(f"No MAIN_RET in output:\n{out}")


def test_arithmetic_and_precedence():
    code = r"""
    #include <os.h>
    #define BASE 10
    #define MASK (0xFF & 0x0F)
    // Line comment test
    /* Block
       comment test */
    int main() {
        int a = 2 + 3 * 4;           // 14
        int b = (2 + 3) * 4;         // 20
        int c = 100 / 7;             // 14
        int d = 100 % 7;             // 2
        int e = (1 << 4) | (MASK ^ 5); // 16 | 10 = 26
        int f = (a > 10) ? 7 : 99;   // 7
        int g = ~0;                  // -1
        int h = BASE;                // 10
        h += 5;                      // 15
        h -= 3;                      // 12
        h *= 2;                      // 24
        h /= 4;                      // 6
        h %= 4;                      // 2
        int pre = ++h;               // h=3, pre=3
        int post = h++;              // post=3, h=4
        // Short-circuit test: RHS must NOT execute!
        int side = 0;
        int sc1 = (0 && (++side));
        int sc2 = (1 || (++side));
        return a + b + c + d + e + f + g + pre + post + h + side * 1000 + sc1 + sc2;
        // 14 + 20 + 14 + 2 + 26 + 7 - 1 + 3 + 3 + 4 + 0 + 0 + 1 = 93
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 93, f"got {main_ret(out)}, expected 93\n{out}"
    print("PASS arithmetic, precedence, #define, bitwise, ternary, ++/--, short-circuit")


def test_constant_operator_precedence():
    cases = (
        ("1 | 2 & 4", 1),
        ("1 | 3 ^ 1", 3),
        ("7 ^ 3 & 1", 6),
        ("12 & 1 << 2", 4),
        ("1 | 8 >> 2", 3),
        ("1 ^ 1 << 2", 5),
        ("2 << 1 + 1", 8),
        ("(~0 & 15) ^ (2 + 3 * 4)", 1),
        ("(1 | 2) & 4", 0),
        ("64 >> 2 << 1", 32),
        ("1 | 2 | 4 ^ 3 ^ 1 & 7 & 3", 7),
    )
    for expr, expected in cases:
        code = f"""
        int value = {expr};
        int main() {{ return value != {expected} || value != ({expr}); }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (expr, expected, rc, out, err)

    code = """
    int values[8 | 7 & 3] = {1 | 2 & 4, 12 & 1 << 2};
    int main() {
        char local[8 | 7 & 3];
        if (sizeof(values) != 44 || sizeof(local) != 11) return 1;
        if (values[0] != 1 || values[1] != 4) return 2;
        switch (11) {
        case 8 | 7 & 3: return 0;
        default: return 3;
        }
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)
    print("PASS constant operator precedence (initializers, array bounds, switch labels)")


def test_control_flow_and_switch():
    code = r"""
    int main() {
        int sum = 0;
        for (int i = 0; i < 10; i++) {
            if (i == 3) continue;
            if (i == 8) break;
            sum += i; // 0+1+2+4+5+6+7 = 25
        }
        // Re-declare 'int i' in second C99 for-loop (block scoping!)
        for (int i = 1; i <= 4; i++) {
            switch (i) {
                case 1:
                case 2:
                    sum += 10; // fallthrough: +10 for 1, +10 for 2
                    break;
                case 3:
                    sum += 100;
                    break;
                default:
                    sum += 1000;
                    break;
            }
        }
        int w = 0;
        do {
            w++;
        } while (w < 5);
        int k = 4;
        while (k > 0) {
            sum += k;
            k--;
        }
        // 25 + 10 + 10 + 100 + 1000 + 5 + (4+3+2+1=10) = 1160? wait: w not added yet
        return sum + w; // 25 + 1120 + 10 + 5 = 1160
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 1160, f"got {main_ret(out)}\n{out}"
    print("PASS for/while/do-while, block scope, break/continue, switch/case fallthrough")


def test_recursion_and_forward_calls():
    code = r"""
    int main() {
        return fib(10) + is_even(8) * 100 + is_odd(7) * 10;
    }
    int fib(int n) {
        if (n <= 1) return n;
        return fib(n - 1) + fib(n - 2);
    }
    int is_odd(int n);
    int is_even(int n) {
        if (n == 0) return 1;
        return is_odd(n - 1);
    }
    int is_odd(int n) {
        if (n == 0) return 0;
        return is_even(n - 1);
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 165, f"got {main_ret(out)}, expected 165\n{out}"
    print("PASS recursion fib(10)==55, forward prototypes & out-of-order mutual calls")


def test_arrays_pointers_strings():
    code = r"""
    int g_arr[] = {10, 20, 30, 40};
    int g_2d[2][3] = {{1, 2, 3}, {4, 5, 6}};
    int grid[4][4];
    const char *labels[] = {"7", "8", "9", "+"};
    char msg[32] = "hello";

    void inc_ptr(int *p) {
        *p += 5;
    }

    int main() {
        int x = 12;
        inc_ptr(&x);                 // x = 17
        int *p = g_arr;
        int s = p[0] + *(p + 2);     // 10 + 30 = 40
        grid[2][3] = 77;
        int loc2d[2][2] = {{10, 20}, {30, 40}};
        const char *lkeys[] = {"7", "8", "9", "+"};
        char lstr[] = "hi";
        int loc_u2d[][3] = {{1, 2, 3}, {4, 5, 6}};
        char buf[32];
        itoa(-123, buf);
        int l1 = strlen(msg);        // 5
        int l2 = strlen(buf);        // 4 ("-123")
        int c0 = labels[3][0];       // '+' == 43
        int eq = (strcmp(buf, "-123") == 0); // 1
        return x + s + grid[2][3] + l1 + l2 + c0 + eq + g_2d[1][2] + loc2d[1][0]
               + (lkeys[3][0] == '+') + strlen(lstr) + loc_u2d[1][2];
        // 17 + 40 + 77 + 5 + 4 + 43 + 1 + 6 + 30 + 1 + 2 + 6 = 232
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert main_ret(out) == 232, f"got {main_ret(out)}, expected 232\n{out}"
    print("PASS 1D/2D arrays (incl. unsized local [] & nested 2D brace init), pointers, strlen/itoa/strcmp")


def test_partial_local_initializers():
    cases = [
        ("int a[3] = {1}", "a[2]", 0),
        ("unsigned char a[5] = {7}", "a[4] + a[0]", 7),
        ('char a[5] = "hi"', "a[4] + a[2] + a[0]", 104),
        ("int *a[3] = {0}", "a[2] == 0", 1),
        ("int a[1024] = {9}", "a[1023] + a[0]", 9),
    ]
    for declaration, expression, expected in cases:
        # A previous call dirties the entire area used by the next frame.
        code = f"""
        int dirty() {{ char bytes[4096]; memset(bytes, 85, 4096); return 0; }}
        int read() {{ {declaration}; return {expression}; }}
        int main() {{ dirty(); return read(); }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == expected, (declaration, rc, out, err)

    # Explicit expressions run once, and each loop execution resets the tail.
    code = """
    int main() {
        int count = 0;
        int sum = 0;
        for (int i = 0; i < 3; i++) {
            int a[3] = {++count};
            sum += a[0] + a[2];
            a[2] = 100;
        }
        return sum * 10 + count;
    }
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 63, (rc, out, err)

    # The VM starts a fresh execution for every callback, reusing local data.
    code = """
    int total = 0;
    void on_tick() {
        int a[3] = {1};
        total += a[0] + a[2];
        a[2] = 100;
    }
    void on_draw() { num(10, 10, total, 0x4ade80); }
    """
    rc, out, err = run_c(code, ticks=3)
    assert rc == 0 and "DRAW num(10,10,3,0x4ade80)" in out, (rc, out, err)
    print("PASS omitted local elements (int/byte/pointer/string, large array, loop, callbacks)")


def test_nested_initializer_rows():
    cases = [
        ("{{1}, {2}}", [1, 0, 0, 2, 0, 0]),
        ("{{1, 2}, {3, 4}}", [1, 2, 0, 3, 4, 0]),
        ("{{1, 2, 3}, {4, 5, 6}}", [1, 2, 3, 4, 5, 6]),
        ("{{}, {2}, {}}", [0, 0, 0, 2, 0, 0, 0, 0, 0]),
        ("{{1,}, {2,},}", [1, 0, 0, 2, 0, 0]),
        ("{1, 2, 3, 4}", [1, 2, 3, 4, 0, 0]),
        ("{{1}, 2, 3, 4, {5}}", [1, 0, 0, 2, 3, 4, 5, 0, 0]),
        ("{1, {2}, 3, {4}}", [1, 2, 3, 4, 0, 0]),
        ("{{/* row */ (1 + 2)}, /* next */ {4}}", [3, 0, 0, 4, 0, 0]),
    ]
    for init, expected in cases:
        for ctype, width in (("int", 4), ("unsigned char", 1)):
            for inferred in (False, True):
                rows = "" if inferred else str(len(expected) // 3)
                declaration = f"{ctype} a[{rows}][3] = {init};"
                checks = [f"a[{i // 3}][{i % 3}] != {value}"
                          for i, value in enumerate(expected)]
                checks.append(f"sizeof(a) != {len(expected) * width}")
                result = " || ".join(checks)
                for local in (False, True):
                    code = f"""
                    {'' if local else declaration}
                    int dirty() {{ char data[256]; memset(data, 85, 256); return 0; }}
                    int check() {{ {declaration if local else ''} return {result}; }}
                    int main() {{ dirty(); return check(); }}
                    """
                    rc, out, err = run_c(code)
                    assert rc == 0 and main_ret(out) == 0, (declaration, local, rc, out, err)

    code = """
    int total = 0;
    int calls = 0;
    void on_tick() {
        int a[][3] = {{++calls}, {++calls}};
        total += a[0][0] + a[1][0] + a[0][2] + a[1][2];
        a[0][2] = 100;
        a[1][2] = 100;
    }
    void on_draw() { num(10, 10, total, 0x4ade80); }
    """
    rc, out, err = run_c(code, ticks=3)
    assert rc == 0 and "DRAW num(10,10,21,0x4ade80)" in out, (rc, out, err)

    # Too many values in an inner brace must not spill into the next row.
    for local in (False, True):
        decl = "int a[2][3] = {{1,2,3,4}, {5}};"
        code = f"{'' if local else decl} int main() {{ {decl if local else ''} return 0; }}"
        rc, out, err = run_c(code)
        assert rc == 2 and "COMPILE_ERR" in out, (local, rc, out, err)
    print("PASS nested initializer rows (72 layouts, callback reuse, excess row diagnostics)")


def test_sparse_global_initializer_rows():
    # Padding must not consume the 256 slots reserved for explicit values.
    for cols in (255, 256, 257):
        for ctype, width in (("int", 4), ("unsigned char", 1)):
            for inferred in (False, True):
                for values in ((1, 2), (0, 2), (1, 0, 3)):
                    rows = "" if inferred else str(len(values))
                    init = ", ".join("{" + str(v) + "}" if v else "{}" for v in values)
                    first = " || ".join(f"a[{i}][0] != {v}" for i, v in enumerate(values))
                    code = f"""
                    {ctype} a[{rows}][{cols}] = {{{init}}};
                    int main() {{
                        if ({first} || sizeof(a) != {len(values) * cols * width}) return 1;
                        for (int i = 0; i < {len(values)}; i++)
                            for (int j = 1; j < {cols}; j++)
                                if (a[i][j] != 0) return 2;
                        return 0;
                    }}
                    """
                    rc, out, err = run_c(code)
                    assert rc == 0 and main_ret(out) == 0, (ctype, rows, cols, values, rc, out, err)

    init = ", ".join("{" + str(i + 1) + "}" for i in range(256))
    code = f"""
    int a[][2] = {{{init}}};
    int main() {{
        if (sizeof(a) != 2048) return 1;
        for (int i = 0; i < 256; i++)
            if (a[i][0] != i + 1 || a[i][1] != 0) return 2;
        return 0;
    }}
    """
    rc, out, err = run_c(code)
    assert rc == 0 and main_ret(out) == 0, (rc, out, err)

    # String allocations must remain separate from the array's destination.
    for rows in ("2", ""):
        code = f"""
        char *a[{rows}][256] = {{{{"ab"}}, {{"cd"}}}};
        int main() {{
            if (a[0][0][0] != 'a' || a[0][0][1] != 'b' || a[0][0][2] != 0) return 1;
            if (a[1][0][0] != 'c' || a[1][0][1] != 'd' || a[1][0][2] != 0) return 2;
            for (int i = 0; i < 2; i++)
                for (int j = 1; j < 256; j++)
                    if (a[i][j] != 0) return 3;
            return 0;
        }}
        """
        rc, out, err = run_c(code)
        assert rc == 0 and main_ret(out) == 0, (rows, rc, out, err)
    print("PASS sparse global rows (39 layouts, slot 255 boundary, 256 values, strings)")


def test_global_initializer_capacity():
    # The static region is 24 KiB, with the first 16 bytes reserved.
    capacity = 24576 - 16
    rejected = []
    for ctype, width in (("int", 4), ("unsigned char", 1)):
        cols = capacity // (2 * width)
        for rows, init in (("2", " = {{1}, {2}}"), ("", " = {{1}, {2}}"), ("2", "")):
            code = f"""
            {ctype} a[{rows}][{cols}]{init};
            int main() {{
                return sizeof(a) != {capacity}
                    || a[0][0] != {1 if init else 0} || a[1][0] != {2 if init else 0}
                    || a[0][{cols - 1}] != 0 || a[1][{cols - 1}] != 0;
            }}
            """
            rc, out, err = run_c(code)
            assert rc == 0 and main_ret(out) == 0, (ctype, rows, init, rc, out, err)
            rejected.append(f"{ctype} a[{rows}][{cols + 1}]{init};")

    rejected += [
        "int a[24577] = {1};",
        "int a[2][24577] = {{1}, {2}};",
        "unsigned char a[128][256] = {{1}, {2}};",
        "unsigned char a[][12288] = {{}, {}, {}};",
        # Earlier globals and string literals also consume the static region.
        "int prefix = 7; int a[2][3070] = {{1}, {2}};",
        'char *a[2][3070] = {{"a"}, {"b"}};',
    ]
    for declaration in rejected:
        rc, out, err = run_c(declaration + " int main() { return 0; }")
        assert rc == 2 and "Static data buffer full" in out, (declaration, rc, out, err)
    print("PASS global initializer capacity (6 valid boundary layouts, 12 rejections)")


def test_interactive_calculator():
    code = r"""
    #include <os.h>

    int acc = 0;
    int cur = 0;
    int op = 0;
    int fresh = 1;
    char disp[32];
    const char *keys[16] = {
        "7", "8", "9", "/",
        "4", "5", "6", "*",
        "1", "2", "3", "-",
        "c", "0", "=", "+"
    };

    void on_init() {
        acc = 0;
        cur = 0;
        op = 0;
        fresh = 1;
    }

    void apply_op() {
        if (op == '+') acc = acc + cur;
        else if (op == '-') acc = acc - cur;
        else if (op == '*') acc = acc * cur;
        else if (op == '/') acc = (cur != 0) ? (acc / cur) : 0;
        else acc = cur;
    }

    void on_key(int k) {
        if (k >= '0' && k <= '9') {
            if (fresh) { cur = 0; fresh = 0; }
            cur = cur * 10 + (k - '0');
        } else if (k == '+' || k == '-' || k == '*' || k == '/') {
            if (!fresh) { apply_op(); cur = acc; }
            else if (op == 0) { acc = cur; }
            op = k;
            fresh = 1;
        } else if (k == '=' || k == 13) {
            apply_op();
            cur = acc;
            op = 0;
            fresh = 1;
        } else if (k == 'c' || k == 'C') {
            on_init();
        } else if (k == 's') {
            cur = cur * cur;
            acc = cur;
        }
    }

    void on_draw() {
        clear(0x0d1117);
        box(16, 16, 432, 40, 0x162235, 0x38bdf8);
        text2(28, 28, "CALC", 0x38bdf8);
        box(16, 72, 432, 64, 0x090d14, 0x243247);
        itoa(cur, disp);
        text2(32, 92, disp, 0x4ade80);
        for (int i = 0; i < 16; i++) {
            int r = i / 4;
            int c = i % 4;
            int bx = 16 + c * 110;
            int by = 156 + r * 96;
            box(bx, by, 100, 84, 0x131b29, 0x243247);
            text2(bx + 42, by + 34, keys[i], 0xe6edf3);
        }
    }
    """
    rc, out, err = run_c(code, keys="1,2,+,5,=")
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert 'DRAW text2(32,92,"17",0x4ade80)' in out, f"Expected 17 on display!\n{out}"

    rc2, out2, err2 = run_c(code, keys="4,2,+,8,=,s")
    assert rc2 == 0, f"rc={rc2}\n{out2}\n{err2}"
    assert 'DRAW text2(32,92,"2500",0x4ade80)' in out2, f"Expected 2500 on display!\n{out2}"
    print("PASS Full Interactive C Calculator (12+5=17, 42+8=50, s->2500 + keypad render)")


def test_snake_game():
    code = r"""
    #include <os.h>
    #define KEY_UP    0x81
    #define KEY_DOWN  0x82
    #define KEY_LEFT  0x83
    #define KEY_RIGHT 0x84

    int sx[64], sy[64], slen;
    int dx, dy;

    void on_init() {
        slen = 3;
        sx[0] = 5; sy[0] = 5;
        sx[1] = 4; sy[1] = 5;
        sx[2] = 3; sy[2] = 5;
        dx = 0; dy = -1;
    }

    void on_key(int k) {
        if (k == KEY_UP && dy != 1) { dx = 0; dy = -1; }
        if (k == KEY_DOWN && dy != -1) { dx = 0; dy = 1; }
        if (k == KEY_LEFT && dx != 1) { dx = -1; dy = 0; }
        if (k == KEY_RIGHT && dx != -1) { dx = 1; dy = 0; }
    }

    void on_tick() {
        for (int i = slen - 1; i > 0; i--) {
            sx[i] = sx[i - 1];
            sy[i] = sy[i - 1];
        }
        sx[0] += dx;
        sy[0] += dy;
    }

    void on_draw() {
        clear(0x090d14);
        num(10, 10, sx[0], 0x4ade80);
        num(60, 10, sy[0], 0x4ade80);
        for (int i = 0; i < slen; i++) {
            rect(sx[i] * 16, sy[i] * 16, 14, 14, 0x22c55e);
        }
    }
    """
    rc, out, err = run_c(code, keys="0x84", ticks=3)
    assert rc == 0, f"rc={rc}\n{out}\n{err}"
    assert "DRAW num(10,10,8,0x4ade80)" in out, f"Snake head x should be 8!\n{out}"
    assert "DRAW num(60,10,5,0x4ade80)" in out, f"Snake head y should be 5!\n{out}"
    print("PASS Snake game logic (on_init, on_key(0x84), 3x on_tick, on_draw -> head (8,5))")


def test_diagnostics():
    # 1. Missing semicolon on line 3
    code1 = "int main() {\n  int x = 1\n  return x;\n}\n"
    rc, out, _ = run_c(code1)
    assert rc == 2 and "Line 3:" in out and "Expected ';'" in out, f"Bad diag1: rc={rc} {out}"

    # 2. Undefined identifier on line 4
    code2 = "int main() {\n  int a = 1;\n  int b = 2;\n  return a + nope_var;\n}\n"
    rc, out, _ = run_c(code2)
    assert rc == 2 and "Line 4:" in out and "nope_var" in out, f"Bad diag2: rc={rc} {out}"

    # 3. Undefined function called on line 3
    code3 = "int main() {\n  int a = 1;\n  return missing_fn(a);\n}\n"
    rc, out, _ = run_c(code3)
    assert rc == 2 and "Line 3:" in out and "missing_fn" in out, f"Bad diag3: rc={rc} {out}"

    # 4. Nesting depth limit in #define, constant exprs, ternary, and chained assignment
    depth_cases = (
        "#define X " + "(" * 100 + "1" + ")" * 100 + "\nint main() { return X; }",
        "int g = " + "(" * 100 + "1" + ")" * 100 + ";\nint main() { return g; }",
        "int g = " + "~" * 100 + "1;\nint main() { return g; }",
        "int main() { return " + "1 ? 2 : " * 100 + "3; }",
        "int main() { int a = 1; " + "a = " * 100 + "2; return a; }",
    )
    for code in depth_cases:
        rc, out, _ = run_c(code)
        assert rc == 2 and "Nesting depth exceeded" in out, f"Expected depth error: rc={rc} {out}"

    # 5. Local array dimension 32-bit overflow and static empty-string capacity overflow
    for code in (
        "int main() { int a[0x40000001]; return sizeof(a); }",
        "int main() { char a[0x100000001]; return sizeof(a); }",
        "int main() { int a[65536][65536]; return sizeof(a); }",
        'char fill[24560];\nint main() { char *p = ""; return p != 0; }',
    ):
        rc, out, _ = run_c(code)
        assert rc == 2, f"Expected compile error for {code!r}: rc={rc} {out}"
    print("PASS Exact Line N diagnostics (missing ';', undefined var, undefined func, nesting depth, array/string bounds)")


def test_sandbox_safety():
    # 1. Infinite loop -> step limit trap (no hang!)
    rc, out, _ = run_c("int main() { while (1) {} return 0; }")
    assert rc == 3 and "VM_FAULT=1:" in out, f"Expected step limit fault: rc={rc} {out}"

    # 2. Division by zero trap
    rc, out, _ = run_c("int main() { int a = 10; int b = 0; return a / b; }")
    assert rc == 3 and "VM_FAULT=2:" in out, f"Expected div0 fault: rc={rc} {out}"

    # 3. Out-of-bounds array write trap
    rc, out, _ = run_c("int arr[4]; int main() { arr[99999] = 1; return 0; }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"Expected OOB fault: rc={rc} {out}"

    # 4. NULL pointer dereference trap
    rc, out, _ = run_c("int main() { int *p = 0; *p = 42; return 0; }")
    assert rc == 3 and "VM_FAULT=3:" in out, f"Expected NULL OOB fault: rc={rc} {out}"

    # 5. Infinite recursion stack overflow trap
    rc, out, _ = run_c("int f(int x) { return f(x + 1); } int main() { return f(0); }")
    assert rc == 3 and "VM_FAULT=4:" in out, f"Expected stack overflow fault: rc={rc} {out}"

    # 6. INT64_MIN / -1 and % -1 must not raise hardware #DE (SIGFPE) at runtime or compile time
    rc, out, err = run_c("int main() { return ((1 << 30) * (1 << 30) * -8) / -1; }")
    assert rc == 0 and main_ret(out) == -(1 << 63), f"VM INT64_MIN / -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("int main() { return ((1 << 30) * (1 << 30) * -8) % -1; }")
    assert rc == 0 and main_ret(out) == 0, f"VM INT64_MIN % -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("#define X (((1 << 63) / -1) >> 62)\nint main() { return X; }")
    assert rc == 0 and main_ret(out) == -2, f"#define INT64_MIN / -1 failed: rc={rc} {out} {err}"

    rc, out, err = run_c("int g = ((1 << 63) / -1) >> 62;\nint m = (1 << 63) % -1;\nint main() { return g + m; }")
    assert rc == 0 and main_ret(out) == -2, f"const INT64_MIN /,-1 failed: rc={rc} {out} {err}"

    # 7. memset out-of-bounds and 64-bit wrap-around traps
    for expr in (
        "memset(-64, 0x41, 64)",
        "memset(-1, 0x41, 1)",
        "memset(32768, 0x41, 1)",
    ):
        rc, out, _ = run_c(f"int main() {{ {expr}; return 0; }}")
        assert rc == 3 and "VM_FAULT=3:" in out, f"Expected OOB fault for {expr}: rc={rc} {out}"

    # Valid memset still succeeds
    rc, out, err = run_c(
        "int main() { char b[8]; memset(b, 7, 8); memset(b, 0, 0); return b[0] + b[7]; }"
    )
    assert rc == 0 and main_ret(out) == 14, f"Valid memset failed: rc={rc} {out} {err}"
    print("PASS Sandbox safety (infinite loop, div-by-zero, INT64_MIN/-1, OOB array, NULL deref, stack overflow, memset bounds)")


if __name__ == "__main__":
    test_arithmetic_and_precedence()
    test_constant_operator_precedence()
    test_control_flow_and_switch()
    test_recursion_and_forward_calls()
    test_arrays_pointers_strings()
    test_partial_local_initializers()
    test_nested_initializer_rows()
    test_sparse_global_initializer_rows()
    test_global_initializer_capacity()
    test_interactive_calculator()
    test_snake_game()
    test_diagnostics()
    test_sandbox_safety()
    print("ALL TINY_C TESTS PASS")
