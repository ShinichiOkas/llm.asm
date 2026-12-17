#!/usr/bin/env python3
"""Verify bare-metal keyboard layouts and UTF-8 input through QEMU QMP."""

import argparse
import os
import json
import socket
import subprocess
import tempfile
import time
from pathlib import Path

from test_qemu_boot import PipeReader


PROMPT = b"asm-llm> "
BACKSPACE = b"\x08 \x08"


class QMP:
    def __init__(self, path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(5)
        self.sock.connect(str(path))
        self.stream = self.sock.makefile("rwb")
        greeting = self.receive()
        if "QMP" not in greeting:
            raise RuntimeError(f"Invalid QMP greeting: {greeting}")
        self.execute("qmp_capabilities")

    def receive(self):
        line = self.stream.readline()
        if not line:
            raise RuntimeError("QMP connection closed")
        return json.loads(line)

    def execute(self, command, arguments=None):
        request = {"execute": command}
        if arguments is not None:
            request["arguments"] = arguments
        self.stream.write(json.dumps(request).encode() + b"\n")
        self.stream.flush()

        while True:
            reply = self.receive()
            if "error" in reply:
                raise RuntimeError(reply["error"])
            if "return" in reply:
                return reply["return"]

    def key(self, keys):
        result = self.execute(
            "human-monitor-command",
            {"command-line": f"sendkey {keys} 40"},
        )
        if result:
            raise RuntimeError(f"sendkey {keys}: {result}")
        time.sleep(0.10)

    def close(self):
        self.stream.close()
        self.sock.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--accel", choices=["kvm", "tcg"],
                    default="kvm",
                    help="QEMU accelerator (default: kvm)")
    ap.add_argument("--kernel", default="build/asm-llm-os.elf")
    ap.add_argument("--model", default="models/qwen3-0.6b-q8_0.asmbin")
    ap.add_argument("--smp", type=int, default=4)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--log", default="runs/keyboard-serial.log")
    args = ap.parse_args()
    if args.accel == "kvm" and not os.access(
        "/dev/kvm", os.R_OK | os.W_OK
    ):
        ap.error("--accel kvm but /dev/kvm is not accessible")

    if args.accel == "kvm":
        accel = ["-enable-kvm", "-cpu", "host"]
    else:
        accel = ["-accel", "tcg,thread=multi", "-cpu", "max"]

    for path in (args.kernel, args.model):
        if not Path(path).is_file():
            ap.error(f"Missing file: {path}")

    log_path = Path(args.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    passed = 0

    with tempfile.TemporaryDirectory(prefix="asm-kbd-") as tmp:
        qmp_path = Path(tmp) / "qmp.sock"

        cmd = [
            "qemu-system-x86_64",
            *accel,
            "-m", "2G", "-smp", str(args.smp),
            "-kernel", args.kernel,
            "-initrd", args.model,
            "-nic", "none",
            "-vga", "std",
            "-display", "none",
            "-monitor", "none",
            "-serial", "stdio",
            "-qmp", f"unix:{qmp_path},server=on,wait=off",
        ]

        proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )

        reader = PipeReader(proc.stdout)
        qmp = None

        def wait_for(marker, start=0):
            if not reader.wait(
                lambda b: marker in b[start:],
                time.time() + args.timeout,
            ):
                raise TimeoutError(
                    f"Waiting for {marker!r}: "
                    f"{reader.data(start)[-500:]!r}"
                )

        def serial(data):
            proc.stdin.write(data)
            proc.stdin.flush()

        def layout(name):
            start = reader.size()
            serial(f"/keymap {name}\n".encode())
            wait_for(PROMPT, start)
            output = reader.data(start)
            expected = f"Current layout: {name}".encode()
            if expected not in output:
                raise AssertionError(output)

        def check(label, keys, expected, erase=0):
            nonlocal passed

            if isinstance(expected, str):
                expected = expected.encode("utf-8")

            start = reader.size()

            for key in keys:
                qmp.key(key)

            if expected:
                reader.wait(
                    lambda b: len(b) >= start + len(expected),
                    time.time() + 3,
                )

            time.sleep(0.15)
            actual = reader.data(start)

            if actual != expected:
                raise AssertionError(
                    f"{label}\n"
                    f"  expected: {expected!r}\n"
                    f"  actual:   {actual!r}\n"
                    f"  expected hex: {expected.hex(' ')}\n"
                    f"  actual hex:   {actual.hex(' ')}"
                )

            if erase:
                start = reader.size()
                for _ in range(erase):
                    qmp.key("backspace")

                expected_bs = BACKSPACE * erase

                wait_for(expected_bs, start)
                time.sleep(0.15)

                if reader.data(start) != expected_bs:
                    raise AssertionError(
                        f"{label}: backspace echo mismatch"
                    )

            passed += 1
            print(f"[PASS] {label}", flush=True)

        try:
            wait_for(PROMPT)
            qmp = QMP(qmp_path)

            layout("us")
            check("US letters", ["q", "w", "a", "z"],
                  "qwaz", erase=4)

            layout("fr")
            check("FR letters", ["q", "w", "a", "z"],
                  "azqw", erase=4)

            check("FR uppercase",
                  ["shift-q", "shift-w", "shift-a", "shift-z"],
                  "AZQW", erase=4)

            check("FR digits",
                  [f"shift-{n}" for n in "1234567890"],
                  "1234567890", erase=10)

            check("FR accented keys",
                  ["2", "7", "9", "0", "apostrophe"],
                  "éèçàù", erase=5)

            check("AltGr euro", ["alt_r-e"], "€", erase=1)

            check("Circumflex e",
                  ["bracket_left", "e"], "ê", erase=1)

            check("Diaeresis e",
                  ["shift-bracket_left", "e"], "ë", erase=1)

            check("Uppercase diaeresis E",
                  ["shift-bracket_left", "shift-e"],
                  "Ë", erase=1)

            check("Circumflex followed by euro",
                  ["bracket_left", "e", "alt_r-e"],
                  "ê€", erase=2)

            check("UTF-8 two-byte backspace",
                  ["2", "backspace", "e"],
                  "é".encode() + BACKSPACE + b"e",
                  erase=1)

            check("UTF-8 three-byte backspace",
                  ["alt_r-e", "backspace", "e"],
                  "€".encode() + BACKSPACE + b"e",
                  erase=1)

            check("Backspace on empty line",
                  ["backspace"], b"")

            # Full French alphabet (physical QWERTY key names).
            physical = [
                "q", "b", "c", "d", "e", "f", "g",
                "h", "i", "j", "k", "l", "semicolon",
                "n", "o", "p", "a", "r", "s", "t",
                "u", "v", "z", "x", "y", "w",
            ]

            alphabet = "abcdefghijklmnopqrstuvwxyz"

            check("FR full lowercase alphabet",
                  physical, alphabet, erase=26)

            check("FR full uppercase alphabet",
                  ["shift-" + k for k in physical],
                  alphabet.upper(), erase=26)

            # All printable AltGr mappings.
            altgr = [
                ("2", "~"),
                ("3", "#"),
                ("4", "{"),
                ("5", "["),
                ("6", "|"),
                ("7", "`"),
                ("8", "\\"),
                ("9", "^"),
                ("0", "@"),
                ("minus", "]"),
                ("equal", "}"),
                ("e", "€"),
            ]

            check("FR all AltGr symbols",
                  ["alt_r-" + k for k, _ in altgr],
                  "".join(c for _, c in altgr),
                  erase=len(altgr))

            # All supported circumflex compositions.
            for base, composed in zip(
                "aeiouAEIOU", "âêîôûÂÊÎÔÛ"
            ):
                key = "q" if base.lower() == "a" else base.lower()
                if base.isupper():
                    key = "shift-" + key

                check("Circumflex " + base,
                      ["bracket_left", key],
                      composed, erase=1)

            # All supported diaeresis compositions.
            for base, composed in zip(
                "aeiouyAEIOUY", "äëïöüÿÄËÏÖÜŸ"
            ):
                key = "q" if base.lower() == "a" else base.lower()
                if base.isupper():
                    key = "shift-" + key

                check("Diaeresis " + base,
                      ["shift-bracket_left", key],
                      composed, erase=1)

            check("Circumflex alone",
                  ["bracket_left", "spc"],
                  "^", erase=1)

            check("Diaeresis alone",
                  ["shift-bracket_left", "spc"],
                  "¨", erase=1)

            check("Dead key cancellation",
                  ["bracket_left", "backspace", "e"],
                  "e", erase=1)

            # Unsupported compositions preserve both characters.
            check("Unsupported circumflex composition",
                  ["bracket_left", "b"],
                  "^b", erase=2)

            check("Unsupported diaeresis composition",
                  ["shift-bracket_left", "w"],
                  "¨z", erase=2)

            check("Circumflex followed by euro",
                  ["bracket_left", "alt_r-e"],
                  "^€", erase=2)

            check("Diaeresis followed by euro",
                  ["shift-bracket_left", "alt_r-e"],
                  "¨€", erase=2)

            # Repeated dead keys emit the accent itself.
            check("Repeated circumflex",
                  ["bracket_left", "bracket_left"],
                  "^", erase=1)

            check("Repeated diaeresis",
                  ["shift-bracket_left", "shift-bracket_left"],
                  "¨", erase=1)

            # Different consecutive dead keys.
            check("Circumflex then diaeresis",
                  ["bracket_left", "shift-bracket_left", "e"],
                  "^ë", erase=2)

            check("Diaeresis then circumflex",
                  ["shift-bracket_left", "bracket_left", "e"],
                  "¨ê", erase=2)

            # Extended keypad slash.
            check("Circumflex then keypad slash",
                  ["bracket_left", "kp_divide"],
                  "^/", erase=2)

            # Enter must discard a pending dead key.
            for label, enter in [
                ("PS/2 Enter", "ret"),
                ("Keypad Enter", "kp_enter"),
                ("Serial Enter", None),
            ]:
                start = reader.size()
                serial(b"/keymap")
                wait_for(b"/keymap", start)

                qmp.key("bracket_left")

                if enter is None:
                    serial(b"\n")
                else:
                    qmp.key(enter)

                wait_for(PROMPT, start)

                if b"Current layout: fr" not in reader.data(start):
                    raise AssertionError(
                        f"{label}: command failed"
                    )

                check("Dead key reset after " + label,
                      ["e"], "e", erase=1)

            # A layout change must not preserve a pending accent.
            qmp.key("bracket_left")
            layout("us")
            layout("fr")

            check("Dead key reset after layout change",
                  ["e"], "e", erase=1)


            # Prove that backspace removes UTF-8 bytes from
            # the input buffer, not merely from the display.
            start = reader.size()
            serial(b"/keymap")
            wait_for(b"/keymap", start)

            qmp.key("2")
            qmp.key("alt_r-e")
            qmp.key("backspace")
            qmp.key("backspace")
            qmp.key("ret")

            wait_for(PROMPT, start)
            output = reader.data(start)

            if b"Current layout: fr" not in output:
                raise AssertionError(
                    f"UTF-8 buffer deletion failed: {output!r}"
                )

            passed += 1
            print("[PASS] UTF-8 buffer deletion", flush=True)

            # LINE_BUF_SIZE = 1024, including the terminating NUL.
            capacity = 1023

            def check_capacity(label, used, keys, expected):
                prefix = b"x" * used

                start = reader.size()
                serial(prefix)
                wait_for(prefix, start)

                # Verify exact keyboard output at the buffer limit.
                check(label, keys, expected)

                # Free the buffer using one backspace per code point.
                count = used + len(expected)
                erased = BACKSPACE * count

                start = reader.size()
                serial(b"\x08" * count)
                wait_for(erased, start)

                # Verify that the buffer is really empty.
                start = reader.size()
                serial(b"/keymap\n")
                wait_for(PROMPT, start)

                if b"Current layout: fr" not in reader.data(start):
                    raise AssertionError(
                        f"{label}: buffer cleanup failed"
                    )

            check_capacity("ASCII exact fit",
                           capacity - 1, ["q"], "a")

            check_capacity("ASCII buffer full",
                           capacity, ["q"], "")

            check_capacity("UTF-8 two-byte exact fit",
                           capacity - 2, ["2"], "é")

            check_capacity("UTF-8 two-byte overflow",
                           capacity - 1, ["2"], "")

            check_capacity("UTF-8 three-byte exact fit",
                           capacity - 3, ["alt_r-e"], "€")

            check_capacity("UTF-8 three-byte overflow by one",
                           capacity - 2, ["alt_r-e"], "")

            check_capacity("UTF-8 three-byte overflow by two",
                           capacity - 1, ["alt_r-e"], "")

            check_capacity("Circumflex fallback at capacity",
                           capacity - 1,
                           ["bracket_left", "b"], "^")

            check_capacity("Diaeresis fallback at capacity",
                           capacity - 1,
                           ["shift-bracket_left", "b"], "b")



            # Keyboard history with UTF-8 input.
            # Use a valid command to avoid model generation.
            start = reader.size()
            serial(b"/keymap")
            wait_for(b"/keymap", start)
            qmp.key("ret")
            wait_for(PROMPT, start)

            check("FR history Up", ["up"],
                  "/keymap")

            check("FR history Down", ["down"],
                  BACKSPACE * 7)

            # Save a UTF-8 line using the /keymap usage handler.
            start = reader.size()
            serial(b"/keymap ")
            wait_for(b"/keymap ", start)

            qmp.key("2")
            qmp.key("bracket_left")
            qmp.key("e")
            qmp.key("alt_r-e")
            qmp.key("ret")

            wait_for(PROMPT, start)

            if b"[keyboard] usage:" not in reader.data(start):
                raise AssertionError("UTF-8 history setup failed")

            history_line = "/keymap éê€"

            check("FR UTF-8 history recall",
                  ["up"], history_line)

            check("FR UTF-8 history Down",
                  ["down"], BACKSPACE * len(history_line))

            # Restore a UTF-8 draft after navigating history.
            check("FR UTF-8 draft",
                  ["2", "alt_r-e"], "é€")

            check("FR history replaces UTF-8 draft",
                  ["up"],
                  BACKSPACE * 2 + history_line.encode("utf-8"))

            check("FR history restores UTF-8 draft",
                  ["down"],
                  BACKSPACE * len(history_line) + "é€".encode("utf-8"),
                  erase=2)

            # Delete complete UTF-8 characters after recall.
            check("FR UTF-8 history recall for editing",
                  ["up"], history_line)

            check("FR history UTF-8 backspace",
                  ["backspace", "backspace", "backspace"],
                  BACKSPACE * 3)

            check("FR history erase remaining ASCII",
                  ["backspace"] * 8,
                  BACKSPACE * 8)

            # History is shared between keyboard layouts.
            layout("us")

            check("US history Up",
                  ["up"], "/keymap us")

            check("US history previous UTF-8 line",
                  ["up"],
                  BACKSPACE * len("/keymap us")
                  + history_line.encode("utf-8"))

            check("US history restores newest command",
                  ["down"],
                  BACKSPACE * len(history_line)
                  + b"/keymap us")

            check("US history restores empty draft",
                  ["down"],
                  BACKSPACE * len("/keymap us"))

            layout("us")
            check("Return to US layout",
                  ["q", "w", "a", "z"],
                  "qwaz", erase=4)

            # History navigation cancels pending dead keys.
            layout("fr")

            check("Circumflex cancelled by PS/2 Up",
                  ["bracket_left", "up"],
                  "/keymap fr")

            check("Plain e immediately after PS/2 Up",
                  ["e"], "e", erase=1)

            check("PS/2 Down restores empty draft",
                  ["down"],
                  BACKSPACE * len("/keymap fr"))

            check("Diaeresis cancelled by PS/2 Down",
                  ["shift-bracket_left", "down", "e"],
                  "e", erase=1)

            # Mix serial history navigation with PS/2 input.
            qmp.key("bracket_left")
            start = reader.size()
            serial(bytes([27, 91, 65]))
            wait_for(b"/keymap fr", start)
            time.sleep(0.15)

            if reader.data(start) != b"/keymap fr":
                raise AssertionError("Mixed serial Up recall failed")

            check("Plain e immediately after Serial Up",
                  ["e"], "e", erase=1)

            check("Serial Up followed by PS/2 Down",
                  ["down"],
                  BACKSPACE * len("/keymap fr"))

            # Serial Down must also cancel a pending dead key.
            check("Pending diaeresis before Serial Down",
                  ["shift-bracket_left"], b"")

            start = reader.size()
            serial(bytes([27, 91, 66]))
            time.sleep(0.25)

            if reader.data(start) != b"":
                raise AssertionError("Unexpected Serial Down echo")

            check("Plain e immediately after Serial Down",
                  ["e"], "e", erase=1)


            # Cross-tests: French keyboard and Tab completion.
            layout("fr")

            check("FR Tab unique /keymap",
                  ["shift-dot", "k", "e", "y", "tab"],
                  "/keymap", erase=7)

            check("FR Tab exact /keymap",
                  ["shift-dot", "k", "e", "y",
                   "semicolon", "q", "p", "tab"],
                  "/keymap", erase=7)

            check("FR Tab unique /status",
                  ["shift-dot", "s", "t", "q",
                   "t", "u", "tab"],
                  "/status", erase=7)

            check("FR Tab common /stat",
                  ["shift-dot", "s", "t", "tab"],
                  "/stat")

            def check_tab_listing(label, choices, draft):
                nonlocal passed

                start = reader.size()
                qmp.key("tab")
                wait_for(PROMPT + draft, start)
                time.sleep(0.15)

                actual = reader.data(start).replace(
                    b"\r\n", b"\n"
                )

                expected = (
                    b"\n" + choices + b"\n"
                    + PROMPT + draft
                )

                if actual != expected:
                    raise AssertionError(
                        f"{label}: expected {expected!r}, "
                        f"got {actual!r}"
                    )

                passed += 1
                print(f"[PASS] {label}", flush=True)

            check_tab_listing(
                "FR Tab list /stats /status",
                b"/stats  /status", b"/stat"
            )

            check("FR erase common /stat",
                  ["backspace"] * 5, BACKSPACE * 5)

            check("FR Tab common /top_",
                  ["shift-dot", "t", "o", "p", "tab"],
                  "/top_")

            check_tab_listing(
                "FR Tab list /top_k /top_p",
                b"/top_k  /top_p", b"/top_"
            )

            check("FR erase common /top_",
                  ["backspace"] * 5, BACKSPACE * 5)

            check("FR Tab preserves UTF-8 text",
                  ["2", "alt_r-e", "tab"],
                  "é€", erase=2)

            check("FR Tab UTF-8 backspace",
                  ["2", "alt_r-e", "tab",
                   "backspace", "backspace"],
                  "é€".encode() + BACKSPACE * 2)

            check("FR Tab preserves unknown UTF-8 command",
                  ["shift-dot", "2", "alt_r-e", "tab"],
                  "/é€", erase=3)

            check("FR Tab cancels circumflex",
                  ["bracket_left", "tab", "e"],
                  "e", erase=1)

            check("FR Tab cancels diaeresis",
                  ["shift-bracket_left", "tab", "e"],
                  "e", erase=1)

            # Serial prefix followed by physical PS/2 Tab.
            start = reader.size()
            serial(b"/key")
            wait_for(b"/key", start)

            check("Serial prefix with FR PS/2 Tab",
                  ["tab"], "map", erase=7)

            # Physical PS/2 prefix followed by serial Tab.
            check("FR PS/2 prefix before serial Tab",
                  ["shift-dot", "k", "e", "y"], "/key")

            start = reader.size()
            serial(b"\t")
            wait_for(b"map", start)
            time.sleep(0.15)

            if reader.data(start) != b"map":
                raise AssertionError("Serial Tab completion failed")

            passed += 1
            print("[PASS] FR PS/2 prefix with serial Tab",
                  flush=True)

            # Execute the completed command, then recall it.
            start = reader.size()
            qmp.key("ret")
            wait_for(PROMPT, start)

            if b"Current layout: fr" not in reader.data(start):
                raise AssertionError("Completed /keymap failed")

            passed += 1
            print("[PASS] Execute completed FR command",
                  flush=True)

            check("FR history recalls completed command",
                  ["up"], "/keymap")

            check("FR history restores empty draft",
                  ["down"], BACKSPACE * 7)

            layout("us")

            check("US Tab after FR completion",
                  ["slash", "k", "e", "y", "tab"],
                  "/keymap", erase=7)

            # Mixed input: serial Tab should cancel a pending
            # PS/2 dead key just like physical Tab.
            layout("fr")

            for label, dead in [
                ("circumflex", "bracket_left"),
                ("diaeresis", "shift-bracket_left"),
            ]:
                check("Pending " + label + " before serial Tab",
                      [dead], b"")

                start = reader.size()
                serial(b"\t")
                time.sleep(0.25)

                if reader.data(start) != b"":
                    raise AssertionError("Unexpected serial Tab echo")

                check("Serial Tab cancels " + label,
                      ["e"], "e", erase=1)

            # Serial BS and DEL must cancel a pending PS/2
            # dead key without deleting an existing character.
            layout("fr")

            for accent, dead in [
                ("circumflex", "bracket_left"),
                ("diaeresis", "shift-bracket_left"),
            ]:
                for code, key in [
                    ("BS", b"\x08"),
                    ("DEL", b"\x7f"),
                ]:
                    for draft in ("", "a"):
                        label = (
                            f"Serial {code} cancels {accent}"
                            f" with {'non-empty' if draft else 'empty'} draft"
                        )

                        start = reader.size()

                        if draft:
                            qmp.key("q")

                        qmp.key(dead)
                        serial(key)
                        time.sleep(0.25)
                        qmp.key("e")

                        expected = (draft + "e").encode()
                        wait_for(expected, start)
                        time.sleep(0.15)

                        actual = reader.data(start)

                        if actual != expected:
                            raise AssertionError(
                                f"{label}: expected {expected!r}, "
                                f"got {actual!r}"
                            )

                        check(label, [], b"",
                              erase=len(draft) + 1)

            layout("us")

            serial(b"/halt\n")
            proc.wait(timeout=15)
            reader.join()

            if proc.returncode != 0:
                raise AssertionError(
                    f"QEMU exit code: {proc.returncode}"
                )

            print(f"\n[PASS] Clean shutdown")
            print(f"[RESULT] {passed} keyboard tests passed")

        finally:
            if qmp is not None:
                qmp.close()

            if proc.poll() is None:
                proc.kill()
                proc.wait()

            reader.join()
            log_path.write_bytes(reader.data())
            print(f"Serial log: {log_path}")


if __name__ == "__main__":
    main()
