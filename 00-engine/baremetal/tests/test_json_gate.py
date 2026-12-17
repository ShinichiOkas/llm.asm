#!/usr/bin/env python3
"""Checks qwen35/json_gate.inc (JSON mode's checker) against Python's json module."""
import json
import random
import subprocess
import sys
import unittest

BIN = sys.argv.pop(1)
DONE, PARTIAL, BAD = 0, 1, 2


def gate(text, piece=None):
    data = text if isinstance(text, bytes) else text.encode()
    args = [BIN] if piece is None else [BIN, str(piece)]
    return subprocess.run(args, input=data, timeout=5).returncode


def random_value(rng, depth=0):
    kind = rng.choice("onsblfa" if depth < 4 else "nsblf")
    if kind == "o":
        return {random_string(rng): random_value(rng, depth + 1) for _ in range(rng.randrange(4))}
    if kind == "a":
        return [random_value(rng, depth + 1) for _ in range(rng.randrange(4))]
    if kind == "s":
        return random_string(rng)
    if kind == "n":
        return rng.choice((0, -0.0, 7, -12, 3.25, -0.001, 1e21, 5e-7, 10 ** 30))
    return rng.choice((True, False, None))


def random_string(rng):
    return "".join(rng.choice('ab "\\/\n\t\x01é€😀{}[]:,') for _ in range(rng.randrange(6)))


class JsonGate(unittest.TestCase):
    def test_complete_objects(self):
        for text in ('{}', ' {\n} \n', '{"a":1}', '{"a":[1,2,{"b":null}],"c":"d"}',
                     '{"n":[0,-0,1.5,-2.5e10,3E-2,4e+3,0.0]}', '{"s":"\\"\\\\\\/\\b\\f\\n\\r\\t\\u00e9\\uABcd"}',
                     '{"t":true,"f":false,"z":null}', '{"":{}}', '{"a":[]}', '{"a":[[],[[]]]}',
                     '{"k" : "v" , "x" : [ 1 , 2 ] }', '{"é":"€ 😀"}'):
            json.loads(text)
            self.assertEqual(gate(text), DONE, text)

    def test_every_prefix_of_valid_text_is_accepted(self):
        text = '{"a": [1, -2.5e+3, true, false, null, "x\\u00e9\\n"], "b": {"c": {}}, "d": 0}'
        for end in range(len(text)):
            self.assertEqual(gate(text[:end]), PARTIAL, text[:end])
        self.assertEqual(gate(text), DONE)

    def test_not_json(self):
        for text in ('[1]', '"s"', '1', 'true', ' null'):   # JSON, but not an object
            self.assertEqual(gate(text), BAD, text)
        for text in ('x', '{a:1}', "{'a':1}", '{"a"}', '{"a":}', '{"a":1,}',
                     '{,}', '{"a":1 "b":2}', '{"a":[1,]}', '{"a":[,1]}', '{"a":[1 2]}', '{"a":01}',
                     '{"a":-}', '{"a":1.}', '{"a":.5}', '{"a":1e}', '{"a":1e+}', '{"a":+1}', '{"a":--1}',
                     '{"a":tru}', '{"a":truE}', '{"a":nul}', '{"a":nulll}', '{"a":"\\x"}', '{"a":"\\u12g4"}',
                     '{"a":"\\u\x10\x11\x12\x13"}', '{"a":"\\u\x19\x19\x19\x19"}',
                     '{"a":"line\nbreak"}', '{"a":"tab\there"}', '{"a":1}}', '{"a":1}x', '{}{}', '{"a":[}',
                     '{"a":{]}', '{"a":1]', '<think>', 'Sure! {"a":1}', '```json\n{}', '{"a":1:2}', '{"a",1}',
                     '{1:2}', '{"a":"b"c}'):
            with self.assertRaises(ValueError, msg=text):
                json.loads(text)
            self.assertEqual(gate(text), BAD, text)

    def test_text_after_the_object(self):
        self.assertEqual(gate('{"a":1} \n\t'), DONE)
        self.assertEqual(gate('{"a":1} {'), BAD)

    def test_nesting_limit(self):
        deep = lambda n: '{"a":' * n + "1" + "}" * n
        self.assertEqual(gate(deep(64)), DONE)
        self.assertEqual(gate(deep(65)), BAD)
        self.assertEqual(gate('{"a":' + "[" * 63 + "]" * 63 + "}"), DONE)
        self.assertEqual(gate('{"a":' + "[" * 64), BAD)

    def test_random_documents_in_pieces(self):
        rng = random.Random(1234)
        for _ in range(150):
            doc = {random_string(rng): random_value(rng) for _ in range(rng.randrange(1, 5))}
            for text in (json.dumps(doc), json.dumps(doc, indent=2, ensure_ascii=False)):
                for piece in (None, 1, 3, 7):
                    self.assertEqual(gate(text, piece), DONE, text)
                # one byte damaged: the checker agrees with Python about what is still JSON
                raw = bytearray(text.encode())
                at = rng.randrange(len(raw))
                raw[at] = rng.choice(b'{}[]":,x0 \\-e.')
                try:
                    # (the checker does not look at UTF-8, so neither does this)
                    ok = isinstance(json.loads(bytes(raw).decode("utf-8", "surrogateescape")), dict)
                except ValueError:
                    ok = False
                self.assertEqual(gate(bytes(raw), 5) == DONE, ok, bytes(raw))


if __name__ == "__main__":
    unittest.main()
