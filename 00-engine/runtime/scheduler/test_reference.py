"""Deterministic differential checks for the System V NASM ABI. Standard library only."""
import ctypes as C
import itertools
import random
import sys
from collections import Counter
from contextlib import contextmanager
from fractions import Fraction

lib = C.CDLL(sys.argv[1])
U, Q, P, I = C.c_uint32, C.c_uint64, C.c_void_p, C.c_int64
UP = C.POINTER(U)
ROOT = 0xffffffff
SEED = 0x86C0FFEE


def record(name, fields):
    return type(name, (C.Structure,), {"_fields_": fields})


Work = record("Work", [(k, U) for k in ("slot", "kind", "pos", "count")] + [("version", Q)])
Node = record("Node", [(k, U) for k in ("parent", "token", "slot", "next")])
Tree = record("Tree", [("nodes", C.POINTER(Node)), ("count", U), ("next", U)])
Sample = record("Sample", [(k, UP) for k in ("p", "q", "random")] +
                [(k, U) for k in ("nrandom", "vocab", "count", "pad")])
Verdict = record("Verdict", [(k, U) for k in ("accepted", "next", "draws")])
Row = record("Row", [(k, U) for k in ("length", "active", "prompt", "end")] + [("version", Q)])
Edge = record("Edge", [(k, U) for k in ("parent", "child", "next", "depth", "phys", "used")] +
              [("touched", Q)])
Arena = record("Arena", [("bytes", Q)] +
               [(k, U) for k in ("blocks", "slots", "limit", "stride", "pitch", "nfree",
                                 "nodes", "top", "node_free", "cursor")] + [("clock", Q)] +
               [(k, UP) for k in ("stack", "refs", "cache_refs")] +
               [("last_used", C.POINTER(Q)), ("tokens", UP)] +
               [("kv", P), ("rows", C.POINTER(Row)), ("tables", UP), ("tree", C.POINTER(Edge))])


def bind(name, result, *args):
    f = getattr(lib, "sb_" + name)
    f.restype, f.argtypes = result, args
    return f


create = bind("create", P, U, U, U, U, U)
destroy = bind("destroy", I, P)
extend = bind("extend", I, P, U, UP, P, U)
truncate = bind("truncate", I, P, U, U)
clone = bind("clone", I, P, U, U, U)
length = bind("length", I, P, U)
token = bind("token", I, P, U, U)
kv = bind("kv", P, P, U, U)
free = bind("free_blocks", I, P)
publish = bind("publish", I, P, U)
match = bind("match", I, P, U, UP, U)
evict = bind("evict", I, P)
admit = bind("admit", I, P, U, U, U)
plan = bind("plan", I, P, C.POINTER(Work), U, U, U)
complete = bind("complete", I, P, C.POINTER(Work), UP, P)
release = bind("release", I, P, U)
verify_tree = bind("verify_tree", I, P, U, U, C.POINTER(Tree), C.POINTER(Verdict))
verify_sample = bind("verify_sample", I, P, U, U, C.POINTER(Sample), C.POINTER(Verdict))


def u32(items):
    return (U * len(items))(*items)


def kv_bytes(tokens, pos=0):
    # A 7-byte opaque KV record also checks non-power-of-two strides.
    return b"".join(((x * 65537 + i) % 2**56).to_bytes(7, "little")
                    for i, x in enumerate(tokens, pos))


def append(a, slot, ids):
    return extend(a, slot, u32(ids), kv_bytes(ids, length(a, slot)), len(ids))


@contextmanager
def pool(blocks, slots, limit=96, nodes=256):
    a = create(blocks, slots, limit, 7, nodes)
    assert a
    try:
        yield a
    finally:
        assert destroy(a) == 0


def check_row(a, slot, reference):
    assert length(a, slot) == len(reference)
    for i, x in enumerate(reference):
        assert token(a, slot, i) == x, (slot, i, x)
        assert C.string_at(kv(a, slot, i), 7) == kv_bytes([x], i)
    assert kv(a, slot, len(reference)) is None
    assert token(a, slot, len(reference)) == -1


def audit(a):
    """Reconstruct every reference from roots; independently enumerate both free lists."""
    h = Arena.from_address(a)
    slot_refs, cache = Counter(), Counter()
    for i in range(h.slots):
        row = h.rows[i]
        assert row.length <= h.limit
        start = i * h.pitch
        ids = h.tables[start:start + (row.length + 15) // 16]
        assert len(set(ids)) == len(ids) and all(b < h.blocks for b in ids)
        slot_refs.update(ids)
    seen, pending = {0}, [0]
    while pending:
        parent = pending.pop()
        node = h.tree[parent].child
        keys = set()
        while node:
            assert node <= h.nodes and node not in seen
            seen.add(node)
            e, depth = h.tree[node], h.tree[parent].depth
            assert e.used and e.parent == parent and depth < e.depth <= (depth // 16 + 1) * 16
            assert e.phys < h.blocks
            key = h.tokens[e.phys * 16 + depth % 16]
            assert key not in keys
            keys.add(key)
            cache[e.phys] += 1
            pending.append(node)
            node = e.next
    unused, node = set(), h.top
    while node:
        assert node not in seen and node not in unused and node <= h.nodes
        assert not h.tree[node].used
        unused.add(node)
        node = h.tree[node].next
    assert len(unused) == h.node_free and len(unused) + len(seen) == h.nodes + 1
    expected = slot_refs + cache
    free_ids = h.stack[:h.nfree]
    assert len(set(free_ids)) == h.nfree
    assert set(free_ids) == set(range(h.blocks)) - set(expected)
    assert h.cache_refs[:h.blocks] == [cache[i] for i in range(h.blocks)]
    assert h.refs[:h.blocks] == [expected[i] for i in range(h.blocks)]


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def radix_collisions():
    rng = random.Random(SEED)
    base = [0xffffffff, 42] * 24
    cached = []
    with pool(4096, 3, nodes=4096) as a:
        for i in range(320):
            cut = rng.choice([0, 1, 14, 15, 16, 17, 30, 31, 32, 33, 47])
            ids = base[:cut] + [rng.randrange(10) for _ in range(rng.randrange(1, 24))]
            if i % 5 == 0 and cached:
                ids = rng.choice(cached)[:rng.randrange(1, 32)]
            expected = max((lcp(ids, path) for path in cached), default=0)
            assert match(a, 1, u32(ids), len(ids)) == expected
            check_row(a, 1, ids[:expected])
            assert append(a, 1, ids[expected:]) == 0
            assert publish(a, 1) == len(ids)
            cached.append(ids)
            assert release(a, 1) == 0
        audit(a)
        while evict(a):
            pass
        assert free(a) == 4096
        audit(a)


def lru_and_oom():
    with pool(3, 4, nodes=3) as a:
        for slot in range(3):
            assert append(a, slot, [slot] * 16) == 0
            assert publish(a, slot) == 16
        assert evict(a) == 0
        assert release(a, 0) == release(a, 1) == 0
        assert match(a, 3, u32([0]), 1) == 1
        assert release(a, 3) == 0
        assert evict(a) == 1  # leaf 1 oldest, 2 still actively pinned
        assert match(a, 3, u32([1]), 1) == 0
        assert match(a, 3, u32([0]), 1) == 1
        check_row(a, 2, [2] * 16)
        assert append(a, 3, [123] * 17) == -2  # COW + new page require two
        check_row(a, 3, [0])
        audit(a)

    # A split radix page has two edges. A hit on its prefix refreshes
    # the whole physical page, including its older suffix.
    with pool(3, 2, nodes=16) as a:
        for path in ([0, 1, 2], [0, 1, 3], [9, 9, 9]):
            assert append(a, 0, path) == 0
            assert publish(a, 0) == 3
            release(a, 0)
        assert match(a, 0, u32([0, 1, 3]), 3) == 3
        release(a, 0)
        assert evict(a) == 1
        assert match(a, 0, u32([9]), 1) == 0
        assert match(a, 0, u32([0, 1, 2]), 3) == 3
        audit(a)

    rng = random.Random(SEED + 1)
    with pool(9, 4, nodes=5) as a:
        for i in range(3000):
            slot = i % 4
            assert release(a, slot) == 0
            ids = [8] * rng.randrange(0, 34) + [rng.randrange(4)] * rng.randrange(1, 18)
            m = match(a, slot, u32(ids), len(ids))
            check_row(a, slot, ids[:m])
            rc = append(a, slot, ids[m:])
            assert rc in (0, -2)
            if rc == 0:
                assert 0 <= publish(a, slot) <= len(ids)
            check_row(a, slot, ids if rc == 0 else ids[:m])
            if i % 20 == 0:
                audit(a)
        for slot in range(4):
            release(a, slot)
        while evict(a):
            pass
        assert free(a) == 9


def allocator_stress():
    rng = random.Random(SEED + 2)
    slots = 1280
    histories = [[] for _ in range(slots)]
    with pool(8192, slots, nodes=0) as a:
        for slot in range(slots):
            ids = [slot] * rng.randrange(1, 33)
            assert append(a, slot, ids) == 0
            histories[slot] = ids
        audit(a)
        for step in range(24000):
            slot = rng.randrange(slots)
            ids = histories[slot]
            op = rng.randrange(4)
            if op == 0:
                cut = rng.randrange(len(ids) + 1)
                assert truncate(a, slot, cut) == 0
                del ids[cut:]
            elif op == 1:
                donor = rng.randrange(slots)
                n = rng.randrange(len(histories[donor]) + 1)
                assert clone(a, slot, donor, n) == 0
                histories[slot] = histories[donor][:n]
            elif op == 2:
                assert release(a, slot) == 0
                histories[slot] = []
            else:
                extra = [rng.getrandbits(32) for _ in range(rng.randrange(1, 20))]
                rc = append(a, slot, extra)
                if len(ids) + len(extra) <= 96:
                    assert rc == 0
                    ids += extra
                else:
                    assert rc == -1
            check_row(a, slot, histories[slot])
            if step % 1000 == 0:
                audit(a)
        for slot in range(slots):
            check_row(a, slot, histories[slot])
            release(a, slot)
        assert free(a) == 8192
        audit(a)


def continuous_batch():
    rng = random.Random(SEED + 3)
    width = 32
    requests = [(rng.randrange(0, 48), rng.randrange(1, 21)) for _ in range(2048)]
    active, finished, next_req, cursor = {}, 0, 0, 0
    mixed = 0
    buffer = (Work * width)()
    with pool(256, width, nodes=0) as a:
        while finished < len(requests):
            for slot in range(width):
                if slot not in active and next_req < len(requests):
                    prompt, decode = requests[next_req]
                    assert admit(a, slot, prompt, decode) == 0
                    active[slot] = (next_req, [], prompt, prompt + decode)
                    next_req += 1
            cap, budget, chunk = rng.randint(1, width), rng.randint(1, 80), rng.randint(1, 12)
            actual = plan(a, buffer, cap, budget, chunk)
            expected = []
            for offset in range(width):
                slot = (cursor + offset) % width
                if slot not in active:
                    continue
                _, ids, prompt, _ = active[slot]
                pos = len(ids)
                kind = 1 if pos < prompt else 2
                count = min(chunk, prompt - pos, budget) if kind == 1 else 1
                expected.append((slot, kind, pos, count))
                budget -= count
                if not budget or len(expected) == cap:
                    break
            assert actual == len(expected) and actual > 0
            cursor = (expected[-1][0] + 1) % width
            mixed += len(set(row[1] for row in expected)) == 2
            for i, entry in enumerate(expected):
                row = buffer[i]
                assert (row.slot, row.kind, row.pos, row.count) == entry
                req, ids, prompt, end = active[row.slot]
                extra = [req * 256 + p for p in range(row.pos, row.pos + row.count)]
                assert complete(a, row, u32(extra), kv_bytes(extra, row.pos)) == 0
                assert complete(a, row, u32(extra), None) == -1
                ids.extend(extra)
                if len(ids) == end:
                    check_row(a, row.slot, ids)
                    release(a, row.slot)
                    assert complete(a, row, u32(extra), None) == -1
                    del active[row.slot]
                    finished += 1
        assert mixed > 100
        audit(a)
    return mixed


def target(history):
    # Deterministic stand-in for a target model's authoritative greedy ID.
    return (sum(t * (i + 1) for i, t in enumerate(history)) + 19 * len(history) + 3) % 31


def scheduled_verification():
    # One prefill slot and one speculative decode slot share the token budget.
    # Replacing staged KV must invalidate work captured before target evaluation.
    with pool(12, 3, limit=64, nodes=8) as a:
        prefix = list(range(15))
        assert append(a, 0, prefix) == 0
        assert admit(a, 0, 15, 3) == admit(a, 1, 24, 1) == 0
        rows = (Work * 2)()
        assert plan(a, rows, 2, 9, 8) == 2
        assert [(r.kind, r.count) for r in rows] == [(2, 1), (1, 8)]
        assert complete(a, rows[1], u32(prefix[:8]), kv_bytes(prefix[:8])) == 0
        assert append(a, 0, [2, 0]) == 0
        # Reject the first staged draft deterministically (p[2] == 0).
        desc = sample_desc([[3, 0, 0], [0, 3, 0], [3, 0, 0]],
                           [[0, 0, 3], [3, 0, 0]], [3, 6])
        v = Verdict()
        assert verify_sample(a, 0, 15, desc, v) == 0
        assert (v.accepted, v.next) == (0, 0)
        assert complete(a, rows[0], u32([0]), None) == -1
        assert plan(a, rows, 2, 9, 8) == 2
        dec = next(r for r in rows if r.kind == 2)
        assert complete(a, dec, u32([v.next]), kv_bytes([0], 15)) == 0
        # Adopt two target-evaluated branches up to the exact decode limit.
        assert clone(a, 2, 0, 16) == 0
        assert append(a, 2, [7, 8, 9]) == 0
        nodes = (Node * 3)(Node(ROOT, 7, 2, 8), Node(0, 8, 2, 9), Node(1, 9, 2, 10))
        tree = Tree(nodes, 3, 7)
        assert verify_tree(a, 0, 16, tree, v) == -1  # beyond request end
        check_row(a, 0, prefix + [0])
        tree.count = 2
        assert verify_tree(a, 0, 16, tree, v) == 0
        assert v.accepted == 2
        check_row(a, 0, prefix + [0, 7, 8])
        assert Arena.from_address(a).rows[0].active == 0
        assert plan(a, rows, 2, 9, 8) == 1 and rows[0].slot == 1
        audit(a)


def fragmented_reuse():
    # Create alternate holes, then fill them all as second pages of
    # surviving requests. Every free physical ID must be usable.
    with pool(64, 64, limit=32, nodes=0) as a:
        for round_id in range(40):
            for slot in range(64):
                assert append(a, slot, [slot + round_id] * 16) == 0
            assert free(a) == 0
            for slot in range(0, 64, 2):
                assert release(a, slot) == 0
            for slot in range(1, 64, 2):
                assert append(a, slot, [127 + slot] * 16) == 0
            assert free(a) == 0
            audit(a)
            for slot in range(1, 64, 2):
                check_row(a, slot, [slot + round_id] * 16 + [127 + slot] * 16)
                assert release(a, slot) == 0
            assert free(a) == 64


def tree_differential():
    rng = random.Random(SEED + 4)
    root = [1, 7, 4] * 5
    accepted_depths = Counter()
    with pool(256, 32, limit=128, nodes=16) as a:
        for iteration in range(480):
            if iteration % 12 == 0:
                root = [1, 7, 4] * 5
                release(a, 0)
                assert append(a, 0, root) == 0
            candidates, paths, frontier = [], [], [ROOT]
            for depth in range(3):
                following = []
                for parent in frontier:
                    src = 0 if parent == ROOT else parent + 1
                    prefix = root if parent == ROOT else paths[parent]
                    correct = target(prefix)
                    proposals = [(correct + 1) % 31, (correct + 2) % 31]
                    if rng.randrange(4):
                        proposals[rng.randrange(2)] = correct
                    for x in proposals:
                        slot = len(paths) + 1
                        assert clone(a, slot, src, len(prefix)) == 0
                        assert append(a, slot, [x]) == 0
                        path = prefix + [x]
                        following.append(len(paths))
                        paths.append(path)
                        candidates.append(Node(parent, x, slot, target(path)))
                frontier = following
            assert append(a, 0, [99, 98]) == 0  # optimistic suffix, to be rolled back
            nodes = (Node * len(candidates))(*candidates)
            desc = Tree(nodes, len(nodes), target(root))
            v = Verdict()
            assert verify_tree(a, 0, len(root), desc, v) == 0
            expected = list(root)
            while expected + [target(expected)] in paths:
                expected.append(target(expected))
            assert (v.accepted, v.next, v.draws) == (len(expected) - len(root), target(expected), 0)
            accepted_depths[v.accepted] += 1
            check_row(a, 0, expected)
            assert append(a, 0, [v.next]) == 0
            root = expected + [v.next]
            for slot in range(1, len(paths) + 1):
                release(a, slot)
        assert set(accepted_depths) == {0, 1, 2, 3}
        audit(a)
    return accepted_depths


def sampling_reference(p, q, drafts, words):
    pos = 0

    def draw(bound):
        nonlocal pos
        while words[pos] < (2**32 % bound):
            pos += 1
        pos += 1
        return words[pos-1] % bound

    def sample(row):
        ticket = draw(sum(row))
        return next(i for i, upper in enumerate(itertools.accumulate(row)) if ticket < upper)

    for i, x in enumerate(drafts):
        if p[i][x] < q[i][x] and draw(q[i][x]) >= p[i][x]:
            next_id = sample([max(0, y - z) for y, z in zip(p[i], q[i])])
            return i, next_id, pos
    return len(drafts), sample(p[-1]), pos


def sample_desc(p, q, words):
    return Sample(u32(list(itertools.chain.from_iterable(p))),
                  u32(list(itertools.chain.from_iterable(q))), u32(words),
                  len(words), len(p[0]), len(q), 0)


def random_masses(rng, n, total):
    cuts = sorted(rng.choices(range(total + 1), k=n-1))
    return [b - a for a, b in zip([0] + cuts, cuts + [total])]


def sampled_differential():
    rng = random.Random(SEED + 5)
    prefix = [6] * 15
    with pool(12, 3, nodes=8) as a:
        assert append(a, 1, prefix) == 0
        for _ in range(2000):
            vocab, n = rng.randint(2, 11), rng.randrange(8)
            p, q, drafts = [], [], []
            for i in range(n):
                total = rng.randint(1, 2**32 - 1)
                p.append(random_masses(rng, vocab, total))
                q.append(random_masses(rng, vocab, total))
                ticket = rng.randrange(total)
                drafts.append(next(j for j, upper in enumerate(itertools.accumulate(q[-1])) if ticket < upper))
            p.append(random_masses(rng, vocab, rng.randint(1, 2**32 - 1)))
            words = [rng.getrandbits(32) for _ in range(128)]
            expect = sampling_reference(p, q, drafts, words)
            assert clone(a, 0, 1, len(prefix)) == 0
            assert append(a, 0, drafts) == 0
            assert clone(a, 2, 0, len(prefix) + len(drafts)) == 0
            v = Verdict()
            desc = sample_desc(p, q, words)
            assert verify_sample(a, 0, len(prefix), desc, v) == 0
            assert (v.accepted, v.next, v.draws) == expect
            check_row(a, 0, prefix + drafts[:v.accepted])
            check_row(a, 2, prefix + drafts)
            assert append(a, 0, [v.next]) == 0
            check_row(a, 1, prefix)
        audit(a)


def exact_probability():
    # Enumerate the actual NASM output over all finite acceptance/residual
    # tickets. The weighted first emitted ID must equal p exactly.
    p, q = [1, 3, 2, 2], [4, 1, 1, 2]
    mass = Counter()
    residual_sum = sum(max(0, y-z) for y, z in zip(p, q))
    with pool(2, 1) as a:
        for x, qx in enumerate(q):
            for acceptance in range(qx):
                for residual in range(residual_sum):
                    assert release(a, 0) == append(a, 0, [x]) == 0
                    words = [100*qx + acceptance, 100*residual_sum + residual, 255]
                    desc = sample_desc([p, p], [q], words)
                    v = Verdict()
                    assert verify_sample(a, 0, 0, desc, v) == 0
                    first = x if v.accepted else v.next
                    mass[first] += Fraction(qx, sum(q)) / (qx * residual_sum)
        assert [mass[x] for x in range(len(p))] == [Fraction(px, sum(p)) for px in p]


def invalid_and_atomic():
    assert not create(0, 1, 16, 4, 0) and not create(1, 1, 0, 4, 0)
    with pool(2, 2, limit=32, nodes=0) as a:
        assert append(a, 0, [1]) == 0
        assert length(a, 2) == -1
        assert token(a, 5, 0) == -1 and kv(a, 5, 0) is None
        assert truncate(a, 0, 2) == clone(a, 0, 1, 1) == -1
        assert match(a, 0, u32([1]), 1) == -1
        assert publish(a, 0) == 0
        assert append(a, 0, [0] * 32) == -1
        assert admit(a, 0, 2, ROOT) == -1
        for p, q, words, reason in [
                ([[1, 2], [1, 2]], [[2, 1]], [], -3),
                ([[2, 1], [1, 2]], [[1, 2]], [1], -3),
                ([[2, 1], [1, 2]], [[3, 1]], [5, 6], -1),
                ([[2, 1], [1, 2]], [[3, 0]], [5], -1),
                ([[ROOT, 2], [2, 1]], [[ROOT, 2]], [5], -1)]:
            desc = sample_desc(p, q, words)
            v = Verdict(99, 99, 99)
            assert verify_sample(a, 0, 0, desc, v) == reason
            assert (v.accepted, v.next, v.draws) == (99, 99, 99)
            check_row(a, 0, [1])
        assert append(a, 1, [8, 9]) == 0
        for parent, branch_token, base in [(1, 8, 0), (ROOT, 7, 0), (ROOT, 9, 1)]:
            nodes = (Node * 1)(Node(parent, branch_token, 1, 5))
            tree = Tree(nodes, 1, branch_token)
            v = Verdict(99, 99, 99)
            assert verify_tree(a, 0, base, tree, v) == -1
            check_row(a, 0, [1])
        audit(a)


if __name__ == "__main__":
    invalid_and_atomic()
    print("PASS invalid inputs and atomic rollback")
    radix_collisions()
    lru_and_oom()
    print("PASS 320 radix-prefix comparisons and 3,000 cache-pressure admissions")
    allocator_stress()
    fragmented_reuse()
    print("PASS 1,280 simultaneous histories and 24,000 seeded allocator mutations")
    print("PASS 2,048 continuously admitted requests,", continuous_batch(), "mixed-phase batches")
    scheduled_verification()
    print("PASS speculative rollback and decode-limit retirement in mixed batches")
    print("PASS greedy branch verification by accepted depth", dict(tree_differential()))
    sampled_differential()
    exact_probability()
    print("PASS 2,000 sampled chains and exact rational target probability enumeration")
