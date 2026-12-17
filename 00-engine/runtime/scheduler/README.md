# Paged KV cache, continuous batching and speculative verification

This Linux x86-64 subsystem owns a fixed pool of KV pages and schedules token work for an inference executor. The library and static native test use NASM, GNU ld and Linux memory syscalls. The executor supplies token IDs, target-model decisions and opaque per-token KV records. A Python standard-library harness compares the native implementation with independent references.

```sh
cd 15-paged-batch-spec
make test
```

## Storage and prefix sharing

Call `sb_create(blocks, slots, max_tokens, kv_bytes_per_token, cache_nodes)` once for a model and KV format. It creates a single anonymous mapping for the physical pool, reference counts, free stack, slot tables and optional radix cache. The slot table maps each group of 16 logical tokens to one physical page. A token's payload can hold K and V across all layers. The caller chooses the record width.

- `sb_extend` preflights the page requirement for a whole append. It takes new pages from the free stack in constant time. A shared, partially filled final page is copied on its next write. A full shared page stays shared when the next page is allocated.
- `sb_clone` replaces a destination with a referenced prefix of another slot. `sb_truncate` drops trailing page references and changes the valid length of the tail. `sb_release` cancels outstanding work and returns all of the slot's references. The last reference returns a page to the stack.
- Every free page can satisfy any logical page request, irrespective of its physical neighbours. Each partial tail can leave up to 15 token positions unused. On allocation failure, slot tokens and KV remain intact. Capacity reclamation may have removed inactive cache entries.
- `sb_publish` inserts compressed token edges, splitting at the first mismatching token and at page boundaries. It returns the number of prefix tokens retained, including a partial prefix if all eligible cache nodes are occupied. `sb_match` pins the longest cached prefix in an empty destination, including a match that ends inside an edge. Each slot holds one reference per logical page, regardless of how many radix edges span it.
- Allocation pressure and `sb_evict` trim unpinned radix leaves, retaining ancestors needed by surviving paths. Candidates are ordered by the physical page's last use, then by edge recency when several edges share that page. Eviction scans the bounded node array. A hit walks sibling edges and compares token IDs directly. Setting the node count to zero disables the cache.

## Scheduling

1. Restore any matching prefix into an empty slot. Call `sb_admit` with the absolute prompt length and the number of decode forwards to schedule.
2. Call `sb_plan` with an output row capacity, total token budget and maximum prefill chunk. It scans occupied slots round-robin. Each emitted row names its slot, phase, absolute position, token count and version. Decode contributes one token per slot. Prefill can occupy the remaining budget up to its chunk limit.
3. Run the selected rows and pass their IDs and KV to `sb_complete`. Completion checks the slot version and position before appending. A released, rolled back or reused slot rejects obsolete work. An out-of-space completion can be retried after releasing capacity.
4. A slot reaching its admitted end becomes inactive and keeps its history for publication or inspection. Release it before using it for an unrelated request. Cancellation can release an active slot between batches.

Each arena has one mutation owner. An executor must finish reading borrowed KV pointers before mutating that arena. Use separate arenas for incompatible model weights, positional conventions or KV representations. The ABI and structure layouts for NASM callers are in [scheduler_abi.inc](scheduler_abi.inc).

## Speculative verification

Both verifiers return the accepted draft length and one **pending** token. That token needs its own target-model KV evaluation before appending. The transaction validates the accepted range against an active slot's decode budget. During target evaluation the owner can stage candidate KV, then commit or roll back before planning the slot again.

**Tree verification.** Supply topologically ordered candidates. Each candidate names its parent, proposed ID, a slot holding its target-evaluated KV path and the target's next greedy ID. Supply the target ID at the committed root as well. `sb_verify_tree` follows matching children, checks that the selected backing slot contains the committed prefix and accepted path, then replaces the destination with that prefix by page references. Off-path nodes contribute no committed tokens. A missing child yields the target's correction, and a fully accepted leaf yields its bonus token. Draft slots remain independently owned and can be released after verification.

**Sampled rejection.** Stage a linear draft in the destination after `base`. Supply one target and draft distribution per candidate plus a final target bonus distribution. Use unsigned integer masses over the same vocabulary, with equal positive row totals for each target/draft pair and totals at most `UINT32_MAX`. The caller must use the actual proposal distribution and independent uniform random words.

For draft token `x`, `sb_verify_sample` accepts with probability `min(1, p[x]/q[x])`. On rejection it samples a correction from normalized `max(p-q, 0)` and truncates KV to the accepted prefix. Full acceptance samples a bonus from the final target row. Bounded integer draws use rejection sampling to remove modulo bias. Exactness is relative to the supplied integer distributions. An invalid visited row or exhausted random stream leaves the destination and verdict unchanged. The caller can retry with more random words.

## CPU verification

The rig run used Linux x86-64, NASM 2.15.05, GNU ld 2.38 and Python 3.10.12. Both the static test executable and shared test library have an RW `PT_GNU_STACK`. The deterministic suite exercises:

| Coverage | Cases |
|---|---|
| Allocation, COW, rollback and release | 1,280 simultaneously resident histories, 24,000 seeded mutations and independent reconstruction of physical reference counts |
| Fragmented reuse | 40 rounds of filling 64 pages, freeing alternate owners and consuming every hole with surviving sequences |
| Radix and eviction | 320 longest-prefix comparisons, 3,000 admissions under tight pool/node limits, full and partial pages, in-page divergence and pinned LRU eviction |
| Continuous batching | 2,048 requests through 32 slots with changing token/row budgets, including 2,301 batches that contained both phases |
| Greedy tree differential | 480 trees with 14 candidate nodes each, all acceptance depths 0–3, target-stream equality and bytewise KV rollback |
| Sampled differential | 2,000 seeded chains against a Python integer sampler, invalid inputs, exhausted randomness and an exhaustive rational probability check over a four-token vocabulary |

The harness also stages speculative work while a second slot is prefilling, checks stale completions, rejects a branch beyond its decode budget and observes automatic retirement at the exact limit.
