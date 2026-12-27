# Glimmer conversation parking: Windows / Ada validation

This branch is a backport of [erkineren's draft PR #11421](https://github.com/Niko1221/Strata/pull/11421), not a new implementation of the cache. The original patch (head `fb3f06ed463b28ac291ee6fd6d0c29afad4d0405`) applied without changes to our deployed Glimmer source revision, `20026432573c5bef61c1a5fcfaca02d79dc98886`. All credit for the cache design and implementation belongs to the original author. This note records independent compatibility testing on a Windows Ada card. The only additional code change in this branch is a regression-test correction.

## Why this matters

One GPU slot with DFlash-2 works well for serial inference, but alternating a main agent and subagents with unrelated histories normally forces the engine to process most of each previous prompt again. The patch saves the inactive conversation's full KV rows and target/draft sliding-window state in host memory and restores those rows on a matching continuation. It does not make draft decoding concurrent or increase the model's context limit.

The feature is opt-in. It uses a bounded host-memory budget, an available-memory floor, least-recently-used eviction and a minimum prefix length. A cache miss must continue with ordinary prefill. Host snapshots exist only for the lifetime of the model process.

## Test environment

- Windows 11, GeForce RTX 4060 Ti 16 GiB (SM89), Core i7-12700F, 64 GB system RAM.
- Glimmer engine 0.1.94: official Windows CUDA 13 binary for the reference; locally compiled CUDA 12.8 binary for the patched comparisons (MSVC 19.44, Ninja).
- Muse Glimmer 1.5 30B YURI IQ3_XXS, revision `86e195a333dff3d809227ea3e96e8eeba98bb769` from [nexuslink/Muse-Glimmer-1.5-30B-YURI-1M](https://huggingface.co/nexuslink/Muse-Glimmer-1.5-30B-YURI-1M).
- Same target, Q4_K DFlash-2 draft, Q8_0 CPU vision projector, Q4_1 KV, one slot and 524,288-token configured context in all comparisons. Temperature 0, seed 42. Tests ran sequentially against isolated servers.

## Results (27 December 2026)

Three independent synthetic 31,000-token histories were filled with distinct seeded text and a unique identifier at the midpoint. The initial requests were followed by MAIN, AGENTA, AGENTB and MAIN again, including an unrelated short title request. Each continuation asked for its own identifier; the engine's reported prompt counts include the chat template. TTFT measures time from the HTTP request to the first streamed reasoning or content delta.

| Measurement | Official CUDA 13 | Fork, cache off | Fork, 8 GiB cache |
|---|---:|---:|---:|
| Initial TTFT, 31,141 tokens | 42.11-42.17 s | 42.11-42.14 s | 42.12-42.23 s |
| Resumed TTFT, four switches | 42.31-42.36 s | 42.29-42.32 s | 0.405-0.536 s |
| Cached prefix on resumption | 0-138 tokens | 0-138 tokens | 31,172-31,241 tokens |
| All identifier checks | Pass | Pass | Pass |
| Cold 204-token completion (engine decode rate) | 35.2 tok/s | 34.9 tok/s | 35.0 tok/s |

The fork-on/off comparison isolates the feature from the toolchain change. With caching enabled, the engine reused approximately 99.9% of the resumed prompt; it processed only 14-25 fresh tokens on these switches. Parking took 49.8-73.3 ms; restoration took 29.1-43.3 ms. The largest logged amount of parked state in this workload was 794,407,896 bytes (758 MiB). No evictions were needed. The decode sample ended at 204 tokens despite a 1,024-token cap, so this is not a sustained throughput claim.

A separate run filled one conversation with 498,139 actual prompt tokens, with three distinct identifiers at approximately 12%, 51% and 91% of the synthetic text. After an unrelated title request, the continuation had 498,335 input tokens.

| Near-limit test | Result |
|---|---:|
| Cold TTFT | 1,381.606 s |
| Restored TTFT | 2.468 s |
| Cached prefix | 498,320 of 498,335 tokens |
| Parked state | 2,209,615,488 bytes (2.06 GiB) |
| Park / restore copy time | 386.5 / 195.0 ms |
| Three-marker retrieval, before and after switch | Pass |

The cold/resume measurements above demonstrate the effect of avoiding prefill; they are not a matched near-limit comparison with the unpatched engine. CPU vision also returned the expected text for the original generated image and its follow-up after a short unrelated request. That short image prompt did not exercise host parking of a large multimodal history; image snapshot equality is covered by the synthetic unit test.

With a 256 MiB budget, one ~252 MiB history fit, the next snapshot was skipped rather than exceeding the budget, and the original history was restored correctly after interrupting the second request (client stopped reading after eight streamed deltas). This tests one cancellation sequence, not all cancellation races. The 6 GiB free-memory floor was configured; physical-memory exhaustion was not deliberately induced.

## Build and reproduce

From a Visual Studio developer prompt with CUDA 12.8 and Ninja available:

```powershell
cmake -G Ninja -S engine/src/glimmer -B build-ada -DCMAKE_BUILD_TYPE=Release -DGLIMMER_VERSION=0.1.94 -DSTRATA_BUILD_TESTS=ON -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-ada --target strata-glimmer glimmer_unit_tests glimmer_protocol_tests -j 2
.\build-ada\glimmer_unit_tests.exe
.\build-ada\glimmer_protocol_tests.exe
```

Set CMAKE_CUDA_COMPILER and CUDAToolkit_ROOT explicitly if more than one toolkit is installed. The official generic CUDA 12 distribution packaging step correctly rejects this SM89-only build; the locally linked executable is sufficient for testing and is not a portable package.

Use the normal Glimmer server setup from this pinned checkout, with the same tokenizer, target, projector and drafter for each run. Engine arguments:

```text
--serve --model <target.gguf> --ctx 524288 --parallel 1 --kv q4_1
--mmproj <projector.gguf> --vision-mode cpu --draft <draft.gguf>
--conversation-cache-mib 8192 --conversation-cache-min-free-mib 6144
```

Remove the final two options for the reference binary. Use cache size zero for the fork-off run. Start each run with a fresh process and no other GPU workload. For the alternating-history fixture, generate independent seeded random word padding (seeds 921-923), add an identifier halfway through each history (MAIN-837291, AGENTA-837291, AGENTB-837291), and use the backend tokenizer to size the raw text to 31,000 tokens. Send a user request asking for the exact identifier, then resubmit the full history including the assistant reply and a new request to repeat it. Keep the conversation histories separate and insert the title request just before MAIN's last return. Measure streamed TTFT, actual prompt/cached token counts, engine timings and cache logs. For the near-limit case, use target 498,000 raw tokens, seed 20261228, and insert three distinct identifiers at the stated fractions. For the budget case, repeat two 31K histories with a 256 MiB cache and interrupt the second response. The exact times depend on the synthetic filler, machine and driver.

All 23 selected Glimmer unit tests and all four protocol tests passed, including the new conversation-cache test across supported KV modes, wrapped ring buffers, image state, and over-budget fallback. The original test asserted precisely eight generated tokens in the fallback case; Ada/CUDA 12.8 could legally terminate before the cap. [Our test-only correction](https://github.com/RocketCaptain/Strata/commit/12b6abd56351a2a21ff6876c864dd88b8153c7e3) instead compares the exact output with an identical cache-disabled sequence.

## Scope

This is a research branch, not a general Strata release. The tested workload uses one GPU, one slot and non-elastic KV with 64 GB host RAM. It does not establish safety or performance under arbitrary multi-GPU or concurrent workloads, memory exhaustion, or every model and quant. The upstream patch remains a draft. The existing production configuration was not changed for this validation.
