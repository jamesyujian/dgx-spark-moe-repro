# CHANGELOG

*English version of `CHANGELOG.md`. The Chinese file remains the reference; where wording differs, the Chinese text wins.*

## v2.0.0 — 2026-12-28 (SM120/121 measured-data release v2.0)

**At a glance**: eight-week phase close-out, consolidating W1–W6: per-1k-token cost of three forms, the 116 platform survey (vLLM / SGLang / Basalt), the 115 dual-GPU concurrency SLO, the MATH-500 quality noise band, SGLang 512K OOM auto-fallback, and 101+102 one-command bring-up plus watchdog guardrails.

**Changes**
- New `docs/SM120-121_实测数据与结论_v2.0.md` (Chinese only): W1–W6 key figures, calibers, boundaries and forbidden claims.
- New `docs/SM120-121_v2.0_release_notes.md` (release body).
- README (zh/en) tables and tree gain v2.0; CHANGELOG (zh/en) gains v2.0.0.
- The public surface carries the de-identified phase document only; raw logs, internal paths and internal scripts are not included.

**Calibers**
- No new measurements; figures follow the already-reviewed calibers.
- Tier-2 electricity price 0.5783 CNY/kWh; power is read by hand from a wall-plug meter; throughput figures are same-machine, same-window measurements.
- W3 covers ~410-token input / 512-token output only; W4 shows no statistically resolvable difference (do not claim fp8 is better); W5 validates only the first fallback step; W6 covers two bring-ups only; W2's ~1M result is 97.12% × 1Mi, with the full 1M not actually sent.

## v1.3.1 — 2026-12-19 (SM120/121 measured-data release v1.1)

**At a glance**: adds the 2026-12-17 to 12-19 measurements to v1.0 — cross-node TP=2×Qwen3.6 throughput and power on 101/102, dual-GPU TP=2×Qwen3.6 / Qwen3.8-27B on 115, and a 2M-context probe on seppia; corrects the seppia 8K step-time attribution. Device-price and formula calibers are unchanged (GB10 at 49,999 CNY per unit, 99,998 CNY per pair).

**Changes**
- New `docs/SM120-121_实测数据与结论_v1.1.md` (Chinese only, 224 lines).
- New `docs/SM120-121_v1.1_release_notes.md` (release body).
- §2.4 gains the cross-node TP=2×Qwen3.6 row (c8 370.6 tok/s, 292.9 W, 0.790 J/token, 1.838 CNY per million; cross-model, not directly comparable to the Qwen4 rows).
- §4.4 gains 115 dual-GPU TP=2×Qwen3.6 (c64–c192 3,084–3,654 tok/s) and Qwen3.8-27B (1,120–1,258 tok/s); §7.5 gaps marked measured.
- §4.2 step-time attribution corrected (12-19 nsys: dense uses s8tc int8-TC GEMV + fp8 vector GEMV; bf16 GEMV/HC kernels are gone; `dense=fp8` holds only in prefill); adds the 2M-context probe.
- §5 conclusions 2 / 6 and §7 gaps updated; README (zh/en) tables and tree gain v1.1; CHANGELOG gains v1.3.1.

**Calibers**
- Device prices use the 2026-12-16 list price: 49,999 CNY per GB10 unit, 99,998 CNY per pair; electricity at tier-2 0.5783 CNY/kWh.
- Power figures are wall-plug readings recorded by hand (no automated collection); throughput figures are same-window measurements.
- Raw logs and reproduction-script lists are not included.

## v1.3.0 — 2026-12-16 (SM120/121 measured-data release v1.0)

**At a glance**: consolidates the 2026-12-13 to 12-16 measurements on four SM12x machines with five engines (vLLM / SGLang / seppia / basalt / Strata) into `docs/SM120-121_实测数据与结论_v1.0.md`: 8K/512/1M throughput and prefill, wall-plug power, and cost under the 2026-12-16 list price (GB10 at 49,999 CNY per unit). Raw logs and reproduction-script lists are not included.

**Changes**
- New `docs/SM120-121_实测数据与结论_v1.0.md` (Chinese only, 209 lines): §1 test platform, §2 GB10 (vLLM + Qwen4), §3 the four engines on 116, §4 the dedicated stacks on 115 (seppia / basalt / Strata), §5 summary table, §6 methodology and pitfalls, §7 known gaps.
- New `docs/SM120-121_v1.0_release_notes.md` (release body).
- README (Chinese and English) tables and directory tree updated; CHANGELOG gains v1.3.0.

**Calibers**
- Device prices use the 2026-12-16 list price: 49,999 CNY per GB10 unit, 99,998 CNY per pair; electricity at tier-2 0.5783 CNY/kWh.
- Power figures are wall-plug readings recorded by hand (no automated collection); throughput figures are same-window measurements.
- Raw logs and reproduction-script lists are not included.

**Known gaps**: see document §7 (no automated power collection, basalt 12-14 c8 caliber pending, 101 stays ~18 W above 102 in TP=2, etc.).

## v1.2.0 — 2026-12-02 (cross-node RoCE correction: whitepaper §7 causality revised, zero fixed values changed)

**At a glance**: §7 of the v1.0 whitepaper asserted that the cross-node speed gap "cannot be reached, and is not something configuration can fix" — **the causal claim was wrong**. The real cause: the container never mounted `/dev/infiniband`, so NCCL silently fell back to `NET/Socket`; once RDMA is mounted and RoCE GID 5 is set, the same machine with the same model is **1.67–4.11× faster (NVFP4 2.11–2.96×)**. This release changes the attribution only — **not a single fixed value**.

**Verdict revised (the only substantive change)**
- §0 introduction (the block at body line 41) and the §7 title: `KV 换到了，速度没换到` → **`KV 换到了，速度换不到净增益（限 8k 单流；32K 与并发为形态对比）`** ("KV is there, but speed gains no *net* benefit — 8k single stream; 32K and concurrency are shape comparisons, not same-precision baselines"). The original claim that "the cross-node cost is a hard hardware constraint that configuration cannot move" is deleted and replaced by **"the ceiling is set by P2P bandwidth (no net gain over a single node); whether that ceiling is reached is decided by NCCL's network selection"**.
- §7 gains a new **7.3**: same-model (Qwen3.8 family) dual-node vs single-node comparison, the five-metric Socket→RoCE multipliers, three citation rules, and the required container parameters plus success criteria (`Using network IB` / `via NET/IB/0`).
- The §1 quick-reference "cross-node" row is rewritten as "ceiling + the loss when RoCE is unconfigured"; **14.71 no longer serves as the cross-node representative value** (it is the Socket-condition figure of DeepSeek-V4-Flash PP=2 and is kept inside that chapter).

**New fixed values (`EVIDENCE_INDEX.md` table +3 rows, both languages)**
- Same model, Socket→RoCE: NVFP4 single stream **2.49×** / thinking **2.96×** / 32K **2.17×** / TTFT **2.34×** / c8 **2.11×**; FP8 **2.05× / 2.13× / 1.67× / 4.11×**.
- Dual-node vs single-node: single stream **39.30** (+2.1 %, noise) / thinking on **45.60** / 32K **47.77 (+16.8 %)** / c8 **150.03 (+23.5 %)** / KV **5,009,519 (19.11×)**; single-node FP4-Local 38.48 / 40.89 / 121.45 / KV 1,265,725 (4.83×).
- Prerequisites: `--device=/dev/infiniband --cap-add=IPC_LOCK` plus `NCCL_IB_HCA=roceP2p1s0f0 NCCL_IB_GID_INDEX=5`; when missing the fallback to TCP is **silent**, with no warning in the log.

**Rules frozen by this release**
- **Do not write "四轴全胜" (a clean sweep on all four axes)**: single stream +2.1 % is noise (116's same-machine run-to-run spread is 1.7 %); the real advantages are only 32K +16.8 %, c8 +23.5 %, and 3.96× KV capacity.
- **Do not present 1.67–4.11× as "speedup over a single node"**: it holds only against the Socket arm.
- **Do not present 45.60 as "hitting the 45 tok/s acceptance target on a single 101 node"**: the acceptance report judged that target not met (38.48, roughly 15 % short); 45.60 is a different metric — dual-node with thinking on.
- The `EVIDENCE_INDEX` unfreeze note sits above the table: **three rows added, no existing row touched**.

**Known gaps**
- Offline retention of the new data **was still zero** at release time (all four machines were powered down; originals live at 101 `~/qwen38/gsm8k/*_summary.json` and `~/qwen38f8/*.log`, to be pulled back and upgraded to "verified (original)" at the next power-on).
- The network multipliers are measured against the **Socket arm**; that arm's original startup log (the two `NET/Socket` lines) is not shipped yet.
- 3–4 nodes remain untested; now that `NCCL_IB` is on, that **can be re-evaluated** — not in this round.

- **Length**: whitepaper body is 6,515 Chinese characters (v1.0: 5,495), above v1.0's self-imposed 4,500–5,500. §7.3 is a mandatory erratum and is not trimmed; recorded here as a known deviation of v1.2.

## v1.1.3 — 2026-11-30 (telemetry + stress driver checked in; release assets completed to 8)

**Nature**: two files only, **no new measurements, no new numbers**, no new published fixed values; the two-tier "6 h + 16 h" wording of `v1.1.2` and every verdict **stay unchanged** — this release only adds the **reproduction tooling** that release was missing.

**Checked in**
- `scripts/obus_watch.sh` (new, **104 lines**): out-of-band telemetry plus freeze evidence, decoupled from the process under test — GPU sampled every **5 s**, host every **30 s**, state judged every **10 s** (`OK` / `HANG` / `GONE`); trigger-driven dumps, at most **6**, spaced **300 s**. Each dump carries `ps --forest`, `docker ps -a` / `stats`, `nvidia-smi -q` / `-d PIDS` / throttle detail, `sudo dmesg -T`, `journalctl -k`, `ss -tanp`, per-thread `stat` / `wchan` / `syscall`, and `py-spy dump` (with `--json`).
- `scripts/s303_stress.py` (**one line changed**): the CSV now opens with **line buffering** (`buffering=1`) instead of the default 8 KB block. Without it, roughly 130 rows (≈11 min) land at a time and the watcher mistakes "buffer not flushed" for a hang — **observed as a false HANG on the first 2026-11-27 run**.

**Why it belongs in the package**: the reason 116's "13.84 h freeze" has no mechanism is that **the only stream was the CSV written by the system under test** — when it stops, you cannot tell "the server died" from "the writer thread died". These two files are exactly what let the 16 h re-test certify itself as "not a freeze" (all six dumps `GONE`, `proc_*` count 0); without them nobody can reproduce evidence of the same grade.

**Boundary**: the watcher is read-only (`nvidia-smi` queries plus `/proc` reads), attaching only via `py-spy --nonblocking` at dump time, so it **does not alter the measured load**; `--max-num-seqs` / `util` and other serve parameters are unaffected.

**Assets in this release (8)**: the first six are **byte-identical** to `v1.1.2` (whitepaper / N2 zh + en / EVIDENCE_INDEX zh + en / evidence jsonl); `obus_watch.sh` and `s303_stress.py` are added ⇒ **downloading this release gives you the full evidence set plus the tooling, no clone needed**.

## v1.1.2 — 2026-11-28 (116 long-run re-test closed at 16 h: "6 h" becomes two-tier evidence "6 h + 16 h")

**Nature of change**: **new measurement** (116's first instrumented long-run re-test), but **no new published fixed values** — every number still has the fixed-value table in `docs/EVIDENCE_INDEX.md` as its single source of truth. **116's verdict level is unchanged**: the freeze mechanism is still undetermined.

**New evidence (116 / RTX PRO 4500 32 G / SM120 / image 26.10)**
- 16 h re-test: **2026-11-27 14:12:23 → 11-28 06:12:18**, **15.9986 h / 11,442 windows / 94,071 requests / 30,309,916 tokens / 0 errors / 0 gaps >10 s**.
- Throughput **526.22 t/s** window mean (p50 526.87; min 257.20 = first-window ramp; max 775.12), **last 10 windows 541.82 ⇒ no decay**; **+0.28 %** vs the 6 h run's 524.73.
- Temperature mean **70.1** / peak **73.0 °C**; power mean **194.7 W**; VRAM 28,451 → **28,483 MiB** (+32 MiB / +0.11 %); latency mean 2.489 s.
- dmesg / journal **Xid 0**; throttle events only SW power cap (`0x4`) + trailing idle (`0x400`), **no hw_thermal / hw_slowdown**.
- All 6 out-of-band dumps are **`GONE` after the stress run ended on schedule** (`proc_*` count 0) — **not freezes**.
- **Cross-point verdict**: the 13.84 h freeze point fell at **≈04:04** in this run; zero errors afterwards ⇒ **"not reproduced in 16 h" holds**.

**Wording rules (do not upgrade; pinned by this release)**
- ✅ May write: "16 h continuous, 0 errors, 0 gaps, **crossed the 13.84 h freeze point without reproducing it**".
- ❌ May not write "fixed" — mechanism unknown; 16 h only widens the non-reproduction window from 6 h to 16 h.
- ❌ May not write "16 h thermally/throughput stable" — single run, ambient temperature unmeasured.

**Five fixes (calendar alignment)**
1. Whitepaper §0 gate item 4: 116 verdict gains the 16 h non-reproduction, and explicitly bans "fixed".
2. Whitepaper §9.3 item 1: "sole positive evidence = 6 h" → **two tiers** (6 h + the 16 h numbers + telemetry self-check).
3. Whitepaper appendix A / B: add the `S3-03 v2.2 §16.2` evidence path and a 2026-11-28 note.
4. `N2` (zh/en) §9: add the 16 h, and **correct the start date** (`2026-11-24` → **started 11-23 16:30, stopped writing 11-24 06:28:33**).
5. `EVIDENCE_INDEX` (zh/en) 116 row + three rows of `N6_evidence.jsonl` (**still 54 lines**): verdict becomes "froze once + 16 h crossed without reproducing", plus a ban on "fixed"; the jsonl freeze row gets the same date correction.

**Unchanged**: `v1.0.9 = be8aa32` untouched; `N6_release_checklist.md` and both earlier release notes are historical snapshots for v1.1.0 / v1.1.1 and stay as-is.

## v1.1.1 — 2026-11-27 (N2 recipe v0.1 → v0.2: aligned clause by clause with the whitepaper, no new measurements)

**Nature of the change**: document alignment only. **No new numbers**, therefore no new items awaiting verification; every figure still takes `docs/EVIDENCE_INDEX.md`'s "fixed values" table as its single source.

**New structure (both files)**
- `docs/N2_GB10双机MoE配方_v0.2.md` (**595 lines**) / `docs/N2_dual_node_recipe_v0.2.en.md` (**593 lines**, numbers aligned digit for digit; the Chinese file wins).
- **§0.1 number conventions**: seven fixed values (155.4 GiB / 165.27 B / 7.63 bit/param with the numerator being the tensor body only at 146.8 GiB / whole-repo 8.08 / 1 byte per parameter; 121 G vs 155.4; 14.71–14.72; 25.5–43.2; 243,733–29.75× and 249,232–30.42×; 261/270/209 s) plus three citation rules.
- **§0.2 cross-index with the whitepaper**: N2's seven sections mapped section by section, marked "same source / N2-only / whitepaper-only".

**Eight fixes**
1. §0 "about 4 min" → **261 s (first attempt) / 270 s (re-run, container start) / 209 s (engine init)**.
2. §4 health-200 note → "container start to ready **261 s**".
3. §5.1 four-way → full range **25.5–43.2**, plus "both endpoints back-calculated, not alignable with any single latency, grade verified (second-hand, endpoints pending)".
4. §7 SGLang lead → **denominator split** (15.3–16.0 % vs marlin, 20.5–21.2 % vs b12x; long context 17.3 / 19.6 / 24.6 %), with an explicit note that "15.3–21.2 % across the board" is wrong.
5. §9 adds **EP**: flags open, `deep_ep`/`mori` missing, no single-machine path, untested (never write "EP is unavailable").
6. §9 adds **3 / 4-node ring**: officially supported, unmeasured, CX-7 firmware ≥1.108.20.
7. §9 adds **116**: frozen after 13.84 h with the mechanism unknown, 6 h does not constitute a fix, and the 8 shapes in §8 are a single kernel-level measurement that must not be extrapolated either way.
8. §3 `util 0.82` → stated as a **measured operating point** (whitepaper §9.3 has downgraded that rule to a recommendation).

**Two overclaims tightened**: ① **261 s is N2-only** (the whitepaper carries only 209 / 270); ② **the driver 595.71.05 appears only in N2 §1** — the whitepaper lists no driver version and only rejects "driver lag" as the freeze cause in §9.3.

**Verification (occurrence counts, whitepaper / N2zh / N2en)**: `155.4 GiB` 13/3/3, `166,898,666,759` 1/1/1, `165.27 B` 6/1/1, `7.63 bit` 2/1/1, `8.08` 1/1/1, `243,733` 6/5/4, `249,232` 3/4/3, `29.75` 8/4/4, `30.42` 2/3/3, `14.71` 9/6/5, `25.5`+`43.2` 3/6/6, `270 s` 2/6/6, `209 s` 1/4/4. Forbidden-string sweep: `8.28` 0, `156 GB` 0, `2 params/byte` 0, "one fifth" 0; the single `18.6` is a decode value in the long-context table.

**File changes**: README (zh+en) and `EVIDENCE_INDEX` (zh+en) now point at `v0.2`; the two `N2_*_v0.1.*` files leave the kit (history stays in the `v1.1.0` tag).

## v1.1.0 — 2026-11-27 (N6 boundary whitepaper v1.0 enters the kit, with the four-piece evidence package)

**New artifacts**
- `docs/N6_boundary_whitepaper_v1.0.md`: **5,495 CJK chars / 364 lines**, ten sections plus appendices A/B; passed independent audit (three hard errors, six annotations, three leftovers all fixed). Chinese-only by design.
- `docs/N6_evidence.jsonl`: **54 rows**, fields `metric/value/grade/machine/image digest/evidence path/capture date`; a third party can diff it row by row instead of reading the paper.
- `scripts/repro_n6.sh`: pull the same image by registry digest → serve with the paper's parameters → run `s303_stress.py` to produce a same-caliber csv. It only makes the numbers independently re-runnable; it does not explain or tune.
- `scripts/s303_stress.py`: the stress client enters the repo for the first time (`--port/--model/--stages/--out-dir/--data`).
- `docs/N6_release_checklist.md`: four hard gates + nine forbidden claims + 12 mappings, checkable, shipped with the release.
- `docs/EVIDENCE_INDEX.md` / `.en.md` **upgraded**: adds the 14-row "number default values" table (single external source of truth) and the §6 copy inventory / freeze record; the previous version was 62 lines with no such table.

**Numbers fixed in this version**
- **Model size**: 155.4 GiB (166,898,666,759 B / 48 shards), **165.27 B params**, **7.63 bit/param** (numerator = tensor body only, 146.8 GiB), whole-repo **8.08**, i.e. **1 byte per parameter**. The old "2 params/byte + 148.18 B + 138.0 GiB" triple is self-contradictory and withdrawn as a set.
- **Does not fit one machine**: the thinnest official form, 155.4 GiB, exceeds the 121 G available (+34.4 GiB). Cross-node PP=2 runs it, but there is **no same-weight single-machine baseline**, so the "14.71 vs 79 = 18.6 %" comparison (cross-model subtraction) is **forbidden** and deleted from all four places.
- **115 concurrency**: c1/c2/c4/c8/c12/c16 = **250.8 / 357.4 / 654.3 / 1,017.2 / 1,314.02 / 1,551.75** (TP=1, single card; GPU1 sat at 0 % throughout — do not halve).
- **NVFP4 vs BF16**: 101 2.47×, 102 2.37×, **115 1.56× (TP=2, c4)**; **8.28× is permanently withdrawn**. **TP 1→2 gains only 1.13×** (PCIe, no NVLink).
- **116**: silent freeze after 13.84 h, **mechanism unknown**; the 6 h positive evidence (524.73 t/s, errs 0) **does not constitute a fix**; the "driver lag / suspected forward compat" attribution is withdrawn because the two 24 h runs that did *not* freeze carry the same banner (101: 14/47 logs, 102: 14/30 logs).
- **§9.3**: `max-num-seqs ≤ Mamba cache blocks` stays a **must** (capacity constraint; the criterion is now the machine's own serve log); `gpu-memory-utilization ≤ 0.82` is downgraded to a **recommendation**. "blocks = 115" appears in zero logs across four machines and has been removed as unsourced.
- **Corrections**: 3.07× is c1-vs-c1 (3.48× is c4-vs-c4); decode at 8k splits its denominator ("15.3–16.0 % vs marlin, 20.5–21.2 % vs b12x"); "zero decay across the 30–70B class" is narrowed to "Qwen3.6-35B-A3B measured, 70B extrapolated"; §3.3 now reads "c1–c12 max ≤ 4.08 s; c16 = 4.32 s".

**Known gaps (new)**
- 3/4-node ring still "officially supported, not measured"; `deep_ep`/`mori` missing, no single-machine EP path.
- Local memory bandwidth (spec 273 GB/s) not measured; only the community 207 figure is cited.
- The whitepaper has **no English edition** (deliberate, to keep translation error out of the evidence chain); all other docs remain zh/en paired.

## v1.0.9 — 2026-11-22 (N2: the GB10 dual-node MoE recipe enters the kit; D8 closed out)

**New artifacts**
- `docs/N2_GB10双机MoE配方_v0.1.md` (14 sections + §5.1 re-measurement + §14 appendix): both PP=2 routes, cross-node TP=2, the long-context sweep, the dual stack, the NVFP4 8-shape table, coverage boundaries, reproduction checklist, eight pitfalls. §14 carries the verbatim `pp2_ngc_entry.sh` / `head_tp2s.sh` / `worker_tp2s.sh`.
- `docs/N2_dual_node_recipe_v0.1.en.md` (full English edition, numbers aligned digit for digit, script blocks kept verbatim; the Chinese file wins).
- `docs/EVIDENCE_INDEX.md` / `.en.md`: new §5 "N2 evidence map" (9 rows); README gains the doc index entry and the corrected "D8 is now covered" boundary.

**Numbers pinned by this release**
- **PP=2**: NGC 26.08 + Ray + `--enforce-eager` works, 270 s to serve; single stream **14.71 / 14.72 t/s** (logged; the 4.4 t/s cold first request is discarded); 4-way concurrency is published **only as a range, 25–43 t/s** (25.5 / 43.2 across two runs); KV **243,733 tokens / 29.75x**.
- **Cross-node TP=2 works** on anemll 0.1.1 + `mp` (HEALTH_OK, 266 s); the long-context sweep ran on it (weights `/models/dsv4-abliterated`). TP=2 on NGC was not tested. The old "vLLM does not support cross-node TP" claim holds only for PyPI 0.24 + `mp`.
- **anemll PP=2 is dead**: cutedsl `state_cache.strides[0] … divisible by 16`; **no log was captured and it cannot be re-run** (the `dsv4-abliterated` weights no longer exist on either node, and the image ships no `/models`).
- **SGLang**: prefill **4,468 / 4,597 t/s**, decode **31.5 / 31.7 t/s** (logged re-measurement at 13:39); warning text `Config file not found … NVIDIA_GB10.json`; the older console figures 4,534–4,648 are no longer citable.
- **NVFP4**: large shapes **3.6–4.3x** (4.212 / 4.132 / 3.610 / 4.286); small shapes mostly parity (0.82–0.97x) **except M1xN8192xK2048 at 3.28x**; error **13.9–16.7%**; FP8 column fails all 8 cells with `Unknown recipe`.
- System facts: driver **595.71.05** (measured on both nodes); the **KV capacity line 19.65 GiB / 2,688,671 / 2.56x is retracted in full**.

**Known gaps (new)**
- The FP8 column of S1-02-g is still missing (needs `fp8_gemm_nt` or a different build).
- Raw serve logs (48–59 KB) are not shipped; fetch them per N2 §10.

## v1.0.8 — 2026-11-20 (A6/SE-03 mechanism revised + identity strings removed)

**Conclusion revision (the only substantive change)**
- `docs/N1_公告_v3_公开版.md`, header A6 item and §10 item 6: mechanism changed from "**spec-decode**" to "**MoE GEMM kernel primary + spec secondary**". Basis: P4-c (night of 11-20, 101+102 TP=2, 20 prompts × 5 reps, prefix cache off) — **rep-to-rep Δ = 0.0000 within the same arm** (`b12x`/`deep_gemm`, 100 pairs each, deterministic); **`b12x` vs `deep_gemm` prefill distributions differ by >0.1 nats on 20/20 prompts** (median 0.363, 0.128–1.396), answer-adjacent gen 20/20 (median 0.525); **spec is additive only** — spec off vs on is identical on 11/20 prompts, ≤0.49 on the other 9, while the spec arm's own rep drift 0.7063 is the only non-deterministic source ⇒ **kernel primary + spec secondary**; **direct proof (switching kernel selection) not done**.
- `docs/SE-03_teacher-forcing判定.md` / `.en.md`: an 11-20 revision section is added and "Conclusion 3" / "Impact 1" are rewritten — **no "more accurate kernel" and no "spec by-product"** any more; only "the kernel-level distribution difference is reproducible on that prompt".
- `docs/N1_闭合状态表.md` #6, `docs/N1_closure_status.en.md` #6 and `docs/N1_v3_executive_summary.en.md` A6 entry are synchronised.
- **Boundary stated**: all four families hit at logit level (**A 6/6, B 5/5, C 3/3, D 6/6**); **the first token is identical on 20/20, but 16-token text is identical on only 13/20 and diverges within 16 tokens on 7/20** (A1, A2, A4, B4, C2, C3, D1, including numerically different answers) ⇒ **the cross-backend difference does reach the output layer**; sample 20 prompts × 5 reps, so "across families and to the output" is allowed, "one family is more accurate / the whole set changes" is not.

**De-identification (new in v1.0.8)**
- Account name and home paths: **9** absolute Windows user-directory paths → `$BASE\chats`; **11** home-directory experiment paths → `$BASE` (`scripts/attrib_tp_vs_dtype.py` keeps the `expanduser` default and contains no user name);
- Hostnames: the two GB10 nodes and node 116 (all carried a user-name suffix) → `node101` / `node102` / `node116` (**machine numbers are all kept**; only account/host names are removed);
- Re-scan: account name **0**, absolute home paths **0**, hostnames **0**; **machine numbers kept by agreement (count not stated; 526 / 536 / 573 tallies unreconciled)**.

**Unchanged**
- Every other scientific conclusion, all original numbers, and the 59-file structure of v1.0.7; in `data/` only two READMEs had hostnames replaced.


## v1.0.7 — 2026-11-20 (SM121 rerun: silent NaN downgraded to a version-scoped claim)

**New artifact**
- `data/reference_l1_semantic/s104_result_sm121_dg023post2.json` — the same `scripts/s104_semantic.py`, run on **101 (GB10 / SM121 / aarch64)** inside `sglang-sm12x:f832b5c39559` (`deep_gemm 0.2.3.post2`, CUDA 13.0.3): 8 `verdict` records, sha256 `126bd77144b0f3d07391d4fde58b8c4582911c9212405d4e5ae5c01d5a15dec3` (1,495 B).
- `data/reference_l1_semantic/README.txt` gains a "Result 2" section: both provenances, the per-case table, the two independently quotable facts, and the rerun prerequisite (**line numbers move with the version**: 2.8.1 → `:346`, 0.2.3.post2 → `:415`).

**The one substantive revision**
- §1.1 "two generations, two failure modes: SM120 fails loudly, SM121 silently returns all-NaN" → now **split by library version**: on `0.2.3.post2`, SM121 hits **`Assertion error (/deepgemm/csrc/apis/gemm.hpp:415)`** (exit=1) — **silent NaN was not reproduced**. The silent behaviour was recorded on **2.8.1**, and neither 101 nor 102 has a 2.8.1 aarch64 build today ⇒ that claim is **clamped to version granularity**; "SM121 is always silent" can no longer be said.
- §1.1 gains a "SM121 rerun (2026-11-20)" row; the "why standalone" note is tightened accordingly, while the **acceptance conclusion is unchanged**: the failure mode swings between "silent" and "crash" across versions, so "it serves and emits tokens" is still not a passing criterion.
- Side fact: **7 of 8 cases are byte-identical to SM120**, including determinism hash **`f92674f9804a1e90`** ⇒ bf16 masked GEMM is **bit-identical** on SM120/SM121; the divergence is only the FP8 scale-type check.
- §8 gains row 15 ("SM121 silence is an architecture property" → version-scoped); audit table 9 → **10 items**; `docs/N1_v3_executive_summary.en.md` now says "Ten claims".
- Data index row 2 **⛔ → ○** (the rerun artifact ships, but with a different library version than the original record — see the "conditions" column). Distribution: ✔15 / ○21 / ⛔1.

**Still open**
- The original "SM121 silently all-NaN" artifact still does not exist; reproducing it requires building **DeepGEMM 2.8.1** on GB10 (not done as of this release).
- Board items awaiting a decision (`code_output`, SE-03, P3) are out of scope for this release.

## v1.0.6 — 2026-11-20 (L1 artifacts shipped, §6 denominator footnote, two-part release)

**Original artifacts recovered (index row 1 ⛔ → ✔)**
- `scripts/s104_semantic.py` — the actual harness behind N1 §1.1 L1 (10,443 B, 7 cases + 1 subprocess-isolated case), pulled back from 116 `~/dgtest/` on 2026-11-20, unmodified, no absolute paths and no secrets. sha256 `36d3de6a81673fc1b2502f8ca0f333d572ae2dc3fc4d5c7c7964e2ee2484930e`.
- `data/reference_l1_semantic/s104_result_sm120.json` — the 8 `verdict` records from the same box and run (7 `ok`/`suspicious` plus 1 `error` = the `gemm.hpp:346` crash), sha256 `606279055f163886cfb66bdeb0a39b498aeb96c1173543c4532ada608fd5377d`; `README.txt` in that folder gives provenance, the 8-row verdict table and the prerequisite for re-running (DeepGEMM 2.8.1).
- **The SM121 side (index row 2) stays ⛔**: the same script's output on GB10 (`exit=0`, all-NaN, no warning) was never persisted. A full `find *s104*` on 101/102 turns up only `s104_deep_gemm.json` (that is a `deepseek-v4-flash` logprob sampling run, not this harness). The advisory's claim comes from the 2026-11-13 field record; the artifact still has to be re-run.

**§6 / §0.5 denominator made explicit (numbers unchanged)**
- The 6.31 % is relative to **`marlin`** (per pair `(marlin−cutlass)/marlin` = 5.78 % / 7.02 % / 6.13 %); with `cutlass` as the denominator the same data reads **+6.74 %**. The two must not be subtracted or mixed.
- Side finding: **there is no `r1`**; the three pairs are the `sm121` baseline plus `r2` and `r3`. §6 now lists all six artifact filenames (including the per-item jsonl).
- The accuracy side (b=25 / c=20 / p=0.5515, 83.09 % vs 82.71 %) was recomputed item by item from the six `gsm8k_*.jsonl` files and matches the text; the single-pair 44/31, 26/37, 38/31 numbers belong to a different convention, and §8 now says so to stop them being read as "the text was wrong".

**Release shape: one place → two places**
- One release, two assets: `dgx-spark-moe-repro-docs-v1.0.6.zip` (docs / scripts / env / README / CHANGELOG / index / LICENSE) and `dgx-spark-moe-repro-data-v1.0.6.zip` (`data/` — all raw JSON and fingerprints).
- Both zips share the same root folder `dgx-spark-moe-repro/`, so extracting into the same parent merges them; each root carries a `MANIFEST.md` naming the other half and its sha256.

**Where it changed**: `docs/N1_公告_v3_公开版.md` (§6 heading and the "actual pair files" block, throughput denominator, §0.5 parenthetical, §1.1 evidence cell, two new §8 rows, revision-7 table now 9 rows), `docs/N1_v3_executive_summary.en.md` (audit table 7 → 9 rows), rows 1–2 of `N1_data_index.md` / `.en.md`, `README.md` / `README.en.md` (inventory table + two-part distribution note), new `scripts/s104_semantic.py` and `data/reference_l1_semantic/`.

## v1.0.5 — 2026-11-20 (renamed to `dgx-spark-moe-repro` + three-second README)

- **Repository / kit name**: `sm12x-repro` → **`dgx-spark-moe-repro`**. Keeps the `repro` signal while `dgx-spark` / `gb10` carry the search intent; a narrow name is fine because topics cover the rest.
- **Repository description (what GitHub shows in search results)**: `Precision and reproducibility baselines for MoE inference on SM120 (RTX PRO 5000/4500/5080) and SM121 (GB10/DGX Spark), covering vLLM, SGLang, and llama.cpp.`
- **Topics (12)**: `dgx-spark` `gb10` `sm120` `sm121` `nvfp4` `fp8` `moe` `vllm` `sglang` `llama-cpp` `reproducibility` `precision`
- **README opening rewritten**: the positioning prose is gone; it is now a "what is in this repository" table plus a one-line navigation (advisory / closure table / data index / harness / pitfall notes / raw JSON paths / reference runs), Chinese and English in sync.
- **Packaging**: the zip root folder is now `dgx-spark-moe-repro/`; the index status findings from v1.0.4 carry over unchanged.

## v1.0.4 — 2026-11-20 (pre-publication numeric audit, 7 items + a root data index)

**Added**: root `N1_data_index.md` (+ English twin) — 37 rows, one per conclusion, with only "conclusion → raw file → conditions → status". No explanation, no recommendation. Four status marks: ✔ recomputed from the raw file on 2026-11-20 / ○ file present, not recomputed this round / ⏳ on 101/102 (both powered off) / ⛔ physically unreachable or no image.

**Audit (7 items; every number recomputed from the raw JSON, no measured data changed)**

| # | Item | Recomputed result |
|---|---|---|
| 1 | Was the `--enforce-eager` Δlp "rise" decisive? | The 1.899 / 1.905 pairing mixed machines, backends and round counts and is void; same stack 3 vs 3 rounds = **1.258 → 1.905 (+0.647)**, natural SD at that run length **0.071** (120 three-round subsets: mean 1.303, range 1.034–1.529) ⇒ ≈9.1 SD, direction decidable |
| 2 | What "consistent" means in §5.3 | 4 stacks × 10 rounds recomputed per prompt: **13/20 prompts byte-identical in text** and matching BF16, while per-stack logprob identity stays **0/20** ⇒ text only; "80 samples" corrected to **40 runs per prompt** |
| 3 | Source of `p_d ≈ 4.7 %` | same-stack pairings: 56/1319 (4.25 %), **62/1319 (4.70 %, cited)**, 63/1319 (4.78 %), 65/1319 (4.93 %); `SD(b−c) = 7.87` ⇒ threshold 1.17 pp, power 1.67 pp |
| 4 | `num_unit` 10/10 vs 0/20 | 115 `marlin` text always `3584` (10/10) with that stack's logprob identity **0/20** ⇒ "answer right, bits not"; `num_unit` is **not** one of the 13 stable prompts |
| 5 | Absolute level vs relative claim | §5.5 now states the claim is **relative only**; a public SM121 NVFP4 report of ≈86.7 % ± 0.9 % is noted as not re-checked here, and 83.4–83.7 % is **not** claimed as a ceiling |
| 6 | GB / GiB | `71,926,861,539 B ÷ 2^30 = 66.98 GiB`, `48,935 MiB ÷ 1024 = 47.79 GiB`; 65.4 GiB comes from misapplying the 1.1 factor |
| 7 | "TP is not the source" | tightened to **"TP is not an *independent* source"**; the TP × NVFP4-kernel interaction is unseparated, so "TP is irrelevant" is barred (§5.3, §10.2, closure table #2, §8) |

**Where**: `docs/N1_公告_v3_公开版.md` (§5.2 row D, §5.3 wording + per-stack flip counts, §5.4, §5.5 b/c table, §8 three new rows, §10.2 conversion footnote, §12.2, new "revision 7" record), `docs/N1_闭合状态表.md` row #2, the audit table in `N1_v3_executive_summary.en.md`, and the README layout + mapping table.

**Index status recheck (same day, after 101/102 came back up)**: the nine ⏳ rows in `N1_data_index.md` were resolved to concrete files — six now point at files confirmed on disk and moved to ○ (SM121 matrix logs and `s104x3_det_*_r1..10`, `se03_tf2_*_101.json`, the full GGUF Q4/Q8 jsonl, SGLang r2/r3, the BF16-side jsonl); the two L1 rows (`s104_semantic.py` and its SM121-side log) are absent on both 101 and 116 and moved to ⛔ **document excerpt only**; SGLang r1 was not found on disk and that row says so. The §6 accuracy pairing (b=25 / c=20) was still not recomputed and stays ○.

## v1.0.3 — 2026-11-20 (English edition completed; the kit is now bilingual)

**Added, nine English files** (`*.en.md`, sitting next to their Chinese originals, numbers aligned digit for digit, Chinese authoritative):

- `README.en.md`, `CHANGELOG.en.md`
- `docs/NOISE_POLICY.en.md`, `docs/EVIDENCE_INDEX.en.md`, `docs/N1_closure_status.en.md`
- `docs/A8_GSM8K_full1319_conclusion.en.md`, `docs/A8_GGUF_offload_matrix.en.md`, `docs/SE-03_teacher_forcing_verdict.en.md`
- `docs/N1_v3_executive_summary.en.md` — the N1 v3 body (~590 Chinese lines) is covered by an **English executive summary only**; its header states "the Chinese text is authoritative, this summary changes no number"

**Cross-links**: `README.md` gains `English: README.en.md` at the top; `README.en.md` gains `中文: README.md` plus the "Chinese is authoritative" note; `README.md` gains a 9-row Chinese↔English mapping table (including the N1 body → summary exception); the `docs/` listing in `README.en.md` gains the `*.en.md` entries and the two evidence directories `data/reference_replay_1120/` and `data/reference_crossmachine_nvfp4/`.

**Unchanged**: no conclusion, no number, no redaction rule was altered. The Chinese document bodies were not edited (only the README gained the language links and the mapping table).

## v1.0.2 — 2026-11-20 (N1 closure status made explicit; prepared for public release)

**Added**: `docs/N1_闭合状态表.md` — each of the advisory's ten §10 items is now labelled **closed / half-open / open / hardware-unreachable**, and every row states three things: (1) what may be quoted externally today, (2) what is still missing before it can be called closed, (3) where the evidence lives. Tally: **6 closed / 2 half-open / 2 open** (half-open = #3 SM121 still lacks a full-1319 repeat-sampling baseline, #8 GGUF still lacks the non-`-ngl 99` offload levels; open = #4 `cutile`/`b12x` have no image, #5 the GB10 `humming` NVML attribution is unproven).

**Where it is flagged**: the "public-release note" at the top of `docs/N1_公告_v3_公开版.md` now carries a hard rule (judge citability by the status table; do not treat closed items as pending, and do not treat blank items as verified). The `docs/` listing in the README was completed to all seven documents.

**Restated stance**: `N1 v3 + the two 2026-11-20 corrections` = **body closed, three blanks on record**; the advisory stays at **warning level**. It must not be published as "N1 fully closed".

## v1.0.1 — 2026-11-20 (cross-machine rerun: only the NVFP4 cell was reachable, and it proved to be non-deterministic)

**What was done**: a second machine (1× PRO 4500 32 GB / vLLM 0.29.0 / NVFP4 weights only) ran NVFP4 + `marlin` for three rounds using the same `run_matrix.sh`, the same 20 prompts and the same parser as the first machine (2×PRO 5000 48 G, TP=1 on GPU0).

**Results (two sentences, do not merge them)**

1. **Cross-machine first round is byte-identical**: both r1 runs produce content-projection md5 `74dc12605c34eb0206372f5dcd48f02d` (only latency differs) ⇒ changing GPU model or memory size does not affect first-round answers.
2. **Within one server, rounds are not equivalent**: 2 prompts change text on machine A and 3 on machine B, and B's r3 flips `code_bug` from wrong to right ⇒ **NVFP4 / marlin cannot serve as a determinism reference**, corroborating `docs/NOISE_POLICY.md` §2.1 on a second GPU model.

**Left unsolved**: cross-machine evidence for the C3 reference cell (FP8 + `triton` + TP=2) is still missing — the second machine is single-GPU 32 GB without FP8 weights, physically unreachable. README §7.4 records this as a hard gap and forbids passing off "one machine after another" as "cross-machine reproduction".

**New evidence**: `data/reference_crossmachine_nvfp4/` (r1–r3 from both machines + meta + notes).

## v1.0.0 — 2026-11-20 (formal release: Apache-2.0, fully public, replay-verified)

**License**: moved from "internal placeholder" to the **full Apache-2.0** text (including the patent grant), `LICENSE` carries `Copyright 2026 James`; README §5 and this file were rewritten accordingly.

**New evidence documents**: `docs/SE-03_teacher-forcing判定.md`, `docs/A8_GSM8K全量1319_结论.md`, `docs/A8_GGUF卸载门栓矩阵.md` (with the 2026-11-20 revision: the 12-cell subset shows "total constant, per-item not constant"); the "public-release note" at the top of `docs/N1_公告_v3_公开版.md` states that A6/A8 are closed while **not altering any original number**.

**De-identification**: all 48 absolute home-directory path occurrences on the release surface were replaced with `$BASE`; `scripts/attrib_tp_vs_dtype.py` now reads the `BASE` environment variable instead of hardcoding an absolute path. Rescan: IP / hostname / email / phone / MAC / UUID / token all **0**.

**Acceptance (2026-11-20 08:08)**: the archive was transferred, `unzip`-ed into an empty directory (original experiment directory untouched) and `scripts/run_matrix.sh` was run directly on FP8 + `triton` + TP=2 ⇒ `HEALTH_OK` in 80 s, **18/20 × 3**, failures `num_mul` + `logic_weekday`, three-round fingerprint `c8db9a77c6d7b58a40df9d66f75344e7` **byte-identical** to the 11-19 baseline, KV 1,355,776 / 165.50×. Artifacts in `data/reference_replay_1120/`.

**Boundary (important)**: the run above is a **same-machine** (original FP8 box) replay from a freshly unpacked archive, **not cross-machine**. The mechanical side (clone / compile / no leaks) was verified on a **second machine**; cross-machine GPU behaviour (the other SM120 box is offline, SM121 has no FP8 weights) remains undone. README §7.3 records this as a hard constraint and forbids describing 7.1 / 7.2 as "cross-machine reproduction".

## v0.2 — 2026-11-19 10:12 (first real-run acceptance; two claims overturned by measurement)

**Acceptance**: after copying the kit to a **fresh directory** on 115, `scripts/run_matrix.sh` on FP8 + `triton` + TP=2 ⇒ `HEALTH_OK` in 60 s, **18/20 × 3**, three-round fingerprint `c8db9a77…`. Artifacts collected into `data/reference_fp8_tp2/`.

**Two claims overturned by measurement**

1. **`run_matrix.sh` shipped without a tool parser, so the "first run" scored 15/20.** Qwen3.6 emits Qwen3-dialect XML; without `--enable-auto-tool-choice --tool-call-parser qwen3_xml` the API-level `tool_calls` stays empty and the `tc_*` prompts score 0/3 ⇒ 15/20; adding those two parameters ⇒ 18/20 with the other 17 prompts scoring exactly the same. **Both parameters are now script defaults**, and this comparison is recorded in `data/fingerprints/expected.md5 §1.5.1` ("the 3-prompt gap is all parser, not precision").
2. **The fingerprint method missed a field: `tool_calls[*].id`.** The original method hashed the whole `tool_calls` block, but the server mints a new id every run (`chatcmpl-tool-9fac2e5d…`) ⇒ tool-calling runs gave three different digests across three rounds (`76b02bd2…` / `578572a3…` / `5f15b543…`), easily misread as "non-deterministic". **Changed to hash only `type/name/arguments`, sorted** ⇒ one digest for all three rounds, `c8db9a77…`.

**Other updates**: README gained a fourth "read this first" item and one "things not to do" row; a new §7 acceptance record (with the boundary: same machine, different directory, not a fresh machine).

## v0.1 — 2026-11-19 (skeleton, never published)

**In place**

- `env/`: exact versions of the three measured stacks (115 venv 0.29.0 / 116 container 0.31.0+dev / 101–102 0.27.1), image ids, the three refusal types, sampling parameter fields.
- `data/prompts/`: 20-prompt fixed set (3 tool-calling `tc_*`), sha256 registered; grading method and three pitfalls (parser, max_tokens budget, `num_mul` being an inherent error).
- `data/fingerprints/`: **content-projection md5** method plus baseline fingerprints (BF16@TP2 ten rounds `3bfdab3a…`, GSM8K BF16 `c455a539…`, GSM8K FP8 `ab097a76…`) and two **counter-example** fingerprints (the cross-version truth one and the 32/40 one).
- `data/gsm8k/`: fetch-and-slice script, md5, evaluation method (the counting field is `verdict`).
- `scripts/`: `serve_fp8_tp2.sh`, `serve_nvfp4_tp1.sh`, `run_matrix.sh` (serve → three rounds → persist → shutdown, and force-recording of the `effective backend`), plus four scripts taken verbatim from the experiment machine (`probe_20_prompts.py`, `eval_gsm8k.py`, `allreduce_lat.py`, `attrib_tp_vs_dtype.py`).
- `docs/`: `EVIDENCE_INDEX.md` (advisory item → command → raw artifact), `NOISE_POLICY.md` (three evidence classes with three credibility levels + five hard rules).

**Deliberately excluded**

- the 156 GB-class 671B surface (does not fit in 96 G, and putting it in host memory was already rejected);
- SGLang paired throughput (needs a second executor);
- the whole GGUF / llama.cpp family;
- `a6_se03_teacher_forcing.py` (unvalidated, kept out of `scripts/`, only flagged as "not executed" in advisory §10).

**Local limitation (2026-11-19)**: the Windows box had no `git` executable, so the repository was **not initialised** (the tree was ready; `git init` works anywhere git exists, and `.gitignore` already excludes result directories, weights and logs).

**Known gaps**

- No one-shot script for the concurrency curve, only the command text (see `docs/EVIDENCE_INDEX.md §3`).
- De-identification: paths inside the kit are written as `$WORK` / `$BASE` / `$MODEL_DIR`; the `$BASE` definition in `docs/EVIDENCE_INDEX.md` is a placeholder statement (no machine name, no user name). Rescan: all 48 path occurrences on the release surface cleared; IP / hostname / email / phone / MAC / UUID / token **all zero** (2026-11-20).
- `LICENSE` set to **Apache-2.0** (2026-11-20, confirmed by the author, fully public); `docs/N1_公告_v3_公开版.md` is published with the kit as the 2026-11-19 snapshot.
