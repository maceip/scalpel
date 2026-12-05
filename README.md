# Scalpel

<img width="640" height="357" alt="image_20261130023302 Medium" src="https://github.com/user-attachments/assets/87c3c43e-d377-42e4-8238-fe42d69f8f6f" />

[![CI](https://github.com/maceip/scalpel/actions/workflows/ci.yml/badge.svg)](https://github.com/maceip/scalpel/actions/workflows/ci.yml)

**Profile-guided abstract transformer synthesis for static analysis** — implementing the **SimplyTheBest** methodology from:

> Dominic Kennedy, Xuanyu Peng, Yuyou Fan, John Regehr, Loris D'Antoni, and Ben Greenman.
> **A Fistful of Abstract Values: Crafting the Transformers Compilers Actually Need.**
> *Proceedings of the ACM on Programming Languages (POPL 2027)*, Vol. 11, Article 32.
> [Paper PDF](https://users.cs.utah.edu/~blg/publications/xsynth/kpfrdg-popl-2027.pdf) · [DOI: 10.1145/3871734](https://doi.org/10.1145/3871734)

---

## Why SimplyTheBest for Static Analysis?

Lightweight static analyzers — eBPF verifiers (`tnum` + ranges), C/LLVM IR bounds/alignment checkers, and Astrée-style abstract interpreters — rely on fast non-relational integer domains (`KnownBits`, `UConstRange`, `SConstRange`). Evaluating instructions one-by-one (**sequential composition**) loses precision across multi-instruction idioms and repeated SSA variables such as:

- `x - (x % 8)` / `x - (x & 7)` / `x ^ (x & 7)` (alignment invariants)
- `x & (x - 1)` (parity / 2-byte alignment)
- `(offset < 64) ? offset : 0` / `(offset <= 63) ? offset : 0` (clamped buffer indices & non-negativity)
- `(mtu == 0) ? 1 : mtu` / `(mtu != 0) ? mtu : 1` (non-zero divisor guards)
- `(shift < 32) ? shift : 0` (shift-UB guards)
- `(x - 1) / x` (quotient identities)

In static analysis, every precision gap becomes a **false-positive alarm**. Writing composite abstract transformers by hand is ad-hoc and error-prone — and an unsound transformer introduces **false negatives** (missed vulnerabilities / verifier bypasses).

**Scalpel** closes these precision gaps automatically using the paper's key empirical discovery: **real analyses exercise only a tiny fraction ("a fistful") of their abstract domains on any given instruction pattern.** Instead of hand-writing composite transfer functions, Scalpel mines recurring SSA DAG patterns from real code, reduces them with completeness theory, profiles the exact abstract inputs observed in practice, computes maximally precise outputs and universal parametric rules offline with **Bitwuzla SMT**, compresses the resulting lookup tables with subsumption pruning, audits every synthesized row and parametric rule with an independent **`2w`-bit LLVM LangRef specification auditor**, and deploys them inside a static analyzer (or exports them to zero-dependency **C99** / **`#![no_std]` Rust** tables).

---

## Architecture & Mapping to POPL 2027

```
  C / LLVM IR Corpus (.c via clang -fwrapv, or .ll)
           │
           ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 1. SSA Frontend & Pattern Mining (Section 4.1)                      │
  │    • Braun et al. (CC 2013) RPO + phi-inserting mem2reg promotion   │
  │    • ICmp boundary (< 16 ↔ <= 15) & negated-select normalization    │
  │    • Backward SSA DAG slicing preserving shared-operand reuse       │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 2. Completeness Reduction & Canonicalization (Section 4.2)          │
  │    • Forward/backward completeness cuts (Def 4.1, Cor 4.2, Def 4.3) │
  │    • Never cuts across reused SSA values                            │
  │    • Exact symmetric-tie-breaking commutative + alpha canonicalizer │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 3. Input Profiling + Bitwuzla SMT Synthesis (Sections 3.3 & 4.3)    │
  │    • Profile observed abstract inputs S_pat against deployed base   │
  │    • Quantifier-free SMT synthesis of f#_best(A) vs pat#_base(A)    │
  │    • SMT-verified lattice widening + universal QF_BV ParametricRule │
  │    • Intra-table (Def 3.6, Thm 3.7) & cross-pattern (Def 3.12)      │
  │      subsumption pruning + independent 2w-bit LangRef SMT audit     │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 4. Static Analysis Deployment & Codegen (Def 3.4, Def 3.11, Fig 3)  │
  │    • Worklist CFG reachability, edge-sensitive phis, relational &   │
  │      bitmask branch refinement, exhaustive switch pruning           │
  │    • Optimal Granger ReducedProduct (KB × UCR × SCR)                │
  │    • 7 safety rule IDs: div-by-zero (incl. INT_MIN/-1), shift-ub,   │
  │      buffer-oob, alignment, signed-nonneg, integer-overflow,        │
  │      assert-violation                                               │
  │    • Exports: SARIF 2.1.0, JSON, C99 header, #![no_std] Rust module │
  └───────────────────────────────┬─────────────────────────────────────┘
                                  ▼
  ┌─────────────────────────────────────────────────────────────────────┐
  │ 5. @gdp-ts/core Proof-Carrying CI Gate (proof-gate/)                │
  │    • Mints 4 phantom-typed proofs bound via name(...) + SHA-256:    │
  │      SmtSoundnessVerified (live Bitwuzla re-audit),                 │
  │      CompletenessVerified (15.38M concrete evals incl. select),     │
  │      ZeroFalsePositives, ZeroFalseNegatives (alarm-set inclusion)   │
  └─────────────────────────────────────────────────────────────────────┘
```

### Static-Analysis-Specific Extensions

1. **Optimal Granger `ReducedProduct` (`KnownBits × UConstRange × SConstRange`)**: Uses $O(w)$ Hacker's Delight bit-constrained bound tightening (`_min_kb_ge` / `_max_kb_le`) and cross-sign straddling interval decomposition so bit-level and signed/unsigned range domains mutually tighten to exact bounds (`100%` exact on all non-empty 4-bit triples).
2. **Universal `QF_BV` Parametric Rules + Lattice Widening**: Combines concrete input widening (`count_trailing_zeros`, `count_trailing_ones`, dyadic alignment completion) with universally quantified `QF_BV` relational templates (`ParametricRule` — e.g. `select(icmp_ult(x, b), x, c) -> [0, hi_b - 1]` whenever `hi_c < hi_b`), raising **5-fold leave-one-file-out cross-validation** across unseen files to **93.8% (`30 / 32`)**.
3. **Two-Tier Independent Soundness Audit (`src/scalpel/audit.py`)**: Every synthesized table row and parametric rule is checked both by `BitwuzlaEncoder` and by `IndependentSoundnessAuditor`, a standalone `2w`-bit extended-precision LLVM LangRef specification encoder (zero shared encoding code) plus deterministic concrete differential testing.
4. **Zero-Dependency Production Table Export**: Emits `-std=c99 -Wall -Wextra -Wpedantic -Werror`-clean C99 (`scalpel_tables.h`) and `-D warnings`-clean `#![no_std]` Rust (`scalpel_tables.rs`) modules with exact `is_bottom` lattice semantics (`leq`/`meet`), parametric rule evaluation, and `*_apply` helpers.

---

## Verified Benchmark Results (`scalpel demo`)

Running `scalpel demo` on the bundled 5-file curated C safety suite (`allocator_align.c`, `ebpf_packet_parser.c`, `ring_buffer.c`, `crypto_bitops.c`, `math_kernels.c` in `benchmarks/`) plus the real-vulnerability negative suite (`benchmarks/true_bugs.c`):

| Metric | Baseline (Per-Instruction) | With Scalpel (SimplyTheBest) |
|---|---:|---:|
| Safety checks evaluated (bundled 5-file safe suite) | 38 | 38 |
| Checks proven safe | 6 | **38** |
| False-positive alarms (in-corpus) | 32 | **0 (100% eliminated)** |
| **5-fold leave-one-file-out cross-validation** (unseen files) | 0 / 32 | **30 / 32 (93.8% eliminated)** |
| Real bugs caught on `true_bugs.c` | 6 / 6 | **6 / 6 (100% alarm-set inclusion)** |
| Synthesized library (`KB + UCR + SCR`) | — | **32 tables, 56 rows, 31 parametric rules** |
| Subsumption pruning (intra-table / cross-pattern) | — | **16 intra / 16 cross** |
| Two-tier soundness audit (Bitwuzla + `2w`-bit LangRef) | — | **87 / 87 verified, 0 failed** |
| Exhaustive 3-bit completeness check (incl. ternary `select`) | — | **32 / 32 entries (15,383,183 concrete evals)** |
| Precision bits added (`KB` / `UCR` / `SCR`) | — | **+442.0 / +413.2 / +441.2 bits** |

Example synthesized & SMT-verified rules discovered automatically from raw C code:

- `[kb i32] sub(x0, urem(x0, x1))`: `(Top, ??...??000) -> ??...??000` *(any multiple of $2^k$ preserves $k$ trailing zero bits — POPL 2027 Section 2)*
- `[kb i32] and(x0, sub(x0, x1))`: `(Top, 1) -> ??...??0` *(LSB always 0 — POPL 2027 Section 1.1)*
- `[ucr i32] select(icmp_eq(x0, x1), x2, x1)`: `(0, Top, [1, UINT32_MAX]) -> [1, UINT32_MAX]` + parametric `lo_c >= 1 -> [lo_c, UINT32_MAX]` *(proves guarded divisor non-zero)*
- `[ucr i32] select(icmp_ult(x0, x1), x0, x2)`: `(Top, [0, 256], [0, 255]) -> [0, 255]` + parametric `hi_b >= 1 && hi_c < hi_b -> [0, hi_b - 1]` *(generalizes clamped buffer indices to unseen array sizes)*

---

## Installation & Quickstart

Requires **Python 3.11+**, **`clang`** (LLVM 18–21, for compiling `.c` files to LLVM IR; `.ll` files work without `clang`), and **Node.js 22.18+** (for the `proof-gate/` CI gate).

```bash
pip install -e ".[dev]"
```

### 1. Run the End-to-End Demo

```bash
scalpel demo --out out/
```

This mines patterns, synthesizes and two-tier SMT-audits lookup tables and parametric rules, renders **`rustc`-style C source-snippet + proof-witness diagnostics**, verifies 100% alarm-set inclusion on `benchmarks/true_bugs.c`, and writes 7 artifacts to `out/`: `tables.json`, `scalpel_tables.h`, `scalpel_tables.rs`, `results.sarif` (with C source snippets & witness metadata), `report.json`, `report.html` (interactive standalone viewer), and `bug_suite.json`.

```text
proven[alignment]: `aligned` proven 8-byte aligned
  --> allocator_align.c:10:5 (@align_down_mod8)
      |
    9 |     uint32_t aligned = x - (x % 8u);
   10 |     scalpel_check_aligned(aligned, 8u);
      |                           ^^^^^^^ KB=KB32(z=0x7,o=0x0) (tz=3)
   = baseline : KB=KB32(z=0x0,o=0x0) (tz=0) (Potential misalignment: `aligned` not proven 8-byte aligned)
   = witness  : [kb i32] sub(x0, urem(x0, x1)): (KB32(z=0x0,o=0x0), KB32(z=0xfffffff7,o=0x8)) -> KB32(z=0x7,o=0x0)

error[buffer-oob]: Potential buffer out-of-bounds: index `idx` may exceed `buf[16]` bounds [0, 15]
  --> true_bugs.c:14:5 (@bug_oob_off_by_one)
      |
   13 |     uint32_t idx = (x <= 16u) ? x : 0u;
   14 |     buf[idx] = v;
      |         ^^^ KB=KB64(z=0xffffffffffffffe0,o=0x0) UCR=u64[0, 16] SCR=s64[0, 16]
   = witness  : [ucr i32] select(icmp_ult(x0, x1), x0, x2): (u32[0, 4294967295], u32[17, 17], u32[0, 0]) -> u32[0, 16]
```

### 2. Run the Pipeline, Source-Annotated `--explain`, or Live Table Audit

```bash
# Train and evaluate on a directory of .c or .ll files (MAX or FAST mode)
scalpel pipeline path/to/src/ --mode max --out out/

# Cross-validation: synthesize on train_dir/, evaluate generalization on held_out/
scalpel pipeline train_dir/ --eval held_out/ --out out/

# Analyze with pre-synthesized tables, render C proof witnesses, and emit SARIF + HTML
scalpel analyze path/to/file.c --tables out/tables.json --explain --sarif results.sarif --html report.html --fail-on-alarm

# Re-run live Bitwuzla + 2w-bit LangRef SMT soundness audit on any tables.json
scalpel audit-tables --tables out/tables.json
```

### 3. Verify the Completeness Table Exhaustively

```bash
scalpel verify-completeness --width 3
```

Exhaustively enumerates all non-empty concrete subsets across unary, binary, and ternary (`Op.SELECT`) entries at 3-bit width (**15,383,183 concrete evaluations**, zero sampling or skipped arities).

### 4. Export & Embed Tables in C99 or `#![no_std]` Rust

```bash
scalpel export --tables out/tables.json --format c --out scalpel_tables.h
scalpel export --tables out/tables.json --format rust --out scalpel_tables.rs
```

Generated functions evaluate all matching SMT-verified table rows and parametric rules (`*_lookup`) or refine a baseline output directly (`*_apply`), with exact `is_bottom` handling:

```c
#include "scalpel_tables.h"

/* Pattern: sub(x0, urem(x0, x1)) | Domain: KnownBits | Width: i32 */
scalpel_kb_t x = { .zeros = 0ULL, .ones = 0ULL };  /* Top */
scalpel_kb_t y = { .zeros = 7ULL, .ones = 0ULL };  /* ??...??000 (any multiple of 8) */
scalpel_kb_t aligned = pat_2_kb_w32_sub_x0_urem_x0_x1_lookup(x, y);
/* aligned.zeros == 7ULL -> proves 8-byte alignment */
```

```rust
use scalpel_tables::{KnownBits, pat_2_kb_w32_sub_x0_urem_x0_x1_lookup};

let aligned = pat_2_kb_w32_sub_x0_urem_x0_x1_lookup(
    KnownBits::TOP,
    KnownBits { zeros: 7, ones: 0 },
);
assert_eq!(aligned.zeros & 7, 7);
```

### 5. Run Linting, Strict Typechecking & the Full Test Suite

```bash
ruff check src/ tests/
mypy src/ tests/
pytest
```

`ruff` and `mypy --strict` pass with zero errors and zero `# type: ignore` suppressions. The 21-test `pytest` suite verifies:
- Lattice laws & exhaustive 4-bit `ReducedProduct` exactness (`tests/test_domains.py`)
- POPL 2027 Section 4.2.1 pattern-reduction examples, symmetric commutative tie-breaking, ICmp boundary normalization, and exhaustive 3-bit completeness verification including ternary `Op.SELECT` (`tests/test_completeness.py`)
- POPL 2027 headline patterns (`x -nsw (x % y)`, `x & (x - 1)`, ClamAV `select`, CMake `udiv(x - 1, x)`), universal `ParametricRule` generalization, intra/cross-pattern pruning, and independent auditor rejection of forged unsound rows (`tests/test_smt_synthesis.py`)
- Randomized soundness fuzzing of all built-in per-instruction transformers (`52` `Op`s) and brute-force exactness + independent `2w`-bit LangRef audit verification (`tests/test_soundness_fuzz.py`)
- End-to-end false-positive elimination, **full 5-fold leave-one-file-out cross-validation (`93.8%`)**, loop/`undef`/`-fwrapv`/relational/switch soundness regressions, and **live compilation + execution** of exported C99 (`-std=c99 -Wall -Wextra -Wpedantic -Werror`) and `#![no_std]` Rust (`-D warnings`) binaries (`tests/test_pipeline_e2e.py`)

### 6. CI-Based Static Analysis Proof Gate (`@gdp-ts/core`)

`proof-gate/` implements a compile-time + lint-time + runtime CI proof-carrying release gate using [`@gdp-ts/core`](https://github.com/rauchg/gdp-ts) (*Ghosts of Departed Proofs* for TypeScript).

No synthesized lookup-table bundle can obtain a release certificate (`emitVerifiedReleaseCertificate`) unless all four independent proofs are minted about the **exact same named artifacts** via `name(...)` and cryptographically bound by the UTF-8 SHA-256 digest of `tables.json`:

- `SmtSoundnessVerified<T>` (`proof-gate/src/proofs/smt-soundness.ts`) — spawns `python3 -m scalpel.cli audit-tables` to **re-verify every row and parametric rule live** via Bitwuzla + `2w`-bit LangRef SMT (never trusting JSON booleans alone).
- `CompletenessVerified<C>` (`proof-gate/src/proofs/completeness.ts`) — requires `exhaustive_enumerated === true`, `>= 100,000` concrete subset evaluations, and zero counterexamples.
- `ZeroFalsePositives<T, R>` (`proof-gate/src/proofs/false-positive-free.ts`) — verifies `R.tablesSha256 === T.sha256` and zero remaining alarms on the safe suite.
- `ZeroFalseNegatives<T, B>` (`proof-gate/src/proofs/zero-false-negatives.ts`) — verifies `B.tablesSha256 === T.sha256` and strict **alarm-set inclusion** (`baselineAlarmKeys ⊆ deployedAlarmKeys`) on `benchmarks/true_bugs.c`.

```bash
scalpel demo --out out/
scalpel verify-completeness --width 3 --json out/completeness.json

cd proof-gate
npm ci
npm run check
npm run verify -- ../out
```

---

## Scope, Limitations & Trust Boundaries

- **Benchmark Corpus Scope**: The `32 → 0` (`100%`) in-corpus reduction and `30 / 32` (`93.8%`) 5-fold cross-validation are measured on the bundled 5-file curated C benchmark suite (`benchmarks/`). The 2 remaining holdout alarms in 5-fold CV (`(x + 15) - ((x + 15) % 16)` and `(x - 1) / x`) occur in only a single file across the corpus, illustrating the expected profile-guided boundary when a DAG structure has never been seen in training.
- **Intraprocedural Analyzer Scope**: `StaticAnalyzer` is an intraprocedural, demand-driven analyzer over scalar integer LLVM IR (`<= 64` bits for C/Rust export, compiled from C with `-fwrapv` so hardware two's-complement wraparound bugs are never masked by `nsw` poison assumptions). It performs Braun et al. `mem2reg` SSA promotion (preserving loop back-edge `phi`s and local pointer-alias provenance), worklist fixpoint CFG reachability, predecessor-edge `phi` evaluation, relational (`x < y`) + bitmask (`(x & M) == C`) branch refinement, and exhaustive `switch` pruning, rather than synthesis of arbitrary inductive loop invariants, general heap alias analysis, or interprocedural summaries.
- **Automatic vs. Explicit Safety Checks**: `div-by-zero` (including `SDIV`/`SREM` `INT_MIN / -1` overflow), `shift-ub`, and local `alloca` / struct-field / pointer-offset `getelementptr` `buffer-oob` checks trigger automatically from LLVM IR; `alignment`, dynamic-length `buffer-oob`, `signed-nonneg`, `integer-overflow`, and `assert-violation` obligations are expressed via explicit `scalpel_check_*` / `scalpel_assert` C hooks.
- **Finite-Width Completeness Check vs. Mechanized Proofs**: `scalpel verify-completeness --width 3` exhaustively checks all 32 `COMPLETENESS_TABLE` entries across every non-empty concrete subset at 3-bit width (`15,383,183` concrete evaluations including ternary `select`), whereas POPL 2027 Section 4.2 mechanizes arbitrary-bitwidth completeness proofs in Lean. Completeness entries only guide DAG slicing/reduction; per-row and per-parametric-rule **soundness** is always verified at the full target bitwidth (`i8`/`i16`/`i32`/`i64`) by both Bitwuzla and the independent `2w`-bit LangRef auditor.
- **`@gdp-ts/core` Trust Boundary**: `@gdp-ts/core` + `@gdp-ts/core/lint/eslint` enforce at compile/lint time that `emitVerifiedReleaseCertificate` cannot be invoked without minting all four phantom-typed proofs over the identical `Named` runtime objects, while the runtime provers verify SHA-256 artifact binding, alarm-set inclusion, and live Bitwuzla SMT re-auditing. The trusted computing base (TCB) consists of the Bitwuzla SMT solver, `src/scalpel/audit.py`, and the four prover modules in `proof-gate/src/proofs/`.

---

## Module Layout

| Path | Role |
|---|---|
| `src/scalpel/domains.py` | `KnownBits`, `UConstRange`, `SConstRange`, and optimal Granger `ReducedProduct` |
| `src/scalpel/ir.py` | Acyclic SSA `Pattern` DAG, 52 flagged LLVM `Op`s (incl. `abs_nsw`), exact symmetric-tie canonicalizer, pattern matching |
| `src/scalpel/completeness.py` | 32-entry forward/backward completeness table, exhaustive unary/binary/ternary verifier, pattern reduction (Def 4.1–4.3) |
| `src/scalpel/smt.py` | Bitwuzla bitvector encoder, quantifier-free best transformer synthesis, universal `QF_BV` `ParametricRule` synthesis |
| `src/scalpel/audit.py` | Standalone `IndependentSoundnessAuditor` (`2w`-bit LLVM LangRef arithmetic spec + concrete differential checker) |
| `src/scalpel/tables.py` | `LookupTableTransformer`, lattice widening, dyadic alignment completion, intra/cross-pattern pruning, SHA-256 binding |
| `src/scalpel/base_transformers.py` | Sound per-instruction baseline transformers (`eval_base_op` & `eval_sequential_base`) |
| `src/scalpel/llvm_parser.py` | LLVM 18–21 IR parser, `-g -fwrapv` Clang C frontend (DWARF line/col & var names), Braun `mem2reg` |
| `src/scalpel/analyzer.py` | Worklist CFG reachability, relational/bitmask/`switch` refinement, edge-sensitive `phi`s, proof witnesses |
| `src/scalpel/diagnostics.py` | `rustc`-style C source-snippet & proof-witness formatter + standalone interactive HTML report exporter |
| `src/scalpel/pipeline.py` | End-to-end SimplyTheBest orchestration, post-reduction alarm prioritization, before/after pairing |
| `src/scalpel/codegen.py` | C99 header (`-Wpedantic`), `#![no_std]` Rust module (`-D warnings`), and snippet-enriched SARIF 2.1.0 |
| `src/scalpel/cli.py` | `scalpel` CLI (`demo`, `pipeline`, `analyze --explain --html`, `verify-completeness`, `audit-tables`, `export`) |
| `benchmarks/` | 5 safe C benchmark suites (38 checks) + `true_bugs.c` negative vulnerability suite (6 real bugs) |
| `tests/` | 22 unit, SMT exactness, randomized soundness fuzz, source-mapping/witness, C99/Rust binary, and 5-fold CV tests |
| `proof-gate/` | `@gdp-ts/core` CI proof gate with live Bitwuzla re-auditing, SHA-256 binding, and 6 adversarial tests |

---

## Citation

If you use this work, please cite the original POPL 2027 paper:

```bibtex
@article{kennedy2027fistful,
  author  = {Kennedy, Dominic and Peng, Xuanyu and Fan, Yuyou and Regehr, John and D'Antoni, Loris and Greenman, Ben},
  title   = {A Fistful of Abstract Values: Crafting the Transformers Compilers Actually Need},
  journal = {Proceedings of the ACM on Programming Languages},
  volume  = {11},
  number  = {POPL},
  articleno = {32},
  year    = {2027},
  doi     = {10.1145/3871734}
}
```

## License

MIT — see [LICENSE](LICENSE).
