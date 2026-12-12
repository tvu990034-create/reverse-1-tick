# Overall Benchmark Report — Initial Build

**Run status:** NOT RUN on historical source data. This is an implementation and integrity report, not a performance report.

| Metric | Current verified value |
|---|---:|
| Historical raw tick rows acquired in this workspace | 0 |
| Earliest / latest locally verified tick | N/A |
| Eligible OOS decisions | N/A |
| Predictions generated | N/A |
| Actual next-tick availability | N/A |
| Final scoring coverage | N/A |
| Conditional DA | N/A |
| All-outcome hit rate | N/A |
| Flat rate | N/A |
| Correct / incorrect directional / flat outcomes | N/A |
| 95% confidence intervals | N/A |
| Complete months with verified trade history | 0 verified; unknown source completeness |

No result has been copied from the one-second reference repository. No monthly table cell in `monthly.md` is inferred from the absence of local files. The 48 months from January 2023 to December 2026 are all represented as `N/A` because this workspace has not acquired a canonical historical event tape.

## Implemented components

- Event-level UP/DOWN/FLAT target using the next actual same-contract trade.
- Stable equal-timestamp ordering, strict contract matching, raw quote exclusion, and explicit no-next-event coverage reasons.
- Tick-native causal feature builder and chronological monthly expanding-window model.
- Prediction ledger with source event, outcome event and training provenance.
- Conditional DA, all-outcome hit rate, flat rate, Wilson intervals and moving-block bootstrap interval.
- Resumable HF file acquisition and DNSE day/page acquisition with checksums and separate failed records.
- Source-overlap audit command, test suite, CI and secret scanning workflows.

## Verified local checks

- Python compilation: PASS.
- Unit tests: **31 passed** (synthetic fixtures only).
- CLI help for benchmark and source-overlap scripts: PASS.
- Credential-material regression test: PASS.
- GitHub Actions CI / secret scan: pending push and PR execution.

## Open blockers

1. HF daily trade files must be downloaded from the pinned dataset revision and checked against the current source snapshot; the advertised Viewer row count is not a local file count.
2. DNSE backfill requires GitHub Actions secrets `DNSE_API_KEY`, `DNSE_API_SECRET`, `DNSE_API_VERSION`, `DNSE_DATE_HEADER`, and an account-valid `boardId`.
3. Pre-15 September 2025 individual ticks, exact contract identity on DNSE responses, and an authoritative timezone/roll map remain unverified.
4. Source completeness must be independently established before coverage can be described as full exchange-universe coverage. Any computed rate from the current scripts is explicitly coverage over observed acquired archive events.
