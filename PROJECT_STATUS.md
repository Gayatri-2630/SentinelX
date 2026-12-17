# SentinelX 2.0 — Release readiness

The implementation is complete for the portfolio/research scope. Final hosted CI and release acceptance are pending. The v1 status is preserved in [PROJECT_STATUS-v1.md](PROJECT_STATUS-v1.md).

| Milestone | Evidence / status |
|---|---|
| Engine models and held-out evaluation | Complete; [Stage 1](reports/v2/stage1/STAGE1_REPORT.md), [Stage 2](reports/v2/stage2/STAGE2_REPORT.md) |
| Edge/runtime benchmarks and deterministic engine states | Complete; [Stage 3](reports/v2/stage3/STAGE3_REPORT.md) |
| Linux resource-constrained inference | Complete; [Stage 4A](reports/v2/stage4a/STAGE4A_REPORT.md) |
| Battery SOH cell-level evaluation | Complete; [Stage 4B](reports/v2/stage4b/STAGE4B_REPORT.md) |
| Grounded diagnostic assistant | Complete; [Stage 5](reports/v2/stage5/STAGE5_REPORT.md) |
| Local monitoring application | Complete; Windows PostgreSQL smoke and dashboard verified, multi-cycle battery replay visually verified |
| Local regression | 14 legacy + 73 v2 passed on Windows (87 tests; warnings and subtests recorded) |
| Hosted CI | Workflow configured; actual GitHub run must be verified |
| Release | Pending final review and explicit merge/tag |

## Release checks

1. Confirm full local tests and run the updated smoke command with PostgreSQL and real battery replay cache.
2. Verify dashboard and cited answer. Refresh browser to load the versioned script.
3. Verify only expected changes are staged; keep ignored datasets, credentials, caches, environments and personal backup files out of Git.
4. Push feature branch and verify all GitHub Actions jobs. Review or resolve any failed job; don't label unexecuted CI as passing.
5. Open a pull request into main, review changes and merge only after checks pass.
6. Tag the merged commit as v2.0.0 and publish release notes if desired.

The repository is a local research prototype, not production deployment or evidence of real vehicle safety performance.
