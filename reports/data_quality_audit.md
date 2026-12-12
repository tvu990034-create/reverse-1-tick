# Data Quality Audit — Downloaded HF Tick Archive

- Files scanned: 305
- Rows scanned: 28,570,664
- Non-positive/non-finite prices: 0
- Negative/non-finite volumes: 0
- Adjacent equal-timestamp pairs: 0
- Duplicate full rows (no event ID supplied): 0
- Out-of-order files: 0
- Out-of-order adjacent pairs: 0

Source timestamps are naive and the exporter does not document its timezone in the archive schema.
The file-name expiry is used as exact contract identity; uploader provenance and exchange-universe completeness remain unverified.
