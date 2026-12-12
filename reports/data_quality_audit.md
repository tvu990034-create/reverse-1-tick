# Data Quality Audit — Initial Workspace Review

**Status: NOT RUN on raw rows.** There are no historical trade files in `data/raw/` in this execution environment. Therefore counts of duplicates, out-of-order events, invalid prices, missing contracts, timezones, symbol changes, timestamp precision, and source overlap are all `N/A`, not zero.

The public HF source advertises daily compressed trade files, but advertised rows are not locally acquired rows. The source inventory records advertised claims separately from local state. DNSE requires the repository secrets and a valid derivative board ID; no API request was attempted without those configured credentials.

After acquisition, run the file manifests and `scripts/audit_source_overlap.py` independently per feed. Do not promote a source to canonical until event type, exact contract identifier, timestamp timezone and ordering semantics pass review.
