# Data manifests

The `source_inventory` files distinguish advertised provider coverage from locally acquired files. Downloaders generate per-file/per-date manifests containing source path, retrieval timestamp, exact row count, byte size, SHA-256, and date range. Raw data belongs under ignored `data/raw/` and must not be committed.
