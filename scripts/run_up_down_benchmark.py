from __future__ import annotations

import json

from validate_temporal_generalization import run_validation


if __name__ == "__main__":
    print(json.dumps(run_validation(), indent=2))
