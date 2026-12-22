import json
from pathlib import Path
import pytest

P = Path(__file__).resolve().parents[1] / "eval" / "replay_summary.json"


def test_replay_summary_after_run():
    if not P.exists():
        pytest.skip("run replay_cache.py --write first")
    s = json.loads(P.read_text())
    assert s["eval_n"] == 6085 and s["eval_outputs"] == 5964 and s["eval_hits"] == 3697
    assert s["eval_post"] == 5710 and s["eval_pre"] == 254 and s["eval_empty"] == 121
    assert s["dev_n"] == 100 and s["dev_outputs"] == 99 and s["dev_hits"] == 52
    assert abs(s["dev_median_final_score"] - 0.8232011479415311) < 1e-15
    assert s["mismatches"] == 0
