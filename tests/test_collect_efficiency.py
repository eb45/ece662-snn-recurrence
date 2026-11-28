import json
import os

import collect_results as cr


def _eff(acc, spikes):
    metrics = {m: {"mean": spikes} for m in cr.EFF_METRICS}
    return {"accuracy": acc, "normalized_spike_activity": 0.01, "num_clips": 288, "metrics": metrics}


def test_efficiency_table_groups_arms_by_run_name(tmp_path, monkeypatch):
    monkeypatch.setattr(cr, "RUNS", str(tmp_path))
    runs = {"rec_fc_s1": _eff(0.9, 100), "rec_fc_s2": _eff(0.8, 300),
            "rec_fc_frozen_s1": _eff(0.95, 50), "rec_fc_rlr1e-4_s1": _eff(0.7, 10),
            "rec_fc_s2026_old": _eff(0.1, 1)}  # not a seed suffix, ignored
    for name, doc in runs.items():
        os.makedirs(tmp_path / name)
        (tmp_path / name / "efficiency.json").write_text(json.dumps(doc))
    rows = {r["arm"]: r for r in cr.efficiency_table()}
    assert set(rows) == {"B", "C", "D"}
    assert rows["C"]["seeds"] == "1 2"
    assert rows["C"]["accuracy_mean"] == 0.85
    assert rows["C"]["total_spikes_mean"] == 200
    assert rows["B"]["accuracy_std"] == ""
