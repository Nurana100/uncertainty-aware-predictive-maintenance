from evaluate import main
from make_fake_runs import make


def test_pipeline_on_fake_runs(tmp_path):
    runs, out, tex = tmp_path / "runs", tmp_path / "out", tmp_path / "results.tex"
    make(str(runs), seeds=(1, 2, 3))
    summary = main(str(runs), str(out), str(tex))

    assert set(summary["model"]) == {"fake_point", "fake_gaussian"}
    assert (summary["seeds"] == 3).all()
    assert len(summary) == 8                       # 2 models x 4 subsets

    gauss = summary[summary["model"] == "fake_gaussian"]
    assert gauss["picp_mean"].between(0.80, 0.97).all()   # nominal 0.90
    point = summary[summary["model"] == "fake_point"]
    assert point["picp_mean"].isna().all()                # point model has no interval

    for name in ("results_per_run.csv", "results_summary.csv",
                 "results_by_stage.csv", "coverage_curve.csv"):
        assert (out / name).exists()
    assert tex.read_text().count("FD00") == 8


def test_no_runs_returns_none(tmp_path):
    assert main(str(tmp_path / "empty"), str(tmp_path / "o"), str(tmp_path / "t.tex")) is None
