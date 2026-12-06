import types

from run_batch import run_batch


def _fake_loader(calls, fail_on=None):
    def loader(module):
        def run(fd, seed=42, epochs=30, batch=256):
            if fail_on == (module, fd, seed):
                raise RuntimeError("boom")
            calls.append((module, fd, seed, epochs))
        return types.SimpleNamespace(run=run)
    return loader


def test_runs_every_combination(tmp_path):
    calls = []
    done, skipped, failed = run_batch(["point", "gaussian"], ["FD001", "FD002"], [1, 2], epochs=5,
                                      out_root=str(tmp_path), loader=_fake_loader(calls))
    assert len(done) == 8 and not skipped and not failed
    assert ("train_gaussian", "FD002", 2, 5) in calls


def test_skip_existing(tmp_path):
    (tmp_path / "point_tcn").mkdir()
    (tmp_path / "point_tcn" / "FD001_seed1.npz").write_bytes(b"x")
    calls = []
    done, skipped, failed = run_batch(["point"], ["FD001"], [1, 2], skip_existing=True,
                                      out_root=str(tmp_path), loader=_fake_loader(calls))
    assert skipped == ["point FD001 seed 1"] and done == ["point FD001 seed 2"]
    assert calls == [("train_point", "FD001", 2, 30)]


def test_a_crash_does_not_stop_the_other_runs(tmp_path):
    calls = []
    loader = _fake_loader(calls, fail_on=("train_point", "FD002", 1))
    done, skipped, failed = run_batch(["point"], ["FD001", "FD002", "FD003"], [1], out_root=str(tmp_path), loader=loader)
    assert failed == ["point FD002 seed 1"]
    assert done == ["point FD001 seed 1", "point FD003 seed 1"]
