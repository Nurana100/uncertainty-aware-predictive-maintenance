"""Run several models on several subsets and seeds in ONE process (made for one Slurm job).

It calls the existing run(fd, seed=..., epochs=...) of the training scripts, so nobody has to change their code.

    python src/run_batch.py --models point gaussian quantile --subsets FD001 FD002 FD003 FD004 --seeds 42 43 44 45 46
    python src/run_batch.py --models ensemble --seeds 42 43 44          # deep ensemble, 3 outer seeds

  --skip-existing   skip runs whose test file already exists, so a job that hit its time limit can simply be resubmitted
  --epochs N        epochs per run (default 30)
A run that crashes is reported at the end and does not stop the others. Exit code is 1 if any run failed.
"""
import argparse
import importlib
import os
import sys
import time
import traceback

# model name -> (module with run(), folder name in runs/)
MODELS = {"point": ("train_point", "point_tcn"),
          "gaussian": ("train_gaussian", "gaussian_tcn"),
          "quantile": ("train_quantile", "quantile_tcn"),
          "ensemble": ("train_ensemble", "gaussian_ensemble")}   # seed = outer seed, 5 members each


def run_batch(models, subsets, seeds, epochs=30, skip_existing=False, out_root="runs",
              loader=importlib.import_module):
    done, skipped, failed = [], [], []
    for model in models:
        module, folder = MODELS[model]
        run = loader(module).run
        for fd in subsets:
            for seed in seeds:
                tag = f"{model} {fd} seed {seed}"
                if skip_existing and os.path.exists(os.path.join(out_root, folder, f"{fd}_seed{seed}.npz")):
                    print(f"=== {tag}: exists, skipped", flush=True)
                    skipped.append(tag)
                    continue
                print(f"=== {tag}", flush=True)
                t0 = time.time()
                try:
                    run(fd, seed=seed, epochs=epochs)
                    done.append(tag)
                except Exception:
                    traceback.print_exc()
                    failed.append(tag)
                print(f"=== {tag}: {time.time() - t0:.0f}s", flush=True)
    return done, skipped, failed


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["point", "gaussian", "quantile"], choices=sorted(MODELS))
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[42])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--skip-existing", action="store_true")
    a = ap.parse_args()
    done, skipped, failed = run_batch(a.models, a.subsets, a.seeds, a.epochs, a.skip_existing)
    print(f"\nfinished: {len(done)} done, {len(skipped)} skipped, {len(failed)} failed")
    for f in failed:
        print("FAILED:", f)
    sys.exit(1 if failed else 0)
