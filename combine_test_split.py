import os
import pickle

import numpy as np

import scan_config as sc

# roots: BDT tests from the full run, ideal-weight tests from the --skip-bdt run
BDT_ROOT = "data"
SKIP_BDT_ROOT = "data_skip_bdt"
OUT_ROOT = "data_test_split"

# tests taken from the --skip-bdt run
SPLIT_TESTS = [r"$\ell$-Weights", r"$r$-Weights", "PRL-Style", r"NP-$\ell$"]


# merged pickle path of one configuration under a root
def merged_path(root, mode, C, background, mu):

    return os.path.join(root, os.path.relpath(sc.merged_pickle(mode, C, background, mu), sc.DATA_ROOT))


def main():

    n_written = 0
    for mode, C, background, mu in sc.iter_configs():

        # both inputs
        with open(merged_path(BDT_ROOT, mode, C, background, mu), "rb") as f:
            payload = pickle.load(f)
        with open(merged_path(SKIP_BDT_ROOT, mode, C, background, mu), "rb") as f:
            split_results = pickle.load(f)["results"]

        # same toys in both runs
        assert np.array_equal(payload["results"]["Poisson"]["t"], split_results["Poisson"]["t"])

        # swap in the test-split fits
        for name in SPLIT_TESTS:
            payload["results"][name] = split_results[name]

        # write beside a symlink to the BDT weight logs
        out = merged_path(OUT_ROOT, mode, C, background, mu)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        bdt_link = os.path.join(os.path.dirname(out), "bdt")
        if not os.path.exists(bdt_link):
            os.symlink(os.path.abspath(os.path.join(BDT_ROOT, mode, f"B{background:g}", "bdt")), bdt_link)
        with open(out, "wb") as f:
            pickle.dump(payload, f)
        n_written += 1

    print(f"{n_written} configurations written to {OUT_ROOT}")


if __name__ == "__main__":
    main()
