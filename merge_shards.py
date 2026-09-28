# merge the per-shard pickles of the (B, mu) scan into one pickle per configuration
import argparse
import os
import pickle

import numpy as np

import scan_config as sc


# concatenate the consolidated results of several shards along the toy axis
def merge_results(payloads):

    names = payloads[0]["test_names"]
    merged = {}

    for name in names:

        # a test present in one shard but not another means the shards disagree on config
        if not all(name in p["results"] for p in payloads):
            raise ValueError(f"test {name!r} missing from some shards")

        keys = payloads[0]["results"][name].keys()
        merged[name] = {k: np.concatenate([p["results"][name][k] for p in payloads]) for k in keys}

    return merged, names


# concatenate the per-toy BDT sidecars, keeping the shared grid
def merge_sidecars(paths):

    arrays = [np.load(p) for p in paths]
    out = {"grid": arrays[0]["grid"]}

    for key in ["r_hat", "loss_train", "loss_val"]:
        out[key] = np.concatenate([a[key] for a in arrays])

    for a in arrays:
        a.close()

    return out


# merge one (mode, C, background, mu), returning a short status string
def merge_config(mode, C, background, mu, force=False):

    target = sc.merged_pickle(mode, C, background, mu)
    if os.path.exists(target) and not force:
        return "already merged"

    # refuse to merge short: name the missing shards instead
    paths = [sc.shard_pickle(mode, C, background, mu, s) for s in range(sc.n_shards(mu))]
    missing = [os.path.basename(p) for p in paths if not os.path.exists(p)]
    if missing:
        return f"MISSING {len(missing)}/{len(paths)} shards: {', '.join(missing[:3])}{' ...' if len(missing) > 3 else ''}"

    payloads = [pickle.load(open(p, "rb")) for p in paths]

    merged, names = merge_results(payloads)

    # config of the first shard, with the shard-specific fields replaced by the totals
    config = dict(payloads[0]["config"])
    config["ntoys"] = sum(p["config"]["ntoys"] for p in payloads)
    config["shard"] = None
    config["seed"] = [p["config"]["seed"] for p in payloads]
    config["n_shards"] = len(payloads)

    os.makedirs(sc.combo_dir(mode, background), exist_ok=True)
    with open(target, "wb") as f:
        pickle.dump({"results": merged, "config": config, "test_names": names}, f)

    # sidecars follow the same rule: merge them only if every shard wrote one
    side_paths = [sc.shard_sidecar(mode, C, background, mu, s) for s in range(sc.n_shards(mu))]
    if all(os.path.exists(p) for p in side_paths):
        os.makedirs(sc.bdt_dir(mode, background), exist_ok=True)
        np.savez(sc.merged_sidecar(mode, C, background, mu), **merge_sidecars(side_paths))

    ntoys = len(merged[names[0]]["t"])
    return f"merged {len(payloads)} shards -> {ntoys} toys, {len(names)} tests"


def main():

    parser = argparse.ArgumentParser(description="Merge scan shards into one pickle per configuration.")
    parser.add_argument("--force", action="store_true", help="re-merge configurations that already have a merged pickle")
    parser.add_argument("--mode", default=None, help="restrict to one feature model")
    args = parser.parse_args()

    n_merged = n_missing = 0
    for mode, C, background, mu in sc.iter_configs():

        if args.mode is not None and mode != args.mode:
            continue

        status = merge_config(mode, C, background, mu, force=args.force)
        if status.startswith("MISSING"):
            n_missing += 1
        elif status.startswith("merged"):
            n_merged += 1
        else:
            continue

        print(f"{mode:9s} C={C:<4g} B={background:<7g} mu={mu:<8.4g} {status}")

    print(f"\n{n_merged} configurations merged, {n_missing} incomplete")


if __name__ == "__main__":
    main()
