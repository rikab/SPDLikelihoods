# progress of the (B, mu) scan, one row per (mode, background)
import os
import pickle

import scan_config as sc


# toys banked in one shard: full shard if the pickle exists, else the checkpoint count
def shard_progress(mode, C, background, mu, shard):

    if os.path.exists(sc.shard_pickle(mode, C, background, mu, shard)):
        return sc.shard_ntoys(mu, shard), True

    ckpt = sc.shard_checkpoint(mode, C, background, mu, shard)
    if os.path.exists(ckpt):
        try:
            with open(ckpt, "rb") as f:
                return pickle.load(f)["toys_done"], False
        except Exception:
            return 0, False

    return 0, False


def main():

    print(f"{'mode':10s} {'C':>4s} {'B':>7s} {'toys':>14s} {'shards':>9s} {'merged':>8s} progress")

    grand_done = grand_total = 0
    for mode in sc.MODES:
        for C in sc.MODE_CS[mode]:
            for background in sc.BACKGROUNDS:

                # toys and shards banked for one row
                done = total = shards_done = shards_total = 0
                for mu in sc.MUS:
                    for shard in range(sc.n_shards(mu)):
                        toys, finished = shard_progress(mode, C, background, mu, shard)
                        done += toys
                        total += sc.shard_ntoys(mu, shard)
                        shards_done += int(finished)
                        shards_total += 1

                # merged configurations for the row
                merged = sum(os.path.exists(sc.merged_pickle(mode, C, background, mu)) for mu in sc.MUS)

                # progress bar row
                frac = done / total if total else 0.0
                bar = "█" * int(24 * frac) + " " * (24 - int(24 * frac))
                print(f"{mode:10s} {C:4g} {background:7g} {done:6d}/{total:<7d} {shards_done:4d}/{shards_total:<4d} {merged:4d}/{len(sc.MUS):<3d} |{bar}| {100*frac:3.0f}%")

                grand_done += done
                grand_total += total

    frac = grand_done / grand_total if grand_total else 0.0
    print(f"\ntotal {grand_done}/{grand_total} toys ({100*frac:.1f}%)")


if __name__ == "__main__":
    main()
