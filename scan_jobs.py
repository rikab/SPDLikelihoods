# emit one run_toys.py command per unfinished shard; finished shards are skipped so xargs resumes
import argparse
import os

import scan_config as sc


# the command that produces one shard
def command_for(mode, background, mu, shard):

    return " ".join(["python3", "run_toys.py",
                     "--mode", mode,
                     "--mu", repr(mu),
                     "--background", f"{background:g}",
                     "--C", f"{sc.MODE_C[mode]:g}",
                     "--kmode", sc.KMODE,
                     "--ntoys", str(sc.shard_ntoys(mu, shard)),
                     "--n-lambda", str(sc.N_LAMBDA),
                     "--n-kappa", str(sc.N_KAPPA),
                     "--n-bins", str(sc.N_BINS),
                     "--n-sr-bins", str(sc.N_SR_BINS),
                     "--rrm-noise", repr(sc.RRM_NOISE),
                     "--fpr-grid", ",".join(f"{f:g}" for f in sc.FPR_GRID),
                     "--shard", str(shard),
                     "--seed", str(sc.seed_for(mode, background, mu, shard)),
                     "--outdir", sc.shard_dir(mode, background)])


def main():

    parser = argparse.ArgumentParser(description="List the run_toys commands for unfinished scan shards.")
    parser.add_argument("--all", action="store_true", help="emit every shard, including finished ones")
    parser.add_argument("--count", action="store_true", help="print a summary instead of the commands")
    args = parser.parse_args()

    # bucket every shard by state so --count can report without re-walking
    todo, resumable, done = [], 0, 0
    for mode, background, mu, shard in sc.iter_shards():

        if not args.all and os.path.exists(sc.shard_pickle(mode, background, mu, shard)):
            done += 1
            continue

        if os.path.exists(sc.shard_checkpoint(mode, background, mu, shard)):
            resumable += 1

        todo.append((mode, background, mu, shard))

    # background-ascending so the cheap low-B configs finish first and B=10000 runs last
    todo.sort(key=lambda t: (sc.BACKGROUNDS.index(t[1]), sc.MODES.index(t[0]), sc.mu_index(t[2]), t[3]))

    # the log directory has to exist before xargs redirects into it
    for mode in sc.MODES:
        for background in sc.BACKGROUNDS:
            os.makedirs(sc.log_dir(mode, background), exist_ok=True)

    if args.count:
        toys = sum(sc.shard_ntoys(mu, shard) for placeholder_mode, placeholder_background, mu, shard in todo)
        print(f"{len(todo)} shards to run ({toys} toys), {resumable} resumable from a checkpoint, {done} already done")
        return

    # one command per line with its log target, ready for xargs
    try:
        for mode, background, mu, shard in todo:
            log = os.path.join(sc.log_dir(mode, background), f"{sc.stem(mode, mu, sc.MODE_C[mode], shard)}.log")
            print(f"{command_for(mode, background, mu, shard)} > {log} 2>&1")
    except BrokenPipeError:
        os._exit(0)


if __name__ == "__main__":
    main()
