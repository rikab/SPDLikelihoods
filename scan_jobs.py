# emit one run_toys.py command per unfinished shard; finished shards are skipped so xargs resumes
import argparse
import os

import scan_config as sc


# the command that produces one shard
def command_for(mode, C, background, mu, shard):

    fpr_grid = ",".join(f"{f:g}" for f in sc.FPR_GRID)
    command = f"python3 run_toys.py --mode {mode} --mu {mu!r} --background {background:g} --C {C:g} --kmode {sc.KMODE} --ntoys {sc.shard_ntoys(mu, shard)} --n-lambda {sc.N_LAMBDA} --n-kappa {sc.N_KAPPA} --n-bins {sc.N_BINS} --n-sr-bins {sc.N_SR_BINS} --rrm-noise {sc.RRM_NOISE!r} --fpr-grid {fpr_grid} --shard {shard} --seed {sc.seed_for(mode, C, background, mu, shard)} --outdir {sc.shard_dir(mode, background)}"

    # test fraction of this run, absent for the default split
    test_frac = sc.test_frac_for(mode, C, background)
    return command if test_frac is None else f"{command} --test-frac {test_frac!r}"


def main():

    parser = argparse.ArgumentParser(description="List the run_toys commands for unfinished scan shards.")
    parser.add_argument("--all", action="store_true", help="emit every shard, including finished ones")
    parser.add_argument("--count", action="store_true", help="print a summary instead of the commands")
    args = parser.parse_args()

    # bucket every shard by state so --count can report without re-walking
    todo, resumable, done = [], 0, 0
    for mode, C, background, mu, shard in sc.iter_shards():

        if not args.all and os.path.exists(sc.shard_pickle(mode, C, background, mu, shard)):
            done += 1
            continue

        if os.path.exists(sc.shard_checkpoint(mode, C, background, mu, shard)):
            resumable += 1

        todo.append((mode, C, background, mu, shard))

    # background-ascending so the cheap low-B configs finish first and B=10000 runs last
    todo.sort(key=lambda t: (sc.BACKGROUNDS.index(t[2]), sc.MODES.index(t[0]), sc.MODE_CS[t[0]].index(t[1]), sc.mu_index(t[3]), t[4]))

    # the log directory has to exist before xargs redirects into it
    for mode in sc.MODES:
        for background in sc.BACKGROUNDS:
            os.makedirs(sc.log_dir(mode, background), exist_ok=True)

    # summary instead of commands
    if args.count:
        toys = sum(sc.shard_ntoys(mu, shard) for placeholder_mode, placeholder_C, placeholder_background, mu, shard in todo)
        print(f"{len(todo)} shards to run ({toys} toys), {resumable} resumable from a checkpoint, {done} already done")
        return

    # one command per line with its log target, ready for xargs
    try:
        for mode, C, background, mu, shard in todo:
            log = os.path.join(sc.log_dir(mode, background), f"{sc.stem(mode, mu, C, shard)}.log")
            print(f"{command_for(mode, C, background, mu, shard)} > {log} 2>&1")
    except BrokenPipeError:
        os._exit(0)


if __name__ == "__main__":
    main()
