"""Time and validate full Apple TE to FDR routes on verified ordered inputs."""
import argparse
import json
from pathlib import Path
import platform

import torch
import tenex as tx
from tenex.apple import _calibrate
from benchmark_metal import read_verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("mesc", "skin"), nargs="+", default=["mesc", "skin"])
    parser.add_argument("--mode", choices=("fast", "exact", "binary", "gaussian"), default="fast")
    parser.add_argument("--coreml", action="store_true", help="Include CPU_AND_NE for binary inputs")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.coreml and args.mode != "binary":
        parser.error("--coreml requires --mode binary")
    estimator = (tx.GaussianTE() if args.mode == "gaussian" else
                 tx.HistogramTE(binarization="detection" if args.mode == "binary" else None))
    pipe = estimator | tx.FDR(use_p_values=args.mode == "gaussian")
    for name in args.dataset:
        data = read_verified(name, args.data_root)
        plan = _calibrate(pipe, data, exact=args.mode != "fast", coreml=args.coreml, repeats=args.repeats)
        result = plan(data)
        print(json.dumps(dict(dataset=name, benchmark=args.mode, system=platform.mac_ver()[0],
                              threads=torch.get_num_threads(), edges=len(result.grn),
                              before_dpi=len(result.pre_trim_grn), **plan.explain())), flush=True)


if __name__ == "__main__":
    main()
