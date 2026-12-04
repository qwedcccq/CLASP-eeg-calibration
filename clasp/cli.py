"""Command line helpers for dataset download and feature preparation."""

from __future__ import annotations

import argparse

from . import data_cog, data_ds007169


def _parse_subjects(spec):
    if spec is None:
        return None
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        elif part.strip():
            out.append(int(part))
    return sorted(set(out))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="command", required=True)

    d = sub.add_parser("download")
    d.add_argument("--dataset", choices=("cog", "ds007169"), required=True)
    d.add_argument("--dest", required=True)
    d.add_argument("--subjects", default=None,
                   help="COG-BCI only: e.g. 1-29 or 1,3,5")
    d.add_argument("--force", action="store_true")

    p = sub.add_parser("prepare")
    p.add_argument("--dataset", choices=("cog", "ds007169"), required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)

    args = ap.parse_args()
    if args.command == "download":
        if args.dataset == "cog":
            data_cog.download(args.dest, _parse_subjects(args.subjects),
                              force=args.force)
        else:
            data_ds007169.download(args.dest, force=args.force)
    else:
        if args.dataset == "cog":
            data_cog.prepare(args.root, args.out)
        else:
            data_ds007169.prepare(args.root, args.out)


if __name__ == "__main__":
    main()
