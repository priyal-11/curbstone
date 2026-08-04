"""Command line interface: generate, indicators, rank, explain, pairs."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .backcheck import backcheck_list, interviews_to_revisit
from .evaluation import evaluate
from .generator import generate
from .io import load_interviews, load_truth, write_dataset
from .permutation import N_PERMUTATIONS, permutation_pvalues
from .pipeline import analyse
from .report import (
    backcheck_table,
    explain_table,
    indicator_table,
    pairs_table,
    quality_line,
)
from .similarity import near_duplicate_pairs

DEFAULT_DATA = "data"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="curbstone",
        description="Rank survey interviewers for back-checks using robust, region-standardised "
        "fabrication indicators.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_data(p: argparse.ArgumentParser) -> None:
        p.add_argument("--data", default=DEFAULT_DATA, help="data directory (default: data)")

    gen = sub.add_parser("generate", help="write a synthetic survey and its ground truth")
    gen.add_argument("--seed", type=int, default=4)
    gen.add_argument("--out", default=DEFAULT_DATA, help="output directory (default: data)")

    ind = sub.add_parser("indicators", help="print the raw indicators per interviewer")
    add_data(ind)
    ind.add_argument("--region", help="only this region")

    rank = sub.add_parser("rank", help="back-check list for a budget of interviewers")
    add_data(rank)
    rank.add_argument("--budget", type=int, default=12)
    rank.add_argument(
        "--no-region-standardize",
        action="store_true",
        help="standardise over all interviewers instead of within region",
    )
    rank.add_argument("--truth", action="store_true", help="score against ground_truth.json")

    exp = sub.add_parser("explain", help="why one interviewer ranks where they do")
    add_data(exp)
    exp.add_argument("interviewer")
    exp.add_argument("--seed", type=int, default=0, help="permutation seed")

    pairs = sub.add_parser("pairs", help="near-duplicate questionnaire pairs")
    add_data(pairs)
    return parser


def _cmd_generate(args: argparse.Namespace) -> int:
    df, truth = generate(args.seed)
    interviews, sidecar = write_dataset(Path(args.out), df, truth)
    n_interviewers = df["interviewer_id"].nunique()
    print(f"wrote {len(df)} interviews by {n_interviewers} interviewers to {interviews}")
    print(f"ground truth (synthetic data): {sidecar}")
    return 0


def _cmd_indicators(args: argparse.Namespace) -> int:
    analysis = analyse(load_interviews(Path(args.data)))
    table = analysis.indicators
    if args.region:
        table = table[table["region"] == args.region]
        if table.empty:
            print(f"unknown region: {args.region}", file=sys.stderr)
            return 2
    print(indicator_table(table))
    return 0


def _cmd_rank(args: argparse.Namespace) -> int:
    directory = Path(args.data)
    standardize = not args.no_region_standardize
    analysis = analyse(load_interviews(directory), region_standardize=standardize)
    truth = load_truth(directory) if args.truth else None
    if args.truth and truth is None:
        print("no ground_truth.json in the data directory", file=sys.stderr)
        return 2
    mode = "within region" if standardize else "pooled over all regions"
    print(f"back-check list, budget {args.budget}, indicators standardised {mode}")
    print(backcheck_table(backcheck_list(analysis, args.budget), truth))
    if truth is not None:
        print(quality_line("quality", evaluate(analysis.ranking, truth, args.budget)))
    return 0


def _cmd_explain(args: argparse.Namespace) -> int:
    analysis = analyse(load_interviews(Path(args.data)))
    iid = args.interviewer
    if iid not in analysis.indicators.index:
        print(f"unknown interviewer: {iid}", file=sys.stderr)
        return 2
    region = analysis.indicators.loc[iid, "region"]
    rank = int(analysis.ranking.loc[analysis.ranking["interviewer_id"] == iid, "rank"].iloc[0])
    pvalues = permutation_pvalues(analysis.kernels, seed=args.seed, regions=[region])
    print(
        f"{iid} in {region}: rank {rank} of {len(analysis.ranking)}, "
        f"robust distance {analysis.scores.distance.loc[iid]:.2f}"
    )
    print(
        explain_table(
            analysis.indicators.loc[iid],
            analysis.z.loc[iid],
            analysis.flagged.loc[iid],
            pvalues.loc[iid],
        )
    )
    print(f"p-values: {N_PERMUTATIONS} permutations within {region}, one-sided towards fabrication")
    print("interviews to revisit: " + " ".join(interviews_to_revisit(analysis, iid)))
    return 0


def _cmd_pairs(args: argparse.Namespace) -> int:
    pairs = near_duplicate_pairs(load_interviews(Path(args.data)))
    print(pairs_table(pairs))
    print(f"{len(pairs)} pairs with at least 90% identical answers")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    handler = {
        "generate": _cmd_generate,
        "indicators": _cmd_indicators,
        "rank": _cmd_rank,
        "explain": _cmd_explain,
        "pairs": _cmd_pairs,
    }[args.command]
    try:
        return handler(args)
    except (FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
