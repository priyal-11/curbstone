"""Demo: back-check list for seed 4 and recall with and without region standardisation."""

from __future__ import annotations

from curbstone.backcheck import backcheck_list
from curbstone.evaluation import evaluate
from curbstone.generator import generate
from curbstone.pipeline import analyse
from curbstone.report import backcheck_table, quality_line

BUDGET = 12
SEED = 4
SEEDS = [1, 2, 3, 4, 5]


def main() -> None:
    df, truth = generate(SEED)
    analysis = analyse(df)
    print(
        f"Synthetic survey, seed {SEED}: {len(df)} interviews, "
        f"{df['interviewer_id'].nunique()} interviewers, "
        f"{len(truth.fabricators)} planted fabricators"
    )
    print(f"\nBack-check list, budget {BUDGET}, indicators standardised within region")
    print(backcheck_table(backcheck_list(analysis, BUDGET), truth))

    print(f"\nRecall of planted fabricators at budget {BUDGET}")
    pooled = analyse(df, region_standardize=False)
    print(quality_line(f"seed {SEED}, within region", evaluate(analysis.ranking, truth, BUDGET)))
    print(quality_line(f"seed {SEED}, pooled       ", evaluate(pooled.ranking, truth, BUDGET)))

    within, pool = [], []
    for seed in SEEDS:
        data, truth_s = generate(seed)
        within.append(evaluate(analyse(data).ranking, truth_s, BUDGET))
        pool.append(evaluate(analyse(data, False).ranking, truth_s, BUDGET))
    for label, results in (("within region", within), ("pooled", pool)):
        recall = sum(q.recall for q in results) / len(results)
        rural = sum(q.honest_rural for q in results) / len(results)
        print(
            f"seeds {SEEDS[0]}-{SEEDS[-1]}, {label:<13}: mean recall {recall:.3f}, "
            f"mean honest rural interviewers in the list {rural:.1f}"
        )


if __name__ == "__main__":
    main()
