"""Train and test the model that picks the batch size for the scheduler in src/scheduler.py.

Run:  python -m src.batch_model

What the model does: at each decision it gets the facts in `scheduler.FEATURES` (forecast cost of each
batch size, waiting time, deadline slack, traffic, free GPUs). It picks one batch size: 1, 2, 4 or 8.
The hard rules stay in the scheduler. The model cannot break a deadline: it only picks among safe places.

How it learns ("learn from a teacher"):
1. The teacher is the planner that sees the REAL future prices and carbon. Nobody has them on the day.
   But for past days we have them. So for each past decision we know which batch size the teacher picks.
2. Round 1: our rule runs over the training days. For each decision we note (facts, size of the teacher).
3. We train LightGBM (gradient boosted trees) to give the size of the teacher from the facts.
4. Round 2: the model runs over the training days itself. It meets situations that its own choices
   cause. We note the size of the teacher there too, and train again on both rounds.

The test is a "walk forward" test: the model learns from the days BEFORE the newest TEST_DAYS days.
Then it runs on the newest TEST_DAYS days. It never sees them before.

The jobs are INVENTED (`scheduler.make_jobs`). The prices and the carbon intensity are real.
"""

import argparse
import json

import numpy as np
import pandas as pd

from src.contracts import BATCHING_PATH, DATA_DIR
from src.scheduler import (
    BATCH_SIZES,
    FEATURES,
    GPUS_PER_SERVER,
    POLICIES,
    cheapest_batch,
    compare,
    load_world,
    make_jobs,
    print_result,
    simulate,
)

MODEL_PATH = DATA_DIR / "batch_model.txt"   # not in Git: make it again with this script
TEST_DAYS = 30
TRAIN_SEED, TEST_SEED = 1, 0               # different invented jobs for training and for the test
MODEL_NAME = "Best hour, the model picks the batch"
RULE_NAME = "Best hour, cheapest batch (ours)"
BASELINE_NAME = "At once, no batches"      # the first policy of POLICIES: the baseline of the app
HINDSIGHT_NAME = "The same with a perfect forecast"

MODEL_SETTINGS = {"objective": "multiclass", "num_class": len(BATCH_SIZES), "learning_rate": 0.05, "num_leaves": 16,
                  "min_child_samples": 50, "seed": 0, "num_threads": 1, "verbose": -1}
TREES = 200


class ModelPolicy:
    """A policy for `scheduler.simulate`: the model picks the batch size."""

    needs_facts = True  # `simulate` then gives the facts to the policy

    def __init__(self, model):
        self.model = model

    def __call__(self, cost: np.ndarray, facts: np.ndarray) -> int:
        """Return the place in BATCH_SIZES of the size with the highest chance. Never a size that is not possible."""
        chance = self.model.predict(facts[None, :])[0]
        return int(np.where(np.isnan(cost), -1.0, chance).argmax())


def teacher_table(world, jobs, policy=cheapest_batch) -> pd.DataFrame:
    """Run `policy` and return one row for each decision: the facts and `teacher_size`.

    `teacher_size` is the batch size that the planner with the real future picks in the same situation.
    """
    log = []
    simulate(world, jobs, policy=policy, log=log)
    table = pd.DataFrame(np.array([facts for facts, _ in log]), columns=FEATURES)
    table["teacher_size"] = [size for _, size in log]
    return table


def fit(table: pd.DataFrame, trees: int = TREES):
    """Train LightGBM to give `teacher_size` from the facts. Return the model."""
    import lightgbm as lgb  # imported here: the rest of the code must load on a computer without LightGBM

    label = np.searchsorted(BATCH_SIZES, table["teacher_size"])  # 1, 2, 4, 8 -> 0, 1, 2, 3
    return lgb.train(MODEL_SETTINGS, lgb.Dataset(table[FEATURES].to_numpy(), label, feature_name=FEATURES), trees)


def train(world, jobs, trees: int = TREES):
    """Train the model in two rounds on one period. Return (model, the table of both rounds)."""
    first = teacher_table(world, jobs)                                        # round 1: our rule runs
    second = teacher_table(world, jobs, ModelPolicy(fit(first, trees)))       # round 2: the model runs
    table = pd.concat([first, second], ignore_index=True)
    return fit(table, trees), table


def rule_size(table: pd.DataFrame) -> np.ndarray:
    """Return the batch size that our rule picks for each row: the lowest forecast cost, the larger size if equal."""
    cost = table[[f"cost_{k}" for k in BATCH_SIZES]].to_numpy()
    return np.array([BATCH_SIZES[cheapest_batch(row)] for row in cost])


def model_size(model, table: pd.DataFrame) -> np.ndarray:
    """Return the batch size that the model picks for each row."""
    chance = model.predict(table[FEATURES].to_numpy())
    possible = table[[f"cost_{k}" for k in BATCH_SIZES]].notna().to_numpy()
    return np.array(BATCH_SIZES)[np.where(possible, chance, -1.0).argmax(axis=1)]


def agreement(model, table: pd.DataFrame) -> dict:
    """Return how often the model and our rule pick the same batch size as the teacher, in percent."""
    teacher = table["teacher_size"].to_numpy()
    return {"decisions": len(table), "rule_pct": 100 * (rule_size(table) == teacher).mean(),
            "model_pct": 100 * (model_size(model, table) == teacher).mean()}


def importance(model) -> pd.Series:
    """Return the share of each fact in the gain of the model, in percent, the most important first."""
    gain = pd.Series(model.feature_importance("gain"), index=FEATURES)
    return (100 * gain / gain.sum()).sort_values(ascending=False)


def _number(value) -> float | None:
    """A number for JSON: a float, or None for a missing value (JSON has no NaN)."""
    value = float(value)
    return None if np.isnan(value) else value


def result(train_world, test_world, test_jobs, totals: pd.DataFrame, sizes: pd.DataFrame, same: dict, model) -> dict:
    """Return the numbers of one train-and-test run as a dict for data/batching.json (the app reads it)."""
    def period(world) -> dict:
        return {"first": world.hours[0].isoformat(), "last": world.hours[-1].isoformat(), "days": round(len(world.hours) / 24)}

    return {
        "made_at": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
        "grid_is_mock": bool(test_world.is_mock),
        "jobs_are_mock": True,  # the jobs of `make_jobs` are always invented
        "train": period(train_world),
        "test": period(test_world),
        "jobs": len(test_jobs),
        "servers": int(test_world.servers.sum()),
        "gpus_per_server": GPUS_PER_SERVER,
        "zones": list(test_world.zones),
        "carbon_eur_per_kg": float(test_world.carbon_eur_per_kg),
        "baseline": BASELINE_NAME, "rule": RULE_NAME, "model": MODEL_NAME, "hindsight": HINDSIGHT_NAME,
        "policies": {name: {column: _number(value) for column, value in row.items()} for name, row in totals.iterrows()},
        "batch_sizes": {name: {str(size): _number(share) for size, share in row.items()} for name, row in sizes.iterrows()},
        "agreement": {key: _number(value) for key, value in same.items()},
        "importance": {fact: _number(share) for fact, share in importance(model).head(8).items()},
    }


def load_policy() -> ModelPolicy:
    """Read the saved model and return it as a policy for `scheduler.simulate`."""
    import lightgbm as lgb

    if not MODEL_PATH.exists():
        raise SystemExit(f"No model at {MODEL_PATH}. Run `python -m src.batch_model` first.")
    return ModelPolicy(lgb.Booster(model_file=str(MODEL_PATH)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--train-days", type=int, default=None, help="days before the test days (default: all)")
    parser.add_argument("--test-days", type=int, default=TEST_DAYS)
    args = parser.parse_args()

    train_world = load_world(args.train_days, before_days=args.test_days)
    test_world = load_world(args.test_days)
    model, table = train(train_world, make_jobs(train_world.hours, TRAIN_SEED))
    MODEL_PATH.parent.mkdir(exist_ok=True)
    model.save_model(str(MODEL_PATH))
    print(f"Trained on {len(table):,} decisions from {train_world.hours[0]} to {train_world.hours[-1]}.")
    print(f"Model written to {MODEL_PATH}.")

    test_jobs = make_jobs(test_world.hours, TEST_SEED)
    policy = ModelPolicy(model)
    same = agreement(model, teacher_table(test_world, test_jobs, policy))
    print(f"\nTest days, {same['decisions']:,} decisions. The same batch size as the teacher: "
          f"our rule {same['rule_pct']:.1f} %, the model {same['model_pct']:.1f} %.")
    print("\nThe facts that the model uses most (share of the gain in percent):")
    print(importance(model).head(8).round(1).to_string())

    print()
    totals, sizes = compare(test_world, test_jobs, {**POLICIES, MODEL_NAME: {"policy": policy}})
    print_result(test_world, test_jobs, totals, sizes)
    rule, learned = totals.loc[RULE_NAME, "total_eur"], totals.loc[MODEL_NAME, "total_eur"]
    change = 100 * (learned / rule - 1)
    if learned < rule:
        print(f"\nRESULT: the model is cheaper than our rule by {-change:.2f} % on the test days.")
    else:
        print(f"\nRESULT: the model is NOT better than our rule on the test days ({change:+.2f} %). Use the rule.")

    BATCHING_PATH.write_text(json.dumps(result(train_world, test_world, test_jobs, totals, sizes, same, model), indent=1))
    print(f"\nThe numbers for the app: {BATCHING_PATH}. `python -m src.save_data` copies them to saved_data/.")


if __name__ == "__main__":
    main()
