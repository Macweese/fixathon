import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from src import scheduler as S
from src.contracts import load_sites
from src.forecast import backtest
from src.mock import make_mock_grid

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def trained():
    """A model trained on MOCK grid data and a few invented jobs. It is small, so the test is fast."""
    pytest.importorskip("lightgbm")
    from src.batch_model import ModelPolicy, train

    grid = make_mock_grid(days=30)
    world = S.build_world(grid, backtest(grid, days=6), load_sites())
    jobs = S.make_jobs(world.hours, seed=1, small_per_hour=10, large_per_hour=1)
    model, table = train(world, jobs, trees=10)
    return world, jobs, ModelPolicy(model), table


def test_the_world_from_mock_data_is_marked_as_mock(trained):
    world, jobs, _, _ = trained
    assert world.is_mock and jobs["is_mock"].all()
    assert world.servers.sum() > 0 and world.cost.shape == world.seen_cost.shape


def test_the_training_table_has_the_facts_and_the_size_of_the_teacher(trained):
    _, _, _, table = trained
    assert list(table.columns) == [*S.FEATURES, "teacher_size"]
    assert table["teacher_size"].isin(S.BATCH_SIZES).all() and len(table) > 200
    assert (table["slack"] >= 0).all() and table["cost_1"].notna().all()  # a batch of 1 is always possible here


def test_the_model_never_picks_a_size_that_is_not_possible(trained):
    _, _, policy, table = trained
    facts = table[S.FEATURES].to_numpy()[0]
    for possible in ([1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0]):
        cost = np.where(possible, 1.0, np.nan)
        assert possible[policy(cost, facts)] == 1


def test_the_scheduler_with_the_model_keeps_every_deadline(trained):
    world, jobs, policy, _ = trained
    table, hourly = S.simulate(world, jobs, policy=policy)
    ran = table[table["status"] == "done"]
    assert len(ran) > 0.9 * len(jobs)
    assert not table["late"].any() and (ran["end"] <= ran["deadline"]).all()
    assert (ran["unit_gpus"] <= 8).all() and hourly["is_mock"].all()


def test_the_rule_size_is_the_cheapest_size_and_the_agreement_is_a_percentage(trained):
    from src.batch_model import agreement, rule_size

    _, _, policy, table = trained
    costs = table[[f"cost_{k}" for k in S.BATCH_SIZES]].to_numpy()
    picked = np.searchsorted(S.BATCH_SIZES, rule_size(table))
    assert np.allclose(costs[np.arange(len(table)), picked], np.nanmin(costs, axis=1))
    same = agreement(policy.model, table)
    assert 0 <= same["rule_pct"] <= 100 and 0 <= same["model_pct"] <= 100


def test_the_scheduler_loads_without_lightgbm():
    """Only the function that trains or reads a model imports LightGBM (see tests/test_forecast.py)."""
    code = "import sys; sys.modules['lightgbm'] = None; import src.scheduler, src.cluster, src.batch_model"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_the_result_for_the_app_is_json_and_names_its_policies(trained):
    import json

    from src.batch_model import BASELINE_NAME, HINDSIGHT_NAME, MODEL_NAME, RULE_NAME, agreement, result

    world, jobs, policy, table = trained
    policies = {**S.POLICIES, MODEL_NAME: {"policy": policy}}
    totals, sizes = S.compare(world, jobs, policies)
    found = json.loads(json.dumps(result(world, world, jobs, totals, sizes, agreement(policy.model, table), policy.model)))
    assert found["grid_is_mock"] and found["jobs_are_mock"]
    assert {BASELINE_NAME, RULE_NAME, MODEL_NAME, HINDSIGHT_NAME} <= set(found["policies"])
    assert found["policies"][RULE_NAME]["total_eur"] == totals.loc[RULE_NAME, "total_eur"]
    assert set(found["batch_sizes"][RULE_NAME]) == {str(size) for size in range(1, 9)}
    assert 0 < len(found["importance"]) <= 8 and found["jobs"] == len(jobs)
