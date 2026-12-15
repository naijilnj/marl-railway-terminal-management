import os
import sys
import unittest

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from env import Platform, RailwayTerminusEnv, ScenarioConfig, TrainSpec, traffic_scenario
from env.allocation import maximum_weight_matching
from training.evaluation import evaluate_episode
from training.research_analysis import (
    ablation_summary,
    bootstrap_ci,
    cohens_d_paired,
    paired_statistical_tests,
)
from training.train import reproducibility_manifest
from env.live_ntes_adapter import LiveNTESAdapter
from training.benchmark_protocol import (
    ABLATION_VARIANTS,
    STRONG_OPTIMIZATION_BASELINES,
    default_benchmark_protocol,
)
from training.external_validation import validate_mas_source
from training.research_analysis import convergence_summary, regret_and_coverage


def scenario(platforms, trains, horizon=12, max_queue=8, name="test"):
    return ScenarioConfig(
        horizon=horizon,
        max_queue=max_queue,
        platforms=platforms,
        trains=trains,
        name=name,
    )


def train(train_id, arrival=0, category="Express", dwell=1, priority=0):
    return TrainSpec(
        id=train_id,
        scheduled_arrival=arrival,
        dwell_time=dwell,
        length_class="short",
        electrified_required=False,
        priority=priority,
        category=category,
    )


class EnvironmentTests(unittest.TestCase):
    def test_turnaround_buffer_blocks_reuse_until_ready_time(self):
        platform = Platform(
            id=0, length_class="long", electrified=True, turnaround_buffer=2
        )
        env = RailwayTerminusEnv(
            scenario([platform], [train(0), train(1, arrival=1)], horizon=8)
        )
        env.reset(seed=11)

        env.step({"platform_0": 0})
        self.assertEqual(env.platform_ready_at["platform_0"], 3)
        env.step({"platform_0": 0})
        env.step({"platform_0": 0})
        self.assertEqual(env.trains_served, 1)
        env.step({"platform_0": 0})
        self.assertEqual(env.trains_served, 2)

    def test_queue_overflow_records_diversion_instead_of_dropping_train(self):
        platform = Platform(id=0, length_class="long", electrified=True)
        env = RailwayTerminusEnv(
            scenario([platform], [train(0), train(1), train(2)], max_queue=1)
        )
        env.reset(seed=3)

        self.assertEqual(len(env.queue), 1)
        self.assertEqual(env.train_states, {0: "waiting", 1: "diverted", 2: "diverted"})
        self.assertEqual(sum(event["type"] == "diverted" for event in env.events), 2)

    def test_closed_platform_cannot_allocate(self):
        platform = Platform(
            id=0,
            length_class="long",
            electrified=True,
            closure_intervals=[(0, 2)],
        )
        env = RailwayTerminusEnv(scenario([platform], [train(0)], horizon=6))
        env.reset()

        env.step({"platform_0": 0})
        self.assertEqual(env.trains_served, 0)
        env.step({"platform_0": 0})
        self.assertEqual(env.trains_served, 0)
        env.step({"platform_0": 0})
        self.assertEqual(env.trains_served, 1)

    def test_matching_respects_categories_and_approach_capacity(self):
        platforms = [
            Platform(
                id=0, length_class="long", electrified=True,
                compatible_categories=["Express"], approach_group="shared",
            ),
            Platform(
                id=1, length_class="long", electrified=True,
                compatible_categories=["Express"], approach_group="shared",
            ),
        ]
        env = RailwayTerminusEnv(
            scenario(platforms, [train(0), train(1)], horizon=5),
            coordination="matching",
        )
        env.reset()

        env.step({"platform_0": 2, "platform_1": 2})
        allocations = [event for event in env.events if event["type"] == "allocate"]
        self.assertEqual(len(allocations), 1)
        self.assertEqual(len({event["train"] for event in allocations}), 1)

    def test_negative_action_is_counted_and_does_not_claim_last_train(self):
        platform = Platform(id=0, length_class="long", electrified=True)
        env = RailwayTerminusEnv(scenario([platform], [train(0)]))
        env.reset()

        env.step({"platform_0": -1})
        self.assertEqual(env.invalid_empty_actions, 1)
        self.assertEqual(env.trains_served, 0)
        self.assertEqual(env.train_states[0], "waiting")

    def test_lowest_id_and_seeded_random_conflict_resolution(self):
        platforms = [
            Platform(id=0, length_class="long", electrified=True, approach_group="a"),
            Platform(id=1, length_class="long", electrified=True, approach_group="b"),
        ]
        baseline = RailwayTerminusEnv(
            scenario(platforms, [train(0)]), coordination="lowest_id"
        )
        baseline.reset(seed=7)
        baseline.step({"platform_0": 0, "platform_1": 0})
        self.assertEqual(
            next(event["platform"] for event in baseline.events if event["type"] == "allocate"),
            0,
        )

        winners = []
        for _ in range(2):
            randomized = RailwayTerminusEnv(
                scenario(platforms, [train(0)]), coordination="random"
            )
            randomized.reset(seed=23)
            randomized.step({"platform_0": 0, "platform_1": 0})
            winners.append(
                next(event["platform"] for event in randomized.events if event["type"] == "allocate")
            )
        self.assertEqual(winners[0], winners[1])

    def test_matching_finds_global_maximum_not_greedy_first_edge(self):
        weights = [
            [10.0, 9.0],
            [9.0, 0.0],
        ]
        self.assertEqual(set(maximum_weight_matching(weights)), {(0, 1), (1, 0)})

    def test_traffic_profiles_are_reproducible_and_contain_disruptions(self):
        first = traffic_scenario("platform_disruption", seed=41)
        second = traffic_scenario("platform_disruption", seed=41)
        self.assertEqual(first.trains, second.trains)
        self.assertEqual(
            [platform.closure_intervals for platform in first.platforms],
            [platform.closure_intervals for platform in second.platforms],
        )
        self.assertTrue(any(platform.closure_intervals for platform in first.platforms))
        self.assertTrue(any(train.unexpected for train in first.trains))
        self.assertGreaterEqual(first.horizon, first.arrival_horizon)

    def test_low_traffic_baseline_can_dispatch_last_scheduled_arrival(self):
        test_scenario = traffic_scenario("low_traffic", seed=10001)
        metrics = evaluate_episode(
            test_scenario, "fcfs", evaluation_seed=10001
        )
        self.assertEqual(metrics["trains_served"], len(test_scenario.trains))
        self.assertEqual(metrics["stranded_trains"], 0)

    def test_shortest_dwell_baseline_is_available_and_complete(self):
        test_scenario = traffic_scenario("low_traffic", seed=10002)
        metrics = evaluate_episode(
            test_scenario, "shortest_dwell", evaluation_seed=10002
        )
        self.assertGreater(metrics["trains_served"], 0)
        self.assertEqual(metrics["trains_served"], len(test_scenario.trains))

    def test_research_statistics_produce_paired_effect_and_ablation_output(self):
        rows = []
        for evaluation_seed in (1, 2, 3):
            rows.extend([
                {
                    "algorithm": "matching",
                    "coordination": "matching",
                    "test_profile": "low_traffic",
                    "evaluation_seed": evaluation_seed,
                    "training_seed": None,
                    "avg_wait": 1.0,
                },
                {
                    "algorithm": "fcfs",
                    "coordination": "lowest_id",
                    "test_profile": "low_traffic",
                    "evaluation_seed": evaluation_seed,
                    "training_seed": None,
                    "avg_wait": 2.0,
                },
            ])
        ci_low, ci_high = bootstrap_ci([1.0, 2.0, 3.0], resamples=500)
        self.assertLess(ci_low, ci_high)
        self.assertEqual(cohens_d_paired([1.0, 1.0], [2.0, 2.0]), 0.0)

        tests = paired_statistical_tests(rows)
        self.assertTrue(tests)
        self.assertIn("holm_adjusted_p_value", tests[0])

        ablations = ablation_summary([
            {
                "algorithm": "centralized_ppo",
                "coordination": "lowest_id",
                "test_profile": "low_traffic",
                "avg_wait": 2.0,
            },
            {
                "algorithm": "matching",
                "coordination": "matching",
                "test_profile": "low_traffic",
                "avg_wait": 1.0,
            },
        ])
        self.assertEqual(len(ablations), 2)

    def test_reproducibility_manifest_records_complete_provenance(self):
        manifest = reproducibility_manifest(
            training_scenario="moderate_traffic",
            training_seeds=(11, 22),
            test_seeds=(1000001, 1000002),
            test_profiles=("low_traffic", "moderate_traffic"),
            total_timesteps=50000,
            coordination="lowest_id",
            device="cpu",
            include_other_architectures=True,
            independent_timesteps=5000,
        )
        self.assertEqual(manifest["training"]["seeds"], [11, 22])
        self.assertEqual(manifest["evaluation"]["test_seeds"], [1000001, 1000002])
        self.assertIn("learning_rate", manifest["training"]["centralized_ppo_hyperparameters"])
        self.assertIn("software_versions", manifest)
        self.assertIn("hardware", manifest)

    def test_ntes_status_exposes_source_reliability_and_no_partial_api_key(self):
        adapter = LiveNTESAdapter(api_key="")
        status = adapter.get_telemetry_status()
        self.assertFalse(status["has_api_key"])
        self.assertNotIn("masked_key", status)
        self.assertIn("reliability", status)
        self.assertFalse(status["reliability"]["live_feed_validated"])
        self.assertFalse(status["reliability"]["operational_use_approved"])

    def test_research_statement_is_present_and_linked_by_platform(self):
        workspace = os.path.dirname(_ROOT)
        research_path = os.path.join(workspace, "RESEARCH.md")
        platform_page = os.path.join(_ROOT, "viz", "research.html")
        readme_path = os.path.join(workspace, "README.md")
        app_path = os.path.join(_ROOT, "server", "app.py")

        self.assertTrue(os.path.isfile(research_path))
        self.assertTrue(os.path.isfile(platform_page))
        with open(readme_path, encoding="utf-8") as file:
            self.assertIn("RESEARCH.md", file.read())
        with open(app_path, encoding="utf-8") as file:
            app_source = file.read()
            self.assertIn('href="/research"', app_source)
            self.assertIn('@app.get("/research"', app_source)

    def test_benchmark_protocol_separates_training_validation_test_seeds(self):
        protocol = default_benchmark_protocol()
        protocol.validate()
        manifest = protocol.as_dict()
        self.assertGreaterEqual(len(manifest["training_seeds"]), 30)
        self.assertLessEqual(len(manifest["training_seeds"]), 50)
        self.assertTrue(set(manifest["training_seeds"]).isdisjoint(manifest["validation_seeds"]))
        self.assertTrue(set(manifest["validation_seeds"]).isdisjoint(manifest["test_seeds"]))
        self.assertTrue(set(manifest["training_seeds"]).isdisjoint(manifest["test_seeds"]))
        self.assertIn("no_action_masks", ABLATION_VARIANTS)
        self.assertIn("platform_only_state", ABLATION_VARIANTS)
        self.assertIn("throughput_reward", ABLATION_VARIANTS)

    def test_environment_supports_mask_disruption_state_and_reward_ablations(self):
        base = traffic_scenario("platform_disruption", seed=101)
        env = RailwayTerminusEnv(
            scenario=base,
            seed=101,
            action_masks=False,
            ignore_disruptions=True,
            observation_variant="platform_only",
            reward_mode="queue_wait",
        )
        env.reset(seed=101)
        self.assertEqual(len(env.valid_action_mask("platform_0")), env.max_queue + 1)
        self.assertTrue(all(env.valid_action_mask("platform_0")))
        self.assertEqual(env.observation_variant, "platform_only")
        self.assertTrue(all(not platform.closure_intervals for platform in env.scenario.platforms))
        self.assertTrue(all(not train.cancelled and not train.unexpected for train in env.scenario.trains))

    def test_strong_optimization_baselines_are_registered(self):
        self.assertIn("lookahead_matching", STRONG_OPTIMIZATION_BASELINES)
        self.assertIn("milp_assignment", STRONG_OPTIMIZATION_BASELINES)
        test_scenario = traffic_scenario("low_traffic", seed=10003)
        lookahead = evaluate_episode(
            test_scenario, "lookahead_matching", evaluation_seed=10003
        )
        milp = evaluate_episode(
            test_scenario, "milp_assignment", evaluation_seed=10003
        )
        self.assertGreater(lookahead["trains_served"], 0)
        self.assertGreater(milp["trains_served"], 0)

    def test_episode_metrics_include_operational_and_fairness_outputs(self):
        test_scenario = traffic_scenario("low_traffic", seed=10004)
        metrics = evaluate_episode(
            test_scenario, "fcfs", evaluation_seed=10004
        )
        for key in (
            "throughput",
            "completion_percentage",
            "delay_minutes",
            "infeasible_action_rate",
            "fairness_index",
        ):
            self.assertIn(key, metrics)
        self.assertGreaterEqual(metrics["fairness_index"], 0.0)
        self.assertLessEqual(metrics["fairness_index"], 1.0)
        self.assertGreaterEqual(metrics["throughput"], 0.0)

    def test_external_mas_data_validation_is_integrated_and_explicit(self):
        validation = validate_mas_source()
        self.assertIn("source_claim", validation)
        self.assertIn("operational_validation", validation)
        self.assertFalse(validation["operational_validation"])
        self.assertIn("timetable", validation)
        self.assertIn("delays", validation)
        check_names = {check["check"] for check in validation["checks"]}
        self.assertIn("mas_platform_layout", check_names)
        self.assertIn("mas_main_suburban_separation", check_names)

    def test_regret_and_convergence_analysis_outputs_are_available(self):
        rows = [
            {
                "algorithm": "matching",
                "coordination": "matching",
                "evaluation_split": "test",
                "test_profile": "low_traffic",
                "evaluation_seed": 1,
                "avg_wait": 1.0,
            },
            {
                "algorithm": "fcfs",
                "coordination": "lowest_id",
                "evaluation_split": "test",
                "test_profile": "low_traffic",
                "evaluation_seed": 1,
                "avg_wait": 2.0,
            },
        ]
        regret = regret_and_coverage(rows)
        self.assertTrue(regret)
        self.assertGreater(regret[0]["regret_avg_wait_mean"], 0.0)


if __name__ == "__main__":
    unittest.main()
