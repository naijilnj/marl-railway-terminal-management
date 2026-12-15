# Research Study: Coordinated Multi-Agent Platform Allocation for Railway Terminals

**Document status:** Research proposal and evidence framing  
**Implementation:** Railway Terminal MARL  
**Station context:** MGR Chennai Central (MAS) simulation

## Abstract

This project studies whether decentralized, platform-level reinforcement learning
can coordinate train-to-platform allocation in a congested railway terminal when
actions compete for shared berths and approach-throat capacity. It combines a
parameter-shared policy, centralized coordination, and maximum-weight bipartite
matching in a reproducible simulation environment. The central research
question is not whether a learned policy can memorize one timetable; it is
whether coordination transfers across multiple traffic profiles and disruption
conditions.

> [!IMPORTANT]
> The environment, NTES-style telemetry, timetable generator, and G&SR
> predicates are research artifacts. They have not been validated against an
> operational railway or approved as safety-critical. Results must not be
> described as evidence of regulatory compliance or field readiness.

## Research Hypothesis

**H1:** In a fixed terminal layout, explicit coordination of feasible
platform-level actions will reduce waiting and conflict relative to independent
dispatch under unseen traffic and disruption scenarios.

**H2:** Maximum-weight bipartite matching will provide a strong optimization
baseline because it resolves the train-platform assignment jointly rather than
through sequential or lowest-ID claim resolution.

**H3:** Parameter-shared PPO and MAPPO will generalize better than
independent local policies when platform observations and shared terminal
pressure vary across held-out scenario seeds.

**H4:** Action masking and platform/approach-feasibility constraints will
reduce invalid allocations and improve sample efficiency relative to an
otherwise equivalent model without masking.

These hypotheses are testable, but they remain unconfirmed until independent
multiseed experiments, ablations, and significance analyses are run and
reproduced.

## Primary Contribution

The project contributes an integrated research platform rather than a claim of
deployment readiness:

1. **A fixed-agent MARL formulation.** Seventeen platform agents provide local
   observations while a shared policy or independent actors control claims.
2. **A closed-loop allocation environment.** The PettingZoo environment models
   platform lengths, electrification, sections, dwell, turnaround, closures,
   queues, approach groups, allocation conflicts, and train dispositions.
3. **Multiple coordination modes.** Lowest-ID, seeded-random, coordinated claim,
   and maximum-weight matching resolvers enable controlled ablations.
4. **True architecture separation.** Centralized PPO, independent local PPO,
   and a MAPPO-style actor/central-critic implementation are represented
   explicitly instead of being inferred from a shared-action wrapper.
5. **A common held-out benchmark.** Heuristics and learned policies are evaluated
   on identical traffic profiles and scenario seeds.
6. **Reproducibility outputs.** Runs record Git state, dependencies, hardware,
   scenario definitions, seeds, hyperparameters, checkpoints, convergence logs,
   and evaluation results.
7. **Research safeguards.** NTES-style feeds and rule predicates are labeled
   separately from authoritative operational data and safety systems.

## Research Questions

- How does joint matching compare with FCFS, priority-first, best-fit,
  shortest-dwell, and centralized MARL policies?
- Does MAPPO outperform independent PPO and centralized PPO in moderate,
  congested, disrupted, and extreme traffic profiles?
- Which coordination rule provides the strongest robustness-to-computation
  trade-off?
- What effect does action masking have on invalid actions and convergence?
- How sensitive are outcomes to training seed, test profile, and disruption
  realization?
- Which environment state features explain the largest differences in waiting,
  completion, and conflicts?

## Experimental Method

### Training and testing separation

Training and test scenarios use separate seeds. The default multiseed protocol
uses 40 distinct training seeds, 10 validation seeds, and 10 test seeds for six traffic
profiles. The protocol supports 30–50 training seeds. The held-out unit is a complete scenario profile plus evaluation seed;
it is not a random split of individual timesteps.

### Algorithms

- FCFS
- Priority-first
- Greedy best-fit
- Shortest-dwell
- Maximum-weight bipartite matching
- Centralized shared-parameter PPO
- Independent local PPO
- MAPPO with parameter-shared actors and a centralized critic

### Primary outcomes

- Average and maximum train waiting time
- Train service completion
- Invalid actions
- Allocation and approach conflicts
- Platform utilization
- Priority compliance
- Convergence and wall-clock/computation time
- Regret relative to matching
- Infeasible action rate
- Throughput and service completion
- Delay in ticks and minutes
- Platform-allocation fairness
- Time-to-convergence across episodes

### Statistical reporting

Candidate policies are paired with matching on the same profile and scenario
seed. Analysis includes:

- Bootstrap 95% confidence intervals
- Paired t-test where assumptions are adequate
- Wilcoxon signed-rank tests for nonparametric paired observations
- Holm-adjusted p-values
- Cohen's dz effect sizes
- Convergence summaries across training seeds

The paired test and effect size do not replace confidence intervals or direct
inspection of result distributions.

## Ablations

The integrated ablation protocol covers:

- Lowest-ID versus random versus coordinated claim resolution
- Matching as a separate controller without MARL actions
- Centralized PPO with and without coordination
- Independent local PPO versus parameter-shared PPO
- Centralized-PPO/MAPPO valid-action masking
- Normal versus disrupted platform and arrival conditions

Additional manuscript ablations should include reward terms, observation
features, policy capacity, rollout length, batch size, and approach-throat
modeling.

## Reproducibility

Run:

```bash
python -m railway_terminal_marl.training.experiments \
  --scenario moderate_traffic \
  --seeds 11 22 33 44 55 \
  --test-episodes 15 \
  --timesteps 50000 \
  --include-other-architectures
```

Each run stores `experiment_config.json`, `reproducibility.json`,
per-seed checkpoints, metadata, scenarios, convergence logs, evaluation JSON,
CSV summaries, and plots. The manifest identifies the source revision, dirty
worktree state, dependencies, hardware, seeds, hyperparameters, test separation,
and algorithm configuration.

## Scope and Limitations

- The project is a policy and scheduling research platform, not a validated
  digital twin of MGR Chennai Central.
- Synthetic profiles and scenario generators do not establish real-station
  external validity.
- NTES-style live and historical data are not independently certified delay
  sources.
- The G&SR-style predicates are simplified research logic, not authoritative
  station-working rules or interlocking logic.
- The present environment does not replace route-relay interlocking, signaling
  safety cases, human authorization, or railway-specific fail-safe design.
- A successful result would support a reproducible research claim only; it
  would not authorize deployment.
- Bundled MAS timetable and delay workbooks are candidate public/historical
  inputs, not independently verified authoritative records. The external
  validation report checks archive readability, workbook schema, identifiers,
  time ranges, source/destination coverage, and source hashes. It does not
  establish operational accuracy.

## Suitable Publication Claims

Appropriate claims after reproducible evidence include:

- "We implemented a reproducible allocation benchmark for a terminal-MARL
  environment."
- "Under the held-out synthetic profiles, matching and coordination produced
  statistically characterized differences."
- "The ablation identified the contribution of masking and coordination."
- "Performance and uncertainty were sensitive to training seed and disruption."

Claims should remain limited until external validation, stronger baselines,
larger seed sets, and independent reruns are available.

## Manuscript Preparation Checklist

- [ ] Fixed research question and preregistered primary outcome
- [ ] Complete environment and baseline descriptions
- [ ] Exact hyperparameters and compute environment
- [ ] Ablation and sensitivity analyses
- [ ] Statistical significance and effect sizes
- [ ] Convergence and sample-efficiency plots
- [ ] Held-out test tables
- [ ] Repeated implementation reruns
- [ ] Independent code review
- [ ] External timetable or railway-operations validation
- [ ] Regulatory and safety-limitations section
- [ ] Reproducibility archive and artifact license

## Related Files

- [Implementation README](README.md)
- [Architecture Audit](PROJECT_ARCHITECTURE_AUDIT.md)
- [Experiment Runner](railway_terminal_marl/training/experiments.py)
- [Statistical and Ablation Analysis](railway_terminal_marl/training/research_analysis.py)
- [Reproducibility Metadata](railway_terminal_marl/training/train.py)
- [Environment](railway_terminal_marl/env/terminal_env.py)
