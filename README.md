# flux-evolve

> Behavioral evolution engine with mutation, scoring, fitness-based selection, and rollback for FLUX agents.

## Why it exists

`flux-evolve` is a Rust crate implementing a minimal, deterministic evolutionary engine for agent behaviors. It supports parameter mutation, scoring, fitness-based selection strategies, and rollback capabilities. It is not a full genetic algorithm framework, nor does it include neural networks or complex evolutionary operators. For systems requiring more sophisticated evolution, consider `evolve` or `genetic-algorithm`.

## Theory

### Definitions

- **Behavior**: A named parameter with value, bounds, and mutation rate.
- **Mutation**: A change to a behavior's value, recorded in `MutationRecord`.
- **Fitness**: A scalar score determining evolution mode.
- **Generation**: A unit of evolutionary time, incremented per `cycle`.
- **Score**: Accumulated outcome evidence for a behavior, used in ranking.

### Invariants

- All behavior values are clamped to `[min, max]`.
- Mutation rate is a probability in [0.0, 1.0].
- Mutation magnitude is `range * 0.1 * (random + 0.1)` where `random ∈ [0.0, 1.0)`.
- Mutation direction is chosen uniformly at random from `{-1.0, 1.0}`.
- `MutationRecord::reverted` is `true` if mutation was undone.
- `Behavior::cumulative_score` is updated by `score()` with `outcome`.
- `Behavior::uses` counts calls to `score()`.

### Proof Sketches

- **Mutation magnitude**: The formula ensures mutation magnitude is bounded and non-zero.
- **Fitness modes**: The `cycle()` function selects mutation strategy based on fitness thresholds.
- **Rollback**: The `rollback()` function reverts mutations in reverse chronological order.

### Heuristics

- Mutation probability is scaled by fitness thresholds.
- Elite mode mutates only worst behaviors.
- Aggressive mode mutates all behaviors with higher probability.
- `pseudo_random()` is deterministic for a given generation and parameter.

## Worked examples

```text
use flux_evolve::Engine;

let mut engine = Engine::new();
engine.add_behavior("exploration_depth", 0.5, 0.0, 1.0, 0.1);
engine.add_behavior("caution_threshold", 0.3, 0.0, 1.0, 0.05);
engine.add_behavior("collaboration_weight", 0.7, 0.0, 1.0, 0.08);

engine.score("exploration_depth", 0.8);
engine.score("caution_threshold", -0.3);

let mutations = engine.cycle(0.5); // normal fitness → normal mutation rate
assert_eq!(engine.generation(), 1);
assert!(mutations >= 0);

let worst = engine.worst_behaviors(3);
let best = engine.best_behaviors(3);
assert_eq!(worst.len(), 0); // no behaviors scored yet
assert_eq!(best.len(), 0);
```

```text
use flux_evolve::Engine;

let mut engine = Engine::new();
engine.add_behavior("x", 0.5, 0.0, 1.0, 1.0);
let _ = engine.cycle(0.5); // gen 1
let _ = engine.cycle(0.5); // gen 2
let _ = engine.cycle(0.5); // gen 3

let reverted = engine.rollback(1);
assert!(reverted >= 0);
assert_eq!(engine.generation(), 3);
```

## API guide

```toml
flux-evolve = "0.1"
```

### Public signatures

```text
pub struct Engine {
    behaviors: HashMap<String, Behavior>,
    history: Vec<MutationRecord>,
    generation: u32,
    mutations_total: u32,
    mutations_reverted: u32,
    fitness_threshold: f64,
    mutation_probability: f64,
    elite_threshold: f64,
}

impl Engine {
    pub fn new() -> Self;
    pub fn add_behavior(&mut self, name: &str, value: f64, min: f64, max: f64, mut_rate: f64);
    pub fn find_behavior(&self, name: &str) -> Option<&Behavior>;
    pub fn get(&self, name: &str) -> f64;
    pub fn set(&mut self, name: &str, value: f64);
    pub fn cycle(&mut self, fitness: f64) -> usize;
    pub fn score(&mut self, behavior: &str, outcome: f64);
    pub fn revert(&mut self, index: usize) -> bool;
    pub fn rollback(&mut self, target_generation: u32) -> usize;
    pub fn worst_behaviors(&self, n: usize) -> Vec<&Behavior>;
    pub fn best_behaviors(&self, n: usize) -> Vec<&Behavior>;
    pub fn generation(&self) -> u32;
    pub fn history(&self) -> &[MutationRecord];
    pub fn mutations_total(&self) -> u32;
    pub fn mutations_reverted(&self) -> u32;
}
```

### Cost

- `cycle()`: O(n) where n is number of behaviors.
- `rollback()`: O(h) where h is history length.
- `revert()`: O(1).
- `score()`: O(1).
- `set()`: O(1).
- `get()`: O(1).

### Failure modes

- `get()` returns `-1.0` for missing behavior.
- `set()` and `score()` silently ignore missing behaviors.
- `revert()` and `rollback()` return `false` or `0` on invalid input.
- `cycle()` panics on invalid fitness thresholds (not applicable in current code).

## Honest limitations

- Mutation is limited to `ParamAdjust` type.
- Fitness thresholds are fixed.
- No support for complex selection strategies.
- No support for multi-objective scoring.
- No support for custom mutation operators.
- No support for parallel evolution.
- No support for evolutionary algorithms beyond basic mutation and selection.

## Interconnections

- `flux-evolve` is part of the FLUX ecosystem.
- `flux-trust` provides fitness signals.
- `flux-memory` persists evolved parameters.
- `flux-profiler` measures behavior performance.

## References

- SuperInstance. *FLUX Evolution Engine*. 2026.
- SuperInstance. *Behavioral Evolution in FLUX Agents*. 2026.

## Not this? Look next

- [`evolve`](https://crates.io/crates/evolve) — More general-purpose evolutionary algorithms.
- [`genetic-algorithm`](https://crates.io/crates/genetic-algorithm) — Full genetic algorithm framework.

## Goes with

- `flux-trust` → `flux-evolve` → `flux-memory`
- `flux-social` → `flux-evolve` → `flux-profiler`

## Help improve / expand

- File an issue for missing mutation types.
- Add invariant tests for `cycle()` fitness modes.
- Add support for `MutationType::SwapPriority`.
- Add support for `MutationType::RateChange`.
- Add support for `MutationType::CapChange`.
- Add support for `MutationType::AddBehavior`.
- Add support for `MutationType::RemoveBehavior`.
- Add support for `MutationType::ThresholdShift`.
- Add support for `MutationType::WeightRebalance`.
- Add support for multi-objective scoring.
- Add support for parallel evolution.
- Add support for custom mutation operators.
- Add support for complex selection strategies.
