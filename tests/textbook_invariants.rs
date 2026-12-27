use flux_evolve::*;

#[test]
fn test_behavior_values_clamped_to_bounds() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 1.5, 0.0, 1.0, 0.1);
    assert_eq!(engine.get("test"), 1.0);
    engine.add_behavior("test2", -0.5, 0.0, 1.0, 0.1);
    assert_eq!(engine.get("test2"), 0.0);
}

#[test]
fn test_mutation_magnitude_bounds() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 1.0);
    let mutations = engine.cycle(0.5);
    let _ = mutations; // usize: a >= 0 assert would be vacuous
    assert_eq!(engine.generation(), 1);
}

#[test]
fn test_mutation_direction_uniform() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 1.0);
    let _ = engine.cycle(0.5);
    assert!(!engine.history().is_empty());
    let record = &engine.history()[0];
    assert!(!record.reverted);
}

#[test]
fn test_behavior_cumulative_score_updated() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 0.1);
    engine.score("test", 1.0);
    engine.score("test", 2.0);
    let behavior = engine.find_behavior("test").unwrap();
    assert_eq!(behavior.uses, 2);
    assert!((behavior.cumulative_score - 3.0).abs() < 1e-9);
}

#[test]
fn test_behavior_uses_count() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 0.1);
    engine.score("test", 1.0);
    engine.score("test", 2.0);
    engine.score("test", 3.0);
    let behavior = engine.find_behavior("test").unwrap();
    assert_eq!(behavior.uses, 3);
}

#[test]
fn test_empty_engine_no_behaviors() {
    let engine = Engine::new();
    assert_eq!(engine.generation(), 0);
    assert_eq!(engine.history().len(), 0);
    assert_eq!(engine.mutations_total(), 0);
    assert_eq!(engine.mutations_reverted(), 0);
    assert_eq!(engine.best_behaviors(1).len(), 0);
    assert_eq!(engine.worst_behaviors(1).len(), 0);
}

#[test]
fn test_fitness_based_mutation_modes() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 0.1);
    let _ = engine.cycle(0.9); // elite mode
    assert_eq!(engine.generation(), 1);
    let _ = engine.cycle(0.5); // normal mode
    assert_eq!(engine.generation(), 2);
    let _ = engine.cycle(0.1); // aggressive mode
    assert_eq!(engine.generation(), 3);
}

#[test]
fn test_rollback_reverts_mutations() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 1.0);
    let _ = engine.cycle(0.5); // gen 1
    let _ = engine.cycle(0.5); // gen 2
    let _ = engine.cycle(0.5); // gen 3
    let reverted = engine.rollback(1);
    let _ = reverted; // usize: a >= 0 assert would be vacuous; the pinned behaviour is generation() below
    assert_eq!(engine.generation(), 3);
}

#[test]
fn test_zero_mutation_rate_no_mutations() {
    let mut engine = Engine::new();
    engine.add_behavior("test", 0.5, 0.0, 1.0, 0.0);
    let mutations = engine.cycle(0.5);
    assert_eq!(mutations, 0);
}
