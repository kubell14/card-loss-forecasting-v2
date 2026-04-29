"""
rebalancer.py — Transition-aware training sample selection.

The core problem with credit risk class imbalance isn't that there aren't enough
charge-off ACCOUNTS — it's that there aren't enough TRANSITION TIMESTEPS.

An account that's been charged-off for 50 months generates 50 timesteps of
CO→CO targets. The model already knows that. What it needs to learn is:
  - Current → Early Delinquent (onset of distress)
  - Early Delinquent → Delinquent (progression)  
  - Delinquent → Charged-off (loss realization)
  - Delinquent → Current (recovery)

These transitions happen at specific points in an account's history.
A sample is maximally informative when its 12-month target window
CONTAINS one or more of these transition points.

Strategy:
  1. Score each sample by how many state transitions its target window contains
  2. Heavily oversample transition-rich samples
  3. Downsample steady-state samples (Current→Current×12)
  4. Keep total sample count manageable
"""

import numpy as np
from collections import defaultdict


def rebalance_samples(samples, target_distribution=None, random_state=42):
    """
    Select training samples prioritizing those with state transitions.
    
    Classifies each sample into:
      - "transition": target window contains at least one state change
      - "steady_current": all valid targets are Current (0)
      - "steady_other": all valid targets are the same non-Current state
    
    Then builds the training set with ~50% transition samples and ~50% steady,
    ensuring the model sees plenty of transition signal every batch.
    
    Args:
        samples: list of sample dicts from sequence generation
        target_distribution: not used (kept for API compat), sampling is transition-based
        random_state: for reproducibility
    
    Returns:
        rebalanced_samples, original_distribution, rebalanced_distribution
    """
    rng = np.random.RandomState(random_state)
    
    # Classify each sample by transition content
    transition_samples = []      # contain at least one state change
    steady_current_samples = []  # all targets are Current
    steady_other_samples = []    # all targets are same non-Current state
    
    transition_counts = defaultdict(int)  # count specific transition types
    
    for i, s in enumerate(samples):
        targets = s['targets']
        mask = s['mask']
        valid_targets = targets[mask == 1]
        
        if len(valid_targets) < 2:
            steady_current_samples.append(i)
            continue
        
        # Count transitions within the target window
        n_transitions = 0
        for t in range(1, len(valid_targets)):
            if valid_targets[t] != valid_targets[t - 1]:
                n_transitions += 1
                # Track transition type
                from_state = int(valid_targets[t - 1])
                to_state = int(valid_targets[t])
                if from_state < 4 and to_state < 4:
                    transition_counts[(from_state, to_state)] += 1
        
        # Also check if initial_state differs from first target
        initial = s.get('initial_state', None)
        if initial is not None and len(valid_targets) > 0:
            if int(initial) != int(valid_targets[0]) and int(initial) < 4:
                n_transitions += 1
                transition_counts[(int(initial), int(valid_targets[0]))] += 1
        
        if n_transitions > 0:
            transition_samples.append((i, n_transitions))
        elif len(valid_targets) > 0 and valid_targets[0] == 0:
            steady_current_samples.append(i)
        else:
            steady_other_samples.append(i)
    
    # Print analysis
    stage_names = ['Current', 'Early DQ', 'Delinq', 'CO']
    print(f"Sample classification:")
    print(f"  Transition samples: {len(transition_samples):,} (contain state changes)")
    print(f"  Steady Current:     {len(steady_current_samples):,} (all targets = Current)")
    print(f"  Steady other:       {len(steady_other_samples):,} (all targets = same non-Current)")
    
    if transition_counts:
        print(f"\nTransition types found:")
        for (fr, to), count in sorted(transition_counts.items(), key=lambda x: -x[1]):
            if fr < 4 and to < 4:
                print(f"  {stage_names[fr]} → {stage_names[to]}: {count:,}")
    
    # Build rebalanced set:
    # - ALL transition samples (these are precious — use every one)
    # - Oversample transition samples with more transitions
    # - Downsample steady-state to fill remaining budget
    
    total_budget = len(samples)  # keep roughly same total
    
    # Take all transition samples, weighted by transition count
    transition_indices = []
    for idx, n_trans in transition_samples:
        # Include each transition sample, plus extra copies for high-transition samples
        copies = min(n_trans, 3)  # up to 3 copies for multi-transition samples
        transition_indices.extend([idx] * copies)
    
    n_transition = len(transition_indices)
    
    # Fill remaining budget with steady-state samples
    n_remaining = max(0, total_budget - n_transition)
    
    # Split remaining between steady_current and steady_other
    # Give steady_other more representation since they're rarer
    n_steady_other = min(len(steady_other_samples), n_remaining // 3)
    n_steady_current = n_remaining - n_steady_other
    
    if len(steady_current_samples) > 0:
        if len(steady_current_samples) >= n_steady_current:
            steady_current_selected = rng.choice(steady_current_samples, size=n_steady_current, replace=False).tolist()
        else:
            steady_current_selected = steady_current_samples
    else:
        steady_current_selected = []
    
    if len(steady_other_samples) > 0:
        if len(steady_other_samples) >= n_steady_other:
            steady_other_selected = rng.choice(steady_other_samples, size=n_steady_other, replace=False).tolist()
        else:
            # Oversample
            extra = rng.choice(steady_other_samples, size=n_steady_other - len(steady_other_samples), replace=True).tolist()
            steady_other_selected = steady_other_samples + extra
    else:
        steady_other_selected = []
    
    all_indices = transition_indices + steady_current_selected + steady_other_selected
    rng.shuffle(all_indices)
    
    rebalanced = [samples[i] for i in all_indices]
    
    # Compute distributions for reporting
    original_dist = defaultdict(int)
    rebalanced_dist = defaultdict(int)
    
    for s in samples:
        cls = min(s.get('initial_state', 0), 3)
        original_dist[cls] += 1
    
    for s in rebalanced:
        cls = min(s.get('initial_state', 0), 3)
        rebalanced_dist[cls] += 1
    
    # Count transition-timesteps in rebalanced data
    n_transition_timesteps = 0
    n_total_timesteps = 0
    for s in rebalanced:
        valid = s['targets'][s['mask'] == 1]
        n_total_timesteps += len(valid)
        for t in range(1, len(valid)):
            if valid[t] != valid[t - 1]:
                n_transition_timesteps += 1
    
    print(f"\nRebalanced set: {len(rebalanced):,} samples")
    print(f"  Transition samples: {n_transition:,} ({n_transition/len(rebalanced)*100:.1f}%)")
    print(f"  Steady Current:     {len(steady_current_selected):,}")
    print(f"  Steady other:       {len(steady_other_selected):,}")
    print(f"  Transition timesteps: {n_transition_timesteps:,} / {n_total_timesteps:,} "
          f"({n_transition_timesteps/n_total_timesteps*100:.1f}%)")
    
    return rebalanced, dict(original_dist), dict(rebalanced_dist)