# Constrained belief head for hidden hands

Predict opponents' resource and development-card counts from the decision-time observation, then turn predictions into legal sampled worlds.

- Read public counts, publicly observed card moves and the observer's own cards. Keep true opponent hands in target tensors only. Fit on whole-game splits and test that two states with identical player observations produce identical logits regardless of hidden labels.
- Enforce hand sizes, remaining resource supply, development-card inventory, and feasible hidden VP jointly across all seats. A sampler that cannot satisfy the constraints must return a documented failure path. Compare calibration and held-out count error with public counting and the current particle tracker.
- Offline gate: beat both resource baselines with a positive paired game-bootstrap lower bound on error reduction, and beat the deck prior on hidden dev-card log loss. Require zero impossible samples on a prespecified stress corpus. Only then isolate the sampler in a powered strength screen with the prior and rollout policy frozen.

This draft defines an independent implementation lane for #77. Keep T9 serving and the running readout experiment frozen.
