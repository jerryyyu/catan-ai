# Opponent reply head for rollouts and trade answers

Predict the next acting player's decision and separately model the acceptance of a proposed trade. Compare against current rollout bots and the production acceptance estimate before changing search.

- Train on the responder's information set. During a sampled rollout, reconstruct the same representation using the sampled hand. Keep real hidden opponent information out of root inference. Include actor offsets, turn phase, offer terms, and legal masks.
- Split by game and policy family. Report calibrated log loss, legality coverage, and performance for rare phases. Require a positive paired improvement over a frozen policy-frequency baseline for action prediction and over the existing smoothed acceptance model for trade answers, at the existing inference budget.
- In the gameplay ablation, swap just the reply policy with root candidates, value, belief sampler, search budget and random streams fixed. Use fresh paired self-play and JSettlers tables. A deeper-search or joint-head experiment follows only after this isolated test.

This draft defines an independent implementation lane for #77. Keep T9 serving and the running readout experiment frozen.
