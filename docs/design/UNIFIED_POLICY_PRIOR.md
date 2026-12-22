# Policy prior for legal candidate proposals

Learn a distribution over the engine's legal actions from replayed decisions. Keep T9's readout and forced-win handling fixed. Use the prior to reorder which own-turn plans the existing planner examines within its compute budget.

- Input is the acting player's board, own hand, and history prefix. Encode action type and typed arguments, including locations and resource bundles. Mask with the authoritative legal set. Treat open-ended offers as a separate scored proposal set, with a separate coverage metric.
- Add a listwise chosen-action loss and report top-k recall plus coverage by phase on whole held-out games. Include a matched no-history baseline. Require at least +3 percentage points top-4 recall with a positive game-bootstrap lower bound at the same proposal budget.
- Then measure independent paired continuation outcomes for candidate sets and a powered T9 DEV screen. Declare seeds, latency, and +2 point gameplay bar before the screen. Keep older controller, fallback and search depth fixed so a change is attributable to the prior.

This draft defines an independent implementation lane for #77. Keep T9 serving and the running readout experiment frozen.
