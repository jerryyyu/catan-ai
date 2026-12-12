# Joint graph training coverage

Report top-1 and top-4 agreement separately by source, decision phase and action kind, alongside eligible and masked counts. Exclude forced moves from policy accuracy. Keep held-out games out of fitting and checkpoint selection.

T13 v1 records omit exploration flags. Mask policy supervision at every action-phase state with an affordable legal settlement or city because exploration could have replaced the move. This removes **all midgame city and settlement targets** from T13, plus alternatives at those states. T13 remains useful for opening choices, other action decisions, value and belief. A pooled T13 accuracy cannot measure building quality.

Use independently verified Greedy games for midgame building labels. Admit T14 only after verifying its v2 flags, source, seed split and replay outcomes. Mask its flagged exploration choices. Native open-ended trade proposals are excluded. Evaluate broadcast offers, answers and confirmations on the OpenHex representation.
