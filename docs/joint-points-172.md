# Terminal scoring audit for #208

The same hybrid averaged 0.883 fewer final points against three Greedy seats
than against three production seats. Paid settlements accounted for just
0.046 points of that change. Those are different boards and opponent fields.
The original arena rows cannot separate the remaining scoring sources.

This diagnostic asks where the hybrid trails the average Greedy opponent
**within the same games**. It cannot attribute the cross-field difference
causally. Use a fixed random sample of 32 of the 256 original boards and
all four rotations. Compare sites (including both starting settlements),
city upgrade points, victory point cards, longest road and largest army.
Report average points per seat and the hybrid minus the three opponents'
mean, averaging rotations first. Intervals are approximate normal 95%
intervals over the 32 board differences. Treat all components as exploratory.
A lead in a category may be the consequence of winning.

Use an isolated checkout based on #208. Bring over the original local
native extensions together with their matching _native_manifest.json
from the verified #208 build. An independent rebuild can change the binary
hashes in the economic binding. Keep the original reference and qualification
inputs, runs/field-172 model files, value checkpoints and runs/greedy1/hybrid.json
available read-only. The Cython launcher rechecks binding parity. Run with
the same Python interpreter as the original arena workers.

```sh
PYTHONHASHSEED=0 PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
  python scripts/cython_run.py -- python -m scripts.joint_points runs/points1.json
```

The callback runs only after a completed game. The output is an offline
research receipt. No player-facing state changes. Require exact source receipt,
runtime identity, action hashes, outcomes and score totals for every sampled
game. Any divergence invalidates the diagnostic. Never replace a divergent
seed or count replays as new games. The original external latency failure stands.
