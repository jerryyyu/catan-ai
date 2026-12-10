"""Bridge between the OpenHex ladder (https://openhex.io, spec + reference engine
https://github.com/bovard/open-hex) and the Catan AI engine and served policy.

Modules: ``board`` (cube coordinates <-> engine board), ``state`` (filtered OpenHex state
-> engine Game + Observation for our seat), ``decide`` (policy call and action translation),
``client`` (the seat driver shared by the ladder daemon and the local runner, the ladder HTTP
client, and the local reference-engine table). See ``README.md``.
"""
