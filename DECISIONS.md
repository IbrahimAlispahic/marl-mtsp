# Decisions

Ambiguities resolved during the build (newest last).

1. **Single batched env implementation.** `VecMtspEnv` (padded arrays + masks) is the only dynamics code; `MtspEnv` wraps it with B=1. Avoids two diverging implementations.
2. **Other-agent target vector** in the observation is relative to the *observing* agent (same frame as its own targets), not to the other agent.
3. **Progress shaping** compares old vs new distance to the target assigned at the *previous* step (the one in the agent's observation).
4. **Layout sampling** is sequential rejection sampling; if it jams (only near M=50) the min distance is relaxed by 10% steps.
5. **Optimality gap** reference = the `classical` baseline's executed total path on the same layout (not its planned route through target centres, which ignores the visit radius and makes every policy look "better than optimal"). Averaged over successful episodes only.
6. **Eval layouts** are `seeded_layout(10000 + 1000·N + 100000·M + k)`; training layouts come from the trainer's RNG stream, so eval layouts are held out.
7. **"Double DQN"** is `algo: dqn` with `dqn.double: true` (UI offers three choices).
8. **Compare mode** is server side: one WS session steps two envs on the same layout in lockstep.
