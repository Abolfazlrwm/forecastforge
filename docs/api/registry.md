# forecastforge.registry

Named models as digest-pinned pointers into the run store (ADR 0005):
a registered model is a versioned pointer to the finished run that
produced it and to the artifact that run pinned. Nothing is copied —
the run record stays the single source of truth, and
[`ModelRegistry.verify()`][forecastforge.registry.store.ModelRegistry.verify]
re-hashes the pointed-to bytes so drift is detectable. Stage pointers
(`staging`, `production`) are the only mutable state; version blocks
are append-only.

The baselines serialize to JSON —
[`save_model()`][forecastforge.registry.serialization.save_model] /
[`load_model()`][forecastforge.registry.serialization.load_model] — so
the full path (fit, track, pin, register, verify, reload, predict)
runs without a server and without copying bytes. Part of the core
install, no optional dependencies. See
[docs/registry.md](../registry.md) for the CLI surface and the
boundary.

::: forecastforge.registry
