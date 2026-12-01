# Covered inference computation

The sixth result column is an estimate of covered arithmetic per waveform,
not runtime, training work, FLOP/s, or an exhaustive operation count.
The common request has 4,096 physical timestamps from −0.2 to +1 microsecond.
Each model retains its own internal integration policy.

Supported PyTorch operations use `torch.utils.flop_counter.FlopCounterMode`
formulas (a multiply-add counts as two). Instrumented internal-circuit basic
arithmetic is added. DPM accounting additionally covers carrier arithmetic and
an explicitly approximate sparse-solver term. Unsupported operators,
transcendental functions, Python/control work, memory traffic and I/O are not
silently assigned exact FLOP prices. Software, shapes and solver behavior can
change the count even though the definition does not depend on machine speed.

Profiling does not train or alter weights. It verifies frozen identities and
bitwise saved-grid replay, then binds the receipt to the model, circuit, source
and common grid. The GUI runs this in an owned background worker and displays
unavailable values until the matching receipt is complete. The original study
is not rewritten. See [live profiler](../GUI/live_cost.py),
[inference runner](../radiation_pinn/inference_cost.py), and
[accounting implementation](../radiation_pinn/inference_accounting.py).
