# Models and evaluation

The PINN estimates excess carriers using a one-dimensional nonlinear ambipolar
diffusion equation. Carrier generation, transport and recombination determine
current; the differentiable internal circuit converts that current to voltage.
Training compares voltage with admitted measured responses and adds the ADE
residual penalty. Initial and absorbing boundary constraints remain part of the
carrier construction. Physics and loss defaults are unchanged from the final
research implementation.

The DPM solves the same assumed carrier physics numerically, then applies the
internal circuit. It has no neural training. Effective area, collection depth,
lifetime and source/circuit assumptions limit experimental accuracy. Generated
waveforms are simulator outputs, not new physical experiments.

Whole-shot LOOCV holds out complete experiments. Input normalization and fitted
parameters use training shots only. Requested times and independently recorded
PCD radiation are known inputs. Predictions and circuit identity freeze before
the excluded diode response is opened. Paired synthetic families remain together.

The first-response accuracy window uses the completed first pulse. Only missing
recovery permits the fixed 200 ns interval from reference onset; full support
is required. NRMSE, R², peak error and RMS error use that interval; onset lag has
its own detector. Missing values remain missing, never zero.

MFLOP is covered inference arithmetic per waveform, using supported PyTorch
FlopCounterMode formulas plus instrumented internal-circuit arithmetic.
Unsupported operations and special functions are not silently assigned exact
FLOP costs. It is not elapsed time, FLOP/s, training cost or an exact end-to-end
operation total. The common request has 4,096 timestamps from −0.2 to 1 µs.
Profiling verifies frozen predictions and saves separate receipts; it does not
retrain or rewrite the original result artifacts.

The standalone fixed-DPM report retains its older completed-pulse convention
and declared incomplete-recovery exception. The final published comparison
tables use the shared 200 ns first-response policy. Do not mix those scopes.

No raw data or private reference documents are included. The three branch
snapshots preserve the project progression; only PINN/DPM is the current runnable
internal-circuit implementation.
