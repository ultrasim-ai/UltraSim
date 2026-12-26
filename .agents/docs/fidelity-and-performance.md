# Fidelity and performance

Read this before making or recording a fidelity or performance claim, when a number is off, and before taking or judging a real execution.

## Definitions

- Fidelity and performance are separate baselines; neither stands in for the other.
- **Fidelity** of the network engine is RTT/FCT error against ns-3: sequential where it finishes,
  MTP elsewhere. A deterministic tie-break is enough; ns-3's event order is not a target. A serving
  or training step's fidelity is its error against a real execution, and an error within ±10 % is
  accepted.
- **A step time with no real execution to compare with is unmeasured,** and is stated so. A Megatron
  step time with `pipeline_model_parallel_size` above 1 is one. When a real execution exists,
  compare each pipeline stage and not only the step: an error of an early stage reaches the later
  ones.
- **Identity** is one digest on every cell across launch shapes and launches of one commit's
  kernel, compared within that commit only.
- **Bias**: when a modelling choice can err either way, the simulation overestimates time.
- Performance has two numbers, and every claim names which one it moves:
  - **Simulation performance** is the kernel device time: the CUDA-event time of the
    `simulation_kernel` launch, the slowest GPU's when a simulation spans several GPUs.
    Simulation speedup = matched MTP simulation time (timed around `Simulator::Run`) ÷ the
    kernel device time.
  - **End-to-end performance** is the end-to-end time: the wall of one `ultrasim.simulate` call on
    one input, from the call to its result written, with the kernel cache warm. It holds the Python
    layer, the engine's host work and the kernel. End-to-end speedup = the matched MTP process's
    wall, from its launch on the scenario to its exit with the result written, its binary already
    built ÷ the end-to-end time.
- A profiled simulation quotes no time.
- UltraSim is compared with MTP, never with an earlier UltraSim simulation.

## A reference execution

A reference execution is a real system measured so a simulation can be judged against it. It is as
much a design artifact as the simulation: the [design rules](design-rules.md)' rule on a baseline
and a spread and the preconditions of a performance gap bind it, and these rules add the rest.

- **The simulation and the reference share every input the model does not predict.** Prompts,
  lengths, sampling, arrival times, routing, the proxy's choices: taken from the real execution or
  forced equal on both sides. An input that differs is a difference the simulation cannot be
  blamed for.

- **Warm before measuring.** The model and the request path alike: a system's first steps and
  first connections cost what its steady state does not, and a measurement that includes them
  measures the harness, not the system.

- **Every leg has a timestamp.** A request's path through the system is recorded at each
  handoff — sent, admitted, first scheduled, done — on every side, so a gap is attributed to a
  leg. A reference that cannot be decomposed cannot name what is wrong.

- **A reference is re-taken only when its inputs change or evidence says it is wrong,** and the
  old one is then marked void where it was used.

## A fidelity gap

A fidelity gap is the simulation's error against a real execution, outside the ±10 % band; an error
inside the band opens no gap. Follow the steps in this order; stop at the first step that explains
the gap and fix there. A rule that a step names by number is one of the
[design rules](design-rules.md).

1. **Is the reference clean?** Same settings on both sides (routing, parallelism, batch limits),
   warmed before it measures (the model and the request path), nothing else on the machine, its
   spread known. If not, fix the reference; nothing measured against a dirty reference is a
   reading.
2. **Attribute before you fix.** Per step shape (which batches are off), then per GPU kernel group
   (which ops), then per request leg (queueing, the step, the handoff, the boundary wait).
   Each level is one cheap job; name the model term that carries most of the gap before touching code.
3. **The profiling table.** Does the table hold this call — the batch's composition, lengths,
   context? If not, calibrate the experiment that reaches it; do not bend the efficiency model.
4. **A collective.** Does the engine's choice of algorithm and protocol match what the real
   library chose at this size and group? Fix the engine's selection; never a fitted efficiency.
5. **A wait.** Does the engine's structure already express it (when work is admitted, when it is
   scheduled, whom it waits for)? Add the structure, never a constant for the wait.
6. **The host.** Are the existing mechanisms' counts right for this step? Only when they are does
   a new mechanism get measured; a host cost is priced in its host category (rule 5).
7. **Everything matches and a gap remains.** If it is inside the reference's spread, it is met.
   If not, the attribution missed a level; go back to step 2 with a finer instrument.

## A performance gap

A performance gap is a kernel device time (simulation performance) or an end-to-end time
(end-to-end performance) against a recorded value of the same number on the same cell.

1. **Identity first.** On one commit, every launch shape and every launch gives one digest for
   the cell. If not, the change is a correctness defect; no time is read until it is fixed.
2. **The reading's preconditions.** A timed job on a GPU with no other compute client, the host's
   CPU load and a clean preflight recorded beside the number, never a GPU known to read slow; a
   profiled simulation quotes no time.
3. **Where the time moved.** For an end-to-end gap, first split the end-to-end time with the
   kernel device time read beside it: the kernel's part and the host's part.
   - **The host's part** (the Python layer, lowering, sim image build, launch, result fold): did the
     input's size change (traces, entries, flows)? Only then profile it phase by phase, and never
     guess.
   - **The kernel's part**, in order: did the lowering's inputs change (entries, flows, how work
     is grouped)? Did the kernel resource usage move between the two cubins' records (registers, shared
     memory, stack, blocks a SM)? Only then profile — dependent-chain latency, occupancy, memory
     layout — and never guess.
4. **Every cell, not the one that triggered.** A kernel change is read as rule 9 says; a
   regression on any recorded cell is a regression, whatever the triggering cell gained.
5. **Report beside the baseline.** A speedup is a label on two measured times — the simulation's
   and the recorded baseline's — never shown alone.
