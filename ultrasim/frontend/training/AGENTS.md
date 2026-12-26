# Training rules

A training step is traced through the framework's own code and simulated by the engine.

- **The adapter patches the framework's seams, not its logic.** Where the framework hands a
  tensor to a GPU kernel, a group to a collective or a token to a dispatcher, the adapter intercepts;
  it never reimplements what the framework computes, so the framework's own choices (orders,
  groupings, fusions) stay the framework's.

- **A pipeline stage's order is the framework's own schedule.** A stage's work is traced on one
  micro-batch, and the order of the mini-batch comes from the framework's schedule, run with stubs
  for its two pass functions. The Megatron adapter records point-to-point traffic at
  `torch.distributed.batch_isend_irecv`.

- **Overlap is the engine's, not a formula's.** Pipeline bubbles, communication hidden behind
  compute and the wait of one rank on another come out of the engine's event graph from the
  trace's dependencies. No closed-form bubble or overlap factor is added beside it.

- **Phases the engine does not simulate are measured rows** (compute modelling's rule), printed
  beside the simulated time.

- **A training number is reported as a step time beside the reference's,** with the simulated
  and measured parts told apart, so a reader knows which part a gap belongs to.
