# User-surface rules

The user surface is what a user touches: the CLI, the Experiment YAML, the public Python API, the
fallbacks a simulation takes when a measurement is missing, and the docs. It is a contract, so these
rules name its entries and names.

- **Experiment configuration lives only in the Experiment YAML.** Flags give input and output
  paths and how a simulation executes or reports, never a field of the experiment. A variant is a new
  YAML; a flag that changes the experiment makes the file no longer describe the simulation. A
  flag may switch on an approximation that changes a result, such as a compression of the trace's
  launches; it is named `--experimental-*`, and the written result names it, so two results are
  never compared without that fact.

- **Every CLI argument is keyworded; a tool takes a spec file.** A positional argument's meaning
  is its position, which a reader cannot see; configuration passed as arguments is a second,
  unversioned copy of a spec.

- **A command is `ultrasim <subcommand>`, its name says its action, and it reads `--input`.**
  A user picks the entry by its name, without reading its source.

- **An Experiment and its YAML are one to one: the dataclass is the schema.** Each section is one
  dataclass named by its key, a list's item by the key's singular (`workload:` is `Workload`,
  `instances:` holds `Instance`). A field the dataclass lacks is refused, and the dataclass has no
  field the YAML cannot set. A reader finds the class from the key; a second schema beside the
  dataclass drifts from it.

- **The public Python API takes objects, never paths.** `Experiment.from_yaml`
  turns a path into an object once; `ultrasim.simulate` is the one simulation entry, and it takes an
  Experiment, a Traces object or a list of them; `ultrasim.__all__` equals the API that
  [`docs/python.md`](../../docs/python.md) documents; a device's pricer is documented at its module.
  A function that takes a path hides its parsing and cannot take an object built in code.

- **A custom model is traced with `ultrasim.trace`, as a `with` block or a decorator.** It is one
  entry in two forms; a second tracing entry would be two paths to one action. `ultrasim.trace`
  takes a pricer (`ultrasim.Pricer`); an Experiment takes no pricer.

- **The one install works from the docs alone, judged from the user's side.** Training, serving
  and engine-only simulations each execute from the one install by following the docs, on a clean machine. An install
  that works only with knowledge the docs do not carry does not work.

- **Public docs carry no measured value and no ticket id.** A measured value goes stale with the
  next change and a ticket id points into a tracker the user cannot read; both belong to the
  issue.

- **Several inputs are one call of the simulation entry, and each result is the one it gets alone.** The
  call places the inputs over the node's GPUs and the launch slots of each GPU; a placement or slot
  shape that changes a result's digest is a correctness defect. A second entry for batches would
  be two paths to one action.
