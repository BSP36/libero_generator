# Sequences (goals with several literals)

A BDDL goal with several literals, or a single literal that needs a precondition step, is run as a sequence: one
primitive per step inside one episode. Code: `sequences/order.py` (the order of the steps) and
`sequences/composer.py` (running them); the options are the fields of `SequenceParams` in `composer.py`. Where this
document says an option is off, that is the code default; the base configuration switches several of them on
(docs/configuration.md).

## Order

Each literal is resolved alone with the single-literal rules (docs/custom_tasks.md, "Goals and primitives"). Then:

- **Implicit Open.** A literal that puts an object into a drawer region or into the microwave gets an Open step
  before it. The step is skipped at run time when the Open already holds. The two-layer shelf has no door and gets
  none.
- **Close last.** A Close of a fixture goes after every In into it.
- **Instruction order.** Otherwise the BDDL order (the order of the instruction) is kept. Steps are not reordered to
  improve a metric.
- **Packing.** When several steps put objects into or onto the same destination, the first object is placed
  off-centre and the next ones where room is left.

## Running the steps

The composer forwards each step to a primitive policy created when the step starts, so every step plans from the
real state.

**When a step is finished.** When its literal holds or its policy reports done. A pick_and_place step also has to
reach its release phase: `On` / `In` can hold while the object is still held above the destination. With
`finish_on_free` a pick step also finishes once the dropped object is predicted free, so the hand does not wait
while the object falls.

**Transition.** The gripper opens and the hand holds still until the pads have opened (at most `release_steps` = 4
steps, or until the pad gap exceeds `open_gap` = 30 mm); then the next step starts, and its approach rises from
there by itself.

**Levelling.** The planners assume a vertical hand at the start of a step. A step can end tilted (the drawer hook:
45°), so the transition turns a hand tilted more than `level_tilt` (5°) back to vertical while rising `level_rise`
(3 cm).

**Joining two steps.** A step normally starts from rest. Two joins remove the stop:

- lead-in (`lead_in`, on): the straight lift out of the finished step is blended into the next step's approach
  (`skills/lead_in.py`), for example from the drawer pull to the approach of the bowl;
- tail-in (`tail_in`, on): a free move still running when its step finishes is handed to the next step, which
  blends its own path into it (`skills/tail_in.py`), for example from the retreat out of the microwave to the
  approach of its door. A levelling before an open_close step is handed over in the same way (`level_tail`).

## Limits

- A step that is not joined to the previous one starts from rest, so SPARC of sequences is worse than that of
  single-literal tasks.
- A literal that already holds when its step starts ends the step at once.
- All steps share one step budget.
