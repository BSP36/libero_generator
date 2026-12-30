# Skills

The variety inside one primitive is large: pick_and_place alone covers rim grasps, grasps under an overhang, nested
objects, containers, low and high carries. The core unit is therefore the **skill**: one well-defined motion. A
**primitive** (pick_and_drop, pick_and_place, ...) is an ordered chain of skills. How a skill is written and added
is in docs/developing_skills.md.

## Catalog

The tables list what each skill does and when it applies. `scripts/skills_table.py` generates them from the skills'
`META` and the primitives' `CHAIN`. Ids such as `S-05`, `L-10` or `N-36` are LIBERO tasks (`ops/libero_tasks.csv`);
`N-xx` are libero_90 tasks.

<!-- CATALOG:BEGIN -->
### Primitives (groupings of skills)

| primitive | chain |
| --- | --- |
| `pick_and_drop` | approach_pick[top] -> grip_settle -> lift_arc_drop |
| `pick_and_place` | approach_pick[box / rim / under / drawer / moka_top / moka_handle / moka_handle2 / stack] -> grip_settle -> (slide_out) -> low_carry_place / lift_move_place / place_into / lay_into |
| `turn_on_off` | approach_pick[knob] -> grip_settle -> turn_knob |
| `open_close` | approach_pose -> pull_drawer / push_drawer / push_door / open_door |
| `insert` | approach_pick[handle_tilted] -> grip_settle -> tilted_carry (a tall mug in a low window: sag_carry) -> tilted_retreat (fallback: approach_pick[handle] -> grip_settle -> insert_carry -> push_in); no handle: approach_pick[top] -> grip_settle -> pitched_carry -> tilted_retreat |

### Skills

| skill | does | applies | used by |
| --- | --- | --- | --- |
| `approach_pick` | approach an object and close on it; the grasp target (point, orientation, incidence) from a grasp-target planner | any object the grasp-target planners find a grasp for (top: box footprint fits the open gripper; rim: hollow objects wider than the gripper; under: rim under an overhang) | pick_and_drop, pick_and_place, turn_on_off, insert |
| `approach_pose` | free-space approach of the hand to a planned pre-contact pose (no close command) | before a contact skill that does not grasp first (drawer pull / push, door push) | open_close |
| `grip_settle` | connector: hold still at the grasp pose until the grip holds, then hand over to the next skill | after any closing grasp, before a carry (touch) or a verification (settle) | pick_and_drop, pick_and_place, turn_on_off, insert |
| `insert_carry` | carry a handle-held object into an enclosure through its side opening (turned handle-out, lifted into the height window, straight in), lower it, release, wait | In(obj, enclosure with a ceiling and a side opening), e.g. a mug into the microwave | insert |
| `lay_into` | lay a tall held object down into a drawer: lift it upright, move over the drawer while pitching the hand about the finger axis (the bottom swings to the far end), descend until its lowest point is lay_drop over the floor, release: it falls over onto its side inside the drawer | In(obj, drawer region) when the object standing on the floor would have its origin above the region top (LIBERO-90 KITCHEN_SCENE5 ketchup); every other In(obj, drawer) keeps place_into | pick_and_place |
| `lift_arc_drop` | lift the held object vertically, turn into the horizontal move on an arc, drop it over a container | In(obj, container): the drop height above the container is free (basket, tray, caddy compartment) | pick_and_drop |
| `lift_move_place` | lift, move and set down on a destination with their own time laws, the move starting as early as the clearance allows (the corners rounded by the overlap) | On(obj, X) whenever low_carry_place does not apply | pick_and_place |
| `low_carry_place` | small lift to a near place: vertical lift, circular fillet (R <= 30 mm) into the cruise at the unchanged height, fillet down into the vertical set-down; one constant speed along the path, <= 6 mm/step in the fillets | cruise <= corner_lift (55 mm) over the grasp incl. the variation's extra lift and straight distance <= corner_dist (15 cm), e.g. a bowl onto the plate next to it | pick_and_place |
| `open_door` | open a hinged door: closed fingers on the handle's face toward the free edge (the hand box just over the door's top) press it toward the hinge and follow the door along the opening arc, the hand's yaw turning by half the door's angle and tilting at the end (reach) | Open(hinged door) with a handle on its outer face, e.g. the microwave (LIBERO-90 KITCHEN_SCENE7) | open_close |
| `pitched_carry` | carry an object without a handle (held from above across its thickness) into an open compartment through its front opening: lift, turn about the vertical (finger axis along the opening direction), pitch the hand toward the opening (the object's bottom leads, it lies nearly flat) while moving to a pre-insert pose, straight in; release, wait | In(obj, open shelf compartment) for an object without a handle (LIBERO-90 STUDY_SCENE4 books) | insert |
| `place_into` | carry into a fixture region (drawer) and set down at the spot inside its box that needs the lowest approach | In(obj, fixture region) with a moving body (drawer); a drawer short of its open threshold is opened first by the sequence, and such an episode can reach the step budget | pick_and_place |
| `pull_drawer` | open a drawer by its handle bar (hook: closed fingertips behind the bar's back edge, hand pitched; or slot: one open finger behind the bar, hand unturned), pulling along the slide past the open threshold + over_travel | Open(drawer) (slide joint with a handle bar) | open_close |
| `push_door` | close a hinged door: push its outer face at door_frac of its width along the closing arc | Close(hinged door), e.g. the microwave | open_close |
| `push_drawer` | close a drawer: closed fingertips on the bar's front face at mid height, hand pitched so the tips lead, push in | Close(drawer) | open_close |
| `push_in` | after the release: push the object deeper with the closed fingers above its handle, or retreat straight up | after insert_carry | insert |
| `sag_carry` | tilted_carry with the mug's sag in the handle pinch compensated: each step the hand is turned about the finger axis by the measured rotation of the mug in the grip (and shifted so that the mug's origin stays on the plan), within the range whose posed hand / wrist clearances were checked at the carry start; the fingers open only once the mug stands within sag_release_deg of upright (or after sag_release_wait steps) | insert of a tall handled mug whose free height in the enclosure is below sag_window (e.g. a red_coffee_mug in the microwave: 11.3 mm of free height), or sag_comp=on | insert |
| `slide_out` | slide the held object out from under an overhang (the approach's final slide reversed, slightly raised) | only after an 'under' grasp | pick_and_place |
| `tilted_carry` | carry an object held by its handle with a tilted hand into an enclosure through its side opening, keeping the tilt: turned handle-out, lifted into the height window, straight in to the deepest release the tilted hand allows, lowered, released, wait | In(obj, enclosure with a ceiling and a side opening) after a handle_tilted grasp (L-10 mug into the microwave) | insert |
| `tilted_retreat` | after a tilted release: back out of the opening, rise and level the hand in one move (two when the joined move does not clear: back along the approach axis first) | after tilted_carry | insert |
| `turn_knob` | turn a held knob about its hinge until the on / off threshold (one extension if short), then wait | Turnon / Turnoff of a stove knob (hinge joint with on / off thresholds) | turn_on_off |
| `verify_lift` | lift the held object straight up and hold it (grasp verification) | grasp-only runs (no destination) | pick_and_drop (no destination) |

### Grasp targets (planners used by approach_pick; not skills)

| target | does | incidence |
| --- | --- | --- |
| `top` | top-down grasp of the footprint, fingers horizontal, yaw / offset searched with clearance | vertical |
| `rim` | grasp a hollow object's wall at its rim; the hand pitched up to 12 deg to the wall's flare over the approach | vertical, pitched |
| `knob` | grasp a stove knob's ridge across it (fingers across the ridge), the approach axis leaned back toward the robot base near the base | vertical, leaned |
| `handle` | grasp an object (mug) by its handle | vertical |
| `handle_tilted` | grasp an object (mug) by its handle with the hand tilted handle_tilt (45 deg) about the finger axis, the fingertips leaning toward the object (and the opening it goes into next); turned and tilted on the free move, then straight in along the approach axis; falls back to `handle` when no candidate keeps the margins | tilted 45 deg, along the approach axis |
| `drawer` | rim grasp of an object lying in an open drawer (S-05): 3-D checked (hand and fingers against the drawer, the cabinet and the target itself); the wrist turns on the way and the hand tilts about the rim tangent (top toward the object's centre, lifting its outer end over the drawer wall), then a straight move down into the grasp joined into the approach; gate: the target rests on a body with a slide joint | vertical, tilted (-4 deg in S-05) |
| `moka_top` | moka pot (moka.py): the pads pinch the lid's knob (10.4 x 12 mm), the fingertips 2 mm over the lid; the finger axis across the handle direction, or along it when that turns the wrist less and the closing fingers keep 5 mm from the handle and the spout (moka_top_axis 'min_turn'); the pot hangs straight under the grip | vertical |
| `moka_handle` | moka pot (moka.py, ctrl moka_grasp='handle'): the pads pinch the handle loop's top across its thin axis (13 mm), the hand outside the body (where human demonstrations grasp it); a 5-10 mm tangential or 10 deg yaw error of the grasp turns the pot in the grip | vertical |
| `moka_handle2` | moka pot (moka.py, ctrl moka_grasp='handle2'): the pads pinch across the handle near its root (the first radius of the admissible range, fingers moka_h2_self_margin from the pot's wall, that keeps the margins), moka_h2_depth under the handle's local top; the hand's top is leaned outward about the finger axis by the first of moka_h2_leans that keeps the margins (fingertips toward the pot's axis) | vertical, or leaned outward (moka_h2_leans) |
| `stack` | a stack of nested hollow objects (the lower bowl with the upper one inside, carried together): the pads pinch the upper object's inner wall and the lower one's outer wall below its rim, the lowest pads whose palm clears the upper rim; rim angle and lean searched, the approach checked in 3-D (primitives/pick_and_place/stack.py) | vertical (lean searched) |
| `pan_handle` | frying pan (LIBERO-90): a handle that rises above the rim (insert.handle.raised_handle) pinched across, the pads below the handle's local top, at the first of pan_insets from its outer end that keeps the margins; the hand outside the pan; falls back to the box / rim grasp when no grip fits | vertical |
| `pan_root` | frying pan beside the moka pot (LIBERO-90 KS3, task option pan_root): the handle pinched at its root, just outside the wall (pan_root.true_wall: the blocks under the root are straddled), the pads 18 mm under the handle's local top; the hand's top leaned 0-20 deg toward the pan about the finger axis where the upright hand misses the margins (pick_and_place/pan_root.py); falls back to the rim grasp when no root grip keeps the margins | vertical (lean about the finger axis searched) |
| `tilt` | LIBERO-90 (suite option under_tilt): a rim object near / under a drawer fixture (or a box after under_box fails) grasped without the wrist turn, the hand tilted about the rim tangent (top away from the centre) and coming down from outside (optionally ending in a level slide in); 3-D checked (under_tilt.py) | tilted, diagonal / vertical |
| `under` | rim grasp under an overhang: down beside the grasp, a level slide in along the rim tangent | horizontal slide |
<!-- CATALOG:END -->

Notes on the chains:

- pick_and_place chooses the place skill from the place plan: `place_into` for a fixture region, `lay_into` for a
  tall object that must lie in a drawer, `low_carry_place` when the planner took the filleted corner, else
  `lift_move_place`. `slide_out` runs only after an `under` grasp.
- open_close's whole path is planned at the start; the skills run it.
- Task-specific planners (`place.py`, `knob.py`, `motions.py`, `pushin.py`, ...) stay in the primitive packages.

## Optional skills

Hooks called from the catalogued skills, or extra skills selected by a flag. All are off in the code except
`lift_off`, which is gated by geometry; `examples/*/options.json` show which ones a kind of task needs. The
docstring of each module describes the geometry and the parameters.

| option | module | for |
|---|---|---|
| `lift_off` (on) | `skills/lift_off.py` | picking an object that stands in a movable object (a bowl in a ramekin) without dragging the support |
| `caddy_grasp`, `caddy_internal_grasp` | `skills/caddy.py` | picking an object out of a tight fixture compartment: a pinch of the part above the walls, or a hold from inside a hollow object |
| `caddy_level` | `skills/caddylevel.py` | a level, low release of a held object into a fixture compartment |
| `mw_take_handle` | `primitives/pick_and_place/microwave_take.py` | taking a mug out of the microwave by its handle |
| `shelf_side`, `shelf_level` | `primitives/pick_and_place/shelf.py`, `shelf_level.py` | side grasps of objects standing in a shelf compartment or under a board |
| `shelf_place`, `shelf_level_place` | `skills/shelf_place.py` | putting a rim object into an open shelf compartment through its side opening; with `shelf_level_place` also any object without a handle, by the level pinch of `shelf_level` |
| `drawer_relay` | `sequences/drawer_relay.py` | moving an object from an open drawer into a lower drawer of the same cabinet |
| set-down goals | `skills/support.py`, `skills/triage_fail.py` | a set-down spot on which the object rests stably and the goal still holds |
| still-step removal | `skills/stillfix.py`, `skills/stills10.py`, `skills/quality.py`, `skills/wine.py` | removing runs of 10 or more steps in which the hand stands still before the goal is reached |

With `caddy_no_fallback` and `shelf_no_fallback`, a case none of these grasps covers is reported as `infeasible`
with a `needs_skill` name instead of a grasp at reduced margins.
