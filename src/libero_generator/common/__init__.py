"""Task-agnostic building blocks shared by all primitives.

    rotation, timing, geometry   numerical helpers (no simulator)
    params, variation            planning limits / margins and bounded diversity
    scene, profile, regions      world snapshot, height profiles, goal regions (privileged state)
    plant, control, gripper      identified controller model, reference tracking, gripper timing models
    approach, carry              reusable motion skills: approach-and-grasp, carry-to-destination
"""
