"""Host-side checks of the skill core (skills.base.SkillChain step semantics, skill metadata)."""
from types import SimpleNamespace

from libero_generator.skills import CATALOG
from libero_generator.skills.base import Skill, SkillChain


class Fixed(Skill):
    """Finishes when k reaches `until`; its reference is its own name (to see which skill answers a step)."""
    def __init__(self, ctx, name, until):
        super().__init__(ctx); self.name = name; self.until = until; self.phase = name; self.started = None

    def start(self, k, p, R, gap):
        self.started = k

    def update(self, k, p, R, gap):
        return k >= self.until

    def reference(self, k):
        return self.name, self.name, None, None


def chain(*spec):
    c = SkillChain.__new__(SkillChain)
    c.env = SimpleNamespace(); c._reset()
    c.skills = [Fixed(c, n, u) for n, u in spec]; c.skills[0].k0 = 0
    return c


def test_next_skill_starts_and_updates_in_the_same_step():
    c = chain(("a", 3), ("b", 3), ("c", 6))
    for k in range(4):
        c.update(k, None, None, 0.0)
    assert [s.k0 for s in c.skills] == [0, 3, 3] and c.skills[2].started == 3 and c.phase == "c"
    assert c.reference(2)[0] == "a" and c.reference(3)[0] == "c"
    for k in range(4, 8):
        c.update(k, None, None, 0.0)
    assert c.finished and c.phase == "done" and len(c.gaps) == 8 and c.reference(7)[0] == "c"


def test_every_skill_documents_itself():
    for name, cls in CATALOG.items():
        assert cls.name == name
        for key in ("does", "starts", "ends", "applies", "variation", "used_by"):
            assert key in cls.META, (name, key)


def test_factory_entries_resolve_or_skip_in_the_same_step():
    c = chain(("a", 2), ("c", 5))
    made = []
    c.skills.insert(1, lambda k, p, R, gap: None)                       # skipped
    c.skills.insert(2, lambda k, p, R, gap: made.append(k) or Fixed(c, "b", 4))
    for k in range(6):
        c.update(k, None, None, 0.0)
    assert made == [2] and [s.name for s in c.skills] == ["a", "b", "c"] and [s.k0 for s in c.skills] == [0, 2, 4]


def test_every_task_is_a_documented_chain():
    from libero_generator.primitives import REGISTRY
    for name, (cls, _) in REGISTRY.items():
        assert issubclass(cls, SkillChain), name
        assert cls.CHAIN, name
