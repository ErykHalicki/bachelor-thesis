"""Genesis simulation of the reBot B601-DM. Needs the `sim` extra (genesis-world)."""


def __getattr__(name):
    # lerobot's make_robot_from_config finds an unknown robot class by looking it up
    # on its config's parent package; import lazily so `thesis.sim` doesn't pull in genesis
    if name == "B601Genesis":
        from thesis.sim.b601_genesis import B601Genesis

        return B601Genesis
    raise AttributeError(name)
