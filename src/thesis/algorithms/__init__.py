def build_algorithm(cfg):
    if cfg.name == "dummy":
        from .dummy import DummyAlgorithm
        return DummyAlgorithm(cfg)
    if cfg.name == "generic_model":
        from .generic_model import GenericModel
        return GenericModel(cfg)
    if cfg.name == "lerobot_policy":
        from .lerobot_policy import LeRobotPolicy
        return LeRobotPolicy(cfg)
    raise ValueError(f"unknown algorithm '{cfg.name}'")
