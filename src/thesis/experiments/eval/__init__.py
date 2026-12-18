def build_eval(cfg):
    """Lazy eval-backend factory, mirroring datasets/. Same `backend=` dimension picks
    the matching eval environment, so training and eval always share one world.
    """
    backend = cfg.backend
    if backend == "dummy":
        from .dummy import DummyEval
        return DummyEval(cfg)
    if backend == "offline":
        from .offline import OfflineEval
        return OfflineEval(cfg)
    if backend == "value_progress":
        from .value_progress import ValueProgressEval
        return ValueProgressEval(cfg)
    if backend == "reconstruction":
        from .reconstruction import ReconstructionEval
        return ReconstructionEval(cfg)
    if backend == "lerobot":
        from .lerobot import LeRobotEval
        return LeRobotEval(cfg)
    if backend == "genesis_batch":
        from .genesis_batch import GenesisBatchEval
        return GenesisBatchEval(cfg)
    if backend == "goal_reaching":
        from .goal_reaching import GoalReachingEval
        return GoalReachingEval(cfg)
    if backend == "ocbench":
        from .ocbench import OCBenchEval
        return OCBenchEval(cfg)
    raise ValueError(
        f"eval backend '{backend}' not installed. "
        f"try: uv pip install 'bachelor-thesis[{backend}]'"
    )
