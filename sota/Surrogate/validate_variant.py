#!/usr/bin/env python3
"""Cheap pre-flight check for a generated model, so broken code never reaches a GPU.

  python sota/Surrogate/validate_variant.py path/to/model_xXx.py [parent.py ...]
Also rejects changes that behave exactly like the seed model or a parent.
Prints VARIANT OK, or the error (which is fed back to the LLM), and exits 0/1.
"""
import ast
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
# Names that would let generated code read labels it has not paid for, or
# change the evaluation budget.
FORBIDDEN = {
    "dataset_api", "nb301_data", "nb301_scorer", "nb301_model", "val_accuracies",
    "test_accuracies", "report_test_data", "report_test_accuracies",
    "Metric", "_set_scores", "new_epoch",
}
# Changing a random seed changes the score by luck alone, which evolution would
# then select for.
SEED_NAMES = {
    "seed", "random_state", "random_seed", "manual_seed", "manual_seed_all",
    "set_seed", "RandomState", "default_rng", "Generator",
}
# Ordinary names in a predictor, but off limits inside the search policy.
POLICY_FORBIDDEN = {"test_data", "num_init", "epochs"}


def forbidden_uses(path):
    found = set()
    tree = ast.parse(Path(path).read_text())
    for cls in ast.walk(tree):
        if isinstance(cls, ast.ClassDef) and any(
            getattr(base, "id", "") == "Bananas" for base in cls.bases
        ):
            found.update(node.attr for node in ast.walk(cls)
                         if isinstance(node, ast.Attribute)
                         and node.attr in POLICY_FORBIDDEN)
    for node in ast.walk(tree):
        for name in (
            getattr(node, "id", None),
            getattr(node, "attr", None),
            node.name if isinstance(node, (ast.FunctionDef, ast.alias)) else None,
            node.arg if isinstance(node, ast.keyword) else None,
            node.value if isinstance(node, ast.Constant)
            and isinstance(node.value, str) else None,
        ):
            if name in FORBIDDEN or name in SEED_NAMES:
                found.add(name)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                and node.func.attr == "query":
            owner = node.func.value
            if getattr(owner, "attr", getattr(owner, "id", "")) in ("arch", "architecture"):
                found.add("arch.query")
    return sorted(found)


def check_predictor(module, np):
    from naslib.predictors.llm_enhanced_301 import LLM_NB301_Predictor

    config = module.get_surrogate_config(corpus_path="unused")
    kwargs = dict(module.build_predictor_kwargs(config))
    cls = kwargs.pop("base_predictor_cls")
    for key in ("corpus_path", "embedding_col", "use_pca", "pca_components",
                "include_primitives"):
        kwargs.pop(key, None)
    mode = kwargs.pop("feature_mode", "arch")
    if mode not in ("arch", "codebert", "hybrid"):
        raise ValueError(f"feature_mode must be arch, codebert or hybrid, not {mode!r}")
    for method in ("fit", "query", "set_hyperparams"):
        if not callable(getattr(cls, method, None)):
            raise TypeError(f"{cls.__name__} must define {method}()")
    predictor = cls(encoding_type=None, **kwargs)
    # Same call order as Ensemble.fit.
    wrapper = LLM_NB301_Predictor.__new__(LLM_NB301_Predictor)
    wrapper.predictor = predictor
    defaults = getattr(predictor, "default_hyperparams", None)
    wrapper.set_hyperparams(defaults.copy() if defaults is not None else None)
    rng = np.random.RandomState(0)
    x, y = rng.rand(40, 30).astype("float32"), list(90 + rng.rand(40) * 4)
    try:
        predictor.fit(x, y, None)
        result = np.asarray(predictor.query(x[:7], None), dtype=float)
    except Exception as error:
        # This check runs on a CPU node; a missing GPU is not the model's fault.
        if any(word in str(error).lower() for word in ("cuda", "nvidia")):
            return
        raise
    if result.reshape(-1).size != 7 or not np.isfinite(result).all():
        raise ValueError(f"query() must return 7 finite values, got shape {result.shape}")


def seed_everything(np):
    import random
    import torch
    np.random.seed(0)
    random.seed(0)
    torch.manual_seed(0)


def predictor_trace(module, np):
    """Everything the predictor contributes to a search, on synthetic data."""
    config = module.get_surrogate_config(corpus_path="unused")
    kwargs = dict(module.build_predictor_kwargs(config))
    cls = kwargs.pop("base_predictor_cls")
    embedding = [str(kwargs.pop(key, None)) for key in
                 ("embedding_col", "use_pca", "pca_components", "include_primitives")]
    kwargs.pop("corpus_path", None)
    mode = kwargs.pop("feature_mode", "arch")
    # Embedding settings do nothing unless embeddings are in use.
    settings = (mode, *(embedding if mode != "arch" else ()))
    predictor = cls(encoding_type=None, **kwargs)
    defaults = getattr(predictor, "default_hyperparams", None)
    predictor.set_hyperparams(defaults.copy() if defaults is not None else None)
    # One-hot rows with a noisy additive score, like encoded architectures.
    rng = np.random.RandomState(0)
    x = rng.randint(0, 2, (250, 100)).astype("float32")
    y = 93 + x @ rng.normal(0, 0.1, 100) + rng.normal(0, 0.05, 250)
    seed_everything(np)
    predictor.fit(x[:200], list(y[:200]), None)
    return settings, np.asarray(predictor.query(x[200:], None), dtype=float).reshape(-1)


def policy_trace(module, np):
    """Run the policy at three points of a search with a stub predictor.

    Returns the architectures it picks and the data it trains on, so two
    policies that pick the same architectures compare equal however their
    code is written.
    """
    import zlib
    from types import SimpleNamespace
    from naslib.optimizers import Bananas
    from naslib.search_spaces import NasBench301SearchSpace

    cls = module.SurrogateUsageOptimizer
    if not issubclass(cls, Bananas):
        raise TypeError("SurrogateUsageOptimizer must subclass Bananas")
    policy = module.get_search_policy_config()
    if not isinstance(policy, dict) or not isinstance(policy.get("acquisition"), str):
        raise TypeError("get_search_policy_config() must return a dict with a string 'acquisition'")

    trace = []
    members = []

    def noise(key, scale):
        return scale * (zlib.crc32(repr(key).encode()) % 10000) / 10000

    class Predictor:
        """Deterministic, with realistic accuracy and ensemble spread."""

        def __init__(self, *args, **kwargs):
            self.hyperparams = {}
            self.member = len(members)
            members.append(self)

        def set_hyperparams(self, params):
            pass

        def fit(self, x, y, *args, **kwargs):
            trace.append(("fit", [str(a.get_hash()) for a in x], [float(v) for v in y]))

        def query(self, x, *args, **kwargs):
            return np.array([
                92 + noise(a.get_hash(), 2) + noise((a.get_hash(), self.member), 0.5)
                for a in x
            ])

    class Scorer(dict):
        def __call__(self, compact):
            return 92 + noise(compact, 2)

    search = SimpleNamespace(
        epochs=300, k=10, num_init=50, num_ensemble=3, predictor_type="xgb",
        acq_fn_type=policy["acquisition"], acq_fn_optimization="mutation",
        encoding_type="adjacency_one_hot", num_arches_to_mutate=16,
        max_mutations=3, num_candidates=100, load_labeled=False, seed=0,
    )
    seed_everything(np)
    optimizer = cls(SimpleNamespace(dataset="cifar10", search=search),
                    predictor_cls=Predictor, predictor_kwargs={})
    space = NasBench301SearchSpace()
    space.instantiate_model = False
    optimizer.search_space, optimizer.ss_type = space, "nasbench301"
    optimizer.test_size = 100
    optimizer.dataset_api = {"nb301_data": {}, "nb301_scorer": Scorer()}
    for size in (60, 160, 280):
        seed_everything(np)
        while len(optimizer.train_data) < size:
            optimizer._set_scores(optimizer._sample_new_model())
        optimizer.current_epoch = size
        seed_everything(np)
        members.clear()
        xtrain, ytrain = optimizer._get_train()
        optimizer.ensemble = optimizer._get_ensemble()
        optimizer.ensemble.fit(xtrain, ytrain)
        if hasattr(optimizer, "_get_search_acquisition"):
            acquisition = optimizer._get_search_acquisition(ytrain)
        else:
            acquisition = lambda archs, info=None: np.mean(
                optimizer.ensemble.query(archs, info), axis=0)
        batch = optimizer._get_best_candidates(
            optimizer._get_new_candidates(ytrain=ytrain), acquisition)
        if not isinstance(batch, list) or not batch \
                or not all(hasattr(m, "arch") for m in batch):
            raise TypeError("_get_best_candidates must return a non-empty list of candidates")
        trace.append([str(m.arch.get_hash()) for m in batch])
    return trace


def same_behaviour(first, second, np):
    (settings_a, scores_a), policy_a = first
    (settings_b, scores_b), policy_b = second
    return (settings_a == settings_b and policy_a == policy_b
            and scores_a.shape == scores_b.shape
            and np.allclose(scores_a, scores_b, rtol=0, atol=1e-5))


def load(path, name):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def validate(path, parents=()):
    source = path.read_text()
    ast.parse(source)
    found = forbidden_uses(path)
    if found:
        hint = ("; random seeds only change luck, so improve the method instead"
                if SEED_NAMES & set(found) else "")
        raise ValueError(f"These names must not be used in generated code: {found}{hint}")
    sys.argv = sys.argv[:1]
    sys.path.insert(0, str(HERE))
    import numpy as np
    from naslib import utils  # noqa: F401  (same import order as eval.py)
    import naslib.search_spaces  # noqa: F401

    module = load(path, "candidate_variant")
    check_predictor(module, np)
    policy = policy_trace(module, np)
    seed = load(HERE / "model.py", "seed_variant")

    def signature(m):
        return m.get_effective_predictor_signature(
            m.get_surrogate_config(corpus_path="unused"))

    # eval.py rejects this too.
    if signature(module) == signature(seed):
        raise ValueError("The change has no effect: behaviour is identical to the seed model")

    try:
        behaviour = predictor_trace(module, np), policy
    except Exception as error:
        if any(word in str(error).lower() for word in ("cuda", "nvidia")):
            return  # needs a GPU; cannot be compared here
        raise
    others = [("the seed model", seed)]
    for index, parent in enumerate(parents):
        if parent != HERE / "model.py" and parent != path and parent.is_file():
            try:
                others.append(("its parent", load(parent, f"parent_variant_{index}")))
            except Exception:
                continue
    for name, other in others:
        try:
            reference = predictor_trace(other, np), policy_trace(other, np)
        except Exception:
            continue
        if same_behaviour(behaviour, reference, np):
            raise ValueError(
                f"The change has no effect: it scores and selects exactly the same "
                f"architectures as {name}. Rewording code, adding comments or adding unused "
                "functions does not count. Change values or logic that actually run, such as "
                "model hyperparameters, features, the acquisition score or candidate selection"
            )


if __name__ == "__main__":
    target, *parent_paths = (Path(arg).resolve() for arg in sys.argv[1:])
    try:
        validate(target, parent_paths)
    except BaseException as error:  # report everything, including SystemExit
        # Not "Traceback": run_improved.py treats that word as a failed job.
        frames = [f for f in traceback.extract_tb(error.__traceback__)
                  if f.filename == str(target)]
        where = f" (line {frames[-1].lineno}: {frames[-1].line})" if frames else ""
        print(f"VARIANT INVALID: {type(error).__name__}: {error}{where}")
        raise SystemExit(1)
    print("VARIANT OK")
