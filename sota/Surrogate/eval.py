import glob
import hashlib
import pandas as pd
import os

os.environ["OMP_NUM_THREADS"] = "4" 
os.environ["MKL_NUM_THREADS"] = "4" 
os.environ["OPENBLAS_NUM_THREADS"] = "4"

import torch
import numpy as np
import logging
from scipy.stats import norm
import sys
import time
import types
import argparse
import ast
import importlib.util
import inspect
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.cfg.constants_surrogate import (
    MODEL as DEFAULT_MODEL_MODULE,
    SURROGATE_CORPUS_PATH,
    SURROGATE_DATASET,
    SURROGATE_RESULTS_DIR,
    SURROGATE_RUN_DIR,
    SURROGATE_SEARCH_SPACE,
    VARIANT_DIR as DEFAULT_VARIANT_DIR,
)

from trajectory_plots import surrogate_data_plots
# --- PARSE CUSTOM ARGUMENTS FIRST (before any NASLib imports) ---
parser = argparse.ArgumentParser(add_help=False)
parser.add_argument('--seed', type=int, default=242, help='Random seed for reproducibility')
parser.add_argument('--run_baselines', action='store_true', help='Run baseline experiments')
parser.add_argument('--surrogate', type=str, default=None, help='Override the surrogate family defined in the model module')
parser.add_argument('--trials', type=int, default=1, help='Number of trials to run')
parser.add_argument('--debug', action='store_true', help='stores trajectory_log and candudate_Log', default=True)
parser.add_argument('--model', type=str, default=DEFAULT_MODEL_MODULE, help='Model module name (LLM-GE evolved variant)')
parser.add_argument('--variant_dir', type=str, default=DEFAULT_VARIANT_DIR, help='Directory where LLM-GE writes model variants')
parser.add_argument('--epochs', type=int, default=300, help='Number of BANANAS search epochs')
parser.add_argument('--smoke', action='store_true', help='Validate the fixed surrogate against baselines and exit')
parser.add_argument('--smoke-train-size', type=int, default=500, help='Training architectures for the surrogate smoke check')
parser.add_argument('--smoke-random-trials', type=int, default=32, help='Random baseline samples for the smoke check')
custom_args, remaining = parser.parse_known_args()
if custom_args.trials < 1:
    parser.error("--trials must be at least 1")
if custom_args.epochs < 0:
    parser.error("--epochs cannot be negative")
if custom_args.smoke_train_size < 2:
    parser.error("--smoke-train-size must be at least 2")
if custom_args.smoke_random_trials < 2:
    parser.error("--smoke-random-trials must be at least 2")

# Update sys.argv to only contain args that NASLib's parser understands
# NASLib parser accepts --seed, so we keep it
sys.argv = [sys.argv[0], '--seed', str(custom_args.seed)] + remaining

# NOW import NASLib (which will parse the cleaned sys.argv)
from naslib import utils 
from naslib.utils import get_dataset_api, create_exp_dir
from naslib.utils.encodings import EncodingType
from naslib.search_spaces import NasBench201SearchSpace, NasBench301SearchSpace
from naslib.optimizers import RegularizedEvolution, Bananas, Npenas
from naslib.defaults.trainer import Trainer

from naslib.predictors.ensemble import Ensemble
from naslib.utils.ranking_metrics import safe_kendalltau
from naslib.predictors.gp import VarSparseGPPredictor, GPPredictor
from naslib.predictors.llm_enhanced_201 import LLM_NB201_Predictor
from naslib.predictors.llm_enhanced_301 import LLM_NB301_Predictor
from naslib.search_spaces.nasbench301.conversions import convert_naslib_to_str

from naslib.optimizers.discrete.bananas import optimizer as bananas_opt
from naslib.optimizers.discrete.bananas import acquisition_functions as acq_funcs

import matplotlib.pyplot as plt
import seaborn as sns
import json

# Store custom args for use later in the script
args = custom_args

if not os.path.isfile(SURROGATE_CORPUS_PATH):
    raise FileNotFoundError(
        "NB301 cannot start because the surrogate corpus is missing: "
        f"{SURROGATE_CORPUS_PATH}. Set SURROGATE_CORPUS_PATH to a local CSV/PKL corpus."
    )

# --- LOAD EVOLVED MODEL CONFIG ---
import importlib
_script_dir = Path(__file__).parent.resolve()
_variant_dir = args.variant_dir if os.path.isabs(args.variant_dir) else str(_script_dir / args.variant_dir)
if str(_script_dir) not in sys.path:
    sys.path.insert(0, str(_script_dir))
sys.path.append(_variant_dir)
from validate_variant import forbidden_uses
_variant_path = Path(_variant_dir) / f"{args.model}.py"
if not _variant_path.is_file():
    _variant_path = _script_dir / f"{args.model}.py"
_violations = forbidden_uses(_variant_path)
if _violations:
    raise RuntimeError(f"{args.model} uses labels or budget it must not touch: {_violations}")
_model_module = importlib.import_module(args.model)
surrogate_config = _model_module.get_surrogate_config(corpus_path=SURROGATE_CORPUS_PATH)
if args.surrogate is not None:
    surrogate_config["name"] = args.surrogate
if not hasattr(_model_module, "SurrogateUsageOptimizer"):
    raise RuntimeError(
        f"{args.model} does not define SurrogateUsageOptimizer; "
        "NB301 evolution requires an evolved search policy."
    )
if not hasattr(_model_module, "get_search_policy_config"):
    raise RuntimeError(
        f"{args.model} does not expose get_search_policy_config(); "
        "cannot record or validate its search-policy settings."
    )
search_policy_config = _model_module.get_search_policy_config()
if not isinstance(search_policy_config, dict):
    raise TypeError("get_search_policy_config() must return a dictionary.")
if not isinstance(search_policy_config.get("acquisition"), str):
    raise TypeError("Search-policy config must include a string 'acquisition'.")
search_policy_config.setdefault("exploration_weight", 0.5)
search_policy_config.setdefault("ei_temperature", 5.0)
for key in ("exploration_weight", "ei_temperature"):
    if key not in search_policy_config or not np.isfinite(float(search_policy_config[key])):
        raise ValueError(f"Search-policy config must include finite {key!r}.")

predictor_api = _model_module.build_predictor_kwargs(surrogate_config).get(
    "base_predictor_cls"
)
if not isinstance(predictor_api, type):
    raise TypeError("The evolved predictor registry must provide a predictor class.")
missing_predictor_methods = [
    method
    for method in ("fit", "query", "set_hyperparams")
    if not callable(getattr(predictor_api, method, None))
]
if missing_predictor_methods:
    raise TypeError(
        f"{predictor_api.__name__} does not implement the NASLib predictor "
        f"interface required by Ensemble: {', '.join(missing_predictor_methods)}."
    )


def _effective_model_signature(model_module, model_config):
    if hasattr(model_module, "get_effective_predictor_signature"):
        return model_module.get_effective_predictor_signature(model_config)

    predictor_kwargs = model_module.build_predictor_kwargs(model_config)
    predictor_cls = predictor_kwargs.pop("base_predictor_cls")
    class_sources = [
        ast.dump(ast.parse(inspect.getsource(cls)), include_attributes=False)
        for cls in (predictor_cls, *predictor_cls.__bases__)
        if cls is not object
    ]
    signature_data = {
        "predictor_kwargs": predictor_kwargs,
        "predictor_classes": class_sources,
    }
    return hashlib.sha256(
        json.dumps(signature_data, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()


seed_model_path = (_script_dir / "model.py").resolve()
current_model_path = Path(_model_module.__file__).resolve()
effective_model_signature = _effective_model_signature(
    _model_module, surrogate_config
)
if current_model_path != seed_model_path:
    seed_module_name = "_nb301_seed_model_for_signature"
    seed_spec = importlib.util.spec_from_file_location(
        seed_module_name, seed_model_path
    )
    if seed_spec is None or seed_spec.loader is None:
        raise ImportError(f"Could not load seed model from {seed_model_path}")
    seed_module = importlib.util.module_from_spec(seed_spec)
    sys.modules[seed_module_name] = seed_module
    seed_spec.loader.exec_module(seed_module)
    seed_config = seed_module.get_surrogate_config(
        corpus_path=SURROGATE_CORPUS_PATH
    )
    if args.surrogate is not None:
        seed_config["name"] = args.surrogate
    seed_signature = _effective_model_signature(seed_module, seed_config)
    if effective_model_signature == seed_signature:
        raise RuntimeError(
            f"{args.model} has no effective predictor or search-policy changes relative to "
            "model.py; refusing to score an unchanged surrogate variant."
        )
print(
    "[Surrogate] Effective predictor signature: "
    f"{effective_model_signature[:12]}"
)

try:
    gene_id = args.model.split('model_')[1]
except:
    gene_id = 'seed'

# --- CONFIGURATION ---
config = utils.get_config_from_args(config_type="nas")
config.search_space = SURROGATE_SEARCH_SPACE 
# NAS-Bench APIs are tied to their benchmark dataset.  In particular,
# NAS-Bench-301 only provides CIFAR-10 evaluations, so using the surrogate
# corpus' dataset label (CIFAR-100) here makes get_dataset_api return None.
benchmark_datasets = {
    "nasbench201": "cifar100",
    "nasbench301": "cifar10",
}
config.dataset = benchmark_datasets.get(config.search_space, SURROGATE_DATASET)
config.optimizer = ""
config.search.seed = args.seed
config.seed = args.seed
config.save_arch_weights = False
config.search.num_init = 50
config.search.k = 10
config.search.epochs = args.epochs
config.search.num_candidates = 100
config.search.acq_fn_type = search_policy_config["acquisition"]
config.out_dir = os.path.join(SURROGATE_RUN_DIR, gene_id)
config.debug_predictor = True
config.search.num_ensemble = 5
config.search.num_arches_to_mutate = 16
config.search.max_mutations = 3
config.search.checkpoint_freq = 10000
# The repository ships the complete NB301 labeled table, while the optional
# NAS-Bench-301 performance models are not required for surrogate search.
from naslib.utils.nb301_scorer import scoring_mode
config.search.load_labeled = (
    SURROGATE_SEARCH_SPACE != "nasbench301" or scoring_mode() == "table"
)
if SURROGATE_SEARCH_SPACE == "nasbench301":
    Ensemble.bag_fraction = 0.9

RUN_BASELINES = args.run_baselines
RUN_ALL = True
SURROGATE = args.surrogate  # Options: 'xgboost' or 'mlp'
NUM_TRIALS = args.trials
DEBUG = args.debug

print("RUN_BASELINES:", RUN_BASELINES)
print("SURROGATE:", SURROGATE or surrogate_config["name"])

if RUN_ALL:
    print("Running Both Baselines and LLM method.")
elif RUN_BASELINES:
    print("Running Baselines only.")
else:
    print("Running LLM method only.")

# config printing
print("Experiment Configuration:")
print(f"Dataset: {config.dataset}")
print(f"Search Space: {config.search_space}")
print(f"Seed: {config.search.seed}")
print(f"Number of Initial Samples: {config.search.num_init}")
print(f"Expansion Size (k): {config.search.k}")
print(f"Number of Search Epochs: {config.search.epochs}")
print(f"Number of Candidates: {config.search.num_candidates}")
print(f"Size of Ensemble: {config.search.num_ensemble}")

def set_config_save():
    global config
    config.save = os.path.join(config.out_dir, config.search_space, config.dataset, config.optimizer, str(config.search.seed))

def write_config_to_file():
    global config
    config_save_path = os.path.join(config.save, "config.txt")
    with open(config_save_path, "w") as f:
        f.write(str(config))
    print(f"Configuration saved to {config_save_path}")


def _policy_ast_features(policy_cls):
    tree = ast.parse(inspect.getsource(policy_cls))
    nodes = list(ast.walk(tree))
    syntax_counts = {}
    for node in nodes:
        key = f"ast_{type(node).__name__.lower()}_count"
        syntax_counts[key] = syntax_counts.get(key, 0) + 1
    method_names = sorted(
        node.name for node in nodes if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    )
    call_names = [
        node.func.attr if isinstance(node.func, ast.Attribute)
        else node.func.id if isinstance(node.func, ast.Name)
        else ""
        for node in nodes
        if isinstance(node, ast.Call)
    ]
    return {
        **syntax_counts,
        "method_names": ",".join(method_names),
        "if_count": sum(isinstance(node, ast.If) for node in nodes),
        "loop_count": sum(isinstance(node, (ast.For, ast.While)) for node in nodes),
        "compare_count": sum(isinstance(node, ast.Compare) for node in nodes),
        "return_count": sum(isinstance(node, ast.Return) for node in nodes),
        "query_call_count": call_names.count("query"),
        "sort_call_count": call_names.count("argsort"),
        "numpy_mean_call_count": call_names.count("mean"),
        "numpy_std_call_count": call_names.count("std"),
    }

original_acq_factory = acq_funcs.acquisition_function

def batch_acquisition_function(ensemble, ytrain, acq_fn_type="its", explore_factor=0.5, ei_calibration_factor=5.0):
    """
    Batched wrapper that returns a function capable of processing 
    a list of architectures in one shot.
    """
    
    # Define helper to handle batch statistics (N, Ensemble_Size) -> (N,)
    def get_stats(preds): 
        return np.mean(preds, axis=0), np.std(preds, axis=0)

    # 2. Define the ACTUAL execution logic (The thing that runs on GPU)
    def batched_executor(archs, info=None):
        t0 = time.time()
        
        # A. Batch Inference (The Bottleneck)
        # ensemble.query passes the full list 'archs' to the predictor
        # This triggers ONE gpu call instead of 2000
        preds = ensemble.query(archs, info) 
        
        # B. Acquisition Math
        mean, std = get_stats(preds)
        
        if acq_fn_type == "its":
            scores = np.random.normal(mean, std)
        elif acq_fn_type == "ucb":
            scores = mean + explore_factor * std
        elif acq_fn_type == "ei":
            fs = std / ei_calibration_factor
            gam = (mean - ytrain.max()) / fs
            scores = fs * (gam * norm.cdf(gam) + norm.pdf(gam))
        else:
            # Fallback for unknown types (rare)
            scores = original_acq_factory(ensemble, ytrain, acq_fn_type)(archs, info)

        t1 = time.time()
        print(f"[Batch Acquisition] Processed {len(archs)} candidates in {t1-t0:.4f}s")
        
        return scores

    # 3. Return the batched callable
    return batched_executor

def _get_best_candidates_batch(self, candidates, acq_fn):
    from naslib.search_spaces.core.query_metrics import Metric
    self._ensure_labeled_candidates(candidates)
    candidates = self._filter_test_candidates(candidates)
    print(f"candidate count: {len(candidates)}")
    info = [{'zero_cost_scores': c.zc_scores} for c in candidates] \
        if self.zc and len(self.train_data) <= self.max_zerocost else None

    preds = self.ensemble.query([c.arch for c in candidates], info)
    mean_preds = np.mean(preds, axis=0)

    acq_values = acq_fn([c.arch for c in candidates], info)

    selected_indices = np.argsort(acq_values)[-self.k:]
    selected = [candidates[i] for i in selected_indices]

    # --- LOG ALL CANDIDATES ---
    if not hasattr(self, "candidate_log" ):
        self.candidate_log = []
    for i, c in enumerate(candidates):
        if config.search_space == "nasbench201":
            arch_index = sum(
                int(op) * (5 ** index)
                for index, op in enumerate(c.arch.op_indices)
            )
            architecture = {
                "arch_index": int(arch_index),
                "op_indices": list(map(int, c.arch.op_indices)),
            }
        else:
            architecture = {
                "arch_string": convert_naslib_to_str(c.arch),
            }
        true_accuracy = c.arch.query(
            metric=Metric.VAL_ACCURACY,
            dataset=config.dataset,
            dataset_api=dataset_api,
        )
        self.candidate_log.append({
            "generation": int(self.current_epoch),
            **architecture,
            "predicted_accuracy": float(mean_preds[i]),
            "acquisition_value": float(acq_values[i]),
            "selected": bool(i in selected_indices),
            "true_accuracy": float(true_accuracy) if true_accuracy is not None else None
        })

    return selected

acq_funcs.acquisition_function = batch_acquisition_function
bananas_opt.acquisition_function = batch_acquisition_function
bananas_opt.Bananas._get_best_candidates = _get_best_candidates_batch
print("Patched Bananas optimizer for batch acquisition function.")


def _record_selected_candidate_data(optimizer, candidates, selected, epoch):
    from naslib.search_spaces.core.query_metrics import Metric

    candidates_to_log = list(candidates)
    candidate_ids = {id(candidate) for candidate in candidates_to_log}
    candidates_to_log.extend(
        candidate
        for candidate in selected
        if id(candidate) not in candidate_ids
    )
    predictions = np.asarray(
        optimizer.ensemble.query(
            [candidate.arch for candidate in candidates_to_log]
        )
    )
    mean_predictions = (
        predictions if predictions.ndim == 1 else np.mean(predictions, axis=0)
    )
    scorer = dataset_api.get("nb301_scorer")
    if scorer is not None:  # score the log in one batch instead of one by one
        scorer.predict_many(c.arch.get_compact() for c in candidates_to_log)
    selected_ids = {id(candidate) for candidate in selected}
    if not hasattr(optimizer, "candidate_log"):
        optimizer.candidate_log = []
    for index, candidate in enumerate(candidates_to_log):
        candidate.predicted_accuracy = float(mean_predictions[index])
        architecture = (
            {"op_indices": list(map(int, candidate.arch.op_indices))}
            if config.search_space == "nasbench201"
            else {"arch_string": convert_naslib_to_str(candidate.arch)}
        )
        accuracy = candidate.arch.query(
            metric=Metric.VAL_ACCURACY,
            dataset=config.dataset,
            dataset_api=dataset_api,
        )
        optimizer.candidate_log.append({
            "generation": int(epoch),
            **architecture,
            "predicted_accuracy": float(mean_predictions[index]),
            "true_accuracy": float(accuracy) if accuracy is not None else None,
            "selected": id(candidate) in selected_ids,
        })


# --- LOAD API ---
dataset_api = get_dataset_api(config.search_space, config.dataset)
if dataset_api is None:
    raise RuntimeError(
        f"Could not load the dataset API for search space "
        f"{config.search_space!r} and dataset {config.dataset!r}."
    )

# --- MONKEY PATCH TO DEBUG TIMING ---
def debug_new_epoch(self, epoch):
    import time
    from naslib.utils.ranking_metrics import safe_kendalltau
    self.current_epoch = epoch

    if epoch < self.num_init:
        model = self._sample_new_model()
        self._set_scores(model)
    else:
        if len(self.next_batch) == 0:
            # 1. Train
            print("[Debug] Starting Fit...")
            t0 = time.time()
            xtrain, ytrain = self._get_train()
            self.ensemble = self._get_ensemble()
            
            # Setup semi-supervised if needed (omitted for brevity as self.semi usually False)
            
            self.ensemble.fit(xtrain, ytrain)
            t1 = time.time()
            print(f"[Debug] Fit finished in {t1-t0:.2f}s")

            # 2. Acquisition Setup
            if hasattr(self, "_get_search_acquisition"):
                acq_fn = self._get_search_acquisition(ytrain)
            else:
                acq_fn = bananas_opt.acquisition_function(
                    ensemble=self.ensemble,
                    ytrain=ytrain,
                    acq_fn_type=self.acq_fn_type,
                )

            # 3. Candidate Generation
            print(f"[Debug] Generating {self.num_candidates} candidates...")
            t2 = time.time()
            candidates = self._get_new_candidates(ytrain=ytrain)
            t3 = time.time()
            print(f"[Debug] Generated candidates in {t3-t2:.2f}s")

            # 4. Selection (Acquisition)
            print("[Debug] Selecting best candidates...")
            self.next_batch = self._get_best_candidates(candidates, acq_fn)
            if hasattr(self, "predictor_cls"):
                _record_selected_candidate_data(
                    self, candidates, self.next_batch, epoch
                )
            t4 = time.time()
            print(f"[Debug] Selection finished in {t4-t3:.2f}s")
            
            # Test data is optional: NASLib's search trainer does not create it.
            if self.test_data and self.test_accuracies:
                pred_scores = self.ensemble.query(self.test_data)
                mean_pred_scores = np.mean(pred_scores, axis=0)
                test_accuracies = np.asarray(self.test_accuracies)
                tau = safe_kendalltau(test_accuracies, mean_pred_scores)
                mse = np.mean((test_accuracies - mean_pred_scores) ** 2)
                self.surrogate_test_metrics.append(tau)
                self.surrogate_test_metrics_mse.append(mse)
                self.surrogate_validation_predictions = {
                    "epoch": int(epoch),
                    "validation_set": os.path.abspath(self.test_cache_filename),
                    "validation_set_hash": hashlib.sha256(
                        "\n".join(
                            str(arch.get_hash()) for arch in self.test_data
                        ).encode("utf-8")
                    ).hexdigest(),
                    "true_accuracy": test_accuracies.astype(float).tolist(),
                    "predicted_accuracy": mean_pred_scores.astype(float).tolist(),
                    "ensemble_std": np.std(pred_scores, axis=0).astype(float).tolist(),
                    "mean_prediction_variance": float(
                        np.mean(np.var(pred_scores, axis=0))
                    ),
                }
                tau_display = (
                    f"{tau:.4f}" if np.isfinite(tau) else "undefined"
                )
                print(
                    f"Epoch {epoch}: Surrogate validation Kendall Tau = {tau_display}, "
                    f"MSE = {mse:.6f}"
                )

        # 5. Evaluation
        print(f"[Debug] Evaluating architecture {len(self.next_batch)}...")
        t5 = time.time()
        model = self.next_batch.pop()
        self._set_scores(model)

        print(f"[Debug] Evaluation finished in {time.time()-t5:.2f}s")

    if not hasattr(self, "trajectory"):
        self.trajectory = []
    self.trajectory.append({
        "architecture": (
            {"op_indices": list(map(int, model.arch.op_indices))}
            if config.search_space == "nasbench201"
            else {"arch_string": convert_naslib_to_str(model.arch)}
        ),
        "generation": epoch,
        "predicted_accuracy": getattr(model, "predicted_accuracy", None),
        "true_accuracy": float(model.accuracy),
    })

# Apply the patch
bananas_opt.Bananas.new_epoch = debug_new_epoch
print("Monkey-patched Bananas.new_epoch for profiling.")




# =============================================================================
# STRICTLY MINIMAL PATCH: SPEED + ACCURACY FIX
# =============================================================================
import torch
import torch.nn as nn
from naslib.search_spaces.core import primitives as core_ops
from naslib.search_spaces.nasbench201 import primitives as nb201_ops
import naslib.search_spaces.nasbench201.conversions as conversions_mod
from naslib.search_spaces import NasBench201SearchSpace

print("[Patch] Applying Minimal Fixes...")

# -----------------------------------------------------------------------------
# 1. SPEED FIX: Replace the Heavy Primitives
# -----------------------------------------------------------------------------
# We replace the __init__ methods of the heavy classes. 

def fast_relu_init(self, C_in, C_out, kernel_size, stride=1, affine=True, track_running_stats=True, **kwargs):
    super(core_ops.ReLUConvBN, self).__init__(locals())
    self.kernel_size = kernel_size  # Required for get_op_name
    self.stride = stride
    self.C_in = C_in
    self.C_out = C_out
    # Speedup: No nn.Conv2d created here.

def fast_avg_pool_init(self, kernel_size, stride=1, affine=True, **kwargs):
    super(core_ops.AvgPool1x1, self).__init__(locals())
    self.kernel_size = kernel_size  # Required for get_op_name
    self.stride = stride

def fast_stem_init(self, C_in, C_out, **kwargs):
    super(core_ops.Stem, self).__init__(locals())
    self.C_in = C_in
    self.C_out = C_out

def fast_resnet_init(self, C_in, C_out, stride, affine=True, track_running_stats=True, **kwargs):
    super(nb201_ops.ResNetBasicblock, self).__init__(locals())
    self.stride = stride
    self.C_in = C_in
    self.C_out = C_out

# Apply the swaps in-place only for NB201.
if SURROGATE_SEARCH_SPACE == "nasbench201":
    core_ops.ReLUConvBN.__init__ = fast_relu_init
    core_ops.AvgPool1x1.__init__ = fast_avg_pool_init
    core_ops.Stem.__init__ = fast_stem_init
    nb201_ops.ResNetBasicblock.__init__ = fast_resnet_init
    print("[Patch] NB201 primitives are now lightweight. Graph creation should be <0.001s.")

# =============================================================================
# OPTIMIZED PATCH: HOLLOW SEARCH SPACE (SAFE MODE)
# =============================================================================
def fast_hollow_init(self, n_classes=10, in_channels=3):
    """
    Replacement __init__ that skips building the graph topology.
    """
    # Initialize parent without heavy setup
    super(NasBench201SearchSpace, self).__init__()
    
    # Essential attributes for NASLib
    self.num_classes = n_classes
    self.op_indices = None
    self.max_epoch = 199
    self.in_channels = in_channels
    self.space_name = "nasbench201"
    self.labeled_archs = None
    
    # CRITICAL: Disables graph interaction
    self.instantiate_model = False 
    self.sample_without_replacement = False

# Override get_op_indices to never look at the (non-existent) graph
def safe_get_op_indices(self):
    if self.op_indices is None:
        # Fallback if accessed before setting (should not happen in Bananas)
        raise ValueError("Attempted to access op_indices of uninitialized Hollow Graph")
    return self.op_indices

# Apply patches only for NB201.
if SURROGATE_SEARCH_SPACE == "nasbench201":
    NasBench201SearchSpace.__init__ = fast_hollow_init
    NasBench201SearchSpace.get_op_indices = safe_get_op_indices
    print("[Patch] NasBench201SearchSpace is now hollow and safe.")

if SURROGATE_SEARCH_SPACE == "nasbench201":
    search_space_cls = NasBench201SearchSpace
    default_llm_predictor_cls = LLM_NB201_Predictor
else:
    search_space_cls = NasBench301SearchSpace
    default_llm_predictor_cls = LLM_NB301_Predictor


def run_surrogate_smoke_test(predictor_cls, predictor_kwargs):
    from naslib.search_spaces.core.query_metrics import Metric
    from naslib.utils.ranking_metrics import safe_kendalltau

    if config.search_space != "nasbench301":
        raise ValueError("--smoke is currently supported only for NB301.")

    smoke_search_space = NasBench301SearchSpace()
    smoke_search_space.instantiate_model = False
    optimizer = Bananas(config)
    optimizer.adapt_search_space(
        smoke_search_space, dataset_api=dataset_api
    )
    if len(optimizer.test_data) != optimizer.test_size:
        raise RuntimeError(
            f"Smoke test expected {optimizer.test_size} held-out architectures, "
            f"found {len(optimizer.test_data)}."
        )

    train_architectures = []
    train_accuracies = []
    seen = set()
    max_attempts = args.smoke_train_size * 20
    attempts = 0
    while len(train_architectures) < args.smoke_train_size:
        if attempts >= max_attempts:
            raise RuntimeError(
                f"Could only sample {len(train_architectures)} unique training "
                f"architectures for the smoke test."
            )
        attempts += 1
        model = optimizer._sample_new_model()
        if model.arch_hash in seen:
            continue
        accuracy = model.arch.query(
            Metric.VAL_ACCURACY,
            config.dataset,
            dataset_api=dataset_api,
        )
        if accuracy is None or not np.isfinite(accuracy):
            raise RuntimeError(
                f"Missing validation accuracy for smoke architecture "
                f"{model.arch_hash}."
            )
        seen.add(model.arch_hash)
        train_architectures.append(model.arch)
        train_accuracies.append(float(accuracy))

    predictor = predictor_cls(**predictor_kwargs)
    predictor.fit(train_architectures, train_accuracies)
    predictions = np.asarray(predictor.query(optimizer.test_data)).reshape(-1)
    test_accuracies = np.asarray(optimizer.test_accuracies, dtype=float)
    if predictions.size != test_accuracies.size:
        raise ValueError(
            f"Smoke predictor returned {predictions.size} values for "
            f"{test_accuracies.size} held-out architectures."
        )

    mean_predictions = np.full(
        test_accuracies.shape, np.mean(train_accuracies), dtype=float
    )
    mean_mse = float(np.mean((test_accuracies - mean_predictions) ** 2))
    surrogate_mse = float(np.mean((test_accuracies - predictions) ** 2))
    surrogate_tau = safe_kendalltau(test_accuracies, predictions)

    random = np.random.RandomState(args.seed)
    random_taus = []
    random_mses = []
    for _ in range(args.smoke_random_trials):
        random_predictions = random.choice(
            train_accuracies, size=test_accuracies.size, replace=True
        )
        tau = safe_kendalltau(test_accuracies, random_predictions)
        if np.isfinite(tau):
            random_taus.append(tau)
        random_mses.append(
            np.mean((test_accuracies - random_predictions) ** 2)
        )
    if not random_taus:
        raise RuntimeError("Random baseline produced no defined Kendall tau.")
    random_tau_95 = float(np.quantile(random_taus, 0.95))

    cache_stats = getattr(predictor.cache_loader, "coverage_stats", None) or {
        "corpus_coverage": 0.0, "unique_queried": 0
    }
    print(
        f"Smoke set: train={len(train_architectures)}, "
        f"holdout={len(optimizer.test_data)}"
    )
    print(
        f"Mean baseline: tau=undefined, mse={mean_mse:.6f}; "
        f"random baseline: tau mean={np.mean(random_taus):.4f}, "
        f"95th percentile={random_tau_95:.4f}, "
        f"mse={np.mean(random_mses):.6f}"
    )
    tau_display = (
        f"{surrogate_tau:.4f}"
        if np.isfinite(surrogate_tau)
        else "undefined"
    )
    print(
        f"Surrogate: tau={tau_display}, mse={surrogate_mse:.6f}; "
        f"embedding coverage={cache_stats['corpus_coverage']:.1%} "
        f"({cache_stats['unique_queried']} unique architectures)"
    )

    passed = (
        np.isfinite(surrogate_tau)
        and surrogate_tau > random_tau_95
        and surrogate_mse < mean_mse
    )
    print(
        "SMOKE RESULT: "
        + ("PASS" if passed else "FAIL; do not start full evolution yet.")
    )
    if not passed:
        raise SystemExit(1)


if args.smoke:
    run_surrogate_smoke_test(
        default_llm_predictor_cls,
        _model_module.build_predictor_kwargs(surrogate_config),
    )
    raise SystemExit(0)


for i in range(NUM_TRIALS):
    print(f"\n\n=== TRIAL {i+1}/{NUM_TRIALS} ===")
    config.search.seed = args.seed*(i+1)
    import random as _py_random
    _py_random.seed(config.search.seed)  # crossover uses the stdlib RNG
    config.seed = config.search.seed
    
    def run_experiment(optimizer_name, predictor_cls=None, predictor_kwargs=None):
        p_name = predictor_cls.__name__ if predictor_cls else "Default"
        print(f"\n\n>>> RUNNING: {optimizer_name} (Predictor: {p_name}) <<<")
        
        if p_name in {"LLM_NB201_Predictor", "LLM_NB301_Predictor"}:
            base_pred = predictor_kwargs['base_predictor_cls'].__name__
            config.optimizer = f"{p_name}_{base_pred}_{optimizer_name}"
        else:
            config.optimizer = f"{p_name}_{optimizer_name}"
        set_config_save()

        # 1. Select Optimizer. The evolved policy is the actual optimizer
        # instance, not a class that is merely imported and ignored.
        if optimizer_name == "rea":
            optimizer = RegularizedEvolution(config)
        elif optimizer_name == "bananas":
            optimizer_cls = _model_module.SurrogateUsageOptimizer
            if not issubclass(optimizer_cls, Bananas):
                raise TypeError("SurrogateUsageOptimizer must subclass NASLib Bananas.")
            optimizer = optimizer_cls(
                config,
                predictor_cls=predictor_cls,
                predictor_kwargs=predictor_kwargs,
            )
        elif optimizer_name == "npenas":
            optimizer = Npenas(config)
        
        # 2. Setup the configured search space.
        search_space = search_space_cls()
        if config.search_space == "nasbench301":
            # Surrogate search only needs compact genotypes and labeled table
            # lookups; constructing every operation graph is prohibitively
            # expensive for the fixed test set.
            search_space.instantiate_model = False
        print("dataset_api is None:", dataset_api is None)
        optimizer.adapt_search_space(search_space, dataset_api=dataset_api)
        if config.search_space == "nasbench301" and optimizer_name == "bananas":
            split = len(optimizer.test_data) // 2
            if split < 2 or len(optimizer.test_data) - split < 2:
                raise RuntimeError(
                    "NB301 requires at least four fixed holdout architectures "
                    "to separate evolution fitness from final reporting."
                )
            optimizer.report_test_data = optimizer.test_data[split:]
            optimizer.report_test_accuracies = np.asarray(
                optimizer.test_accuracies[split:], dtype=float
            )
            optimizer.test_data = optimizer.test_data[:split]
            optimizer.test_accuracies = optimizer.test_accuracies[:split]

        
        # 3. INJECT CUSTOM PREDICTOR
        if predictor_cls is not None and not hasattr(optimizer, "predictor_cls"):
            print(f"Injecting Custom Predictor: {p_name}")
            
            if optimizer_name == "bananas":
                # --- MONKEY PATCHING ENSEMBLE ---
                def _get_custom_ensemble(self):
                    ensemble = Ensemble(num_ensemble=self.num_ensemble, ss_type=self.ss_type, predictor_type=self.predictor_type, config=self.config, zc=self.zc)
                    # CHANGE: Create 3 instances matching the given custom predictor
                    ensemble.ensemble = [
                        predictor_cls(**predictor_kwargs) 
                        for _ in range(self.num_ensemble)
                    ]
                    # try:
                    #     print("Ensemble Predictor Hyperparameters:")
                    #     print(ensemble.ensemble[0].default_hyperparams)
                    # except:
                    #     print("Predictor has no default_hyperparams attribute.")
                    return ensemble

                optimizer._get_ensemble = types.MethodType(_get_custom_ensemble, optimizer)
                # --- END MONKEY PATCHING ---
            else:
                optimizer.predictor = predictor_cls(**predictor_kwargs)
        
        # 4. Run Search
        create_exp_dir(config.save)
        create_exp_dir(config.save + "/search")
        create_exp_dir(config.save + "/eval")
        write_config_to_file()
        trainer = Trainer(optimizer, config, lightweight_output=True)
        trainer.search() 


        # Access the optimizer instance from the trainer
        optimizer = trainer.optimizer
        trajectory = getattr(optimizer, "trajectory", [])
        guided_accuracies = [
            float(row["true_accuracy"])
            for row in trajectory
            if row.get("generation", -1) >= config.search.num_init
            and row.get("true_accuracy") is not None
            and np.isfinite(float(row["true_accuracy"]))
        ]
        if not guided_accuracies:
            raise RuntimeError(
                "The search produced no valid guided architecture evaluations; "
                "refusing to report a successful fitness."
            )
        random_start_accuracies = [
            float(row["true_accuracy"])
            for row in trajectory
            if row.get("generation", -1) < config.search.num_init
            and row.get("true_accuracy") is not None
            and np.isfinite(float(row["true_accuracy"]))
        ]
        if not random_start_accuracies:
            raise RuntimeError(
                "The search produced no valid random-start architectures for "
                "comparison."
            )
        guided_best_accuracy = max(guided_accuracies)
        guided_mean_accuracy = float(np.mean(guided_accuracies))
        random_start_best_accuracy = max(random_start_accuracies)
        search_gain = guided_best_accuracy - random_start_best_accuracy

        report_test_predictions = None
        if config.search_space == "nasbench301":
            if not getattr(optimizer, "report_test_data", None):
                raise RuntimeError("The independent NB301 report holdout is missing.")
            if getattr(optimizer, "ensemble", None) is None:
                raise RuntimeError("The evolved predictor was never fitted.")
            report_scores = np.asarray(
                optimizer.ensemble.query(optimizer.report_test_data)
            )
            report_mean = (
                report_scores if report_scores.ndim == 1
                else np.mean(report_scores, axis=0)
            )
            report_truth = np.asarray(optimizer.report_test_accuracies, dtype=float)
            report_tau = safe_kendalltau(report_truth, report_mean)
            report_mse = float(np.mean((report_truth - report_mean) ** 2))
            report_test_predictions = {
                "true_accuracy": report_truth.astype(float).tolist(),
                "predicted_accuracy": np.asarray(report_mean, dtype=float).tolist(),
                "kendall_tau": (
                    float(report_tau) if np.isfinite(report_tau) else None
                ),
                "mse": report_mse,
                "holdout_hash": hashlib.sha256(
                    "\n".join(
                        str(arch.get_hash()) for arch in optimizer.report_test_data
                    ).encode("utf-8")
                ).hexdigest(),
            }

        #save trajectory if available
        if hasattr(optimizer, "trajectory") and DEBUG:
            trajectory_path = os.path.join(
                config.save,
                f"trajectory_trial_{i}_seed_{config.search.seed}.json"
            )
            with open(trajectory_path, "w") as f:
                json.dump(optimizer.trajectory, f, indent=2)
            print(f"Trajectory saved to {trajectory_path}")
        else:
            print("No trajectory found on optimizer.")
        if hasattr(optimizer, "candidate_log") and DEBUG:
            candidate_path = os.path.join(
                config.save,
                f"candidate_log_trial_{i}_seed_{config.search.seed}.json"
            )
            
            with open(candidate_path, "w") as f:
                json.dump(optimizer.candidate_log, f, indent=2)
            surrogate_data_plots(config.save, sel = False)
            surrogate_data_plots(config.save, sel = True)
            print(f"Candidate log saved to {candidate_path}")
        else:
            print("No candidate_log found on optimizer.")
        # Retrieve the stored metrics
        if hasattr(optimizer, 'surrogate_test_metrics') and len(optimizer.surrogate_test_metrics) > 0:
            metrics_tau = optimizer.surrogate_test_metrics
            metrics_mse = optimizer.surrogate_test_metrics_mse if hasattr(optimizer, 'surrogate_test_metrics_mse') else []
            epochs = list(range(len(metrics_tau)))

            # Save metrics to JSON file for later analysis
            # Create a unique experiment identifier
            predictor_type = (
                p_name
                if p_name not in {"LLM_NB201_Predictor", "LLM_NB301_Predictor"}
                else f"LLM_{predictor_kwargs['base_predictor_cls'].__name__}"
            )
            experiment_id = f"{predictor_type}_{optimizer_name}"
            ensemble = getattr(optimizer, "ensemble", None)
            ensemble_predictors = getattr(ensemble, "ensemble", [])
            cache_loader = (
                getattr(ensemble_predictors[0], "cache_loader", None)
                if ensemble_predictors
                else None
            )
            
            metrics_data = {
                'experiment_id': experiment_id,
                'optimizer_type': optimizer_name,
                'predictor_class': p_name,
                'base_predictor': (
                    predictor_kwargs.get('base_predictor_cls').__name__
                    if p_name in {"LLM_NB201_Predictor", "LLM_NB301_Predictor"}
                    else None
                ),
                'surrogate_type': SURROGATE,
                'uses_llm': p_name in {"LLM_NB201_Predictor", "LLM_NB301_Predictor"},
                'dataset': config.dataset,
                'seed': config.search.seed,
                'trial': i,
                'epochs': epochs,
                'kendall_tau': metrics_tau,
                'mse': metrics_mse,
                'validation_predictions': getattr(
                    optimizer, "surrogate_validation_predictions", None
                ),
                'test_predictions': report_test_predictions,
                'guided_best_accuracy': guided_best_accuracy,
                'guided_mean_accuracy': guided_mean_accuracy,
                'random_start_best_accuracy': random_start_best_accuracy,
                'search_gain': search_gain,
                'model_features': {
                    "predictor_config": {
                        key: value
                        for key, value in surrogate_config.items()
                        if key != "corpus_path"
                    },
                    "search_policy_config": search_policy_config,
                    "search_policy_class": optimizer.__class__.__name__,
                    "search_budget": {
                        "num_init": int(config.search.num_init),
                        "batch_size": int(config.search.k),
                        "epochs": int(config.search.epochs),
                        "num_candidates": int(config.search.num_candidates),
                        "num_ensemble": int(config.search.num_ensemble),
                    },
                    "policy_ast": _policy_ast_features(
                        _model_module.SurrogateUsageOptimizer
                    ),
                },
                'embedding_cache': getattr(
                    cache_loader, "coverage_stats", None
                ),
                'effective_model_signature': effective_model_signature,
                'config_str': config.optimizer
            }
            
            metrics_path = os.path.join(config.save, f"surrogate_metrics_trial_{i}_seed_{config.search.seed}.json")
            with open(metrics_path, 'w') as f:
                json.dump(metrics_data, f, indent=2)
            print(f"Surrogate metrics saved to {metrics_path}")

            # Plot individual trial with dual panels
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
            
            # Plot Kendall Tau
            ax1.plot(epochs, metrics_tau, marker='o', linestyle='-', color='b', label='Kendall Tau')
            ax1.set_title(f'Surrogate Kendall Tau on Test Set ({config.optimizer})')
            ax1.set_xlabel('Search Iterations (Model Updates)')
            ax1.set_ylabel('Kendall Tau')
            ax1.grid(True)
            ax1.legend()
            
            # Plot MSE (if available)
            if metrics_mse:
                ax2.plot(epochs, metrics_mse, marker='s', linestyle='-', color='r', label='MSE')
                ax2.set_title(f'Surrogate MSE on Test Set ({config.optimizer})')
                ax2.set_xlabel('Search Iterations (Model Updates)')
                ax2.set_ylabel('MSE')
                ax2.grid(True)
                ax2.legend()
            else:
                ax2.text(0.5, 0.5, 'MSE data not available', 
                        ha='center', va='center', transform=ax2.transAxes)
            
            plt.tight_layout()
            
            # Save the plot
            plot_path = os.path.join(config.save, f"surrogate_test_metrics_trial_{i}_seed_{config.search.seed}.png")
            plt.savefig(plot_path)
            print(f"Surrogate metrics plot saved to {plot_path}")
            plt.close()
    
            return trainer.optimizer.history


# ----------------------------
# Run experiment
# ----------------------------

if not RUN_BASELINES or RUN_ALL:
    start_time = time.time()

    history = run_experiment(
        "bananas",
        predictor_cls=default_llm_predictor_cls,
        predictor_kwargs=_model_module.build_predictor_kwargs(surrogate_config),
    )

    metrics_path = os.path.join(
        config.save, f"surrogate_metrics_trial_{i}_seed_{config.search.seed}.json"
    )
    if not os.path.isfile(metrics_path):
        raise RuntimeError(
            f"Surrogate evaluation did not produce metrics: {metrics_path}"
        )
    with open(metrics_path) as metrics_file:
        metrics_data = json.load(metrics_file)
    if not metrics_data["kendall_tau"] or not metrics_data["mse"]:
        raise RuntimeError(
            f"Surrogate evaluation produced no held-out metrics: {metrics_path}"
        )
    final_kendall_tau = float(metrics_data["kendall_tau"][-1])
    final_mse = float(metrics_data["mse"][-1])
    guided_best_accuracy = float(metrics_data["guided_best_accuracy"])
    search_gain = float(metrics_data["search_gain"])
    fitness = (final_kendall_tau, final_mse, search_gain)
    if not all(np.isfinite(value) for value in fitness):
        raise RuntimeError(f"NB301 produced non-finite fitness values: {fitness}")

    # Write LLM-GE results file
    os.makedirs(SURROGATE_RESULTS_DIR, exist_ok=True)
    filename = os.path.abspath(os.path.join(SURROGATE_RESULTS_DIR, f'{gene_id}_results.txt'))
    with open(filename, 'w') as _f:
        _f.write(",".join(str(value) for value in fitness))

    print(f"Results written to {filename}")
    print(
        f"  Kendall Tau: "
        f"{final_kendall_tau:.4f}"
        if np.isfinite(final_kendall_tau)
        else "  Kendall Tau: undefined"
    )
    print(f"  MSE:         {final_mse:.6f}")
    print(f"  Search gain over random start: {search_gain:.4f}")
    print('=' * 120); print('job done'); print('=' * 120)
