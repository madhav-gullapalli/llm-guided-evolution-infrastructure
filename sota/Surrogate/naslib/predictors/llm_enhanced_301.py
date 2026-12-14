import numpy as np
import pandas as pd
import json
from pathlib import Path
from sklearn.decomposition import PCA

# NASLib Utilities for 301
from naslib.search_spaces.nasbench301.conversions import (
    convert_naslib_to_genotype,
    convert_genotype_to_str,
    Genotype,
)
from naslib.search_spaces.core.graph import Graph

#logger = logging.getLogger(__name__)

# ==========================================
# GLOBAL DEBUG FLAG
# ==========================================
#DEBUG_LOGGING = False

#def debug_log(msg):
#    if DEBUG_LOGGING:
#        print(f"[DEBUG] {msg}")
#        logger.debug(msg)

# ==========================================
# Workflow:
# NASLib NB301 architecture -> generated source -> CodeBERT embedding -> base surrogate predictor
# ==========================================

# ==========================================
# 1. PRE-COMPUTED EMBEDDING CACHE LOADER
# ==========================================
class EmbeddingCacheLoader:
    _instance = None
    _cache = {}
    MODEL_NAME = "microsoft/codebert-base"

    def __new__(
        cls,
        corpus_path=None,
        embedding_col="codebert_pytorch_code_exclude_helper_fp32_embedding",
    ):
        if cls._instance is None:
            cls._instance = super(EmbeddingCacheLoader, cls).__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(
        self,
        corpus_path=None,
        embedding_col="codebert_pytorch_code_exclude_helper_fp32_embedding",
    ):
        if self._initialized:
            return
        if corpus_path is None:
            raise ValueError("corpus_path must be provided on first initialization")

        self.corpus_path = corpus_path
        self.embedding_col = embedding_col
        self._encoder_model = None
        self._encoder_tokenizer = None
        self._encoder_device = None
        self._requested_architectures = set()
        self._runtime_architectures = set()
        self._load_corpus()
        self._initialized = True

    def _load_corpus(self):
        print(f"[Cache Loader] Loading embeddings from {self.corpus_path}...")
        path = Path(self.corpus_path)
        if path.suffix == ".pkl":
            dataframe = pd.read_pickle(path)
        else:
            dataframe = pd.read_csv(path)

        missing_columns = {
            "arch_string",
            self.embedding_col,
        }.difference(dataframe.columns)
        if missing_columns:
            raise KeyError(
                f"Embedding corpus {path} is missing required column(s): "
                f"{', '.join(sorted(missing_columns))}"
            )
        if dataframe.empty:
            raise ValueError(f"Embedding corpus contains no rows: {path}")

        def parse_embedding(value):
            if isinstance(value, (np.ndarray, list)):
                embedding = np.asarray(value, dtype=np.float32)
            else:
                value = str(value).strip()
                try:
                    parsed = json.loads(value)
                except (TypeError, ValueError, json.JSONDecodeError):
                    from ast import literal_eval

                    parsed = literal_eval(value)
                embedding = np.asarray(parsed, dtype=np.float32)
            if embedding.ndim != 1 or embedding.size == 0:
                raise ValueError(
                    f"Expected a non-empty 1D embedding, found shape "
                    f"{embedding.shape}"
                )
            if not np.isfinite(embedding).all():
                raise ValueError("Embedding corpus contains non-finite values")
            return embedding

        embeddings = [
            parse_embedding(value) for value in dataframe[self.embedding_col]
        ]
        dimensions = {embedding.size for embedding in embeddings}
        if len(dimensions) != 1:
            raise ValueError(
                f"Embedding corpus contains inconsistent dimensions: "
                f"{sorted(dimensions)}"
            )

        EmbeddingCacheLoader._cache = dict(
            zip(dataframe["arch_string"], embeddings)
        )
        if len(EmbeddingCacheLoader._cache) != len(dataframe):
            raise ValueError("Embedding corpus contains duplicate architecture keys")
        self._corpus_architectures = frozenset(EmbeddingCacheLoader._cache)
        self.embedding_dim = dimensions.pop()
        print(
            f"[Cache Loader] Successfully loaded "
            f"{len(EmbeddingCacheLoader._cache)} embeddings "
            f"({self.embedding_dim} dimensions)."
        )

    def has_embedding(self, arch_string):
        return arch_string in EmbeddingCacheLoader._cache

    @property
    def coverage_stats(self):
        requested = len(self._requested_architectures)
        corpus_hits = len(
            self._requested_architectures & self._corpus_architectures
        )
        return {
            "unique_queried": requested,
            "corpus_hits": corpus_hits,
            "corpus_misses": requested - corpus_hits,
            "corpus_coverage": corpus_hits / requested if requested else None,
            "on_demand_embeddings": len(self._runtime_architectures),
        }

    def _load_encoder(self):
        if self._encoder_model is not None:
            return
        if "codebert" not in self.embedding_col.lower():
            raise RuntimeError(
                f"Cannot generate missing embeddings for {self.embedding_col!r}; "
                "on-demand encoding is configured for CodeBERT only."
            )

        import torch
        from transformers import AutoConfig, AutoModel, AutoTokenizer

        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.MODEL_NAME, local_files_only=True
            )
            model = AutoModel.from_pretrained(
                self.MODEL_NAME, local_files_only=True
            )
        except (OSError, AttributeError) as load_error:
            from huggingface_hub.constants import HF_HUB_CACHE

            snapshots_path = (
                Path(HF_HUB_CACHE)
                / "models--microsoft--codebert-base"
                / "snapshots"
            )
            snapshots = sorted(
                path for path in snapshots_path.iterdir() if path.is_dir()
            ) if snapshots_path.is_dir() else []
            config_snapshot = next(
                (path for path in snapshots if (path / "config.json").is_file()),
                None,
            )
            tokenizer_snapshot = next(
                (
                    path
                    for path in snapshots
                    if all(
                        (path / filename).is_file()
                        for filename in ("vocab.json", "merges.txt")
                    )
                ),
                None,
            )
            weights_snapshot = next(
                (
                    path
                    for path in snapshots
                    if any(
                        (path / filename).is_file()
                        for filename in ("model.safetensors", "pytorch_model.bin")
                    )
                ),
                None,
            )
            if not all(
                (config_snapshot, tokenizer_snapshot, weights_snapshot)
            ):
                raise RuntimeError(
                    f"CodeBERT is not available as a complete local Hugging "
                    f"Face snapshot. Pre-cache {self.MODEL_NAME} before "
                    "starting NB301 search; network downloads are disabled."
                ) from load_error
            try:
                config = AutoConfig.from_pretrained(
                    config_snapshot, local_files_only=True
                )
                tokenizer = AutoTokenizer.from_pretrained(
                    tokenizer_snapshot, local_files_only=True
                )
                model = AutoModel.from_pretrained(
                    weights_snapshot,
                    config=config,
                    local_files_only=True,
                )
            except (OSError, AttributeError, ValueError) as cache_error:
                raise RuntimeError(
                    f"Could not load cached CodeBERT configuration, tokenizer, "
                    f"and weights for {self.MODEL_NAME}."
                ) from cache_error

        self._encoder_device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self._encoder_model = model.to(self._encoder_device)
        self._encoder_model.eval()
        self._encoder_tokenizer = tokenizer
        if self._encoder_model.config.hidden_size != self.embedding_dim:
            raise ValueError(
                f"CodeBERT produces {self._encoder_model.config.hidden_size}-D "
                f"embeddings, but the corpus contains {self.embedding_dim}-D "
                "embeddings."
            )
        print(
            f"[Cache Loader] Loaded local {self.MODEL_NAME} on "
            f"{self._encoder_device} for unseen architectures."
        )

    def _encode_code(self, code_strings):
        import torch

        self._load_encoder()
        tokenizer_limit = getattr(
            self._encoder_tokenizer, "model_max_length", 512
        )
        if tokenizer_limit is None or tokenizer_limit > 1_000_000:
            tokenizer_limit = 512
        config_limit = getattr(
            self._encoder_model.config, "max_position_embeddings", 512
        )
        max_length = min(2048, tokenizer_limit, config_limit)
        vectors = []

        with torch.inference_mode():
            for start in range(0, len(code_strings), 16):
                encoded = self._encoder_tokenizer(
                    code_strings[start : start + 16],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                input_ids = encoded["input_ids"].to(self._encoder_device)
                attention_mask = encoded["attention_mask"].to(
                    self._encoder_device
                )
                output = self._encoder_model(
                    input_ids=input_ids, attention_mask=attention_mask
                )
                mask = attention_mask.unsqueeze(-1).to(
                    output.last_hidden_state.dtype
                )
                pooled = (output.last_hidden_state * mask).sum(dim=1) / mask.sum(
                    dim=1
                ).clamp(min=1e-9)
                vectors.append(pooled.cpu().numpy().astype(np.float32))
        return np.vstack(vectors)

    def get_embeddings(self, arch_strings, code_by_architecture=None):
        code_by_architecture = code_by_architecture or {}
        missing = list(
            dict.fromkeys(
                key
                for key in arch_strings
                if key not in EmbeddingCacheLoader._cache
            )
        )
        if missing:
            absent_code = [
                key for key in missing if not code_by_architecture.get(key)
            ]
            if absent_code:
                raise KeyError(
                    f"No generated architecture code supplied for "
                    f"{len(absent_code)} uncached NB301 architecture(s)."
                )
            new_embeddings = self._encode_code(
                [code_by_architecture[key] for key in missing]
            )
            if new_embeddings.shape != (len(missing), self.embedding_dim):
                raise ValueError(
                    f"On-demand encoder returned shape {new_embeddings.shape}; "
                    f"expected {(len(missing), self.embedding_dim)}."
                )
            for key, embedding in zip(missing, new_embeddings):
                EmbeddingCacheLoader._cache[key] = embedding
                self._runtime_architectures.add(key)

        self._requested_architectures.update(arch_strings)
        result = np.vstack(
            [EmbeddingCacheLoader._cache[key] for key in arch_strings]
        )
        if self._requested_architectures:
            covered = len(
                self._requested_architectures & self._corpus_architectures
            )
            total = len(self._requested_architectures)
            print(
                f"[Cache Loader] Corpus coverage: {covered}/{total} unique "
                f"queried architectures ({covered / total:.1%}); "
                f"on-demand embeddings: {len(self._runtime_architectures)}.",
                flush=True,
            )
        return result

# ==========================================
# 2. NB301 ARCHITECTURE STRINGIFIER
# ==========================================
class NB301Stringifier:
    def __init__(self, include_primitives=False):
        self.include_primitives = include_primitives

    def stringify(self, arch):
        try:
            # 1. PRIORITY: Check for explicit genotype accessor (Works with Hollow Patch)
            if hasattr(arch, 'get_genotype'):
                genotype = arch.get_genotype()
            
            # 2. Check if it's already a Genotype (named tuple)
            elif hasattr(arch, 'normal') and hasattr(arch, 'reduce'):
                genotype = arch
            
            # 3. FALLBACK: Standard NASLib Graph conversion (Only for full, unpatched graphs)
            elif isinstance(arch, Graph):
                genotype = convert_naslib_to_genotype(arch)
            
            else:
                raise TypeError(f"Unknown architecture object type: {type(arch)}")
                
        except Exception as e:
            print(f"[Stringifier Error] Could not convert {type(arch)} to Genotype.")
            raise e

        # 1. Stringify Cells
        normal_cell_def = self._stringify_cell_class(genotype.normal, "NormalCell", reduction=False)
        reduce_cell_def = self._stringify_cell_class(genotype.reduce, "ReductionCell", reduction=True)

        full_code = []

        # 2. Optionally include Primitives
        if self.include_primitives:
            full_code.append(self._get_primitives())
            full_code.append("")

        # 3. Add Cell Definitions (Backbone removed)
        full_code.append(normal_cell_def)
        full_code.append("")
        full_code.append(reduce_cell_def)

        return "\n".join(full_code)

    def _stringify_cell_class(self, cell_ops, class_name, reduction):
        # 1. PRE-PROCESS EDGES (Avoid Dictionary Collisions & Identify Zero/Identity)
        processed_edges = []
        for i, (op_name, src_idx) in enumerate(cell_ops):
            dst_node = 2 + (i // 2)
            stride = 2 if reduction and src_idx < 2 else 1
            
            # Smart Logic: 'zero' is cut. 'skip_connect' w/ stride 1 is identity.
            is_zero = (op_name == 'zero') or (op_name == 'none')
            is_identity = (op_name == 'skip_connect' and stride == 1)
            
            processed_edges.append({
                'layer_name': f"edge_{i}_op", # Unique name for every edge
                'op_name': op_name,
                'src': src_idx,
                'dst': dst_node,
                'stride': stride,
                'is_zero': is_zero,
                'is_identity': is_identity
            })

        lines = [f"class {class_name}(nn.Module):"]
        lines.append("    def __init__(self, channels):")
        lines.append("        super().__init__()")

        if reduction:
            c_in = "channels // 2"
        else:
            c_in = "channels"

        lines.append(f"        self.preprocess0 = ReLU_Conv2d_BatchNorm({c_in}, channels, 1, 1, 0, affine=False)")
        lines.append(f"        self.preprocess1 = ReLU_Conv2d_BatchNorm({c_in}, channels, 1, 1, 0, affine=False)")
        
        # 2. GENERATE LAYERS
        for edge in processed_edges:
            if edge['is_zero'] or edge['is_identity']:
                continue
            
            # Generate code for actual operations
            if self.include_primitives:
                op_code = self._get_short_op_code(edge['op_name'], edge['stride'])
            else:
                op_code = self._get_descriptive_op_call(edge['op_name'], edge['stride'])
                
            lines.append(f"        self.{edge['layer_name']} = {op_code}")

        lines.append("")
        lines.append("    def forward(self, s0, s1):")
        lines.append("        s0 = self.preprocess0(s0)")
        lines.append("        s1 = self.preprocess1(s1)")
        
        # 3. GENERATE FORWARD PASS
        # Iterate through intermediate nodes (2, 3, 4, 5)
        for node_idx in range(2, 6):
            # NB301: Each node sums inputs from 2 specific edges
            edge_a = processed_edges[(node_idx - 2) * 2]
            edge_b = processed_edges[(node_idx - 2) * 2 + 1]
            
            inputs = []
            for edge in [edge_a, edge_b]:
                if edge['is_zero']:
                    continue
                
                input_var = f"s{edge['src']}"
                if edge['is_identity']:
                    inputs.append(input_var)
                else:
                    inputs.append(f"self.{edge['layer_name']}({input_var})")
            
            if not inputs:
                # If both edges are zero/dead
                lines.append(f"        s{node_idx} = torch.zeros_like(s0)")
            else:
                lines.append(f"        s{node_idx} = {' + '.join(inputs)}")

        # NB301/DARTS concatenates the outputs of all intermediate nodes (2,3,4,5)
        lines.append(f"        return torch.cat([s2, s3, s4, s5], dim=1)")
        
        return "\n".join(lines)

    def _get_short_op_code(self, op_name, stride):
        """Used when include_primitives=True"""
        if op_name == 'skip_connect':
            # This branch only hit if stride != 1 (FactorizedReduce)
            return "FactorizedReduce(channels)" 
        elif op_name == 'sep_conv_3x3': return f"SepConv(channels, 3, {stride}, 1)"
        elif op_name == 'sep_conv_5x5': return f"SepConv(channels, 5, {stride}, 2)"
        elif op_name == 'dil_conv_3x3': return f"DilConv(channels, 3, {stride}, 2, 2)"
        elif op_name == 'dil_conv_5x5': return f"DilConv(channels, 5, {stride}, 4, 2)"
        elif op_name == 'max_pool_3x3': return f"nn.MaxPool2d(3, stride={stride}, padding=1)"
        elif op_name == 'avg_pool_3x3': return f"nn.AvgPool2d(3, stride={stride}, padding=1, count_include_pad=False)"
        return "Zero()"

    def _get_descriptive_op_call(self, op_name, stride):
        """Used when include_primitives=False"""
        if op_name == 'skip_connect':
            # Only hit if stride != 1
            return "FactorizedReduce(channels, stride=2)"
        elif op_name == 'sep_conv_3x3': 
            return f"SeparableConv2d_BatchNorm_ReLU(channels, kernel_size=3, stride={stride}, padding=1)"
        elif op_name == 'sep_conv_5x5': 
            return f"SeparableConv2d_BatchNorm_ReLU(channels, kernel_size=5, stride={stride}, padding=2)"
        elif op_name == 'dil_conv_3x3': 
            return f"DilatedConv2d_BatchNorm_ReLU(channels, kernel_size=3, stride={stride}, padding=2, dilation=2)"
        elif op_name == 'dil_conv_5x5': 
            return f"DilatedConv2d_BatchNorm_ReLU(channels, kernel_size=5, stride={stride}, padding=4, dilation=2)"
        elif op_name == 'max_pool_3x3': 
            return f"MaxPool2d(kernel_size=3, stride={stride}, padding=1)"
        elif op_name == 'avg_pool_3x3': 
            return f"AvgPool2d(kernel_size=3, stride={stride}, padding=1)"
        return "Zero()"

    def _get_primitives(self):
        return """
class DilConv(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, dilation, affine=True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels, affine=affine),
        )
    def forward(self, x): return self.op(x)

class SepConv(nn.Module):
    def __init__(self, channels, kernel_size, stride, padding, affine=True):
        super().__init__()
        self.op = nn.Sequential(
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=stride, padding=padding, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels, affine=affine),
            nn.ReLU(inplace=False),
            nn.Conv2d(channels, channels, kernel_size=kernel_size, stride=1, padding=padding, groups=channels, bias=False),
            nn.Conv2d(channels, channels, kernel_size=1, padding=0, bias=False),
            nn.BatchNorm2d(channels, affine=affine),
        )
    def forward(self, x): return self.op(x)

class FactorizedReduce(nn.Module):
    def __init__(self, channels, affine=True):
        super().__init__()
        assert channels % 2 == 0
        self.relu = nn.ReLU(inplace=False)
        self.conv_1 = nn.Conv2d(channels, channels // 2, 1, stride=2, padding=0, bias=False)
        self.conv_2 = nn.Conv2d(channels, channels // 2, 1, stride=2, padding=0, bias=False) 
        self.bn = nn.BatchNorm2d(channels, affine=affine)
    def forward(self, x):
        x = self.relu(x)
        out = torch.cat([self.conv_1(x), self.conv_2(x[:,:,1:,1:])], dim=1)
        return self.bn(out)
"""

# ==========================================
# 3. THE LLM PREDICTOR WRAPPER
# ==========================================
def architecture_features(compact):
    """Edge/op one-hots plus op counts and node depths for a compact NB301 genotype."""
    features = []
    for cell in compact:
        onehot = np.zeros((14, 7), dtype=np.float32)
        counts = np.zeros(7, dtype=np.float32)
        depth = [0, 0]
        for node in range(4):
            edges = cell[2 * node: 2 * node + 2]
            for source, op in edges:
                onehot[sum(range(2, node + 2)) + source, op] = 1
                counts[op] += 1
            depth.append(1 + max(depth[source] for source, _ in edges))
        features.extend([onehot.ravel(), counts,
                         np.asarray(depth[2:], dtype=np.float32)])
    return np.concatenate(features)


class LLM_NB301_Predictor:
    def __init__(
        self,
        base_predictor_cls,
        corpus_path,
        embedding_col="codebert_pytorch_code_exclude_helper_fp32_embedding",
        use_pca=True,
        pca_components=128,
        include_primitives=False,
        feature_mode="codebert",
        **kwargs,
    ):
        """
        Args:
            include_primitives (bool): 
                If True: Includes Helper Class defs (SepConv, etc) and uses concise op calls.
                If False: Excludes Class defs and uses verbose, descriptive op calls.
        """
        if feature_mode not in ("codebert", "arch", "hybrid"):
            raise ValueError(f"Unknown feature_mode: {feature_mode}")
        self.feature_mode = feature_mode
        self.cache_loader = (
            None if feature_mode == "arch"
            else EmbeddingCacheLoader(corpus_path, embedding_col)
        )
        
        # PASS TOGGLE TO STRINGIFIER
        self.stringifier = NB301Stringifier(include_primitives=include_primitives)
        
        self.predictor = base_predictor_cls(encoding_type=None, **kwargs)
        self.use_pca = use_pca
        self.pca_components = pca_components
        self.pca = None
        self._debug_printed = False

    def _get_arch_string(self, arch):
        """Convert an NB301 architecture to the corpus key format."""
        if hasattr(arch, "get_genotype"):
            return convert_genotype_to_str(arch.get_genotype())
        if isinstance(arch, Genotype) or (
            hasattr(arch, "normal") and hasattr(arch, "reduce")
        ):
            return convert_genotype_to_str(arch)
        if isinstance(arch, Graph):
            return convert_genotype_to_str(convert_naslib_to_genotype(arch))
        raise TypeError(f"Unknown architecture object type: {type(arch)}")

    def _add_arch_features(self, architectures, embeddings):
        if self.feature_mode == "codebert":
            return embeddings
        features = np.vstack(
            [architecture_features(arch.get_compact()) for arch in architectures]
        )
        return features if embeddings is None else np.hstack([features, embeddings])

    def _get_embeddings_from_cache(self, architectures):
        arch_strings = [self._get_arch_string(arch) for arch in architectures]
        code_by_architecture = {}
        for arch_string, arch in zip(arch_strings, architectures):
            if (
                not self.cache_loader.has_embedding(arch_string)
                and arch_string not in code_by_architecture
            ):
                code_by_architecture[arch_string] = self.stringifier.stringify(
                    arch
                )
        return self.cache_loader.get_embeddings(
            arch_strings, code_by_architecture
        )

    def fit(self, xtrain, ytrain, train_info=None, **kwargs):
        xtrain_emb = (
            None if self.feature_mode == "arch"
            else self._get_embeddings_from_cache(xtrain)
        )
        if self.use_pca and xtrain_emb is not None:
            current_dims = min(
                self.pca_components,
                xtrain_emb.shape[0],
                xtrain_emb.shape[1],
            )
            if current_dims < self.pca_components and not self._debug_printed:
                print(f"[LLM] PCA: {current_dims} dims.")
                self._debug_printed = True
            self.pca = PCA(n_components=current_dims)
            xtrain_emb = self.pca.fit_transform(xtrain_emb)
        xtrain_emb = self._add_arch_features(xtrain, xtrain_emb)
        return self.predictor.fit(xtrain_emb, ytrain, train_info, **kwargs)

    def set_hyperparams(self, params):
        predictor = self.predictor
        setter = getattr(predictor, "set_hyperparams", None)
        if not callable(setter):
            raise TypeError(
                f"{type(predictor).__name__} must implement set_hyperparams()."
            )

        existing = getattr(predictor, "hyperparams", None)
        existing = dict(existing) if isinstance(existing, dict) else {}
        custom = getattr(predictor, "custom_hyperparams", None)
        custom = dict(custom) if isinstance(custom, dict) else {}

        setter(params)
        merged = dict(params) if isinstance(params, dict) else {}
        for key, value in existing.items():
            merged.setdefault(key, value)
        merged.update(custom)
        if isinstance(getattr(predictor, "hyperparams", None), dict):
            predictor.hyperparams.update(merged)

    def query(self, xtest, info=None, *args, **kwargs):
        xtest_emb = (
            None if self.feature_mode == "arch"
            else self._get_embeddings_from_cache(xtest)
        )
        if self.use_pca and self.pca is not None:
            xtest_emb = self.pca.transform(xtest_emb)
        xtest_emb = self._add_arch_features(xtest, xtest_emb)
        return self.predictor.query(xtest_emb, info, *args, **kwargs)
    
    def get_model(self, **kwargs):
        return self.predictor.get_model(**kwargs)
        
    def __getattr__(self, name):
        if name == "predictor":
            raise AttributeError(name)
        return getattr(self.predictor, name)