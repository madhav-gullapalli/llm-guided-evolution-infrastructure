import torch
import pandas as pd
import numpy as np
import gc
import os
import shutil
import argparse
from pathlib import Path
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel, BitsAndBytesConfig
from embedding_config import MODEL_CONFIGS, get_model_config, FORCE_RECOMPUTE_EMBEDDINGS
try:
    from stringify_utils import (
        generate_dependency_classes,
        generate_network_class,
        generate_context_docstring,
        generate_helper_class,
    )
except ModuleNotFoundError:
    generate_dependency_classes = None
    generate_network_class = None
    generate_context_docstring = None
    generate_helper_class = None

# Try to import sentence-transformers
try:
    from sentence_transformers import SentenceTransformer
    SENTENCE_TRANSFORMERS_AVAILABLE = True
except ImportError:
    SENTENCE_TRANSFORMERS_AVAILABLE = False
    SentenceTransformer = None

def mean_pooling(model_output, attention_mask):
    """
    Perform mean pooling on token embeddings to get sentence embeddings.
    
    Args:
        model_output: Model output containing hidden states
        attention_mask: Attention mask to ignore padding tokens
    
    Returns:
        Mean-pooled embeddings
    """
    token_embeddings = model_output.last_hidden_state  # Shape: [batch_size, seq_len, hidden_size]
    if token_embeddings.size(1) != attention_mask.size(1):
        sequence_length = min(token_embeddings.size(1), attention_mask.size(1))
        token_embeddings = token_embeddings[:, :sequence_length, :]
        attention_mask = attention_mask[:, :sequence_length]
    input_mask_expanded = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
    sum_embeddings = torch.sum(token_embeddings * input_mask_expanded, 1)
    sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
    return sum_embeddings / sum_mask


def _model_input_device(model, fallback):
    """Return the device expected by the model's input embedding layer."""
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, RuntimeError):
        try:
            return next(model.parameters()).device
        except StopIteration:
            return torch.device(fallback)


def get_embeddings(texts, model, tokenizer, device, batch_size=32, max_length=2048, pooling_mode='mean'):
    """
    Extract embeddings for a list of texts using various pooling strategies.
    
    Args:
        texts: List of text strings
        model: HuggingFace model
        tokenizer: HuggingFace tokenizer
        device: torch device
        batch_size: Batch size for processing
        max_length: Maximum sequence length
        pooling_mode: Pooling strategy to use:
            - 'mean': Average pooling on last layer (default)
            - 'last_token': Last token of last layer
            - 'multi_layer': Average pooling across multiple layers (every 4th layer)
            - 'avg_avg': Average all tokens from all layers (Avg-Avg from paper)
    
    Returns:
        numpy array of embeddings
        - For 'mean', 'last_token': [num_texts, embedding_dim]
        - For 'multi_layer': [num_texts, num_selected_layers, embedding_dim]
        - For 'avg_avg': [num_texts, embedding_dim]
    """
    all_embeddings = []
    tokenizer_limit = getattr(tokenizer, "model_max_length", max_length)
    if tokenizer_limit is None or tokenizer_limit > 1_000_000:
        tokenizer_limit = max_length
    config_limit = getattr(model.config, "max_position_embeddings", max_length)
    max_length = min(max_length, tokenizer_limit, config_limit)
    
    model.eval()
    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc="Extracting embeddings"):
            batch_texts = texts[i:i+batch_size]
            
            # Tokenize
            encoded = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )

            tokenized_lengths = encoded['attention_mask'].sum(dim=1)
            # if any length exceeds max_length, print a warning
            if (tokenized_lengths > max_length).any():
                print(f"WARNING: Some sequences in batch exceed max_length={max_length} after tokenization.")
            
            # With device_map="auto", the input embedding layer may be on CPU
            # even when other model layers are on CUDA.
            input_device = _model_input_device(model, device)
            input_ids = encoded['input_ids'].to(input_device)
            attention_mask = encoded['attention_mask'].to(input_device)
            
            # Prepare basic inputs
            model_inputs = {
                'input_ids': input_ids, 
                'attention_mask': attention_mask
            }
            
            # Only pass use_cache=False if the model config has this attribute (e.g. DeepSeek).
            # ModernBERT (encoder) does not have this arg and will error if it is passed.
            if getattr(model.config, 'use_cache', False):
                model_inputs['use_cache'] = False

            # Run inference based on pooling mode
            if pooling_mode in ['multi_layer', 'avg_avg']:
                # Need hidden states for these modes
                outputs = model(**model_inputs, output_hidden_states=True)
            else:
                # Standard forward pass
                outputs = model(**model_inputs)
            
            # Apply pooling strategy
            if pooling_mode == 'mean':
                # Default: Mean pooling on last layer
                embeddings = mean_pooling(outputs, attention_mask)
                all_embeddings.append(embeddings.cpu().numpy())
                
            elif pooling_mode == 'last_token':
                # Last token pooling (last valid token of last layer)
                hidden_states = outputs.last_hidden_state  # (Batch, Seq_Len, Hidden_Dim)
                sequence_lengths = attention_mask.sum(dim=1) - 1  # (Batch,)
                
                # Gather the vector corresponding to the last real token
                indices = sequence_lengths.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
                embeddings = torch.gather(hidden_states, 1, indices).squeeze(1)  # (Batch, Hidden_Dim)
                all_embeddings.append(embeddings.cpu().numpy())
                
            elif pooling_mode == 'multi_layer':
                # Multi-layer: Average pooling on selected layers (every 4th), keep separate
                all_layers = outputs.hidden_states
                selected_indices = range(len(all_layers) - 1, -1, -4)
                selected_layers = [all_layers[i] for i in selected_indices][::-1]
                
                layer_vectors = []
                input_mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)

                for layer_tensor in selected_layers:
                    # layer_tensor shape: (Batch, Seq_Len, Hidden_Dim)
                    curr_mask = input_mask_expanded.expand(layer_tensor.size())
                    sum_embeddings = torch.sum(layer_tensor * curr_mask, 1)
                    pooled_layer = sum_embeddings / sum_mask  # (Batch, Hidden_Dim)
                    layer_vectors.append(pooled_layer.cpu().numpy())
                
                # Stack to get (Batch, Num_Selected_Layers, Hidden_Dim)
                batch_result = np.stack(layer_vectors, axis=1)
                all_embeddings.append(batch_result)
                
            elif pooling_mode == 'avg_avg':
                # Avg-Avg: Average all tokens from all layers
                all_layers = outputs.hidden_states  # Tuple of (Batch, Seq_Len, Hidden_Dim)
                
                # Prepare mask for token averaging
                input_mask_expanded = attention_mask.unsqueeze(-1).float()
                sum_mask = torch.clamp(input_mask_expanded.sum(1), min=1e-9)
                
                # Average tokens in each layer, then average across layers
                layer_pooled = []
                for layer_tensor in all_layers:
                    curr_mask = input_mask_expanded.expand(layer_tensor.size())
                    sum_embeddings = torch.sum(layer_tensor * curr_mask, 1)
                    pooled = sum_embeddings / sum_mask  # (Batch, Hidden_Dim)
                    layer_pooled.append(pooled)
                
                # Stack and average across layers: (Num_Layers, Batch, Hidden_Dim) -> (Batch, Hidden_Dim)
                stacked = torch.stack(layer_pooled, dim=0)  # (Num_Layers, Batch, Hidden_Dim)
                avg_avg_embedding = torch.mean(stacked, dim=0)  # (Batch, Hidden_Dim)
                all_embeddings.append(avg_avg_embedding.cpu().numpy())
                
            else:
                raise ValueError(f"Unknown pooling_mode: {pooling_mode}. Must be 'mean', 'last_token', 'multi_layer', or 'avg_avg'")
    
    return np.vstack(all_embeddings)

def get_echo_embeddings(texts, model, tokenizer, device, batch_size=16, max_length=2048, pooling='mean'):
    """
    Extract Echo Embeddings with corrected pooling logic.
    
    Args:
        pooling: 'last_token' (Recommended for Llama/Mistral) or 'mean'.
    """
    all_embeddings = []
    
    # Encoder check
    is_encoder = model.config.is_encoder_decoder if hasattr(model.config, 'is_encoder_decoder') else False
    if is_encoder or 'bert' in model.config.model_type.lower():
        print("WARNING: Echo embeddings are for causal decoders (Llama, Qwen, etc).")

    model.eval()
    
    # Ensure tokenizer pads on the RIGHT for easy indexing, though Llama usually likes Left.
    # For embedding extraction, Right padding makes index calculation easier.
    tokenizer.padding_side = "right" 
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    with torch.no_grad():
        for i in tqdm(range(0, len(texts), batch_size), desc=f"Echo Embeddings ({pooling})"):
            batch_texts = texts[i:i+batch_size]
            
            # 1. Construct Echo: [x, x]
            # We use a space + \n\n + space to prevent accidental BPE merges across the boundary
            echo_texts = [f"{t} \n\n {t}" for t in batch_texts]
            
            encoded = tokenizer(
                echo_texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors='pt'
            )
            
            input_device = _model_input_device(model, device)
            input_ids = encoded['input_ids'].to(input_device)
            attention_mask = encoded['attention_mask'].to(input_device)
            
            # Forward pass
            outputs = model(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
            
            # Use last hidden state
            if hasattr(outputs, 'last_hidden_state'):
                hidden_states = outputs.last_hidden_state
            else:
                hidden_states = outputs[0]
            
            # --- POOLING LOGIC ---
            
            # Find the index of the last valid token for each sequence
            # (batch_size,)
            sequence_lengths = attention_mask.sum(dim=1) - 1
            
            if pooling == 'last_token':
                # Gather the vector corresponding to the last real token
                # hidden_states: [batch, seq_len, dim]
                # indices: [batch, 1, dim]
                indices = sequence_lengths.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, hidden_states.size(-1))
                # Gather along sequence dimension (dim 1)
                embeddings = torch.gather(hidden_states, 1, indices).squeeze(1)
                
            elif pooling == 'mean':
                # Safe approximation: The second half is the latter 50% of the valid tokens.
                # This avoids the Tokenizer mismatch bug.
                batch_embeddings = []
                for b_idx in range(len(batch_texts)):
                    valid_len = sequence_lengths[b_idx].item() + 1
                    
                    # Approximated start of the second repetition
                    # (Sequence is A + sep + A, so A is roughly half)
                    half_point = valid_len // 2 
                    
                    # Take slice from half_point to end
                    # shape: (seq_slice, dim)
                    second_half_vecs = hidden_states[b_idx, half_point:valid_len, :]
                    
                    # Mean pool
                    pooled = torch.mean(second_half_vecs, dim=0)
                    batch_embeddings.append(pooled)
                
                embeddings = torch.stack(batch_embeddings)

            all_embeddings.append(embeddings.cpu().float().numpy())
            
    return np.vstack(all_embeddings)

def get_embeddings_sentence_transformers(texts, model, batch_size=16):
    """
    Extract embeddings using sentence-transformers library.
    
    Args:
        texts: List of text strings
        model: SentenceTransformer model
        batch_size: Batch size for processing
    
    Returns:
        numpy array of embeddings [num_texts, embedding_dim]
    """
    # sentence-transformers handles batching and device management internally
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True
    )
    return embeddings

def embed_with_model(df, model_name, model_display_name, device='cuda', force=None, pytorch_only=False, 
                     pytorch_all=False, onnx_only=False, grammar_only=False, use_sentence_transformers=False, 
                     quantization='int8', use_echo_embeddings=False,
                     pytorch_context_mode=None, max_length=2048, pooling_mode='mean'):
    """
    Add embeddings from a specific model to the dataframe.
    
    Args:
        df: DataFrame with code representations
        model_name: HuggingFace model name
        model_display_name: Display name for column naming
        device: Device to run model on
        force: If True, force recompute even if embeddings exist. 
               If None, uses FORCE_RECOMPUTE_EMBEDDINGS from config.
        pytorch_only: If True, only embed pytorch_code_exclude_helper (overridden by pytorch_all)
        pytorch_all: If True, embed all columns with 'pytorch' in their name (takes precedence over pytorch_only)
        onnx_only: If True, only embed true_onnx_encoding (or columns containing 'onnx')
        grammar_only: If True, only embed grammar_code (derivation tree string)
        use_sentence_transformers: If True, use sentence-transformers library instead of transformers
        quantization: Quantization mode: 'int8', 'int4', 'fp16', or None/False for full precision
        use_echo_embeddings: If True, use echo embeddings (repeat text twice, pool second half)
        pytorch_context_mode: None (default), "network" (add full Network code), or "comment" (add docstring).
                             Affects pytorch_code embedding by appending context information.
        max_length: Maximum sequence length for tokenization
        pooling_mode: Pooling strategy ('mean', 'last_token', 'multi_layer', or 'avg_avg')
    
    Returns:
        DataFrame with added embedding columns
    """
    if force is None:
        force = FORCE_RECOMPUTE_EMBEDDINGS
    
    # Determine code types and expected columns
    if pytorch_all:
        # Find all columns in dataframe that contain 'pytorch' in their name
        code_types = [col for col in df.columns if 'pytorch' in col.lower() and not col.endswith('_embedding')]
        if not code_types:
            print("WARNING: pytorch_all=True but no pytorch columns found in dataframe")
            code_types = ['pytorch_code']  # fallback
        print(f"Processing all pytorch columns: {code_types}")
    elif pytorch_only:
        # Only embed pytorch_code_exclude_helper
        code_types = ['pytorch_code_exclude_helper']
        if 'pytorch_code_exclude_helper' not in df.columns:
            print("WARNING: pytorch_only=True but 'pytorch_code_exclude_helper' not found in dataframe")
            code_types = ['pytorch_code']  # fallback
        print(f"Processing pytorch columns: {code_types}")
    elif onnx_only:
        # Only embed the specific true_onnx_encoding column
        code_types = ['true_onnx_encoding']
        if 'true_onnx_encoding' not in df.columns:
            print("WARNING: onnx_only=True but 'true_onnx_encoding' column not found in dataframe")
            print(f"Available columns: {list(df.columns)}")
        print(f"Processing ONNX column: {code_types}")
    elif grammar_only:
        # Only embed the specific grammar_code column
        code_types = ['grammar_code']
        if 'grammar_code' not in df.columns:
            print("WARNING: grammar_only=True but 'grammar_code' column not found in dataframe")
            print(f"Available columns: {list(df.columns)}")
        print(f"Processing grammar column: {code_types}")
    else:
        code_types = ['pytorch_code', 'onnx_code', 'grammar_code']
    
    # Build expected column names based on context mode
    expected_cols = []
    for ct in code_types:
        # Build suffix based on echo, quantization, and pooling mode
        suffix_parts = []
        if use_echo_embeddings:
            suffix_parts.append('echo')
        # Add quantization info to suffix (always)
        if quantization:
            suffix_parts.append(quantization)  # Add 'int8', 'int4', or 'fp16'
        else:
            suffix_parts.append('noquant')
        if pooling_mode != 'mean':  # Only add suffix if not default
            suffix_parts.append(pooling_mode)
        suffix = '_' + '_'.join(suffix_parts) if suffix_parts else ''
        
        # Apply context mode naming for any pytorch column
        if 'pytorch' in ct.lower() and pytorch_context_mode == 'network':
            col_name = f'{model_display_name}_{ct}_with_network{suffix}_embedding'
        elif 'pytorch' in ct.lower() and pytorch_context_mode == 'comment':
            col_name = f'{model_display_name}_{ct}_with_comment{suffix}_embedding'
        else:
            col_name = f'{model_display_name}_{ct}{suffix}_embedding'
        expected_cols.append(col_name)
    
    # Check if embeddings already exist
    existing_cols = [col for col in expected_cols if col in df.columns]
    
    if existing_cols and not force:
        print(f"\n{'='*80}")
        print(f"Embeddings for {model_display_name} already exist")
        print(f"{'='*80}")
        print(f"Found existing columns: {existing_cols}")
        print(f"Skipping embedding computation (set FORCE_RECOMPUTE_EMBEDDINGS=True to override)")
        print(f"{'='*80}\n")
        return df
    
    if existing_cols and force:
        print(f"\nWARNING: Overwriting existing embeddings for {model_display_name}")
        df = df.drop(columns=existing_cols)
    
    print(f"\n{'='*80}")
    print(f"Processing with {model_display_name}")
    print(f"Model: {model_name}")
    print(f"{'='*80}\n")
    
    if use_sentence_transformers:
        print(f"Detected sentence-transformers model. Using SentenceTransformer API...")
        if not SENTENCE_TRANSFORMERS_AVAILABLE:
            raise ImportError(
                f"Model {model_name} requires sentence-transformers library but it's not installed. "
                f"Install with: pip install sentence-transformers"
            )
        
        # Load using sentence-transformers
        model = SentenceTransformer(model_name, device=device, trust_remote_code=True)
        tokenizer = None  # sentence-transformers handles tokenization internally
        print(f"Model loaded on {device}")
        print(f"Model embedding dimension: {model.get_sentence_embedding_dimension()}")
    else:
        pooling_method = "echo embeddings" if use_echo_embeddings else "mean pooling"
        print(f"Using transformers library with custom {pooling_method}...")
        # Load model and tokenizer
        print(f"Loading {model_display_name} model and tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        
        # Set padding token if not present (common for decoder-only models like Llama)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        # Load model with specified quantization or precision
        if quantization == 'int4':
            print(f"Using 4-bit quantization")
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16
            )
            model = AutoModel.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map='auto',
                trust_remote_code=True,
                use_safetensors=True
            )
            print(f"Model loaded with 4-bit quantization on {device}")
        elif quantization == 'int8':
            print(f"Using 8-bit quantization")
            quantization_config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0
            )
            model = AutoModel.from_pretrained(
                model_name,
                quantization_config=quantization_config,
                device_map='auto',
                trust_remote_code=True,
                use_safetensors=True
            )
            print(f"Model loaded with 8-bit quantization on {device}")
        else:
            dtype = torch.float16 if quantization == "fp16" else torch.float32
            print(f"Loading model in {dtype} precision (no quantization)")
            model = AutoModel.from_pretrained(
                model_name,
                device_map='auto',
                trust_remote_code=True,
                use_safetensors=True,
                torch_dtype=dtype
            )
            print(f"Model loaded in {dtype} precision on {device}")
        
        print(f"Model hidden size: {model.config.hidden_size}")
    
    # Process each representation type
    for i, code_type in enumerate(code_types):
        print(f"\nProcessing {code_type}...")
        
        # Check if column exists in dataframe
        if code_type not in df.columns:
            print(f"WARNING: Column '{code_type}' not found in dataframe. Skipping.")
            continue
        
        texts = df[code_type].tolist()
        
        # Apply context mode for any pytorch column (not just 'pytorch_code')
        if 'pytorch' in code_type.lower() and pytorch_context_mode is not None:
            if any(
                helper is None
                for helper in (
                    generate_dependency_classes,
                    generate_network_class,
                    generate_context_docstring,
                )
            ):
                raise ModuleNotFoundError(
                    "stringify_utils is required when pytorch_context_mode is set"
                )
            print(f"Applying pytorch_context_mode='{pytorch_context_mode}'...")
            modified_texts = []
            for text in texts:
                if pytorch_context_mode == 'network':
                    # Append full network code
                    dependency_code = generate_dependency_classes()
                    network_code = generate_network_class()
                    modified_text = f"{dependency_code}\n\n{text}\n\n{network_code}"
                elif pytorch_context_mode == 'comment':
                    # Prepend docstring description
                    docstring = generate_context_docstring()
                    modified_text = f"{docstring}\n\n{text}"
                else:
                    modified_text = text
                modified_texts.append(modified_text)
            texts = modified_texts
            print(f"Modified {len(texts)} texts with context")
        
        # Get embeddings using appropriate method
        if use_sentence_transformers:
            embeddings = get_embeddings_sentence_transformers(texts, model, batch_size=32)
        elif use_echo_embeddings:
            embeddings = get_echo_embeddings(texts, model, tokenizer, device)
        else:
            embeddings = get_embeddings(texts, model, tokenizer, device, max_length=max_length, pooling_mode=pooling_mode)
        
        # Add to dataframe as a column (store as list for each row)
        column_name = expected_cols[i]
        df[column_name] = embeddings.tolist()
        
        print(f"Added column: {column_name}")
        print(f"Embedding shape: {embeddings.shape}")
        
        # Aggressively free memory after each representation to avoid OOM
        del embeddings
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    
    # Thorough cleanup to free VRAM and disk space for next model
    print(f"\nCleaning up {model_display_name} from memory...")
    
    # Step 1: Move model to CPU and delete objects
    try:
        model.cpu()
        print("Moved model to CPU")
    except:
        pass  # Model might not support .cpu() if quantized
    
    del model
    if tokenizer is not None:  # tokenizer is None for sentence-transformers
        del tokenizer
    print("Deleted model and tokenizer objects")
    
    # Force garbage collection
    gc.collect()
    
    # Step 3: Clear CUDA cache thoroughly
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
        torch.cuda.ipc_collect()  # Additional cleanup for inter-process memory
    
    print(f"GPU memory cleared")
    print(f"Memory cleaned. Ready for next model.\n")
    
    return df


def add_embeddings_to_corpus(
    corpus_path,
    model_name='codebert',
    output_path=None,
    device='cuda',
    force=None,
    pytorch_only=False,
    pytorch_all=False,
    onnx_only=False,
    grammar_only=False,
    use_echo_embeddings=False,
    quantization='int8',
    pytorch_context_mode=None,
    max_length=2048,
    pooling_mode='mean'
):
    """
    Add embeddings from a new model to an existing corpus.
    
    This function:
    1. Loads source corpus from corpus_path (for code text)
    2. Loads output corpus from output_path (if exists) to preserve existing embeddings
    3. Adds only the new embedding columns
    4. Saves to output_path
    
    Args:
        corpus_path: Path to source corpus (must have code columns like pytorch_code)
        model_name: Display name of model to add (must be in embedding_config.py)
        output_path: Path to save updated corpus. If None, overwrites corpus_path.
        device: Device to run model on
        force: If True, force recompute even if embeddings exist.
               If None, uses FORCE_RECOMPUTE_EMBEDDINGS from config.
        pytorch_only: If True, only embed pytorch_code_exclude_helper (overridden by pytorch_all)
        pytorch_all: If True, embed all columns with 'pytorch' in their name (takes precedence over pytorch_only)
        onnx_only: If True, only embed true_onnx_encoding (or columns containing 'onnx')
        grammar_only: If True, only embed grammar_code
        use_echo_embeddings: If True, use echo embeddings (repeat text twice, pool second half)
        quantization: Quantization mode: 'int8' (default), 'int4', 'fp16', or None/False for full precision
        pytorch_context_mode: None (default), "network" (add full Network code), or "comment" (add docstring).
                             Affects pytorch_code embedding by appending context information.
        pooling_mode: Pooling strategy ('mean', 'last_token', 'multi_layer', or 'avg_avg')
    
    Returns:
        DataFrame with added embeddings
    """
    if force is None:
        force = FORCE_RECOMPUTE_EMBEDDINGS
    
    print(f"{'='*80}")
    print(f"Adding embeddings from {model_name}")
    print(f"{'='*80}\n")
    
    # Determine output path
    if output_path is None:
        output_path = corpus_path
    
    # Load source corpus for code text
    print(f"Loading source corpus (for code text) from {corpus_path}...")
    df_source = pd.read_pickle(corpus_path)
    print(f"  Loaded {len(df_source)} architectures")
    
    # Load or initialize output corpus
    if os.path.exists(output_path) and output_path != corpus_path:
        print(f"Loading existing output corpus from {output_path}...")
        df_output = pd.read_pickle(output_path)
        print(f"  Loaded {len(df_output)} architectures")
        print(f"  Existing columns: {list(df_output.columns)}")
        
        # Verify same architectures
        if len(df_source) != len(df_output):
            raise ValueError(f"Source and output corpus sizes don't match: {len(df_source)} vs {len(df_output)}")
    else:
        print(f"Output corpus doesn't exist or same as source, will create new")
        df_output = df_source.copy()
    
    # Build expected embedding column names based on context mode
    # This MUST match the logic in embed_with_model to avoid losing columns!
    if pytorch_all:
        # Find all columns in dataframe that contain 'pytorch' in their name
        code_types = [col for col in df_source.columns if 'pytorch' in col.lower() and not col.endswith('_embedding')]
        if not code_types:
            print("WARNING: pytorch_all=True but no pytorch columns found in dataframe")
            code_types = ['pytorch_code']  # fallback
        print(f"Processing all pytorch columns: {code_types}")
    elif pytorch_only:
        # Only embed pytorch_code_exclude_helper
        code_types = ['pytorch_code_exclude_helper']
        if 'pytorch_code_exclude_helper' not in df_source.columns:
            print("WARNING: pytorch_only=True but 'pytorch_code_exclude_helper' not found in dataframe")
            code_types = ['pytorch_code']  # fallback
        print(f"Processing pytorch columns: {code_types}")
    elif onnx_only:
        # Only embed the specific true_onnx_encoding column
        code_types = ['true_onnx_encoding']
        if 'true_onnx_encoding' not in df_source.columns:
            print("WARNING: onnx_only=True but 'true_onnx_encoding' column not found in dataframe")
            print(f"Available columns: {list(df_source.columns)}")
        print(f"Processing ONNX column: {code_types}")
    elif grammar_only:
        # Only embed the specific grammar_code column
        code_types = ['grammar_code']
        if 'grammar_code' not in df_source.columns:
            print("WARNING: grammar_only=True but 'grammar_code' column not found in dataframe")
            print(f"Available columns: {list(df_source.columns)}")
        print(f"Processing grammar column: {code_types}")
    else:
        code_types = ['pytorch_code', 'onnx_code', 'grammar_code']
    
    expected_embedding_cols = []
    for ct in code_types:
        # Build suffix based on echo, quantization, and pooling mode
        suffix_parts = []
        if use_echo_embeddings:
            suffix_parts.append('echo')
        # Add quantization info to suffix (always)
        if quantization:
            suffix_parts.append(quantization)  # Add 'int8', 'int4', or 'fp16'
        else:
            suffix_parts.append('noquant')
        if pooling_mode != 'mean':  # Only add suffix if not default
            suffix_parts.append(pooling_mode)
        suffix = '_' + '_'.join(suffix_parts) if suffix_parts else ''
        
        # Apply context mode naming for any pytorch column
        if 'pytorch' in ct.lower() and pytorch_context_mode == 'network':
            col_name = f'{model_name}_{ct}_with_network{suffix}_embedding'
        elif 'pytorch' in ct.lower() and pytorch_context_mode == 'comment':
            col_name = f'{model_name}_{ct}_with_comment{suffix}_embedding'
        else:
            col_name = f'{model_name}_{ct}{suffix}_embedding'
        expected_embedding_cols.append(col_name)
    
    # Check if the SPECIFIC embeddings we want to create already exist in OUTPUT corpus
    existing_expected_cols = [col for col in expected_embedding_cols if col in df_output.columns]
    
    if existing_expected_cols and not force:
        print(f"\nINFO: Embeddings already exist in output: {existing_expected_cols}")
        print(f"Skipping embedding computation (set force=True or FORCE_RECOMPUTE_EMBEDDINGS=True to override)")
        return df_output

    if existing_expected_cols and force:
        print(f"\nWARNING: Overwriting existing embeddings: {existing_expected_cols}")
        df_output = df_output.drop(columns=existing_expected_cols)
        print(f"Dropped existing embedding columns from output")
    
    # Get model config
    model_config = get_model_config(model_name)
    if model_config is None:
        raise ValueError(f"Model '{model_name}' not found in embedding_config.py")
    
    # Check device
    if device == 'cuda' and not torch.cuda.is_available():
        print("WARNING: CUDA not available, falling back to CPU")
        device = 'cpu'
    
    print(f"\nEmbedding with {model_name}...")
    
    # Add embeddings (use SOURCE corpus for code text)
    df_with_new_embeddings = embed_with_model(
        df_source,
        model_config['name'],
        model_config['display_name'],
        device=device,
        force=force,
        use_sentence_transformers=model_config.get('sentence_transformer', False),
        quantization=quantization,
        pytorch_only=pytorch_only,
        pytorch_all=pytorch_all,
        onnx_only=onnx_only,
        grammar_only=grammar_only,
        use_echo_embeddings=use_echo_embeddings,
        pytorch_context_mode=pytorch_context_mode,
        max_length=max_length,
        pooling_mode=pooling_mode
    )
    
    # The new columns should match the expected_embedding_cols we computed earlier
    # Verify they exist in the returned dataframe
    new_embedding_cols = [col for col in expected_embedding_cols if col in df_with_new_embeddings.columns]
    
    if not new_embedding_cols:
        print("\nWARNING: No new embedding columns found in returned dataframe!")
        print(f"Expected: {expected_embedding_cols}")
        print(f"Available: {[c for c in df_with_new_embeddings.columns if 'embedding' in c]}")
    
    print(f"\nNew embedding columns to add: {new_embedding_cols}")
    
    # Add new columns to output corpus
    for col in new_embedding_cols:
        df_output[col] = df_with_new_embeddings[col]
    
    # Save
    print(f"\n{'='*80}")
    print("Saving updated corpus...")
    print(f"{'='*80}\n")
    
    print(f"Saving to {output_path}")
    df_output.to_pickle(output_path)
    
    csv_path = output_path.replace('.pkl', '.csv')
    print(f"Saving CSV version to {csv_path}")
    df_output.to_csv(csv_path, index=False)
    
    print(f"\nUpdate complete!")
    print(f"Final DataFrame shape: {df_output.shape}")
    print(f"Final columns: {list(df_output.columns)}")
    
    return df_output


def parse_args():
    parser = argparse.ArgumentParser(
        description="Add frozen language-model embeddings to a corpus."
    )
    parser.add_argument("--corpus", required=True, help="Input corpus pickle")
    parser.add_argument("--output", required=True, help="Output corpus pickle")
    parser.add_argument(
        "--model",
        default="codebert",
        help="Embedding model display name from embedding_config.py",
    )
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument(
        "--pytorch-only",
        action="store_true",
        help="Embed pytorch_code_exclude_helper only",
    )
    parser.add_argument(
        "--quantization",
        default="int8",
        choices=("int8", "int4", "fp16", "fp32"),
        help="Model loading mode",
    )
    parser.add_argument(
        "--pooling",
        default="mean",
        choices=("mean", "last_token", "multi_layer", "avg_avg"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    add_embeddings_to_corpus(
        corpus_path=args.corpus,
        model_name=args.model,
        output_path=args.output,
        device=args.device,
        pytorch_only=args.pytorch_only,
        quantization=args.quantization,
        max_length=args.max_length,
        pooling_mode=args.pooling,
    )
