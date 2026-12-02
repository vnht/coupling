"""Base model, tokenizer and LoRA adapter loading.

Per docs/experiments.md: base weights stay frozen and only a single shared LoRA
adapter is trained. Everything downstream therefore treats the trainable
parameter vector theta as the adapter parameters alone.

A note that matters for Part I. LoRA initialises B to zero, so at theta_0 the
adapter is an exact no-op and b_theta0 is the base model's score. It also means
the gradient with respect to A is exactly zero at initialisation, because that
path is multiplied by B. The first-order forecast therefore lives entirely in
the B coordinates. This is not an approximation we chose; it is what
grad_theta b(x) is at theta_0. Training will move A once B becomes non-zero, and
that movement lands in the remainder term of section 5.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from src.common.config import Config
from src.common.logging_utils import get_logger, heartbeat, log_step
from src.common.seeding import derive_seed

log = get_logger(__name__)

_DTYPES = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
_MULTIMODAL = ("ConditionalGeneration", "ImageTextToText")


def resolve_device(cfg: Config) -> torch.device:
    requested = cfg.get_path("model.device", "auto")
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_tokenizer(cfg: Config) -> Any:
    name = cfg.get_path("model.name")
    log_step(log, "loading tokenizer %s", name)
    kwargs: dict[str, Any] = {}
    # Ministral's LlamaTokenizerFast ships a broken split regex; without this
    # flag every prompt is tokenised incorrectly.
    # https://huggingface.co/mistralai/Mistral-Small-3.1-24B-Instruct-2503/discussions/84
    if cfg.get_path("model.tokenizer_family") == "mistral":
        kwargs["fix_mistral_regex"] = True
    try:
        tokenizer = AutoTokenizer.from_pretrained(name, **kwargs)
    except TypeError:
        tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"  # scoring only; nothing is generated here
    # An explicit overlay template replaces the checkpoint's, unless
    # LUCKY_KEEP_NATIVE_TEMPLATE=1 (used to finish a run frozen under the
    # native Ministral system prompt).
    from src.model.scoring import apply_overlay_chat_template

    apply_overlay_chat_template(tokenizer, cfg)
    log_step(log, "tokenizer ready (%d tokens)", len(tokenizer))
    return tokenizer


def check_kernels(device: torch.device) -> list[str]:
    """Warn when Qwen3.5's fast kernels are missing.

    Without them the gated-delta-rule and causal-conv1d layers fall back to
    reference PyTorch. Measured on an M4 Max, that made a 300-token prompt take
    235 s to score instead of well under a second, so this is worth failing
    loudly about rather than discovering hours into a run.
    """
    missing = []
    for module, package in (("fla", "flash-linear-attention"), ("causal_conv1d", "causal-conv1d")):
        try:
            __import__(module)
        except ImportError:
            missing.append(package)
    if missing:
        where = "install them with: pip install -e '.[cuda]'" if device.type == "cuda" else (
            "they are CUDA-only, so this device will run the slow reference path"
        )
        log.warning("missing Qwen3.5 kernels (%s); %s", ", ".join(missing), where)
    return missing


def _needs_qwen_kernels(name: str) -> bool:
    lowered = name.lower()
    return "qwen3.5" in lowered or "qwen3_5" in lowered


def _is_multimodal(architectures: list[str]) -> bool:
    return any(marker in architecture for architecture in architectures for marker in _MULTIMODAL)


def resolve_model_class(cfg: Config):
    """Pick the transformers class for this checkpoint.

    Qwen3.5 and gpt-oss-20b are CausalLM. Ministral 3, Gemma 4 and Muse
    Glimmer are ConditionalGeneration wrappers around a language model plus
    vision (and, for Gemma 4, audio). AutoModelForCausalLM will not load them.
    """
    forced = cfg.get_path("model.architecture", "auto")
    if forced == "causal_lm":
        return AutoModelForCausalLM

    name = cfg.get_path("model.name")
    config = AutoConfig.from_pretrained(name)
    architectures = list(getattr(config, "architectures", None) or [])
    wants_multimodal = forced == "conditional_generation" or (
        forced == "auto" and _is_multimodal(architectures)
    )
    if not wants_multimodal:
        return AutoModelForCausalLM

    for class_name in (
        "AutoModelForMultimodalLM",
        "AutoModelForImageTextToText",
        "Gemma4ForConditionalGeneration",
        "Mistral3ForConditionalGeneration",
        "MuseGlimmerForConditionalGeneration",
    ):
        try:
            return getattr(__import__("transformers", fromlist=[class_name]), class_name)
        except (ImportError, AttributeError):
            continue
    raise ImportError(
        f"{name} is a ConditionalGeneration model ({architectures}) and this "
        f"transformers build cannot load it. Upgrade transformers."
    )


def load_base_model(cfg: Config) -> Any:
    """Load the frozen base model in eval mode with gradients disabled."""
    device = resolve_device(cfg)
    name = cfg.get_path("model.name")
    log_step(log, "preparing %s on %s", name, device)
    if _needs_qwen_kernels(name):
        check_kernels(device)
    dtype = _DTYPES[cfg.get_path("model.dtype", "bfloat16")]
    attn = cfg.get_path("model.attn_implementation", "sdpa")
    log_step(log, "reading model config")
    cls = resolve_model_class(cfg)
    log_step(log, "loading weights %s via %s (%s, %s)", name, cls.__name__, dtype, device)
    with heartbeat(log, f"loading {name}"):
        try:
            model = cls.from_pretrained(name, dtype=dtype, attn_implementation=attn)
        except TypeError:
            model = cls.from_pretrained(name, torch_dtype=dtype, attn_implementation=attn)
    log_step(log, "moving %s to %s", name, device)
    with heartbeat(log, f"moving {name} to {device}"):
        model.to(device)
    model.eval()
    if hasattr(model, "config"):
        model.config.use_cache = False
    # Ministral ships max_length=262144. generate() then warns that both
    # max_new_tokens and max_length are set and the longer one wins in some
    # versions, which would try to decode a 256k sequence.
    generation = getattr(model, "generation_config", None)
    if generation is not None and getattr(generation, "max_length", None):
        generation.max_length = None
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    log_step(log, "base model ready on %s", device)
    return model


def resolve_target_modules(model: Any, cfg: Config) -> Any:
    """LoRA targets, as a name list or a regex string.

    A list is PEFT's suffix match. A string is a regex. Ministral 3 needs the
    regex: the vision tower also has q_proj / k_proj, and those must not enter
    theta. Passing a string through ``list()`` would turn it into characters
    and silently attach to nothing useful.
    """
    configured = cfg.get_path("lora.target_modules")
    if configured is None:
        raise ValueError("lora.target_modules is not set")
    if isinstance(configured, str):
        pattern = re.compile(configured)
        matches = [name for name, _ in model.named_modules() if pattern.search(name)]
        if not matches:
            sample = [name for name, _ in model.named_modules() if name][:24]
            raise ValueError(
                f"LoRA target regex {configured!r} matched no modules. "
                f"Named modules include: {sample}"
            )
        log.info("LoRA regex matched %d modules", len(matches))
        return configured
    return list(configured)


def adapter_fingerprint(model: Any) -> str:
    """A short hash of the adapter parameters, identifying theta_0.

    The forecast and the training run it predicts must start from the same
    point. This makes that checkable rather than assumed.
    """
    import hashlib

    digest = hashlib.sha256()
    for name, parameter in trainable_parameters(model).items():
        digest.update(name.encode())
        digest.update(parameter.detach().float().cpu().numpy().tobytes())
    return digest.hexdigest()[:16]


def attach_adapter(model: Any, cfg: Config) -> Any:
    """Attach a fresh LoRA adapter, returning the wrapped trainable model.

    The RNG is seeded first. LoRA initialises B to zero but draws A randomly,
    and while that leaves b_theta0 untouched -- the adapter is a no-op at
    theta_0 -- the behavioural gradient and the update estimate both live in
    the B coordinates, where the gradient is proportional to A. An unseeded
    draw therefore changes the forecast.

    Two runs on identical data produced forecasts of +4.09 and -0.19 nats for
    HaluEval before this was seeded, with the sign flipping for two of four
    domains. Everything downstream of theta_0 has to be conditional on a
    recorded theta_0.
    """
    seed = derive_seed(int(cfg.get_path("seed", 0)), "lora_init")
    log_step(log, "attaching LoRA (seed %d)", seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    targets = resolve_target_modules(model, cfg)
    lora = LoraConfig(
        r=int(cfg.get_path("lora.r", 16)),
        lora_alpha=int(cfg.get_path("lora.alpha", 32)),
        lora_dropout=float(cfg.get_path("lora.dropout", 0.0)),
        target_modules=targets,
        bias=cfg.get_path("lora.bias", "none"),
        task_type="CAUSAL_LM",
    )
    wrapped = get_peft_model(model, lora)
    if cfg.get_path("model.gradient_checkpointing"):
        enable_gradient_checkpointing(wrapped)
        log.info("gradient checkpointing enabled")
    trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    log.info(
        "LoRA adapter attached: %s trainable parameters | seed %d | theta_0 %s",
        f"{trainable:,}",
        seed,
        adapter_fingerprint(wrapped),
    )
    return wrapped


def enable_gradient_checkpointing(model: Any) -> None:
    """Turn on checkpointing on the wrapper and any inner language model.

    Hugging Face only rematerialises activations when ``module.training`` is
    True, so callers still have to enter train mode for a backward (see
    ``src.model.training.for_backward``). Dropout stays off there so b is
    unchanged.
    """
    seen: list[Any] = []
    queue = [model]
    if hasattr(model, "get_base_model"):
        try:
            queue.append(model.get_base_model())
        except Exception:
            pass
    for obj in list(queue):
        for name in ("language_model", "model", "text_model"):
            inner = getattr(obj, name, None)
            if inner is not None:
                queue.append(inner)
    for obj in queue:
        if obj in seen:
            continue
        seen.append(obj)
        if hasattr(obj, "enable_input_require_grads"):
            try:
                obj.enable_input_require_grads()
            except Exception:
                pass
        if hasattr(obj, "gradient_checkpointing_enable"):
            try:
                obj.gradient_checkpointing_enable(
                    gradient_checkpointing_kwargs={"use_reentrant": False}
                )
            except TypeError:
                obj.gradient_checkpointing_enable()
        config = getattr(obj, "config", None)
        if config is not None:
            if hasattr(config, "use_cache"):
                config.use_cache = False
            if hasattr(config, "gradient_checkpointing"):
                config.gradient_checkpointing = True


def load_trained(cfg: Config, adapter_path: str) -> Any:
    """Load the base model with a trained adapter from a completed run."""
    from peft import PeftModel

    base = load_base_model(cfg)
    return PeftModel.from_pretrained(base, adapter_path)


def adapter_weight_path(adapter_path: str | Path) -> Path | None:
    """Return the PEFT weight file if the checkpoint still has one."""
    path = Path(adapter_path)
    for name in ("adapter_model.safetensors", "adapter_model.bin"):
        candidate = path / name
        if candidate.exists():
            return candidate
    return None


def load_adapter_weights(model: Any, adapter_path: str | Path) -> None:
    """Replace the current LoRA tensors with a saved checkpoint, in place."""
    from peft import set_peft_model_state_dict

    path = Path(adapter_path)
    weights = adapter_weight_path(path)
    if weights is None:
        raise FileNotFoundError(
            f"{path}: adapter_config.json is present but the weight file was removed; "
            "re-run 03.01 to restore the checkpoint"
        )
    if weights.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(weights)
    else:
        state = torch.load(weights, map_location="cpu")
    set_peft_model_state_dict(model, state)
    log.info("loaded adapter weights from %s", weights)


def trainable_parameters(model: Any) -> dict[str, torch.nn.Parameter]:
    """Named adapter parameters in a fixed order.

    This ordering is the coordinate system shared by grad b(x) and the update
    estimate, so it must be stable across steps. Sorting by name rather than
    relying on module traversal order is what guarantees that.
    """
    named = {name: p for name, p in model.named_parameters() if p.requires_grad}
    return {name: named[name] for name in sorted(named)}
