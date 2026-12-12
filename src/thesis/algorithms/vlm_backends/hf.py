"""transformers + PEFT: any vision-language model transformers loads, optionally in
bitsandbytes NF4, placed by `algorithm.placement` (accelerate's device_map)."""

from . import lora_target_regex, placement_kwargs


def load(cfg, dtype):
    import transformers
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import AutoProcessor

    trust = bool(cfg.get("trust_remote_code", False))
    processor = AutoProcessor.from_pretrained(cfg.model, trust_remote_code=trust)
    kwargs = placement_kwargs(cfg.get("placement"))
    quant = cfg.get("quantization")
    if quant == "nf4":
        from transformers import BitsAndBytesConfig

        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=dtype)
    elif quant:
        raise ValueError(f"unknown algorithm.quantization '{quant}' (null | nf4)")
    auto = getattr(transformers, cfg.get("auto_class") or "AutoModelForImageTextToText")
    model = auto.from_pretrained(cfg.model, dtype=dtype, trust_remote_code=trust,
                                 attn_implementation=cfg.get("attn_implementation") or "sdpa", **kwargs)
    model.config.use_cache = False
    gc = bool(cfg.get("gradient_checkpointing", True))
    if quant:
        from peft import prepare_model_for_kbit_training

        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=gc)
    lora = cfg.lora
    if cfg.get("adapter_init"):
        model = PeftModel.from_pretrained(model, str(cfg.adapter_init), is_trainable=True)
    else:
        model = get_peft_model(model, LoraConfig(
            r=int(lora.r), lora_alpha=int(lora.alpha), lora_dropout=float(lora.get("dropout", 0.0)),
            target_modules=lora_target_regex(lora), bias="none"))
    for p in model.parameters():
        if p.requires_grad:
            p.data = p.data.float()
    if gc:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
    return model, processor
