"""Model-side primitives shared by the steps.

    loader      base model + tokenizer + LoRA adapter
    scoring     b(x), the behavioural log-odds
    gradients   grad b(x), the behavioural gradient
    updates     estimating the planned parameter update
    objectives  SFT, DPO and GRPO losses
    training    the registered optimiser loop
"""
