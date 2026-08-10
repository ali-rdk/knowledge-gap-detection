import marimo

__generated_with = "0.23.16"
app = marimo.App()


@app.cell
def _():
    import gc
    import torch
    from transformer_lens.model_bridge import TransformerBridge

    return TransformerBridge, gc, torch


@app.cell
def _(TransformerBridge, gc, torch):
    # Clean up any leftover GPU allocations from previous OOM runs
    gc.collect()
    torch.cuda.empty_cache()

    model_id = r"E:\Models\Qwen3.5-0.8B"  # or "Qwen/Qwen3.5-0.8B"

    print("✓ Loading Qwen 3.5 with activation caching enabled...")

    bridge = TransformerBridge.boot_transformers(
        model_id,
        device="cuda",
        dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    print("✓ Successfully loaded Qwen 3.5 without running out of memory!")

    # Run activation caching directly without compatibility mode
    prompt = "Explain attention mechanisms in one sentence:"
    with torch.inference_mode():
        logits, cache = bridge.run_with_cache(prompt)

    print("✓ Successfully hooked Qwen 3.5 without running out of memory!")
    print(f"✓ Cached activation keys: {len(cache)}")
    return


if __name__ == "__main__":
    app.run()
