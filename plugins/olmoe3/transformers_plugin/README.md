# OLMoE3 Transformers plugin

This package registers the OLMo Core `olmo3moe` Hugging Face implementation
used by the OLMoE3 KDA + LatentMoE ladder and provides a checkpoint
conversion CLI.

```python
from olmoe3_transformers_plugin import register

register()
```

Convert an OLMo Core checkpoint:

```bash
uv run python -m olmoe3_transformers_plugin.convert_checkpoint \
  -i /path/to/step1234 \
  -o /path/to/hf-output \
  --tokenizer allenai/dolma2-tokenizer \
  --tokenizer-revision 5292e5d6c0f40b67cc765fe41bec991cf4345b5c
```

The exported config records KDA, NoPE attention, LatentMoE, routed-expert, and
global-load-balancing metadata. The current ladder's evaluation pool contains
all routed experts, making inference equivalent to ordinary global top-k
routing. Other evaluation-pool sizes fail closed during export.

New exports also set `moe_use_core_numerics=true`. HF then reproduces the
source no-EP expert inference path: packed SwiGLU with one activation rounding,
followed by TransformerEngine index-map combination in routing-slot order. That
combiner rounds its probabilities and each fused multiply-add to the activation
dtype; it is not an FP32 reduction. Existing HF configs without this field keep
the original HF expert implementation. This is the normal exported model's
forward behavior, not a validation-only override.

KDA recurrent caching is not implemented. Use `use_cache=False`.

Install this package from the same OLMo-core ref as `ai2-olmo-core` itself. The
implementation stays in olmo-core; this package only registers its Auto classes
and exposes the conversion entry point. No model code is vendored here.
For the final architecture this includes independent per-head Q/K gains and
scalable-softmax weights, expanded-value KDA, latent projections, and router
normalization/scale restoration.

The CLI validates by default. `--skip-validation` explicitly bypasses numerical
forward validation, **not** the exact state-tensor roundtrip check. Conversion
correctness and inference-runtime qualification are different gates; see the
sibling vLLM README before interpreting fast benchmark results.

For SFT checkpoints, copy and verify the intended tokenizer/chat template and
generation configuration from the actual training recipe. This generic PT
converter does not guess a reasoning template or sampling settings.

`--tokenizer` is required by this plugin and wins over any tokenizer directory
beside the native checkpoint. For SFT, pass the **saved training tokenizer**,
not the PT example above: preserving token IDs does not establish that the chat
template or numeric splitting matches training. The companion core converter
requires a serialized `tokenizer.json`, preserves its backend, and checks an
independent `AutoTokenizer` save/reload. These checks are never disabled by
`--skip-validation`; a mismatch fails the export. `tokenizer-export-audit.json`
records the source, revision, backend hash, and reload result. Use the updated
companion core PR; older core revisions do not have this contract.

The package deliberately depends on core **without its training FLA extra**:
inference must use a separately pinned vLLM/Torch environment, not silently
upgrade Torch to satisfy the latest training stack.

## Tests

The plugin tests live in `plugins/olmoe3/tests` and are not part of the root
`pytest src/` run. Install both plugins (the vLLM one with `--no-deps`) and run
`pytest plugins/olmoe3/tests`. They cover Auto-class
registration, normalization arithmetic, and HF save/reload of latent hybrid
models with EMO enabled and disabled. GPU generation tests require a separate
pinned vLLM environment and `OLMOE3_RUN_GPU_TESTS=1`. 