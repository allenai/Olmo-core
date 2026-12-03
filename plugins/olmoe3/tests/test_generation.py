"""GPU integration against an exported HF model, including recurrent cache boundaries.

Run in a separately pinned vLLM environment with OLMOE3_RUN_GPU_TESTS=1.
The ordinary CPU CI job never installs or imports vLLM.
"""

import gc
import json
import os

import pytest
import torch

pytestmark = pytest.mark.skipif(
    os.environ.get("OLMOE3_RUN_GPU_TESTS") != "1",
    reason="Requires the pinned GPU runtime",
)


@pytest.mark.parametrize(
    ("attention_interval", "global_load_balancing"),
    # Midtraining and long-context checkpoints use global load balancing with EMO off.
    [(4, False), (8, False), (8, True)],
)
def test_prefill_and_cached_generation(
    tmp_path, attention_interval, global_load_balancing, record_property
):
    from olmoe3_transformers_plugin import Olmo3MoeConfig, Olmo3MoeForCausalLM, register
    from olmoe3_vllm_plugin.compat import IS_V019
    from vllm import LLM, SamplingParams

    register()
    os.environ["OLMO_VLLM_TORCH_GROUPED_MOE"] = "1"
    os.environ["OLMO_VLLM_FLA_KDA"] = "1"
    torch.manual_seed(237)
    config = Olmo3MoeConfig(
        vocab_size=128,
        hidden_size=128,
        attention_hidden_size=128,
        head_dim=64,
        num_hidden_layers=attention_interval,
        num_attention_heads=2,
        num_key_value_heads=1,
        dense_mlp_intermediate_size=128,
        moe_intermediate_size=128,
        shared_expert_intermediate_size=128,
        n_routed_experts=4,
        num_experts_per_tok=2,
        dense_layers_indices=[0],
        dense_layers_use_shared_expert=True,
        layer_types=["linear_attention"] * (attention_interval - 1) + ["full_attention"],
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        linear_key_head_dim=64,
        linear_value_head_dim=128,
        linear_allow_neg_eigval=True,
        latent_moe_dim=64,
        use_peri_ln=True,
        embed_norm=True,
        embed_scale=128**0.5,
        use_head_qk_norm=True,
        qk_norm_per_head_gains=True,
        scalable_softmax=True,
        use_rope=False,
        attention_gate_type="elementwise",
        rms_norm_eps=1e-6,
        max_position_embeddings=8192,
        use_cache=False,
        pad_token_id=None,
        eos_token_id=None,
        global_load_balancing=global_load_balancing,
        emo_eval_document_expert_pool=None,
    )
    config._attn_implementation = "sdpa"
    hf = Olmo3MoeForCausalLM(config).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, p in hf.named_parameters():
            if name.endswith(("q_norm.weight", "k_norm.weight", "ssmax_scale")):
                p.copy_(torch.linspace(0.5, 1.5, p.numel()).reshape(p.shape))
    hf.save_pretrained(tmp_path / "hf")
    kernel_options = {} if IS_V019 else {"kernel_config": {"moe_backend": "triton"}}
    engine = LLM(
        **kernel_options,
        model=str(tmp_path / "hf"),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        tensor_parallel_size=1,
        mamba_ssm_cache_dtype="float32",
        enforce_eager=True,
        enable_prefix_caching=False,
        max_num_seqs=1,
        max_num_batched_tokens=512,
        max_model_len=8192,
        gpu_memory_utilization=0.35,
        attention_backend="FLASH_ATTN" if IS_V019 else "FLASHINFER",
        max_logprobs=config.vocab_size,
        trust_remote_code=False,
    )
    hf = hf.cuda()
    # Straddle convolution, KDA chunk, and scheduler prefill boundaries, then a longer context.
    failures = []
    first_prompt = first_generated = first_distribution = None
    for length in (31, 127, 129, 1023, 4097):
        prompt = torch.randint(2, config.vocab_size, (length,)).tolist()
        result = engine.generate(
            [{"prompt_token_ids": prompt}],
            SamplingParams(
                temperature=0,
                max_tokens=16,
                ignore_eos=True,
                detokenize=False,
                prompt_logprobs=0,
                logprobs=config.vocab_size,
            ),
            use_tqdm=False,
        )[0]
        generated = list(result.outputs[0].token_ids)
        assert len(generated) == 16
        all_tokens = torch.tensor([prompt + generated], device="cuda")
        with torch.no_grad():
            prompt_reference = (
                hf(all_tokens[:, :length], use_cache=False).logits.float().log_softmax(-1)[0]
            )
            # Compare each cached step against exactly the same uncached prefix.
            # A single longer HF forward can choose different GEMM/chunk arithmetic.
            expected_distribution = torch.stack(
                [prompt_reference[-1]]
                + [
                    hf(all_tokens[:, : length + step], use_cache=False)
                    .logits[0, -1]
                    .float()
                    .log_softmax(-1)
                    for step in range(1, len(generated))
                ]
            )
        assert result.prompt_logprobs is not None and result.outputs[0].logprobs is not None
        actual_prompt = torch.tensor(
            [result.prompt_logprobs[i][prompt[i]].logprob for i in range(1, length)],
            device="cuda",
        )
        expected_prompt = (
            prompt_reference[: length - 1].gather(1, all_tokens[0, 1:length, None]).squeeze(1)
        )
        assert torch.isfinite(actual_prompt).all() and torch.isfinite(expected_prompt).all()
        prompt_error = (actual_prompt - expected_prompt).abs().max().item()
        actual_decode = torch.tensor(
            [p[token].logprob for p, token in zip(result.outputs[0].logprobs, generated)],
            device="cuda",
        )
        expected_decode = expected_distribution.gather(1, all_tokens[0, length:, None]).squeeze(1)
        decode_error = (actual_decode - expected_decode).abs().max().item()
        decode_distribution = torch.tensor(
            [
                [p[token].logprob for token in range(config.vocab_size)]
                for p in result.outputs[0].logprobs
            ],
            device="cuda",
        )
        assert torch.isfinite(decode_distribution).all()
        assert torch.isfinite(expected_distribution).all()
        if first_prompt is None:
            first_prompt = prompt
            first_generated = generated
            first_distribution = decode_distribution.clone()
        row_error = (decode_distribution - expected_distribution).abs().amax(-1)
        preferred = expected_distribution.argmax(-1)
        generated_tensor = torch.tensor(generated, device="cuda")
        gaps = expected_distribution.amax(-1) - expected_decode
        errors = (decode_distribution - expected_distribution).abs()
        metrics = {
            "interval": attention_interval,
            "global_load_balancing": global_load_balancing,
            "length": length,
            "max_logprob_error": row_error.max().item(),
            "rms_logprob_error": errors.square().mean().sqrt().item(),
            "p99_logprob_error": errors.flatten().quantile(0.99).item(),
            "prompt_error": prompt_error,
            "decode_error": decode_error,
            "greedy_mismatches": (preferred != generated_tensor).sum().item(),
            "non_tie_greedy_mismatches": ((preferred != generated_tensor) & (gaps > 0))
            .sum()
            .item(),
            "mismatch_hf_gaps": gaps[preferred != generated_tensor].tolist(),
        }
        print(metrics, flush=True)
        record_property(f"context_{length}", json.dumps(metrics))
        if row_error.max() > 0.03 or prompt_error > 0.03 or decode_error > 0.03:
            failures.append((length, row_error.max().item(), prompt_error, decode_error))
        # Keep exact greedy agreement as a separate gate from distribution agreement.
        if preferred.tolist() != generated:
            failures.append((length, "greedy", gaps[preferred != generated_tensor].tolist()))
    # Repeat a request after much longer intervening work. This checks request
    # lifecycle reproducibility independently of HF's chunk/recurrent rounding.
    repeated = engine.generate(
        [{"prompt_token_ids": first_prompt}],
        SamplingParams(
            temperature=0,
            max_tokens=16,
            ignore_eos=True,
            detokenize=False,
            prompt_logprobs=0,
            logprobs=config.vocab_size,
        ),
        use_tqdm=False,
    )[0].outputs[0]
    assert list(repeated.token_ids) == first_generated
    repeated_distribution = torch.tensor(
        [[p[token].logprob for token in range(config.vocab_size)] for p in repeated.logprobs],
        device="cuda",
    )
    repeat_error = (repeated_distribution - first_distribution).abs().max().item()
    record_property("repeated_request_max_logprob_error", repeat_error)
    torch.testing.assert_close(repeated_distribution, first_distribution, rtol=0, atol=1e-6)
    del engine, hf
    gc.collect()
    torch.cuda.empty_cache()
    assert not failures, failures
