import torch

from fastwam.models.wan22.action_dit import ActionDiT
from fastwam.models.wan22.force_expert import ForceExpert, ForceExpertConfig
from fastwam.models.wan22.force_mot import ForceBridgeMoT
from fastwam.models.wan22.wan_video_dit import WanVideoDiT


def _experts():
    video = WanVideoDiT(
        hidden_dim=32, in_dim=4, ffn_dim=64, out_dim=4, text_dim=24, freq_dim=16,
        eps=1e-6, patch_size=(1, 1, 1), num_heads=4, attn_head_dim=8,
        num_layers=30, has_image_input=False, seperated_timestep=True,
        require_vae_embedding=False, require_clip_embedding=False,
        fuse_vae_embedding_in_latents=True, video_attention_mask_mode="first_frame_causal",
    )
    action = ActionDiT(
        hidden_dim=32, action_dim=7, ffn_dim=64, text_dim=24, freq_dim=16,
        eps=1e-6, num_heads=4, attn_head_dim=8, num_layers=30,
    )
    force = ForceExpert(ForceExpertConfig(
        hidden_dim=32, encoder_hidden_dim=8, ffn_dim=64, text_dim=24, freq_dim=16,
        num_heads=4, head_dim=8, bridge_num_heads=4, bridge_head_dim=8,
    ))
    return video, action, force


def test_zero_bridge_gate_strictly_preserves_va_path():
    torch.manual_seed(4)
    video, action, force = _experts()
    mot = ForceBridgeMoT(
        {"video": video, "action": action}, force, force_bridge_mode="gated"
    ).eval()
    context = torch.randn(1, 5, 24)
    context_mask = torch.ones(1, 5, dtype=torch.bool)
    video_pre = video.pre_dit(
        x=torch.randn(1, 4, 1, 2, 2), timestep=torch.tensor([0.0]), context=context,
        context_mask=context_mask, action=None, fuse_vae_embedding_in_latents=True,
    )
    action_pre = action.pre_dit(
        action_tokens=torch.randn(1, 3, 7), timestep=torch.tensor([500.0]),
        context=context, context_mask=context_mask,
    )
    force_state = force.prepare(
        torch.randn(1, 33, 2), torch.tensor([500.0]), 1,
        torch.ones(1, 33, 2, dtype=torch.bool), context, context_mask,
    )
    sv, sa = video_pre["tokens"].shape[1], action_pre["tokens"].shape[1]
    mask = torch.zeros(sv + sa, sv + sa, dtype=torch.bool)
    mask[:sv, :sv] = True
    mask[sv:, :] = True

    base_v, base_a = video_pre["tokens"], action_pre["tokens"]
    for layer in range(30):
        base_v, base_a = mot._forward_joint_layer(
            video.blocks[layer], action.blocks[layer], base_v, base_a,
            video_pre["freqs"], action_pre["freqs"], video_pre["t_mod"], action_pre["t_mod"],
            video_pre["context"], video_pre["context_mask"],
            action_pre["context"], action_pre["context_mask"], mask,
        )
    bridge_v, bridge_a, _ = mot.forward_joint_force_core(
        video_tokens=video_pre["tokens"], action_tokens=action_pre["tokens"],
        force_state=force_state, video_freqs=video_pre["freqs"], action_freqs=action_pre["freqs"],
        video_t_mod=video_pre["t_mod"], action_t_mod=action_pre["t_mod"],
        video_context=video_pre["context"], video_context_mask=video_pre["context_mask"],
        action_context=action_pre["context"], action_context_mask=action_pre["context_mask"],
        attention_mask=mask, first_frame_tokens=sv,
    )
    assert torch.allclose(bridge_v, base_v, atol=1e-6, rtol=1e-6)
    assert torch.allclose(bridge_a, base_a, atol=1e-6, rtol=1e-6)

    # With active gates, changing an invalid force scalar still cannot change
    # the action output through the three-expert bridge.
    for gate in mot.bridge_gates.values():
        gate.data.fill_(0.4)
    valid = torch.ones(1, 33, 2, dtype=torch.bool)
    valid[:, 4, 0] = False
    force_values = torch.randn(1, 33, 2)

    def run(values):
        state = force.prepare(values, torch.tensor([500.0]), 1, valid, context, context_mask)
        return mot.forward_joint_force_core(
            video_tokens=video_pre["tokens"], action_tokens=action_pre["tokens"], force_state=state,
            video_freqs=video_pre["freqs"], action_freqs=action_pre["freqs"],
            video_t_mod=video_pre["t_mod"], action_t_mod=action_pre["t_mod"],
            video_context=video_pre["context"], video_context_mask=video_pre["context_mask"],
            action_context=action_pre["context"], action_context_mask=action_pre["context_mask"],
            attention_mask=mask, first_frame_tokens=sv,
        )[1]

    action_a = run(force_values)
    force_values[:, 4, 0] = 1.0e9
    action_b = run(force_values)
    assert torch.allclose(action_a, action_b, atol=1e-6, rtol=1e-6)

    cache_k, cache_v = mot.prefill_video_cache_tensor(
        video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"], video_context=video_pre["context"],
        video_context_mask=video_pre["context_mask"],
        video_attention_mask=torch.ones(sv, sv, dtype=torch.bool),
    )
    cached_action, cached_force = mot.forward_action_force_with_video_cache(
        action_tokens=action_pre["tokens"], action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"], action_context=action_pre["context"],
        action_context_mask=action_pre["context_mask"],
        force_state=force.prepare(force_values, torch.tensor([500.0]), 1, valid, context, context_mask),
        video_cache_k=cache_k, video_cache_v=cache_v,
        action_attention_mask=torch.ones(sa, sv + sa, dtype=torch.bool),
    )
    assert cached_action.shape == action_pre["tokens"].shape
    assert cached_force["tokens"].shape == (1, 33, 2, 32)


def test_direct_bridge_has_no_gates_and_masks_invalid_force():
    torch.manual_seed(7)
    video, action, force = _experts()
    mot = ForceBridgeMoT(
        {"video": video, "action": action}, force, force_bridge_mode="direct"
    ).eval()
    assert not hasattr(mot, "bridge_gates")
    assert not any("bridge_gates" in name for name, _ in mot.named_parameters())
    assert not any("bridge_gates" in name for name in mot.state_dict())
    assert mot.bridge_diagnostics() == {}

    context = torch.randn(1, 5, 24)
    context_mask = torch.ones(1, 5, dtype=torch.bool)
    video_pre = video.pre_dit(
        x=torch.randn(1, 4, 1, 2, 2), timestep=torch.tensor([0.0]), context=context,
        context_mask=context_mask, action=None, fuse_vae_embedding_in_latents=True,
    )
    action_pre = action.pre_dit(
        action_tokens=torch.randn(1, 3, 7), timestep=torch.tensor([500.0]),
        context=context, context_mask=context_mask,
    )
    sv, sa = video_pre["tokens"].shape[1], action_pre["tokens"].shape[1]
    mask = torch.zeros(sv + sa, sv + sa, dtype=torch.bool)
    mask[:sv, :sv] = True
    mask[sv:, :] = True
    valid = torch.zeros(1, 33, 2, dtype=torch.bool)

    def run(values):
        state = force.prepare(values, torch.tensor([500.0]), 1, valid, context, context_mask)
        return mot.forward_joint_force_core(
            video_tokens=video_pre["tokens"], action_tokens=action_pre["tokens"], force_state=state,
            video_freqs=video_pre["freqs"], action_freqs=action_pre["freqs"],
            video_t_mod=video_pre["t_mod"], action_t_mod=action_pre["t_mod"],
            video_context=video_pre["context"], video_context_mask=video_pre["context_mask"],
            action_context=action_pre["context"], action_context_mask=action_pre["context_mask"],
            attention_mask=mask, first_frame_tokens=sv,
        )

    values_a = torch.randn(1, 33, 2)
    values_b = torch.full_like(values_a, 1.0e9)
    video_a, action_a, force_a = run(values_a)
    video_b, action_b, force_b = run(values_b)
    base_video, base_action = video_pre["tokens"], action_pre["tokens"]
    for layer in range(30):
        base_video, base_action = mot._forward_joint_layer(
            video.blocks[layer], action.blocks[layer], base_video, base_action,
            video_pre["freqs"], action_pre["freqs"], video_pre["t_mod"], action_pre["t_mod"],
            video_pre["context"], video_pre["context_mask"],
            action_pre["context"], action_pre["context_mask"], mask,
        )
    assert torch.isfinite(video_a).all()
    assert torch.isfinite(action_a).all()
    assert torch.isfinite(force_a["tokens"]).all()
    assert torch.allclose(video_a, base_video, atol=1e-6, rtol=1e-6)
    assert torch.allclose(action_a, base_action, atol=1e-6, rtol=1e-6)
    assert torch.allclose(video_a, video_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(action_a, action_b, atol=1e-6, rtol=1e-6)
    assert torch.allclose(force_a["tokens"], force_b["tokens"], atol=1e-6, rtol=1e-6)

    cache_k, cache_v = mot.prefill_video_cache_tensor(
        video_tokens=video_pre["tokens"], video_freqs=video_pre["freqs"],
        video_t_mod=video_pre["t_mod"], video_context=video_pre["context"],
        video_context_mask=video_pre["context_mask"],
        video_attention_mask=torch.ones(sv, sv, dtype=torch.bool),
    )
    cached_action, cached_force = mot.forward_action_force_with_video_cache(
        action_tokens=action_pre["tokens"], action_freqs=action_pre["freqs"],
        action_t_mod=action_pre["t_mod"], action_context=action_pre["context"],
        action_context_mask=action_pre["context_mask"],
        force_state=force.prepare(values_a, torch.tensor([500.0]), 1, valid, context, context_mask),
        video_cache_k=cache_k, video_cache_v=cache_v,
        action_attention_mask=torch.ones(sa, sv + sa, dtype=torch.bool),
    )
    assert torch.isfinite(cached_action).all()
    assert torch.isfinite(cached_force["tokens"]).all()
    assert cached_action.shape == action_pre["tokens"].shape
    assert cached_force["tokens"].shape == (1, 33, 2, 32)

    valid_state = force.prepare(
        torch.randn(1, 33, 2), torch.tensor([500.0]), 1,
        torch.ones(1, 33, 2, dtype=torch.bool), context, context_mask,
    )
    _, valid_action, _ = mot.forward_joint_force_core(
        video_tokens=video_pre["tokens"], action_tokens=action_pre["tokens"],
        force_state=valid_state, video_freqs=video_pre["freqs"],
        action_freqs=action_pre["freqs"], video_t_mod=video_pre["t_mod"],
        action_t_mod=action_pre["t_mod"], video_context=video_pre["context"],
        video_context_mask=video_pre["context_mask"], action_context=action_pre["context"],
        action_context_mask=action_pre["context_mask"], attention_mask=mask,
        first_frame_tokens=sv,
    )
    valid_action.sum().backward()
    force_key_grad = force.blocks[1].bridge_attn.k.weight.grad
    assert force_key_grad is not None
    assert torch.isfinite(force_key_grad).all()
    assert force_key_grad.abs().sum() > 0


def test_bridge_mode_state_dict_transition_only_changes_gate_keys():
    direct_video, direct_action, direct_force = _experts()
    direct = ForceBridgeMoT(
        {"video": direct_video, "action": direct_action},
        direct_force,
        force_bridge_mode="direct",
    )
    gated_video, gated_action, gated_force = _experts()
    gated = ForceBridgeMoT(
        {"video": gated_video, "action": gated_action},
        gated_force,
        force_bridge_mode="gated",
    )

    into_direct = direct.load_state_dict(gated.state_dict(), strict=False)
    assert into_direct.missing_keys == []
    assert set(into_direct.unexpected_keys) == {
        f"bridge_gates.{layer}" for layer in range(1, 8)
    }
    into_gated = gated.load_state_dict(direct.state_dict(), strict=False)
    assert into_gated.unexpected_keys == []
    assert set(into_gated.missing_keys) == {
        f"bridge_gates.{layer}" for layer in range(1, 8)
    }


def test_direct_bridge_masks_cover_h0_h16_and_future_force_ablation():
    video, action, force = _experts()
    mot = ForceBridgeMoT(
        {"video": video, "action": action}, force, force_bridge_mode="direct"
    )
    video_len, first_frame_tokens, action_len = 6, 2, 4
    for observed_frames, total_frames in ((1, 33), (17, 49)):
        force_len = total_frames * 2
        valid = torch.ones(1, force_len, dtype=torch.bool)
        valid[:, observed_frames * 2] = False
        force_mask, action_mask = mot._force_masks(
            valid, observed_frames, video_len, first_frame_tokens, action_len
        )
        assert force_mask.shape == (1, force_len, video_len + force_len + action_len)
        assert action_mask.shape == (1, action_len, video_len + force_len + action_len)
        assert not force_mask[:, :, video_len + force_len :].any()
        assert not action_mask[:, :, first_frame_tokens:video_len].any()
        assert not action_mask[:, :, video_len + observed_frames * 2].any()
        assert action_mask[:, :, video_len + force_len :].all()

        mot.action_reads_future_force = False
        _, observed_only_action_mask = mot._force_masks(
            valid, observed_frames, video_len, first_frame_tokens, action_len
        )
        assert not observed_only_action_mask[
            :, :, video_len + observed_frames * 2 : video_len + force_len
        ].any()
        mot.action_reads_future_force = True
