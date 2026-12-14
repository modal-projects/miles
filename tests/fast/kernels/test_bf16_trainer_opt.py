"""GPU unit tests for Gen 9-11 pure-BF16 multi-LoRA MoE trainer kernels."""

from __future__ import annotations

import os

import pytest
import torch
import torch.nn.functional as F

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA GPU required for Triton/CuTeDSL kernels"
)


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got.detach().float() - ref.detach().float()).norm() / (ref.detach().float().norm() + 1e-12))


@pytest.mark.parametrize(
    "gen",
    [
        "gen9_cutedsl_bf16_opt",
        "gen10_cutedsl_bf16_turbo",
        "gen11_cutedsl_bf16_chunked_lm",
        "gen12_cutedsl_bf16_megakernel",
    ],
)
def test_gen9_to_12_registered_in_active_generation(monkeypatch: pytest.MonkeyPatch, gen: str) -> None:
    from miles.backends.megatron_utils.lora.native.modules.cutedsl_multilora import active_generation

    monkeypatch.setenv("MILES_CUTEDSL_MULTILORA_GEN", gen)
    assert active_generation() == gen


def test_fast_topk_2d_exact_fwd_bwd() -> None:
    from miles.kernels.lora.deepep_multilora import fast_topk_2d

    torch.manual_seed(42)
    scores_ref = torch.randn((4096, 256), dtype=torch.float32, device="cuda", requires_grad=True)
    scores_got = scores_ref.detach().clone().requires_grad_(True)
    gv = torch.randn((4096, 8), dtype=torch.float32, device="cuda")

    v_ref, i_ref = torch.topk(scores_ref, 8, dim=1)
    v_ref.backward(gv)
    v_got, i_got = fast_topk_2d(scores_got, 8)
    v_got.backward(gv)

    assert torch.equal(v_got, v_ref)
    assert torch.equal(i_got, i_ref)
    assert torch.equal(scores_got.grad, scores_ref.grad)


def test_extract_slot_ids_from_indices_bit_exact() -> None:
    from miles.kernels.lora.cutedsl_multilora import extract_slot_ids_fused
    from miles.kernels.lora.deepep_multilora import (
        extract_slot_ids_from_indices,
        indices_to_multihot_triton,
    )

    torch.manual_seed(7)
    T_recv, E_local, S = 16384, 64, 4
    _, top8 = torch.topk(torch.randn((T_recv, E_local), device="cuda"), 8, dim=1)
    keep = torch.rand((T_recv, 8), device="cuda") < 0.3
    disp_idx = torch.where(keep, top8, torch.full_like(top8, -1))
    disp_probs = torch.where(keep, torch.rand((T_recv, 8), device="cuda"), torch.zeros((T_recv, 8), device="cuda"))
    recv_slots = torch.randint(0, S, (T_recv,), dtype=torch.int32, device="cuda")

    rmap, _ = indices_to_multihot_triton(disp_idx, disp_probs, E_local)
    total_routed = int(rmap.sum().item())
    ref = extract_slot_ids_fused(rmap, recv_slots, total_routed)
    got = extract_slot_ids_from_indices(disp_idx, recv_slots, E_local, total_routed)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("trainable_hc", [False, True])
def test_fused_hc_mix_inject_v3_parity(trainable_hc: bool) -> None:
    from miles.kernels.hyper_connection.fused_hc import fused_hc_mix_inject
    from miles.kernels.hyper_connection.hc import hc_mix_inject

    torch.manual_seed(11)
    T, n, C, R = 1024, 4, 2048, 64
    W = n * C
    x0 = torch.randn((T, W), dtype=torch.bfloat16, device="cuda")
    w_norm = torch.randn((W,), dtype=torch.bfloat16, device="cuda") * 0.1
    w_down = torch.randn((R, W), dtype=torch.bfloat16, device="cuda") * (W**-0.5)
    w_up = torch.randn((W, R), dtype=torch.bfloat16, device="cuda") * (R**-0.5)
    w_inj = torch.randn((n, W), dtype=torch.bfloat16, device="cuda") * (W**-0.5)
    dm = torch.randn((T, C), dtype=torch.bfloat16, device="cuda")
    dhp = torch.randn((T, n), dtype=torch.float32, device="cuda")

    x_ref = x0.clone().requires_grad_(True)
    wn_ref = w_norm.clone().requires_grad_(trainable_hc)
    wd_ref = w_down.clone().requires_grad_(trainable_hc)
    wu_ref = w_up.clone().requires_grad_(trainable_hc)
    wi_ref = w_inj.clone().requires_grad_(trainable_hc)
    m_ref, hp_ref = hc_mix_inject(x_ref, wn_ref, wd_ref, wu_ref, wi_ref, n, 1e-6)
    torch.autograd.backward([m_ref, hp_ref], [dm, dhp])

    x_got = x0.clone().requires_grad_(True)
    wn_got = w_norm.clone().requires_grad_(trainable_hc)
    wd_got = w_down.clone().requires_grad_(trainable_hc)
    wu_got = w_up.clone().requires_grad_(trainable_hc)
    wi_got = w_inj.clone().requires_grad_(trainable_hc)
    m_got, hp_got = fused_hc_mix_inject(x_got, wn_got, wd_got, wu_got, wi_got, n, 1e-6)
    torch.autograd.backward([m_got, hp_got], [dm, dhp])

    assert _rel_l2(m_got, m_ref) < 5e-3
    assert _rel_l2(hp_got, hp_ref) < 5e-3
    assert _rel_l2(x_got.grad, x_ref.grad) < 1e-2
    if trainable_hc:
        assert _rel_l2(wd_got.grad, wd_ref.grad) < 2e-2
        assert _rel_l2(wu_got.grad, wu_ref.grad) < 2e-2


@pytest.mark.parametrize("inv_temp", [1.0, 1.0 / 0.8])
def test_online_ce_and_chunked_lm_head_parity(inv_temp: float) -> None:
    from miles.kernels.softmax.fused_ce import (
        _ChunkedLMHeadOnlineCE,
        _FusedOnlineCrossEntropy,
        _split_subchunks,
    )

    torch.manual_seed(19)
    # Direct online CE
    lg_ref = torch.randn((512, 32768), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    lg_got = lg_ref.detach().clone().requires_grad_(True)
    tgt = torch.randint(0, 32768, (512,), dtype=torch.int64, device="cuda")
    go = torch.randn((512,), dtype=torch.float32, device="cuda")
    l_ref = F.cross_entropy(lg_ref.float() * inv_temp, tgt, reduction="none")
    l_ref.backward(go)
    l_got = _FusedOnlineCrossEntropy.apply(lg_got, tgt, inv_temp)
    l_got.backward(go)
    assert _rel_l2(l_got, l_ref) < 1e-5
    assert _rel_l2(lg_got.grad, lg_ref.grad) < 1e-4

    # Chunked multi-LoRA LM-head + online CE with prompt prefix skipped & multi-slot split
    T, H, V, R, S = 3000, 512, 32768, 32, 4
    slot_counts = [800, 700, 900, 600]
    w_base = torch.randn((V, H), dtype=torch.bfloat16, device="cuda") * 0.02
    As = [torch.randn((R, H), dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(S)]
    Bs = [torch.randn((V, R), dtype=torch.bfloat16, device="cuda") * 0.02 for _ in range(S)]
    scales = (1.0, 0.5, 2.0, 1.0)
    h0 = torch.randn((T, H), dtype=torch.bfloat16, device="cuda")
    rr = [
        (100, 1500, torch.randint(0, V, (1400,), dtype=torch.int64, device="cuda")),
        (1600, 3000, torch.randint(0, V, (1400,), dtype=torch.int64, device="cuda")),
    ]
    go2 = torch.randn((2800,), dtype=torch.float32, device="cuda")

    h_ref = h0.clone().requires_grad_(True)
    A_ref = [a.clone().requires_grad_(True) for a in As]
    B_ref = [b.clone().requires_grad_(True) for b in Bs]
    deltas = []
    off = 0
    for s, c in enumerate(slot_counts):
        deltas.append(F.linear(F.linear(h_ref[off : off + c], A_ref[s]) * scales[s], B_ref[s]))
        off += c
    logits_ref = F.linear(h_ref, w_base) + torch.cat(deltas, dim=0)
    loss_ref = torch.cat([F.cross_entropy(logits_ref[a:b].float() * inv_temp, t, reduction="none") for a, b, t in rr])
    loss_ref.backward(go2)

    h_got = h0.clone().requires_grad_(True)
    A_got = [a.clone().requires_grad_(True) for a in As]
    B_got = [b.clone().requires_grad_(True) for b in Bs]
    subchunks, _ = _split_subchunks(rr, slot_counts, chunk_size=512)
    loss_got = _ChunkedLMHeadOnlineCE.apply(h_got, subchunks, inv_temp, w_base, scales, *A_got, *B_got)
    loss_got.backward(go2)

    assert _rel_l2(loss_got, loss_ref) < 1e-5
    assert _rel_l2(h_got.grad, h_ref.grad) < 2e-3
    for s in range(S):
        assert _rel_l2(A_got[s].grad, A_ref[s].grad) < 5e-3
        assert _rel_l2(B_got[s].grad, B_ref[s].grad) < 5e-3


def test_fused_gdn_split_repeat_gate_parity() -> None:
    from miles.kernels.attention.fused_gdn import _FusedGDNGate, _FusedGDNSplitRepeat

    torch.manual_seed(23)
    T, Hk, Hv, Dk, Dv = 2048, 16, 32, 128, 128
    kd, vd = Hk * Dk, Hv * Dv
    mixed = torch.randn((1, T, 2 * kd + vd), dtype=torch.bfloat16, device="cuda")
    b_in = torch.randn((1, T, Hv), dtype=torch.bfloat16, device="cuda")
    a_in = torch.randn((1, T, Hv), dtype=torch.bfloat16, device="cuda")
    A_log = torch.randn((Hv,), dtype=torch.float32, device="cuda")
    dt_bias = torch.randn((Hv,), dtype=torch.bfloat16, device="cuda")
    dq = torch.randn((1, T, Hv, Dk), dtype=torch.bfloat16, device="cuda")
    dk = torch.randn((1, T, Hv, Dk), dtype=torch.bfloat16, device="cuda")
    dv = torch.randn((1, T, Hv, Dv), dtype=torch.bfloat16, device="cuda")
    dbeta = torch.randn((1, T, Hv), dtype=torch.bfloat16, device="cuda")
    dg = torch.randn((1, T, Hv), dtype=torch.float32, device="cuda")

    m1, b1, a1 = mixed.clone().requires_grad_(True), b_in.clone().requires_grad_(True), a_in.clone().requires_grad_(True)
    q1, k1, v1 = torch.split(m1, [kd, kd, vd], dim=-1)
    q1 = q1.reshape(1, T, Hk, Dk).repeat_interleave(2, dim=2).contiguous()
    k1 = k1.reshape(1, T, Hk, Dk).repeat_interleave(2, dim=2).contiguous()
    v1 = v1.reshape(1, T, Hv, Dv).contiguous()
    beta1 = b1.sigmoid()
    g1 = -A_log.float().exp() * F.softplus(a1.float() + dt_bias)
    torch.autograd.backward([q1, k1, v1, beta1, g1], [dq, dk, dv, dbeta, dg])

    m2, b2, a2 = mixed.clone().requires_grad_(True), b_in.clone().requires_grad_(True), a_in.clone().requires_grad_(True)
    q2, k2, v2 = _FusedGDNSplitRepeat.apply(m2, Hk, Hv, Dk, Dv)
    beta2, g2 = _FusedGDNGate.apply(b2, a2, A_log, dt_bias)
    torch.autograd.backward([q2, k2, v2, beta2, g2], [dq, dk, dv, dbeta, dg])

    assert torch.equal(q2, q1)
    assert torch.equal(k2, k1)
    assert torch.equal(v2, v1)
    assert _rel_l2(beta2, beta1) < 1e-4
    assert _rel_l2(g2, g1) < 1e-4
    assert _rel_l2(m2.grad, m1.grad) < 1e-4
    assert _rel_l2(b2.grad, b1.grad) < 1e-2
    assert _rel_l2(a2.grad, a1.grad) < 1e-3


def test_wgrad_tma_smem_zero_partial_tails_deterministic() -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("SM100 Blackwell tcgen05 required")
    from miles.kernels.lora.cutedsl_multilora import build_moe_tile_table, cute_tile_wgrad

    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    prev_det = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        torch.manual_seed(31)
        E_local, S, H, R = 16, 4, 512, 32
        run_lens = torch.randint(70, 190, (E_local, 4, S), dtype=torch.int32, device="cuda")
        M = int(run_lens.sum().item())
        cnts_e = run_lens.sum(dim=(1, 2)).to(torch.int32)
        sa = torch.arange(S, dtype=torch.int32, device="cuda").view(1, 1, S).expand(E_local, 4, S).reshape(-1)
        slot_of_row = sa.repeat_interleave(run_lens.reshape(-1))
        tab = build_moe_tile_table(
            cnts_e, slot_of_row, num_slots=S, num_experts=E_local, num_rows=M, single_slot=-1, bm=128, ep_size=4
        )
        x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda")
        y = torch.randn((M, R), dtype=torch.bfloat16, device="cuda")
        out1 = cute_tile_wgrad(x, y, tab, mw=H, nw=R)
        out2 = cute_tile_wgrad(x, y, tab, mw=H, nw=R)
        assert torch.equal(out1, out2)

        e_offs = torch.cat([torch.zeros(1, dtype=torch.int32, device="cuda"), cnts_e.cumsum(0)])
        for e in range(4):
            r0, r1 = int(e_offs[e].item()), int(e_offs[e + 1].item())
            for s in range(S):
                m_se = slot_of_row[r0:r1] == s
                ref = x[r0:r1][m_se].float().t() @ y[r0:r1][m_se].float()
                assert _rel_l2(out1[s, e], ref) < 5e-3
    finally:
        torch.use_deterministic_algorithms(prev_det)


@pytest.mark.parametrize(
    ("w_major", "k_base", "k_lora", "n_out"),
    [("K", 512, 32, 2048), ("MN", 1024, 64, 2048)],
)
def test_cute_fused_base_lora_gemm_scatter_parity(
    w_major: str, k_base: int, k_lora: int, n_out: int
) -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("SM100 Blackwell tcgen05 required")
    from miles.kernels.lora.cutedsl_fused_moe import cute_fused_base_lora_gemm
    from miles.kernels.lora.cutedsl_multilora import build_moe_tile_table
    from miles.kernels.lora.cutedsl_scatter_moe import cute_fused_base_lora_gemm_scatter

    torch.manual_seed(53)
    E, S, peers, slots_per_peer = 8, 4, 4, 2048
    run_lens = torch.randint(40, 140, (E, S), dtype=torch.int32, device="cuda")
    M = int(run_lens.sum().item())
    cnts_e = run_lens.sum(dim=1).to(torch.int32)
    slot_of_row = (
        torch.arange(S, dtype=torch.int32, device="cuda").view(1, S).expand(E, S).reshape(-1)
    ).repeat_interleave(run_lens.reshape(-1))
    tab = build_moe_tile_table(
        cnts_e, slot_of_row, num_slots=S, num_experts=E, num_rows=M, single_slot=-1, bm=128, ep_size=1
    )

    x = torch.randn((M, k_base), dtype=torch.bfloat16, device="cuda") * 0.5
    z = torch.randn((M, k_lora), dtype=torch.bfloat16, device="cuda") * 0.5
    if w_major == "K":
        w_base = torch.randn((E, n_out, k_base), dtype=torch.bfloat16, device="cuda") * 0.05
        w_lora = torch.randn((S, E, n_out, k_lora), dtype=torch.bfloat16, device="cuda") * 0.05
    else:
        w_base = torch.randn((E, k_base, n_out), dtype=torch.bfloat16, device="cuda") * 0.05
        w_lora = torch.randn((S, E, k_lora, n_out), dtype=torch.bfloat16, device="cuda") * 0.05

    ref = cute_fused_base_lora_gemm(
        x, w_base, z, w_lora, tab, n_out=n_out, w_base_major=w_major, w_lora_major=w_major
    )

    # Unique (dst_rank, dst_slot) per row mimicking SymmMem peer combine buffers.
    peer_bufs = [torch.zeros((slots_per_peer, n_out), dtype=torch.bfloat16, device="cuda") for _ in range(peers)]
    peer_ptrs = torch.tensor([b.data_ptr() for b in peer_bufs], dtype=torch.int64, device="cuda")
    perm = torch.randperm(peers * slots_per_peer, device="cuda")[:M].to(torch.int32)
    dst_rank = (perm // slots_per_peer).contiguous()
    dst_slot = (perm % slots_per_peer).contiguous()

    cute_fused_base_lora_gemm_scatter(
        x,
        w_base,
        z,
        w_lora,
        peer_ptrs,
        dst_rank,
        dst_slot,
        tab,
        n_out=n_out,
        w_base_major=w_major,
        w_lora_major=w_major,
    )
    torch.cuda.synchronize()
    stacked = torch.stack(peer_bufs, dim=0)
    got = stacked[dst_rank.long(), dst_slot.long()]
    assert _rel_l2(got, ref) < 2e-3
    assert torch.equal(got, ref)


def test_fgao_exit_releases_tensor_reference() -> None:
    from megatron.core.pipeline_parallel.fine_grained_activation_offload import (
        FineGrainedActivationOffloadingInterface,
    )
    from miles.backends.megatron_utils.lora.native.modules.gen6_megafused import (
        _patch_fgao_tensor_release,
    )

    _patch_fgao_tensor_release()
    x = torch.randn((4, 8), device="cuda", requires_grad=True)
    y = x * 2.0
    mgr = FineGrainedActivationOffloadingInterface(False, y, "mlp_norm")
    with mgr as out:
        assert out is y
    assert mgr.tensor is None


def test_resolve_symm_group_unwraps_reloadable_wrapper() -> None:
    from types import SimpleNamespace

    from miles.kernels.lora.symm_1wave_megakernel import _resolve_symm_group

    raw = SimpleNamespace(group_name="ep_pg_0")
    wrapped = SimpleNamespace(group=raw)
    resolved, name = _resolve_symm_group(wrapped)  # type: ignore[arg-type]
    assert resolved is raw
    assert name == "ep_pg_0"


def test_channel_chunked_causal_conv1d_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    from fla.modules import ShortConvolution
    from miles.kernels.attention import fused_gdn

    torch.manual_seed(61)
    T, C, K = 512, 256, 4
    conv = ShortConvolution(hidden_size=C, kernel_size=K, activation="silu", bias=False).to(
        device="cuda", dtype=torch.bfloat16
    )
    x = torch.randn((1, T, C), dtype=torch.bfloat16, device="cuda", requires_grad=True)
    cu = torch.tensor([0, 200, T], dtype=torch.int32, device="cuda")
    dy = torch.randn((1, T, C), dtype=torch.bfloat16, device="cuda")

    y_ref = fused_gdn._safe_short_conv1d(conv, x, cu)
    y_ref.backward(dy)
    dx_ref, dw_ref = x.grad.clone(), conv.weight.grad.clone()

    # Force channel-chunked path (normally triggered when T * C > INT32_MAX at 256k context).
    monkeypatch.setattr(fused_gdn, "_CONV1D_MAX_ELEMS", T * 128)
    conv.zero_grad(set_to_none=True)
    x2 = x.detach().clone().requires_grad_(True)
    y_chk = fused_gdn._safe_short_conv1d(conv, x2, cu)
    y_chk.backward(dy)

    assert torch.equal(y_chk, y_ref)
    assert torch.equal(x2.grad, dx_ref)
    assert torch.equal(conv.weight.grad, dw_ref)


def test_clamped_swiglu_fc1_and_bwd_parity() -> None:
    """ClampedSwiGLU (activation_func_clamp_value) forward + backward parity on SM100."""
    from miles.kernels.lora.cutedsl_fused_moe import cute_fused_base_lora_fc1_swiglu, fused_swiglu_bwd
    from miles.kernels.lora.cutedsl_multilora import build_moe_tile_table, cute_tile_shrink

    torch.manual_seed(73)
    E, S, R, H, inter, clamp = 4, 2, 32, 512, 256, 10.0
    counts = torch.tensor([140, 96, 128, 70], dtype=torch.int32, device="cuda")
    M = int(counts.sum().item())
    sa = torch.cat([torch.sort(torch.randint(0, S, (int(c),), dtype=torch.int32, device="cuda")).values for c in counts])
    tab = build_moe_tile_table(counts, sa, num_slots=S, num_experts=E, num_rows=M, single_slot=-1, bm=128, ep_size=1)
    # Large input variance ensures gate/up values exceed +-clamp and exercise the clamping branches.
    x = torch.randn((M, H), dtype=torch.bfloat16, device="cuda") * 4.0
    w1 = torch.randn((E, 2 * inter, H), dtype=torch.bfloat16, device="cuda") * 0.2
    a1 = torch.randn((S, E, 2 * R, H), dtype=torch.bfloat16, device="cuda") * 0.05
    b1 = torch.randn((S, E, 2 * inter, R), dtype=torch.bfloat16, device="cuda") * 0.05
    probs = torch.rand((M,), dtype=torch.float32, device="cuda") * 2.5
    scales = torch.ones((S,), dtype=torch.float32, device="cuda")

    z1 = cute_tile_shrink(x, a1.reshape(S * E * 2 * R, H), tab, n=2 * R, k=H, scales=scales)
    act, h = cute_fused_base_lora_fc1_swiglu(x, w1, z1, b1, tab, probs=probs, save_h=True, clamp_limit=clamp)
    assert h is not None

    da = torch.randn((M, inter), dtype=torch.bfloat16, device="cuda")
    dh, dprobs = fused_swiglu_bwd(da, h, probs=probs, clamp_limit=clamp)
    assert dprobs is not None

    h_ref = h.float()
    g, u = h_ref.chunk(2, dim=-1)
    g_c = g.clamp(max=clamp)
    u_c = u.clamp(min=-clamp, max=clamp)
    sig = torch.sigmoid(g_c)
    silu_g = g_c * sig
    act_ref = silu_g * u_c * probs[:, None]
    # Matches Megatron clamped_swiglu_back subgradient convention (<= at boundary).
    da_f = da.float()
    dprobs_ref = (da_f * silu_g * u_c).sum(dim=-1)
    da_w = da_f * probs[:, None]
    dg_ref = da_w * u_c * sig * (1.0 + g_c * (1.0 - sig)) * (g <= clamp).float()
    du_ref = da_w * silu_g * ((u >= -clamp) & (u <= clamp)).float()
    dh_ref = torch.cat([dg_ref, du_ref], dim=-1)

    assert _rel_l2(act, act_ref) < 1e-2
    assert _rel_l2(dh, dh_ref) < 1e-2
    assert _rel_l2(dprobs, dprobs_ref) < 1e-3

