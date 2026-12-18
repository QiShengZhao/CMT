import torch

from cmltw.detection import compute_text_z_score, compute_visual_ar_z_scores
from cmltw.watermark import DualLayerKeyManager, TextWatermarkInjector, VisualARInjector


def test_dual_layer_key_independence_and_lsh_similarity() -> None:
    km = DualLayerKeyManager(master_key=b"test-master-secret-key")
    assert km.k_text != km.k_vis
    assert km.k_text != km.k_bind
    assert km.k_vis != km.k_bind

    orig = "The experiment achieved 94.2 percent accuracy on the benchmark dataset."
    para = "On the benchmark dataset, the experiment reached 94.2 percent accuracy."
    unrelated = "A golden retriever is running across a sunny green meadow."

    sig_orig = km.compute_text_lsh(orig)
    sig_para = km.compute_text_lsh(para)
    sig_unrel = km.compute_text_lsh(unrelated)

    sim_para = km.lsh_hamming_similarity(sig_orig, sig_para, lsh_bits=32)
    sim_unrel = km.lsh_hamming_similarity(sig_orig, sig_unrel, lsh_bits=32)
    assert sim_para > sim_unrel


def test_single_end_survival_and_detection_signal() -> None:
    km = DualLayerKeyManager(master_key=b"test-master-secret-key")
    vocab_size = 512
    codebook_size = 256

    text_inj = TextWatermarkInjector(km, gamma=0.25, delta=4.0)
    vis_inj = VisualARInjector(km, gamma=0.25, delta=4.0, coupling_ratio=0.25)

    # Simulate watermarked text tokens
    tokens = [10]
    p_t = torch.tensor([[1.0]])
    for _ in range(60):
        logits = torch.zeros(1, vocab_size)
        biased = text_inj.apply_logit_bias(logits, prev_token_id=tokens[-1], p_t=p_t)
        next_tok = int(torch.distributions.Categorical(logits=biased).sample().item())
        tokens.append(next_tok)

    z_text = compute_text_z_score(tokens, km, vocab_size=vocab_size, gamma=0.25)
    assert z_text > 3.0

    # Simulate watermarked visual tokens conditioned on preceding text
    ctx = "Chart showing revenue growth from 2020 to 2025."
    lsh_sig = km.compute_text_lsh(ctx)
    vis_tokens = []
    for cell_idx in range(64):
        logits = torch.zeros(1, codebook_size)
        biased = vis_inj.apply_logit_bias(logits, cell_idx=cell_idx, p_v_cell=torch.tensor([[1.0]]), lsh_sig=lsh_sig)
        vis_tokens.append(int(torch.distributions.Categorical(logits=biased).sample().item()))

    # Even if text is completely replaced (unrelated text), Z_vis stays high while Z_bind drops
    z_vis_intact, z_bind_intact = compute_visual_ar_z_scores(
        vis_tokens, preceding_text=ctx, key_manager=km, codebook_size=codebook_size, gamma=0.25
    )
    z_vis_spliced, z_bind_spliced = compute_visual_ar_z_scores(
        vis_tokens, preceding_text="Completely unrelated cooking recipe.", key_manager=km, codebook_size=codebook_size, gamma=0.25
    )
    assert z_vis_intact > 3.0
    assert z_vis_spliced > 3.0
    assert z_bind_intact > z_bind_spliced


def test_bitwise_fm_binding_graceful_decay_and_null() -> None:
    import numpy as np
    from cmltw.detection import compute_visual_fm_z_scores
    from cmltw.watermark import VisualFMInjector

    emb_a = np.ones(16, dtype=np.float32)
    emb_near = emb_a.copy()
    emb_near[:2] = -1.0  # slight paraphrase drift
    emb_far = -emb_a

    enc_map = {"A": emb_a, "A_near": emb_near, "B_far": emb_far}
    km = DualLayerKeyManager(
        master_key=b"bitwise-test-key", lsh_bits=64, embed_dim=16, text_encoder=lambda s: enc_map[s]
    )
    inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    z0 = torch.randn((1, 16, 16, 16), generator=torch.Generator().manual_seed(7))
    wm = z0 + 0.25 * inj.build_watermark_pattern((1, 16, 16, 16), lsh_sig=km.compute_text_lsh("A"), device=z0.device, dtype=z0.dtype)

    zv_a, zb_a = compute_visual_fm_z_scores(wm, "A", km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    _, zb_near = compute_visual_fm_z_scores(wm, "A_near", km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    _, zb_far = compute_visual_fm_z_scores(wm, "B_far", km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    assert zv_a > 5.0 and zb_a > 5.0
    assert zb_near > 0.3 * zb_a  # graceful Hamming decay rather than 0-collapse
    assert zb_far < zb_near

    # Null check on unwatermarked noise
    null_lat = torch.randn((1, 16, 16, 16), generator=torch.Generator().manual_seed(99))
    zv_null, zb_null = compute_visual_fm_z_scores(null_lat, "A", km, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    assert abs(zv_null) < 4.0 and abs(zb_null) < 4.0


def test_latent_allocator_and_contrastive_binder_v4() -> None:
    from cmltw.selector import LatentAwareAllocator
    from cmltw.watermark import ContrastiveBitBinder, VisualFMInjector

    alloc = LatentAwareAllocator(latent_channels=16, base_channels=80)
    assert 3_500_000 < alloc.count_parameters() < 6_000_000

    x1 = torch.randn(2, 16, 54, 54, requires_grad=True)
    v_cfg = torch.randn(2, 16, 54, 54)
    cfg = torch.rand(2, 1, 54, 54)
    tol = torch.rand(2, 1, 54, 54)
    lvar = torch.rand(2, 1, 54, 54)
    r_txt = torch.tensor([[0.4], [0.7]])

    p_tot, p_sp, gain = alloc(x1, v_cfg, cfg, tol, lvar, r_txt)
    assert p_tot.shape == (2, 1, 54, 54)
    assert torch.allclose(p_sp.mean(dim=(1, 2, 3)), torch.ones(2), atol=1e-3)
    assert (p_sp >= alloc.p_v_floor - 1e-4).all()
    assert ((gain >= alloc.gain_min) & (gain <= alloc.gain_max)).all()
    loss = p_tot.pow(2).mean()
    loss.backward()
    assert x1.grad is not None

    binder = ContrastiveBitBinder(input_dim=3072, hidden_dim=1024, out_bits=64)
    emb = torch.randn(3072)
    sig_int = binder.encode_sig_int(emb, text="Chart accuracy reached 94.2% in 2024.", hybrid_lex_bits=16)
    km = DualLayerKeyManager(master_key=b"v4-direct-bits", lsh_bits=64, direct_bit_encoder=lambda _: sig_int)
    assert km.compute_text_lsh("anything") == sig_int
    inj = VisualFMInjector(km, gamma_vis=0.25, orthogonal_channels=True, bind_channel_frac=0.375, bitwise_bind=True)
    pat = inj.build_watermark_pattern((1, 16, 54, 54), lsh_sig=sig_int, device=torch.device("cpu"), dtype=torch.float32)
    assert pat.shape == (1, 16, 54, 54)


def test_external_sync_and_prc_baselines() -> None:
    from cmltw.watermark.external_baselines import (
        embed_gaussian_shading,
        embed_prc_watermark,
        embed_tree_ring,
        score_gaussian_shading_sync_z,
        score_prc_watermark_z,
        score_tree_ring_sync_z,
    )

    z0 = torch.randn((1, 16, 24, 24), generator=torch.Generator().manual_seed(123))
    gs = embed_gaussian_shading(z0, seed=77, tile_hw=6)
    tr = embed_tree_ring(z0, radius=6, seed=88)
    prc = embed_prc_watermark(z0, seed=99, sparsity=3)

    assert score_gaussian_shading_sync_z(gs, seed=77, tile_hw=6, area_scales=(1.0, 0.75, 0.5)) > 8.0
    assert score_tree_ring_sync_z(tr, radius=6, seed=88, area_scales=(1.0, 0.75, 0.5)) > 5.0
    assert score_prc_watermark_z(prc, seed=99, sparsity=3) > 10.0

    # Null calibration sanity
    assert abs(score_prc_watermark_z(z0, seed=99, sparsity=3)) < 3.5
    assert score_gaussian_shading_sync_z(z0, seed=77, tile_hw=6, area_scales=(1.0, 0.75, 0.5)) < 2.7119
    assert score_tree_ring_sync_z(z0, radius=6, seed=88, area_scales=(1.0, 0.75, 0.5)) < 2.7119
