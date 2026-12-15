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
