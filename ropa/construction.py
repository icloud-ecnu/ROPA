"""Static Q/K construction, extracted from the audited step-0 implementation.

No optimizer changes or trainability fixes are applied implicitly. See docs/KNOWN_ISSUES.md.
"""
import math
import torch
import torch.nn.functional as F
from transformers.modeling_utils import no_init_weights


def dimension_map(old, new, mode):
    if mode == "clone":
        assert new == 2*old
        return torch.arange(old).repeat(2)
    assert new >= old
    return torch.cat((torch.arange(old), torch.full((new-old,), -1)))


def expand(x, size, mode):
    if mode == "clone":
        assert size == x.shape[-1]*2
        return torch.cat((x, x), dim=-1)
    return F.pad(x, (0, size-x.shape[-1]))


@torch.no_grad()
def copy_linear(dst, src, rows, cols, input_divisor=1.):
    ri = (rows >= 0).nonzero().flatten()
    ci = (cols >= 0).nonzero().flatten()
    dst.weight.zero_()
    block = src.weight[rows[ri]][:, cols[ci]]/input_divisor
    dst.weight[ri[:, None], ci[None, :]] = block
    if dst.bias is not None:
        dst.bias.zero_()
        if src.bias is not None:
            dst.bias[ri] = src.bias[rows[ri]]


@torch.no_grad()
def copy_norm(dst, src, mode):
    old, new = src.weight.numel(), dst.weight.numel()
    if mode == "clone":
        dst.weight.copy_(src.weight.repeat(2))
        dst.variance_epsilon = src.variance_epsilon
    else:
        ratio = new/old
        dst.weight.fill_(1.)
        dst.weight[:old].copy_(src.weight/math.sqrt(ratio))
        dst.variance_epsilon = src.variance_epsilon/ratio


@torch.no_grad()
def write_complex_qk(dst, src, heads, ds, dt, owner, scales, mode):
    old_hidden, new_hidden = src.weight.shape[1], dst.weight.shape[1]
    ws = src.weight.view(heads, ds, old_hidden)
    real = ws[:, :ds//2][:, owner]
    imag = ws[:, ds//2:][:, owner]
    sr, si = scales.real.float()[None, :, None], scales.imag.float()[None, :, None]
    block = torch.cat((sr*real-si*imag, si*real+sr*imag), dim=1).reshape(heads*dt, old_hidden)
    if mode == "clone":
        dst.weight.copy_(block.repeat(1, 2)/2)
    else:
        dst.weight.zero_()
        dst.weight[:, :old_hidden].copy_(block)
    if dst.bias is not None:
        dst.bias.zero_()
        if src.bias is not None:
            bs = src.bias.view(heads, ds)
            br, bi = bs[:, :ds//2][:, owner], bs[:, ds//2:][:, owner]
            sr, si = scales.real.float()[None, :], scales.imag.float()[None, :]
            dst.bias.copy_(torch.cat((sr*br-si*bi, si*br+sr*bi), dim=1).reshape(-1))


@torch.no_grad()
def build_target(source, method, solution, target_head_dim=None):
    import copy
    if method not in {"cloning", "zero_padding", "ropa_integer", "ropa_noninteger"}:
        raise ValueError(f"Unknown construction: {method}")
    mode = "clone" if method in ("cloning", "ropa_integer") else "pad"
    cfg = copy.deepcopy(source.config)
    ratio = 2 if mode == "clone" else 1.5
    if target_head_dim is not None:
        source_head_dim = source.config.hidden_size // source.config.num_attention_heads
        if target_head_dim <= source_head_dim or target_head_dim % 2:
            raise ValueError("Target head dimension must be even and larger than the source.")
        ratio = target_head_dim / source_head_dim
        if mode == "clone" and ratio != 2:
            raise ValueError("The existing cloning construction supports only 2x expansion.")
    cfg.hidden_size = int(source.config.hidden_size*ratio)
    cfg.intermediate_size = int(source.config.intermediate_size*ratio)
    # LlamaConfig explicitly caches head_dim; resize it with the projection output.
    if hasattr(cfg, "head_dim"):
        cfg.head_dim = cfg.hidden_size // cfg.num_attention_heads
    cfg.tie_word_embeddings = False
    cfg._attn_implementation = "eager"
    if mode == "pad":
        cfg.rms_norm_eps = source.config.rms_norm_eps/ratio
    with no_init_weights():
        target = type(source)(cfg).float().eval()
    hs, ht = source.config.hidden_size, cfg.hidden_size
    ds, dt = hs//cfg.num_attention_heads, ht//cfg.num_attention_heads
    hmap = dimension_map(hs, ht, mode)
    imap = dimension_map(source.config.intermediate_size, cfg.intermediate_size, mode)
    div = 2 if mode == "clone" else 1
    target.model.embed_tokens.weight.copy_(expand(source.model.embed_tokens.weight, ht, mode))
    copy_linear(target.lm_head, source.lm_head, torch.arange(cfg.vocab_size), hmap, div)
    copy_norm(target.model.norm, source.model.norm, mode)
    if method.startswith("ropa"):
        owner = torch.tensor(solution["owner"])
        c = torch.tensor([complex(v["real"], v["imag"]) for v in solution["coefficients"]],
                         dtype=torch.complex128)
        qscale = torch.polar(c.abs().sqrt(), -c.angle()/2)
        kscale = torch.polar(c.abs().sqrt(), c.angle()/2)
        torch.testing.assert_close(qscale.conj()*kscale, c)
    elif method == "cloning":
        owner = torch.arange(ds//2).repeat(2)
        qscale = kscale = torch.full((dt//2,), 2**(-.25), dtype=torch.complex128)
    for sl, tl in zip(source.model.layers, target.model.layers):
        copy_norm(tl.input_layernorm, sl.input_layernorm, mode)
        copy_norm(tl.post_attention_layernorm, sl.post_attention_layernorm, mode)
        for name, heads in (("q_proj", cfg.num_attention_heads), ("k_proj", cfg.num_key_value_heads)):
            src, dst = getattr(sl.self_attn, name), getattr(tl.self_attn, name)
            if method == "zero_padding":
                # Literal per-head [q,0]/[k,0], not split-half pair-preserving padding.
                rmap = torch.cat([torch.cat((torch.arange(h*ds, (h+1)*ds),
                                            torch.full((dt-ds,), -1))) for h in range(heads)])
                copy_linear(dst, src, rmap, hmap)
                dst.weight.mul_(ratio**.25)
                if dst.bias is not None:
                    dst.bias.mul_(ratio**.25)
            else:
                write_complex_qk(dst, src, heads, ds, dt, owner,
                                 qscale if name == "q_proj" else kscale, mode)
        vmap = torch.cat([torch.where(dimension_map(ds, dt, mode) >= 0,
                                      dimension_map(ds, dt, mode)+h*ds, -1)
                          for h in range(cfg.num_key_value_heads)])
        omap = torch.cat([torch.where(dimension_map(ds, dt, mode) >= 0,
                                      dimension_map(ds, dt, mode)+h*ds, -1)
                          for h in range(cfg.num_attention_heads)])
        copy_linear(tl.self_attn.v_proj, sl.self_attn.v_proj, vmap, hmap, div)
        copy_linear(tl.self_attn.o_proj, sl.self_attn.o_proj, hmap, omap, div)
        for name in ("gate_proj", "up_proj"):
            copy_linear(getattr(tl.mlp, name), getattr(sl.mlp, name), imap, hmap, div)
        copy_linear(tl.mlp.down_proj, sl.mlp.down_proj, hmap, imap, div)
    expected_freq = torch.pow(torch.tensor(cfg.rope_theta), -torch.arange(dt//2).float()/(dt//2))
    rotary = ([target.model.rotary_emb] if hasattr(target.model, "rotary_emb") else
              [layer.self_attn.rotary_emb for layer in target.model.layers])
    for module in rotary:
        torch.testing.assert_close(module.inv_freq, expected_freq)
    assert all(torch.isfinite(p).all() for p in target.parameters())
    return target, mode
