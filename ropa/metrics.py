"""Layer-streamed end-to-end FP32 diagnostics; no attention-map retention."""
import numpy as np
import torch
import torch.nn.functional as F


def rel_errors(actual, source, mode='pad'):
    expected = torch.cat((source, source), -1) if mode == "clone" else F.pad(source, (0, actual.shape[-1] - source.shape[-1]))
    # FP64 reductions, performed per sequence to keep temporary memory bounded.
    return [float((a.double() - b.double()).norm() / b.double().norm().clamp_min(1e-30))
            for a, b in zip(actual, expected)]


@torch.inference_mode()
def streamed_pair(source, target, ids, device, progress=None, mode="pad"):
    """Return measurements and CPU logits for a batch, without retaining attention maps."""
    ids = ids.to(device)
    n, length = ids.shape
    sh = source.model.embed_tokens(ids.cpu()).to(device)
    th = target.model.embed_tokens(ids.cpu()).to(device)
    pos = torch.arange(length, device=device)
    # No padding in these fixed-length C4 sequences; exactly the standard causal mask.
    mask = torch.full((length, length), torch.finfo(sh.dtype).min, device=device,
                      dtype=sh.dtype).triu(1)[None, None]
    # Transformers 4.44 Llama shares a rotary module; Qwen2 keeps one per layer.
    sp, tp = {}, {}
    for model, hidden, extra in ((source, sh, sp), (target, th, tp)):
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb.to(device)
            extra["position_embeddings"] = model.model.rotary_emb(hidden, pos[None])
    kwargs = dict(attention_mask=mask, position_ids=pos[None], cache_position=pos,
                  use_cache=False, output_attentions=True)
    rows, heads = [], []
    for layer, (sl, tl) in enumerate(zip(source.model.layers, target.model.layers)):
        sl.to(device)
        tl.to(device)
        refs, handles = {}, []
        for name in ('input_layernorm', 'self_attn', 'post_attention_layernorm', 'mlp'):
            def capture(module, inputs, output, name=name):
                refs[name] = output[0] if isinstance(output, tuple) else output
            handles.append(getattr(sl, name).register_forward_hook(capture))
        so = sl(sh, **sp, **kwargs)
        for handle in handles:
            handle.remove()
        handles = []
        for name in ('input_layernorm', 'self_attn', 'post_attention_layernorm', 'mlp'):
            def compare(module, inputs, output, name=name):
                value = output[0] if isinstance(output, tuple) else output
                for seq, err in enumerate(rel_errors(value, refs.pop(name), mode)):
                    rows.append(dict(sequence=seq, layer=layer, module=name, relative_l2=err))
            handles.append(getattr(tl, name).register_forward_hook(compare))
        to = tl(th, **tp, **kwargs)
        for handle in handles:
            handle.remove()
        sh, th = so[0], to[0]
        for seq, err in enumerate(rel_errors(th, sh, mode)):
            rows.append(dict(sequence=seq, layer=layer, module='layer_output', relative_l2=err))
        pieces = []
        for lo in range(0, length, 64):
            pieces.append((so[1][..., lo:lo+64, :] - to[1][..., lo:lo+64, :]).abs().sum(-1) / 2)
        tv = torch.cat(pieces, -1)
        assert torch.isfinite(tv).all() and float(tv.max()) <= 1.00001
        mean, maximum = tv.mean(-1).cpu(), tv.amax(-1).cpu()
        for seq in range(n):
            for head in range(mean.shape[1]):
                heads.append(dict(sequence=seq, layer=layer, head=head,
                                  tv=float(mean[seq, head]), max_query_tv=float(maximum[seq, head])))
        if progress:
            progress(layer, float(mean.mean()), rows[-1]['relative_l2'])
        del so, to, tv, pieces, refs
        sl.cpu()
        tl.cpu()
    logits = []
    for model, hidden in ((source, sh), (target, th)):
        model.model.norm.to(device)
        model.lm_head.to(device)
        hidden = model.model.norm(hidden)
        # Avoid keeping full-vocabulary outputs on GPU for every sequence.
        logits.append(torch.cat([model.lm_head(h[None]).float().cpu() for h in hidden]))
        model.model.norm.cpu()
        model.lm_head.cpu()
        if hasattr(model.model, "rotary_emb"):
            model.model.rotary_emb.cpu()
    return rows, heads, logits


def summarize(modules, heads, losses, layers):
    cell = {}
    for row in heads:
        cell.setdefault((row['layer'], row['head']), []).append(row['tv'])
    worst = max(cell, key=lambda key: np.mean(cell[key]))
    return dict(mean_tv=float(np.mean([r['tv'] for r in heads])),
                max_cell_tv=float(np.mean(cell[worst])),
                max_cell_layer_0based=worst[0], max_cell_head_0based=worst[1],
                final_hidden_relative_l2=float(np.mean([r['relative_l2'] for r in modules
                    if r['layer'] == layers-1 and r['module'] == 'layer_output'])),
                module_relative_l2={name: float(np.mean([r['relative_l2'] for r in modules
                    if r['module'] == name])) for name in sorted({r['module'] for r in modules})},
                source_loss=float(np.mean([r['source_loss'] for r in losses])),
                target_loss=float(np.mean([r['target_loss'] for r in losses])),
                loss_delta=float(np.mean([r['loss_delta'] for r in losses])))
