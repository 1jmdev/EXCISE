import torch
import torch.nn.functional as F

from excise.kernels import gram_mixture, swiglu


def expert_outputs(experts, states, indices):
    order = indices.flatten().argsort()
    offsets = torch.bincount(indices.flatten(), minlength=experts.num_experts).cumsum(0).to(torch.int32)
    sorted_states = states[order // indices.shape[1]]
    gate_up = torch._grouped_mm(sorted_states, experts.gate_up_proj.transpose(1, 2), offs=offsets)
    outputs = torch._grouped_mm(swiglu(gate_up), experts.down_proj.transpose(1, 2), offs=offsets)
    rows = torch.empty_like(order, dtype=torch.int32)
    rows[order] = torch.arange(len(order), device=order.device, dtype=torch.int32)
    return outputs, rows.view(indices.shape)


def collecting_forward(block, store, slots, hidden_states):
    shape = hidden_states.shape
    states = hidden_states.reshape(-1, shape[-1])
    probabilities = F.linear(states, block.gate.weight).float().softmax(-1)
    top, indices = probabilities.topk(slots, -1)
    routed = block.gate.top_k
    weights = torch.zeros_like(top)
    weights[:, :routed] = top[:, :routed] / top[:, :routed].sum(-1, keepdim=True)
    outputs, rows = expert_outputs(block.experts, states, indices)
    gram, mixture = gram_mixture(outputs, rows, weights)
    store.append((indices.to(torch.uint8), top, gram))
    shared = torch.sigmoid(block.shared_expert_gate(states)) * block.shared_expert(states)
    return (mixture + shared).view(shape)


@torch.inference_mode()
def collect_statistics(model, windows, slots=16, batch_size=8):
    layers = model.model.language_model.layers
    stores = [[] for _ in layers]
    for layer, store in zip(layers, stores):
        layer.mlp.forward = lambda hidden_states, block=layer.mlp, store=store: collecting_forward(
            block, store, slots, hidden_states
        )
    for batch in windows.split(batch_size):
        model.model.language_model(input_ids=batch.to(model.device), use_cache=False)
    for layer in layers:
        del layer.mlp.forward
    return [tuple(torch.cat(parts) for parts in zip(*store)) for store in stores]
