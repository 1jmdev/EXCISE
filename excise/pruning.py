import torch


@torch.no_grad()
def remove_experts(model, removed):
    for layer, mask in zip(model.model.language_model.layers, removed):
        kept = (~mask).nonzero().squeeze(1).to(model.device)
        block = layer.mlp
        block.experts.gate_up_proj = torch.nn.Parameter(block.experts.gate_up_proj.data[kept].clone(), requires_grad=False)
        block.experts.down_proj = torch.nn.Parameter(block.experts.down_proj.data[kept].clone(), requires_grad=False)
        block.gate.weight = torch.nn.Parameter(block.gate.weight.data[kept].clone(), requires_grad=False)
        block.experts.num_experts = block.gate.num_experts = len(kept)
    model.config.text_config.num_experts = len(kept)
    torch.cuda.empty_cache()
