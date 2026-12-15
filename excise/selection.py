import torch


def quadratic(difference, gram):
    return ((difference @ gram) * difference).sum(-1)


def original_weights(top, routed):
    weights = torch.zeros_like(top)
    weights[:, :routed] = top[:, :routed] / top[:, :routed].sum(-1, keepdim=True)
    return weights


def single_scores(indices, top, gram, routed, experts, method, chunk=131072):
    totals = torch.zeros(experts, device=top.device)
    counts = torch.zeros(experts, device=top.device)
    for start in range(0, len(top), chunk):
        part = slice(start, start + chunk)
        selected = indices[part, :routed].long().flatten()
        weights = original_weights(top[part], routed)
        slot_weights = weights[:, :routed]
        if method == "frequency":
            token = torch.ones_like(slot_weights)
        elif method == "reap":
            token = slot_weights * gram[part].diagonal(dim1=1, dim2=2)[:, :routed].clamp_min(0).sqrt()
        elif method == "rcs":
            eye = torch.eye(top.shape[1], device=top.device)[:routed]
            token = quadratic(slot_weights[:, :, None] * (eye[None] - weights[:, None, :]), gram[part])
        else:
            refill = top[part, routed] / top[part, :routed].sum(-1) if method == "razor" else torch.zeros_like(top[part, 0])
            eye = torch.eye(top.shape[1], device=top.device)[:routed]
            removed = weights[:, None, :] - slot_weights[:, :, None] * eye
            removed[:, :, routed] += refill[:, None]
            denominator = (1 - slot_weights + refill[:, None]).clamp_min(1e-6)
            token = quadratic(weights[:, None, :] - removed / denominator[:, :, None], gram[part])
        totals.index_add_(0, selected, token.flatten())
        counts.index_add_(0, selected, torch.ones_like(token).flatten())
    if method == "frequency":
        return totals
    if method == "reap":
        return totals / counts.clamp_min(1)
    return (totals / counts.clamp_min(1)).sqrt()


def greedy_removal(indices, top, gram, routed, experts, removals, alpha=0.0, token_weights=None, chunk=131072):
    indices = indices.long()
    token_weights = torch.ones(len(top), device=top.device) if token_weights is None else token_weights
    removed = torch.zeros(experts, dtype=torch.bool, device=top.device)

    def evaluate(rows):
        index, probability, weights = indices[rows], top[rows], original_weights(top[rows], routed)
        alive = ~removed[index]
        rank = alive.cumsum(1)
        selected = alive & (rank <= routed)
        current = probability * selected
        mass = probability * (alive & (rank <= routed + 1))
        candidate = mass[:, None, :] - torch.diag_embed(current)
        candidate = candidate / candidate.sum(-1, keepdim=True).clamp_min(1e-12)
        base = weights - current / current.sum(-1, keepdim=True).clamp_min(1e-12)
        increase = quadratic(weights[:, None, :] - candidate, gram[rows]) - quadratic(base[:, None, :], gram[rows])
        return increase * selected * token_weights[rows, None], selected.float() * token_weights[rows, None]

    contributions = torch.empty_like(top)
    usage = torch.empty_like(top)
    for start in range(0, len(top), chunk):
        rows = torch.arange(start, min(start + chunk, len(top)), device=top.device)
        contributions[rows], usage[rows] = evaluate(rows)
    cost = torch.zeros(experts, device=top.device).index_add_(0, indices.flatten(), contributions.flatten())
    count = torch.zeros(experts, device=top.device).index_add_(0, indices.flatten(), usage.flatten())
    order = []
    for _ in range(removals):
        score = (cost / count.clamp_min(1e-6) ** alpha).masked_fill(removed, torch.inf)
        expert = int(score.argmin())
        removed[expert] = True
        order.append(expert)
        rows = (indices == expert).any(1).nonzero().squeeze(1)
        for part in rows.split(chunk):
            new_contributions, new_usage = evaluate(part)
            cost.index_add_(0, indices[part].flatten(), (new_contributions - contributions[part]).flatten())
            count.index_add_(0, indices[part].flatten(), (new_usage - usage[part]).flatten())
            contributions[part], usage[part] = new_contributions, new_usage
    return removed


def relative_error(indices, top, gram, routed, removed, chunk=131072):
    error, energy = 0.0, 0.0
    for start in range(0, len(top), chunk):
        part = slice(start, start + chunk)
        weights = original_weights(top[part], routed)
        alive = ~removed[indices[part].long()]
        current = top[part] * (alive & (alive.cumsum(1) <= routed))
        difference = weights - current / current.sum(-1, keepdim=True).clamp_min(1e-12)
        error += quadratic(difference[:, None, :], gram[part]).sum()
        energy += quadratic(weights[:, None, :], gram[part]).sum()
    return float(error / energy)


def token_weighting(top, gram, routed, scheme):
    if scheme == "uniform":
        return None
    weights = original_weights(top, routed)
    energy = quadratic(weights[:, None, :], gram)[:, 0]
    weights = energy.clamp_min(1e-6) ** (-1.0 if scheme == "relative" else -0.5)
    return weights / weights.mean()


def select(statistics, routed, experts, ratio, method, weighting="uniform", **options):
    removals = round(experts * ratio)
    masks = []
    for indices, top, gram in statistics:
        if method == "greedy":
            token_weights = token_weighting(top, gram, routed, weighting)
            removed = greedy_removal(indices, top, gram, routed, experts, removals, token_weights=token_weights, **options)
        else:
            scores = single_scores(indices, top, gram, routed, experts, method)
            removed = torch.zeros(experts, dtype=torch.bool, device=top.device)
            removed[scores.argsort()[:removals]] = True
        masks.append(removed)
    errors = [relative_error(*layer, routed, removed) for layer, removed in zip(statistics, masks)]
    return torch.stack(masks), errors
