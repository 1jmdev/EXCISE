import torch
import triton
import triton.language as tl


@triton.jit
def swiglu_kernel(gate_up, output, rows, CHANNELS: tl.constexpr, BLOCK_ROWS: tl.constexpr):
    row = tl.program_id(0) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    column = tl.arange(0, CHANNELS)
    valid = (row < rows)[:, None]
    base = row.to(tl.int64)[:, None] * 2 * CHANNELS + column[None, :]
    gate = tl.load(gate_up + base, mask=valid).to(tl.float32)
    up = tl.load(gate_up + base + CHANNELS, mask=valid).to(tl.float32)
    result = gate * tl.sigmoid(gate) * up
    pointer = output + row.to(tl.int64)[:, None] * CHANNELS + column[None, :]
    tl.store(pointer, result.to(output.dtype.element_ty), mask=valid)


@triton.jit
def gram_mixture_kernel(
    outputs, rows, weights, gram, mixture, HIDDEN: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr
):
    token = tl.program_id(0).to(tl.int64)
    slot = tl.arange(0, SLOTS)
    row = tl.load(rows + token * SLOTS + slot).to(tl.int64)
    weight = tl.load(weights + token * SLOTS + slot)
    accumulator = tl.zeros((SLOTS, SLOTS), tl.float32)
    for start in range(0, HIDDEN, BLOCK):
        column = start + tl.arange(0, BLOCK)
        tile = tl.load(outputs + row[:, None] * HIDDEN + column[None, :])
        accumulator += tl.dot(tile, tl.trans(tile))
        combined = tl.sum(tile.to(tl.float32) * weight[:, None], 0)
        tl.store(mixture + token * HIDDEN + column, combined.to(mixture.dtype.element_ty))
    tl.store(gram + token * SLOTS * SLOTS + slot[:, None] * SLOTS + slot[None, :], accumulator)


def swiglu(gate_up):
    rows, channels = gate_up.shape[0], gate_up.shape[1] // 2
    output = torch.empty(rows, channels, device=gate_up.device, dtype=gate_up.dtype)
    swiglu_kernel[(triton.cdiv(rows, 16),)](gate_up, output, rows, channels, 16)
    return output


def gram_mixture(outputs, rows, weights):
    tokens, slots = rows.shape
    gram = torch.empty(tokens, slots, slots, device=outputs.device, dtype=torch.float32)
    mixture = torch.empty(tokens, outputs.shape[1], device=outputs.device, dtype=outputs.dtype)
    gram_mixture_kernel[(tokens,)](outputs, rows, weights, gram, mixture, outputs.shape[1], slots, 128)
    return gram, mixture
