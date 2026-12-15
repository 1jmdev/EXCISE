import torch
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM

SEED = 1234
TASK_LIMITS = {
    "arc_challenge": 500,
    "arc_easy": 500,
    "piqa": 500,
    "hellaswag": 500,
    "winogrande": 500,
    "mmlu": 20,
    "gsm8k": 250,
}
PRIMARY_METRICS = ("acc_norm,none", "acc,none", "exact_match,flexible-extract")


@torch.inference_mode()
def choice_accuracy(model, benchmark, batch_size=32):
    predictions = []
    for start in range(0, len(benchmark["prompts"]), batch_size):
        prompts = benchmark["prompts"][start : start + batch_size]
        padded = torch.nn.utils.rnn.pad_sequence(prompts, batch_first=True).to(model.device)
        hidden = model.model(input_ids=padded, use_cache=False).last_hidden_state
        last = hidden[torch.arange(len(prompts)), torch.tensor([len(prompt) - 1 for prompt in prompts])]
        predictions.append(model.lm_head(last)[:, benchmark["choices"].to(model.device)].argmax(-1).cpu())
    return (torch.cat(predictions) == benchmark["answers"]).float().mean().item()


@torch.inference_mode()
def perplexity(model, windows, batch_size=4):
    losses = [model(input_ids=batch, labels=batch, use_cache=False).loss for batch in windows.to(model.device).split(batch_size)]
    return torch.stack(losses).mean().exp().item()


@torch.inference_mode()
def evaluate(model, tokenizer, windows, benchmark, task_limits, batch_size=64):
    scores = {f"perplexity/{name}": perplexity(model, tensor) for name, tensor in windows.items()}
    scores["accuracy/mmlu_proxy"] = choice_accuracy(model, benchmark)
    lm = HFLM(pretrained=model, tokenizer=tokenizer, backend="causal", batch_size=batch_size, max_length=4096)
    for task, limit in task_limits.items():
        results = simple_evaluate(
            model=lm,
            tasks=[task],
            limit=limit,
            bootstrap_iters=0,
            random_seed=SEED,
            numpy_random_seed=SEED,
            torch_random_seed=SEED,
            fewshot_random_seed=SEED,
        )["results"][task]
        scores[f"accuracy/{task}"] = float(next(results[metric] for metric in PRIMARY_METRICS if metric in results))
    if task_limits:
        scores["accuracy/mean"] = sum(scores[f"accuracy/{task}"] for task in task_limits) / len(task_limits)
    return scores
