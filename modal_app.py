import hashlib
import json
import time
from importlib.metadata import version
from pathlib import Path

import modal

MODEL_ID = "Qwen/Qwen3.5-35B-A3B"
CACHE = Path("/cache")
RESULTS = Path("/results")

app = modal.App("excise")
cache_volume = modal.Volume.from_name("shear-cache")
results_volume = modal.Volume.from_name("excise-results", create_if_missing=True)
volumes = {"/cache": cache_volume, "/results": results_volume}
image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "torch",
        "transformers",
        "accelerate",
        "datasets",
        "lm-eval[hf]",
        "flash-linear-attention",
        "typing-extensions",
    )
    .env({"HF_HOME": "/cache/huggingface", "HF_XET_HIGH_PERFORMANCE": "1", "TOKENIZERS_PARALLELISM": "false"})
    .env({"HF_HUB_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1"})
    .add_local_python_source("excise")
)


def load_model():
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    started = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, device_map="cuda", experts_implementation="grouped_mm"
    )
    model.eval().requires_grad_(False)
    print(f"model loaded in {time.time() - started:.0f}s")
    return model, AutoTokenizer.from_pretrained(MODEL_ID)


def calibration_windows(domain_set, fraction):
    import torch

    windows = torch.load(CACHE / "data" / f"calibration_{domain_set}.pt")
    return torch.cat([tensor[: max(1, round(len(tensor) * fraction))] for tensor in windows.values()])


def configuration_name(configuration):
    return "_".join(f"{key}-{value}" for key, value in sorted(configuration.items()))


def task_limits(limited):
    return "fast" if limited is None else limited


@app.function(image=image, volumes=volumes, cpu=8, memory=32768, timeout=1800)
def prepare_benchmarks():
    import torch
    from transformers import AutoTokenizer

    from excise.benchmarks import prepare
    from excise.evaluation import TASK_LIMITS

    prepared = prepare(AutoTokenizer.from_pretrained(MODEL_ID), TASK_LIMITS)
    torch.save(prepared, RESULTS / "benchmarks.pt")
    results_volume.commit()
    return {task: len(entries) for task, entries in prepared.items()}


def benchmark(model, tokenizer, limits):
    import torch

    from excise.benchmarks import evaluate_fast
    from excise.evaluation import evaluate

    started = time.time()
    fast = limits == "fast"
    scores = evaluate(
        model,
        tokenizer,
        torch.load(CACHE / "data" / "evaluation.pt"),
        torch.load(CACHE / "data" / "choice_benchmark.pt"),
        {} if fast else limits,
    )
    if fast:
        scores |= evaluate_fast(model, tokenizer, torch.load(RESULTS / "benchmarks.pt"))
    print(f"evaluated in {time.time() - started:.0f}s")
    return scores


def baseline_path(limits):
    versions = {package: version(package) for package in ("torch", "transformers", "lm_eval")}
    identity = json.dumps({"tasks": limits, "versions": versions}, sort_keys=True)
    return RESULTS / "baselines" / f"{hashlib.sha256(identity.encode()).hexdigest()[:12]}.json"


def report(baseline, pruned):
    print(f"{'metric':28s} {'baseline':>10s} {'pruned':>10s} {'change':>9s}")
    for metric, value in pruned.items():
        print(f"{metric:28s} {baseline[metric]:10.4f} {value:10.4f} {100 * (value / baseline[metric] - 1):+8.2f}%")


@app.function(image=image, gpu="H200", volumes=volumes, memory=65536, timeout=3600)
def evaluate_baseline(limits: dict | None = None):
    limits = task_limits(limits)
    path = baseline_path(limits)
    if not path.exists():
        model, tokenizer = load_model()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(benchmark(model, tokenizer, limits), indent=2))
        results_volume.commit()
    return json.loads(path.read_text())


@app.function(image=image, gpu="H200", volumes=volumes, memory=65536, timeout=3600)
def select_experts(configurations: list[dict], domain_set: str = "extended", fraction: float = 0.5, slots: int = 16):
    import torch

    from excise.collection import collect_statistics
    from excise.selection import select

    model, _ = load_model()
    windows = calibration_windows(domain_set, fraction)
    started = time.time()
    statistics = collect_statistics(model, windows, slots)
    torch.cuda.synchronize()
    print(f"statistics for {windows.numel()} tokens collected in {time.time() - started:.0f}s")
    config = model.config.text_config
    outcomes = []
    for configuration in configurations:
        started = time.time()
        removed, errors = select(statistics, config.num_experts_per_tok, config.num_experts, **configuration)
        name = f"{domain_set}_{fraction}_{configuration_name(configuration)}"
        seconds = time.time() - started
        path = RESULTS / "selections" / f"{name}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"removed": removed.cpu(), "errors": errors, "configuration": configuration}, path)
        outcomes.append({"name": name, "seconds": seconds, "mean_error": sum(errors) / len(errors)})
        print(json.dumps(outcomes[-1]))
    results_volume.commit()
    return outcomes


@app.function(image=image, gpu="H200", volumes=volumes, memory=65536, timeout=3600)
def evaluate_selection(name: str, limits: dict | None = None):
    import torch

    from excise.pruning import remove_experts

    limits = task_limits(limits)
    model, tokenizer = load_model()
    remove_experts(model, torch.load(RESULTS / "selections" / f"{name}.pt")["removed"])
    scores = benchmark(model, tokenizer, limits)
    path = RESULTS / "evaluations" / f"{name}_{hashlib.sha256(json.dumps(limits, sort_keys=True).encode()).hexdigest()[:8]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scores, indent=2))
    results_volume.commit()
    return name, scores


@app.function(image=image, gpu="H200", volumes=volumes, memory=65536, timeout=3600)
def prune_model(
    method: str = "greedy",
    ratio: float = 0.25,
    domain_set: str = "extended",
    fraction: float = 0.5,
    weighting: str = "uniform",
    export: bool = False,
):
    import torch

    from excise.collection import collect_statistics
    from excise.pruning import remove_experts
    from excise.selection import select

    started = time.time()
    model, tokenizer = load_model()
    statistics = collect_statistics(model, calibration_windows(domain_set, fraction))
    config = model.config.text_config
    options = {"weighting": weighting} if method == "greedy" else {}
    removed, errors = select(statistics, config.num_experts_per_tok, config.num_experts, ratio, method, **options)
    del statistics
    remove_experts(model, removed)
    print(f"pruned in {time.time() - started:.0f}s, mean local relative error {sum(errors) / len(errors):.4f}")
    limits = task_limits(None)
    scores = benchmark(model, tokenizer, limits)
    path = baseline_path(limits)
    if path.exists():
        report(json.loads(path.read_text()), scores)
    if export:
        model.save_pretrained(RESULTS / "models" / f"{method}_{ratio}")
        tokenizer.save_pretrained(RESULTS / "models" / f"{method}_{ratio}")
        results_volume.commit()
    print(f"total {time.time() - started:.0f}s")
    return scores


@app.local_entrypoint()
def sweep(configurations: str, domain_set: str = "extended", fraction: float = 0.5, limits: str = ""):
    limits = json.loads(limits) if limits else None
    baseline = evaluate_baseline.spawn(limits)
    outcomes = select_experts.remote(json.loads(configurations), domain_set, fraction)
    baseline = baseline.get()
    names = [outcome["name"] for outcome in outcomes]
    for name, scores in evaluate_selection.starmap([(name, limits) for name in names]):
        print(f"\n{name}")
        report(baseline, scores)



@app.function(image=image, gpu="H200", volumes=volumes, memory=65536, timeout=1800)
def verify():
    import torch

    from excise.collection import collect_statistics

    model, _ = load_model()
    windows = calibration_windows("extended", 0.02)[:2].cuda()
    language_model = model.model.language_model
    with torch.inference_mode():
        first = language_model(input_ids=windows, use_cache=False, output_hidden_states=True).hidden_states
        second = language_model(input_ids=windows, use_cache=False).last_hidden_state
        captured = []
        handles = [layer.register_forward_hook(lambda module, args, output: captured.append(output)) for layer in language_model.layers]
        collect_statistics(model, windows)
        for handle in handles:
            handle.remove()
    print("original repeat error", ((second - first[-1]).float().norm() / first[-1].float().norm()).item())
    for index in (0, 1, 2, 10, 20, 39):
        output = captured[index][0] if isinstance(captured[index], tuple) else captured[index]
        target = first[index + 1] if index < 39 else first[-1]
        print(index, "patched vs original hidden", ((output.float() - target.float()).norm() / target.float().norm()).item())


@app.local_entrypoint()
def evaluate_saved(names: str):
    baseline = evaluate_baseline.remote(None)
    for name, scores in evaluate_selection.starmap([(name, None) for name in names.split(",")]):
        print(f"\n{name}")
        report(baseline, scores)


@app.local_entrypoint()
def baseline():
    print(json.dumps(evaluate_baseline.remote(None), indent=2))
