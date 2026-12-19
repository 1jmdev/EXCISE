import re

import torch

SEED = 1234
GENERATION_STOPS = ("Question:", "<|im_end|>", "</s>")


def prepare(tokenizer, task_limits):
    from lm_eval.tasks import TaskManager, get_task_dict

    def flatten(tasks, root=None):
        for name, task in tasks.items():
            key = root or getattr(name, "group_name", name)
            yield from flatten(task, key) if isinstance(task, dict) else [(key, task)]

    flat = list(flatten(get_task_dict(list(task_limits), TaskManager())))
    prepared = {}
    for root, task in flat:
        task.set_fewshot_seed(SEED)
        task.build_all_requests(limit=task_limits[root], rank=0, world_size=1)
        documents = {}
        for instance in task.instances:
            documents.setdefault(instance.doc_id, []).append(instance)
        entries = prepared.setdefault(root, [])
        for instances in documents.values():
            document = instances[0].doc
            if instances[0].request_type == "generate_until":
                context = instances[0].args[0]
                answer = task.doc_to_target(document)
                entries.append({"prompt": torch.tensor(tokenizer(context).input_ids), "answer": answer.split("####")[-1]})
                continue
            choices = []
            for instance in instances:
                context, continuation = instance.args
                spaces = len(context) - len(context.rstrip())
                context, continuation = context[: len(context) - spaces], context[len(context) - spaces :] + continuation
                whole = tokenizer(context + continuation).input_ids
                prefix = len(tokenizer(context).input_ids)
                choices.append((torch.tensor(whole), prefix, len(continuation)))
            entries.append({"choices": choices, "gold": task.doc_to_target(document)})
    return prepared


@torch.inference_mode()
def choice_scores(model, sequences, token_budget=65536):
    order = sorted(range(len(sequences)), key=lambda index: len(sequences[index][0]))
    scores = [None] * len(sequences)
    start = 0
    while start < len(order):
        end = start
        while end < len(order) and (end - start + 1) * len(sequences[order[end]][0]) <= token_budget:
            end += 1
        end = max(end, start + 1)
        batch = [sequences[index] for index in order[start:end]]
        ids = torch.nn.utils.rnn.pad_sequence([item[0] for item in batch], batch_first=True).to(model.device)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state
        for row, (index, (tokens, prefix, _)) in enumerate(zip(order[start:end], batch)):
            positions = torch.arange(prefix - 1, len(tokens) - 1, device=model.device)
            logits = model.lm_head(hidden[row, positions]).float().log_softmax(-1)
            scores[index] = logits.gather(1, tokens[prefix:].to(model.device)[:, None]).sum().item()
        start = end
    return scores


def multiple_choice_accuracy(model, entries, normalized):
    sequences = [choice for entry in entries for choice in entry["choices"]]
    scores = iter(choice_scores(model, sequences))
    correct = 0
    for entry in entries:
        values = [next(scores) / (characters if normalized else 1) for _, _, characters in entry["choices"]]
        correct += max(range(len(values)), key=values.__getitem__) == entry["gold"]
    return correct / len(entries)


def extract_number(text):
    numbers = re.findall(r"-?[\d,]*\.?\d+", text)
    return numbers[-1].replace(",", "").rstrip(".") if numbers else ""


@torch.inference_mode()
def generation_accuracy(model, tokenizer, entries, batch_size=128, new_tokens=256):
    correct = 0
    tokenizer.padding_side = "left"
    for start in range(0, len(entries), batch_size):
        batch = entries[start : start + batch_size]
        prompts = [entry["prompt"] for entry in batch]
        width = max(len(prompt) for prompt in prompts)
        ids = torch.full((len(prompts), width), tokenizer.pad_token_id, dtype=torch.long)
        mask = torch.zeros_like(ids)
        for row, prompt in enumerate(prompts):
            ids[row, width - len(prompt) :] = prompt
            mask[row, width - len(prompt) :] = 1
        output = model.generate(
            input_ids=ids.to(model.device),
            attention_mask=mask.to(model.device),
            max_new_tokens=new_tokens,
            do_sample=False,
            stop_strings=list(GENERATION_STOPS),
            tokenizer=tokenizer,
        )
        for entry, completion in zip(batch, tokenizer.batch_decode(output[:, width:], skip_special_tokens=True)):
            completion = min((completion.split(stop)[0] for stop in GENERATION_STOPS), key=len)
            correct += extract_number(completion) == extract_number(entry["answer"])
    return correct / len(entries)


def evaluate_fast(model, tokenizer, prepared):
    scores = {}
    for task, entries in prepared.items():
        if "prompt" in entries[0]:
            scores[f"accuracy/{task}"] = generation_accuracy(model, tokenizer, entries)
        else:
            scores[f"accuracy/{task}"] = multiple_choice_accuracy(model, entries, task in ("arc_challenge", "arc_easy", "piqa", "hellaswag"))
    scores["accuracy/mean"] = sum(scores.values()) / len(scores)
    return scores
