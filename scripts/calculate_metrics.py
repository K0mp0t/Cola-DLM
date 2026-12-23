import os
import re
import tempfile
import json
import argparse
import shutil

import difflib

from cola_dlm.eval_utils import get_score


def process_line(data):
    """
    Process one JSON record.

    Split the ``generate`` field at the first newline whose preceding
    segment contains an actual word or sentence.
    """
    if "generate" in data and isinstance(data["generate"], str):
        content = data["generate"]
        split_index = -1
        current_pos = 0

        while True:
            idx = content.find("\n", current_pos)
            if idx == -1:
                break

            part1_candidate = content[:idx]
            if re.search(r"\w", part1_candidate):
                split_index = idx
                break
            else:
                current_pos = idx + 1

        if split_index != -1:
            part1 = content[:split_index]
            part2 = content[split_index + 1 :]

            data["generate"] = part1
            data["others"] = part2

    return data


def reorder_keys(data):
    """
    Reorder dictionary keys so id, prompt, generate, and ground_truth come first.
    """
    ordered_data = {}
    priority_keys = ["id", "prompt", "generate", "ground_truth"]

    for key in priority_keys:
        if key in data:
            ordered_data[key] = data[key]

    for key, value in data.items():
        if key not in priority_keys:
            ordered_data[key] = value

    return ordered_data


def preprocess_jsonl_file(file_path):
    """
    Preprocess one JSONL file in place.

    Extract the common prompt prefix, split generate, and reorder keys.
    """
    print(f"  -> [preprocess] Cleaning file: {os.path.basename(file_path)}")
    all_lines_data = []
    prompts = []

    try:
        with open(file_path, encoding="utf-8") as source_file:
            for _line_num, line in enumerate(source_file):
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                    processed_data = process_line(data)
                    all_lines_data.append(processed_data)

                    if "prompt" in processed_data and isinstance(processed_data["prompt"], str):
                        prompts.append(processed_data["prompt"])
                except json.JSONDecodeError:
                    pass
    except Exception as e:
        print(f"    [error] Failed to read file {file_path}: {e}")
        return

    if not all_lines_data:
        return

    common_prefix = ""
    if prompts:
        common_prefix = os.path.commonprefix(prompts)

    if common_prefix:
        preview = common_prefix[:40].replace("\n", "\\n") + "..."
        print(f"    -> [preprocess] Detected few-shot prefix (length: {len(common_prefix)}) | preview: {preview}")

    temp_fd, temp_path = tempfile.mkstemp(dir=os.path.dirname(file_path), text=True)
    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8") as temp_file:
            for data in all_lines_data:
                if common_prefix and "prompt" in data and data["prompt"].startswith(common_prefix):
                    data["few_shot_prefix"] = common_prefix
                    data["prompt"] = data["prompt"][len(common_prefix) :]

                final_data = reorder_keys(data)
                temp_file.write(json.dumps(final_data, ensure_ascii=False) + "\n")

        shutil.move(temp_path, file_path)
        print("    -> [preprocess] Cleaning complete; original file overwritten")
    except Exception as e:
        print(f"    [error] Failed to write temporary file: {e}")
        if os.path.exists(temp_path):
            os.remove(temp_path)


def process_single_file(file_path, threshold=1.0):
    filename = os.path.basename(file_path)
    if filename == 'lambada.jsonl':
        task = 'nwp'
    elif filename in ["mmlu.jsonl", "obqa.jsonl", "race.jsonl", "siqa.jsonl"]:
        task = 'choice'
    else:
        task = 'unknown'

    preprocess_jsonl_file(file_path)

    print(f"  -> [evaluate] Scoring: {filename} | threshold: {threshold}")

    stats = {"total": 0, "correct": 0, "wrong": 0, "accuracy": None}
    remainder_buckets = {}
    id_to_correct = {}
    id_to_remainder = {}
    
    with open(file_path, encoding="utf-8") as f_in:
        for line_idx, line in enumerate(f_in, 1):
            line = line.strip()
            if not line:
                continue

            try:
                data = json.loads(line)
                gen = data.get("generate", "")
                gt = data.get("ground_truth", data.get("answer", ""))

                score = get_score(gen, gt, task=task, choices=data.get('choices', list()))

                data["similarity_score"] = round(score, 4)
                is_correct = score >= threshold
                stats["total"] += 1

                if is_correct:
                    stats["correct"] += 1
                else:
                    stats["wrong"] += 1

                record_id = data.get("id")
                if record_id is not None:
                    id_to_correct[record_id] = is_correct

                remainder = data.get("prompt_len_mod_patch_size")
                if remainder is not None:
                    r = int(remainder)
                    if record_id is not None:
                        id_to_remainder[record_id] = r
                    if r not in remainder_buckets:
                        remainder_buckets[r] = {"total": 0, "correct": 0, "wrong": 0, "records": []}
                    remainder_buckets[r]["total"] += 1
                    if is_correct:
                        remainder_buckets[r]["correct"] += 1
                    else:
                        remainder_buckets[r]["wrong"] += 1
                    remainder_buckets[r]["records"].append(data)

            except json.JSONDecodeError:
                pass
            except Exception as e:
                print(f"  [error] Failed to process line {line_idx}: {e}")

    if stats["total"] > 0:
        acc = (stats["correct"] / stats["total"]) * 100
        stats["accuracy"] = acc
        print(f"  -> result: accuracy {acc:.2f}% (correct {stats['correct']} / wrong {stats['wrong']})")
    else:
        print("  -> no valid data")

    remainder_stats = {}
    if remainder_buckets:
        for r in sorted(remainder_buckets.keys()):
            bucket = remainder_buckets[r]
            if bucket["total"] > 0:
                r_acc = (bucket["correct"] / bucket["total"]) * 100
                remainder_stats[r] = {
                    "total": bucket["total"],
                    "correct": bucket["correct"],
                    "wrong": bucket["wrong"],
                    "accuracy": r_acc,
                }
                print(
                    f"    -> mod={r}: accuracy {r_acc:.2f}% (correct {bucket['correct']} / total {bucket['total']})"
                )

    print("-" * 50)
    return stats, remainder_stats, id_to_correct, id_to_remainder


def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('output_dir', type=str)

    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()

    OUTPUT_DIR = args.output_dir

    tasks_accuracy = dict()

    for fn in os.listdir(OUTPUT_DIR):
        if not fn.endswith('.jsonl'):
            continue

        task = fn[:-6]
        task_stats, _, _, _ = process_single_file(os.path.join(OUTPUT_DIR, fn))
        tasks_accuracy[task] = (task_stats["correct"] / task_stats["total"]) * 100
        

    for task, accuracy in tasks_accuracy.items():
        print(f'{task} accuracy = {accuracy:.4f}')
