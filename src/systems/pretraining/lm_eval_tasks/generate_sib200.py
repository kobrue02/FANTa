"""Write the per-language SIB-200 task YAMLs and the `sib200` group into ./sib200."""

import argparse
import os

UNUSABLE = {"jpn_Jpan"}  # the Hub config has 11 training rows and no test split
LABELS = ["entertainment", "geography", "health", "politics", "science/technology", "sports", "travel"]
PROMPT = "Topic classification of the following text.\\nText: {{text}}\\nTopic:"
# Nine Arabic-script configs ship a string `category` instead of an integer `label`.
TARGET = "{{label if label is defined else %s.index(category)}}" % LABELS


def task_name(config: str) -> str:
    return f"sib200_{config}"


def task_yaml(config: str) -> str:
    choices = ", ".join(f'"{x}"' for x in LABELS)
    return "\n".join([
        f"task: {task_name(config)}", "dataset_path: mteb/sib200", f"dataset_name: {config}", "output_type: multiple_choice",
        "training_split: train", "validation_split: validation", "test_split: test", "fewshot_split: train",
        f'doc_to_text: "{PROMPT}"', f"doc_to_choice: [{choices}]", f'doc_to_target: "{TARGET}"',
        "metric_list:", "  - metric: acc", "    aggregation: mean", "    higher_is_better: true", "metadata:", "  version: 0.0", "",
    ])


def group_yaml(configs: list[str]) -> str:
    return "group: sib200\ntask:\n" + "".join(f"  - {task_name(c)}\n" for c in configs)


def write(configs: list[str], out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for config in configs:
        with open(os.path.join(out_dir, f"{task_name(config)}.yaml"), "w", encoding="utf-8") as f:
            f.write(task_yaml(config))
    with open(os.path.join(out_dir, "_sib200.yaml"), "w", encoding="utf-8") as f:
        f.write(group_yaml(configs))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "sib200"))
    args = p.parse_args()
    from datasets import get_dataset_config_names

    configs = sorted(c for c in get_dataset_config_names("mteb/sib200") if c != "default" and c not in UNUSABLE)  # "default" is a Hub placeholder
    write(configs, args.out_dir)
    print(f"wrote {len(configs)} tasks + the sib200 group to {args.out_dir}")


if __name__ == "__main__":
    main()
