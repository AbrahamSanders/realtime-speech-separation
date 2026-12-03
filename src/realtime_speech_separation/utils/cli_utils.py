import argparse
import hashlib
import json
import os
from collections.abc import Mapping


def add_common_inference_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--llm_model_path",
        default="Qwen3-1.7B-magicodec-no-bpe-131k-test/Qwen3-1.7B-magicodec-no-bpe-131k-test-F16.gguf",
        help="Path to the model GGUF file.",
    )


def write_inference_args(input_dir: str | os.PathLike[str], inference_args: Mapping[str, object]) -> str:
    """Save resolved JSON-serializable settings and return their eight-character hash."""
    payload = dict(inference_args)
    sorted_json = json.dumps(payload, sort_keys=True)
    hash_str = hashlib.md5(sorted_json.encode()).hexdigest()[:8]

    json_file = os.path.join(input_dir, f"args_{hash_str}.json")
    if not os.path.exists(json_file):
        os.makedirs(input_dir, exist_ok=True)
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=4)

    return hash_str


def get_inference_args_hash(parser: argparse.ArgumentParser, args: argparse.Namespace) -> str:
    """Record the RTSS inference argument group and the configured model path."""
    inf_group = next((g for g in parser._action_groups if g.title == "Inference Arguments"), None)
    if inf_group is None:
        raise ValueError("Inference Arguments group not found in the parser.")
    inf_args = {a.dest: getattr(args, a.dest) for a in inf_group._group_actions}
    inf_args["llm_model_path"] = args.llm_model_path
    return write_inference_args(args.input_dir, inf_args)
