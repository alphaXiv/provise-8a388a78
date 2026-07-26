#!/usr/bin/env python3
"""Fresh bounded reproduction of the two central ProVisE measurement claims.

The script intentionally prints a compact, self-contained JSON evidence block:
OpenResearch local-mode runs preserve logs, not arbitrary pod artifacts.
"""

from __future__ import annotations

import ast
import gc
import json
import os
import re
import shutil
import subprocess
import time
from argparse import Namespace
from collections import Counter
from pathlib import Path
from typing import Any

import torch
import yaml

from provise.evaluation.runner import (
    load_data,
    load_protocol_pool,
    resolve_task_config,
    run_protocol_eval,
)
from provise.protocols import create_protocol
from provise.protocols.base import ParseResult


ROOT = Path(__file__).resolve().parents[1]
WORK = Path("/tmp/provise-reproduction")
DATASET = WORK / "dataset"
DATA_FILE = DATASET / "data" / "spatialgen_bench.jsonl"
BENCHMARK_ROOT = DATASET / "benchmarks"
VISUAL_OUTPUT = WORK / "visual"
CONFIG_PATH = ROOT / "configs/protocols/spatialgen_bench/configs/spatialgen_bench_agentic.yaml"
SPEC_DIR = ROOT / "configs/protocol_specs"


def emit(label: str, payload: Any) -> None:
    print(f"{label}={json.dumps(payload, sort_keys=True, ensure_ascii=False)}", flush=True)


def run_checked(command: list[str]) -> None:
    print("+ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def prepare_dataset(tasks: list[str]) -> None:
    DATASET.mkdir(parents=True, exist_ok=True)
    includes = ["data/spatialgen_bench.jsonl"]
    for task in tasks:
        capability = {
            "depth": "perception",
            "relationship": "understanding",
            "grounding": "understanding",
            "trajectory": "interaction",
            "counting": "perception",
            "prediction": "reasoning",
            "multihop": "reasoning",
            "orientation": "perception",
        }[task]
        directory = "orient" if task == "orientation" else task
        includes.append(f"benchmarks/{capability}/{directory}/**")
    command = [
        "hf",
        "download",
        "wx91726/SpatialGen-Bench",
        "--repo-type",
        "dataset",
        "--local-dir",
        str(DATASET),
        "--include",
        *includes,
    ]
    run_checked(command)
    if not DATA_FILE.is_file():
        raise FileNotFoundError(DATA_FILE)


def enrich_item(item: dict[str, Any], task_cfg: dict[str, Any]) -> dict[str, Any]:
    row = dict(item)
    raw_metadata = row.pop("metadata_json", "")
    if raw_metadata and not row.get("metadata"):
        row["metadata"] = json.loads(raw_metadata)
    row["evaluation"] = {
        "metric": task_cfg["metric"],
        "metric_config": task_cfg.get("metric_config") or {},
    }
    if row.get("mask_path"):
        row["evaluation"]["mask_path"] = row["mask_path"]
    return row


def selected_items(
    tasks: list[str], task_configs: dict[str, Any], limit: int
) -> dict[str, list[dict[str, Any]]]:
    selected: dict[str, list[dict[str, Any]]] = {}
    for task in tasks:
        rows = load_data(str(DATA_FILE), task, limit, task_configs[task])
        selected[task] = [enrich_item(row, task_configs[task]) for row in rows]
    return selected


def write_enriched_selection(
    selected: dict[str, list[dict[str, Any]]],
) -> Path:
    path = WORK / "selected.jsonl"
    with path.open("w", encoding="utf-8") as handle:
        for task in selected:
            for row in selected[task]:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return path


def run_visual(tasks: list[str], selected_path: Path, model: str, limit: int) -> None:
    args = Namespace(
        benchmark_config=str(CONFIG_PATH),
        benchmark_root=str(BENCHMARK_ROOT),
        config="",
        data_file=str(selected_path),
        generation_retries=2,
        generation_retry_backoff=3.0,
        gpu="",
        heartbeat_seconds=30.0,
        limit=limit,
        max_samples=0,
        model=model,
        no_reuse=True,
        output=str(VISUAL_OUTPUT),
        print_prompt=False,
        progress_events="",
        protocol="",
        protocol_dir="",
        protocol_spec_dir=str(SPEC_DIR),
        reuse_only=False,
        tasks=",".join(tasks),
    )
    code = run_protocol_eval(args)
    if code:
        raise RuntimeError(f"visual evaluator exited {code}")


def make_protocols(
    tasks: list[str],
    task_configs: dict[str, Any],
) -> dict[str, Any]:
    pool = load_protocol_pool(str(SPEC_DIR))
    protocols = {}
    for task in tasks:
        name, cfg, _ = resolve_task_config(task, task_configs[task], pool)
        protocols[task] = create_protocol(name, cfg)
    return protocols


def visual_records(tasks: list[str]) -> list[dict[str, Any]]:
    records = []
    for task in tasks:
        payload = json.loads((VISUAL_OUTPUT / task / "results.json").read_text())
        records.extend(payload["detailed_results"])
    return records


def deterministic_reparse(
    records: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    protocols: dict[str, Any],
) -> dict[str, Any]:
    checks = []
    for record in records:
        if not record.get("generation_success"):
            continue
        item = items_by_id[str(record["id"])]
        protocol = protocols[str(record["task"])]
        first = protocol.parse(record["generated_image"], item, BENCHMARK_ROOT)
        second = protocol.parse(record["generated_image"], item, BENCHMARK_ROOT)
        checks.append(
            {
                "id": record["id"],
                "task": record["task"],
                "agreement": (
                    first.parse_success == second.parse_success
                    and canonical(first.prediction) == canonical(second.prediction)
                ),
                "matches_recorded": (
                    first.parse_success == record.get("parse_success")
                    and canonical(first.prediction) == canonical(record.get("prediction"))
                ),
            }
        )
    return {
        "checked": len(checks),
        "repeat_agreement": sum(row["agreement"] for row in checks),
        "recorded_agreement": sum(row["matches_recorded"] for row in checks),
        "details": checks,
    }


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, default=str)


class LocalQwen:
    def __init__(self, model_name: str, *, shard_across_gpus: bool):
        from huggingface_hub import snapshot_download
        from transformers import AutoModelForImageTextToText, AutoProcessor

        model_dir = WORK / "models" / model_name.replace("/", "--")
        snapshot_download(
            repo_id=model_name,
            local_dir=model_dir,
            token=os.environ.get("HF_TOKEN") or None,
        )
        self.processor = AutoProcessor.from_pretrained(
            model_dir, trust_remote_code=True, local_files_only=True
        )
        kwargs: dict[str, Any] = {
            "dtype": torch.bfloat16,
            "low_cpu_mem_usage": True,
            "trust_remote_code": True,
            "local_files_only": True,
            "attn_implementation": "sdpa",
        }
        if shard_across_gpus:
            kwargs["device_map"] = "balanced"
            kwargs["max_memory"] = {
                index: "82GiB" for index in range(torch.cuda.device_count())
            }
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, **kwargs
        ).eval()
        if not shard_across_gpus:
            self.model.to("cuda:0")

    def predict(self, images: list[str], prompt: str, max_tokens: int = 128) -> str:
        from qwen_vl_utils import process_vision_info

        content = [
            {
                "type": "image",
                "image": f"file://{Path(path).resolve()}",
                "max_pixels": 1_003_520,
            }
            for path in images
        ]
        content.append({"type": "text", "text": prompt})
        messages = [{"role": "user", "content": content}]
        rendered = self.processor.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        image_inputs, video_inputs = process_vision_info(messages)
        inputs = self.processor(
            text=[rendered],
            images=image_inputs,
            videos=video_inputs,
            padding=True,
            return_tensors="pt",
        )
        target = next(self.model.parameters()).device
        inputs = inputs.to(target)
        with torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=max_tokens,
                do_sample=False,
                pad_token_id=self.processor.tokenizer.eos_token_id,
            )
        trimmed = [result[len(source) :] for source, result in zip(inputs.input_ids, output)]
        return self.processor.batch_decode(
            trimmed, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0].strip()


def release_model(model: LocalQwen) -> None:
    del model.model
    del model.processor
    gc.collect()
    torch.cuda.empty_cache()


def direct_prompt(item: dict[str, Any]) -> str:
    task = item["task"]
    question = str(item["question"]).strip()
    lines = [
        "Answer the spatial task from the supplied source image(s).",
        f"Question: {question}",
    ]
    choices = item.get("choices") or []
    if choices:
        lines.append("Choices: " + " | ".join(map(str, choices)))
    rules = {
        "depth": "Return only (A) or (B).",
        "relationship": "Return only true or false.",
        "grounding": 'Return only JSON: {"points": [[x, y]]}, normalized to [0,1].',
        "trajectory": 'Return only JSON: {"points": [[x1,y1],[x2,y2],...]}, normalized to [0,1].',
        "counting": "Return only the integer count.",
        "prediction": "Return only the integer hole number.",
        "multihop": "Return only the option letter.",
        "orientation": "Return only the orientation phrase.",
    }
    lines.extend([rules[task], "Do not include reasoning or Markdown."])
    return "\n".join(lines)


def universal_prompt(item: dict[str, Any]) -> str:
    task = item["task"]
    rules = {
        "depth": "Decode which labeled point is brighter/closer; return only (A) or (B).",
        "relationship": "Decode the visible relationship evidence; return only true or false.",
        "grounding": 'Decode the visible marker; return only {"points":[[x,y]]} in [0,1].',
        "trajectory": 'Decode the visible red path; return only {"points":[[x1,y1],...]} in [0,1].',
        "counting": "Decode the visual count markers; return only the integer count.",
        "prediction": "Decode the visual option code; return only the integer hole number.",
        "multihop": "Decode the visual option code; return only the option letter.",
        "orientation": "Decode the visible direction evidence; return only the orientation phrase.",
    }
    return (
        "You are a universal parser, not a solver. Read only the concrete spatial "
        "evidence expressed in the generated visual answer. Do not use a ground-truth "
        "answer or a ProVisE prediction.\n"
        f"Original task: {item['question']}\n"
        f"{rules[task]}"
    )


def parse_prediction(raw: str, task: str) -> Any:
    text = raw.strip().replace("```json", "").replace("```", "").strip()
    if task == "depth":
        match = re.search(r"(?i)\(?\b([AB])\b\)?", text)
        return f"({match.group(1).upper()})" if match else ""
    if task == "relationship":
        match = re.search(r"(?i)\b(true|false|yes|no)\b", text)
        return match.group(1).lower() if match else ""
    if task in {"counting", "prediction"}:
        match = re.search(r"-?\d+", text)
        return match.group(0) if match else ""
    if task == "multihop":
        match = re.search(r"(?i)\b([A-D])\b", text)
        return match.group(1).upper() if match else ""
    if task == "orientation":
        return text.splitlines()[0].strip().rstrip(".")
    if task in {"grounding", "trajectory"}:
        try:
            value = json.loads(text)
        except json.JSONDecodeError:
            try:
                value = ast.literal_eval(text)
            except (SyntaxError, ValueError):
                match = re.search(r"\{.*\}|\[.*\]", text, flags=re.DOTALL)
                if not match:
                    return []
                try:
                    value = ast.literal_eval(match.group(0))
                except (SyntaxError, ValueError):
                    return []
        if isinstance(value, dict):
            value = value.get("points", value.get("point", value))
        return value
    return text


def evaluate_text(
    model: LocalQwen,
    selected: dict[str, list[dict[str, Any]]],
    protocols: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for task, items in selected.items():
        protocol = protocols[task]
        for item in items:
            images = protocol.input_paths(item, BENCHMARK_ROOT)
            raw = model.predict(images, direct_prompt(item))
            prediction = parse_prediction(raw, task)
            score_error = ""
            try:
                scored = protocol.score(
                    ParseResult(prediction, bool(prediction)), item, BENCHMARK_ROOT
                )
            except Exception as exc:
                score_error = f"{type(exc).__name__}: {exc}"
                scored = None
            row = {
                "id": item["id"],
                "task": task,
                "raw": raw,
                "prediction": prediction,
                "score": float(scored.score) if scored is not None else 0.0,
                "is_correct": bool(scored.is_correct) if scored is not None else False,
                "valid": bool(prediction) and scored is not None,
                "score_error": score_error,
            }
            rows.append(row)
            emit("TEXT_ITEM", row)
    return rows


def evaluate_universal(
    model: LocalQwen,
    visual: list[dict[str, Any]],
    items_by_id: dict[str, dict[str, Any]],
    protocols: dict[str, Any],
) -> list[dict[str, Any]]:
    rows = []
    for visual_row in visual:
        item = items_by_id[str(visual_row["id"])]
        task = str(visual_row["task"])
        if not visual_row.get("generation_success"):
            rows.append(
                {
                    "id": item["id"],
                    "task": task,
                    "raw": "",
                    "prediction": "",
                    "score": 0.0,
                    "is_correct": False,
                    "valid": False,
                    "availability": "generation_failed",
                }
            )
            continue
        images = [visual_row["generated_image"]]
        if task == "depth":
            images = protocols[task].input_paths(item, BENCHMARK_ROOT) + images
        raw = model.predict(images, universal_prompt(item), max_tokens=160)
        prediction = parse_prediction(raw, task)
        score_error = ""
        try:
            scored = protocols[task].score(
                ParseResult(prediction, bool(prediction)), item, BENCHMARK_ROOT
            )
        except Exception as exc:
            score_error = f"{type(exc).__name__}: {exc}"
            scored = None
        row = {
            "id": item["id"],
            "task": task,
            "raw": raw,
            "prediction": prediction,
            "score": float(scored.score) if scored is not None else 0.0,
            "is_correct": bool(scored.is_correct) if scored is not None else False,
            "valid": bool(prediction) and scored is not None,
            "score_error": score_error,
            "availability": "available",
        }
        rows.append(row)
        emit("UNIVERSAL_ITEM", row)
    return rows


def summarize_rows(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        by_task.setdefault(str(row["task"]), []).append(row)
    return {
        "n": len(rows),
        "mean_score": sum(float(row["score"]) for row in rows) / max(len(rows), 1),
        "valid_rate": sum(bool(row.get("valid")) for row in rows) / max(len(rows), 1),
        "by_task": {
            task: {
                "n": len(task_rows),
                "mean_score": sum(float(row["score"]) for row in task_rows)
                / len(task_rows),
                "valid_rate": sum(bool(row.get("valid")) for row in task_rows)
                / len(task_rows),
            }
            for task, task_rows in sorted(by_task.items())
        },
    }


def summarize_visual(rows: list[dict[str, Any]]) -> dict[str, Any]:
    compact = [
        {
            "id": row["id"],
            "task": row["task"],
            "score": float(row.get("score", 0.0)),
            "is_correct": bool(row.get("is_correct")),
            "valid": bool(row.get("parse_success")),
            "failure_category": str(row.get("failure_category") or ""),
            "sample_status": str(row.get("sample_status") or ""),
            "prediction": row.get("prediction"),
        }
        for row in rows
    ]
    summary = summarize_rows(compact)
    summary["failure_categories"] = dict(
        Counter(row["failure_category"] for row in compact if row["failure_category"])
    )
    summary["records"] = compact
    return summary


def paired_summary(
    visual: list[dict[str, Any]], text: list[dict[str, Any]]
) -> dict[str, int]:
    text_by_id = {str(row["id"]): row for row in text}
    counts = Counter()
    for row in visual:
        visual_ok = bool(row.get("is_correct"))
        text_ok = bool(text_by_id[str(row["id"])].get("is_correct"))
        if visual_ok and text_ok:
            counts["both_correct"] += 1
        elif visual_ok:
            counts["visual_only"] += 1
        elif text_ok:
            counts["text_only"] += 1
        else:
            counts["neither"] += 1
    return dict(counts)


def main() -> None:
    started = time.time()
    config = json.loads((ROOT / "reproduction_config.json").read_text())
    shard_id = int(config["shard_id"])
    tasks = list(config["tasks_by_shard"][shard_id])
    limit = int(config["samples_per_task"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 4:
        raise RuntimeError(
            f"Expected exactly four allocated CUDA devices, got {torch.cuda.device_count()}"
        )
    gpu_names = [torch.cuda.get_device_name(index) for index in range(4)]
    emit(
        "RUN_CONTRACT",
        {
            "paper_id": "2607.21072",
            "backend": "kubernetes",
            "gpu_names": gpu_names,
            "gpu_count": 4,
            "shard_id": shard_id,
            "tasks": tasks,
            "samples_per_task": limit,
            "dataset": "wx91726/SpatialGen-Bench",
            "dataset_revision": "4f777db69601234b49ba7ce09a3b153ef8d0afd8",
            "visual_model": config["visual_model"],
            "text_model": config["text_model"],
            "universal_parser_model": config["universal_parser_model"],
        },
    )
    prepare_dataset(tasks)
    benchmark_cfg = yaml.safe_load(CONFIG_PATH.read_text())
    task_configs = benchmark_cfg["tasks"]
    selected = selected_items(tasks, task_configs, limit)
    selected_path = write_enriched_selection(selected)
    items_by_id = {
        str(item["id"]): item for items in selected.values() for item in items
    }
    emit("SAMPLE_IDS", {task: [row["id"] for row in rows] for task, rows in selected.items()})
    protocols = make_protocols(tasks, task_configs)

    run_visual(tasks, selected_path, config["visual_model"], limit)
    visual = visual_records(tasks)
    reparse = deterministic_reparse(visual, items_by_id, protocols)

    text_model = LocalQwen(config["text_model"], shard_across_gpus=False)
    text = evaluate_text(text_model, selected, protocols)
    release_model(text_model)

    universal_model = LocalQwen(
        config["universal_parser_model"], shard_across_gpus=True
    )
    universal = evaluate_universal(
        universal_model, visual, items_by_id, protocols
    )
    release_model(universal_model)

    visual_summary = summarize_visual(visual)
    text_summary = summarize_rows(text)
    universal_summary = summarize_rows(universal)
    result = {
        "schema": "provise.reproduction.evidence.v1",
        "paper_id": "2607.21072",
        "shard_id": shard_id,
        "tasks": tasks,
        "sample_ids": {
            task: [row["id"] for row in rows] for task, rows in selected.items()
        },
        "visual": visual_summary,
        "text": text_summary,
        "universal_parser": universal_summary,
        "parser_score_delta": (
            universal_summary["mean_score"] - visual_summary["mean_score"]
        ),
        "deterministic_reparse": reparse,
        "paired": paired_summary(visual, text),
        "elapsed_seconds": round(time.time() - started, 3),
        "compute": {
            "backend": "kubernetes",
            "gpu_model": "NVIDIA RTX PRO 6000 Blackwell",
            "gpu_count": 4,
        },
    }
    print("===BEGIN_REPRODUCTION_EVIDENCE===", flush=True)
    print(json.dumps(result, sort_keys=True, ensure_ascii=False), flush=True)
    print("===END_REPRODUCTION_EVIDENCE===", flush=True)


if __name__ == "__main__":
    main()
