from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import sys
from typing import Any

if __package__ in {None, ""}:
    project_root = Path(__file__).resolve().parent.parent
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    from kg_pipeline.executor import execute_query, pretty_results
    from kg_pipeline.kg_loader import KGDataset
    from kg_pipeline.llm_parser import parse_question_to_query
    from kg_pipeline.schema import QueryValidationError, validate_query
else:
    from .executor import execute_query, pretty_results
    from .kg_loader import KGDataset
    from .llm_parser import parse_question_to_query
    from .schema import QueryValidationError, validate_query


def _parse_splits(value: str) -> tuple[str, ...]:
    parts = [part.strip() for part in value.split(",") if part.strip()]
    if not parts:
        raise argparse.ArgumentTypeError("At least one split must be provided.")
    return tuple(parts)


def _load_dotenv_file(path: Path) -> None:
    if not path.exists() or not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if value and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        # Preserve already-defined environment values from the shell.
        if key not in os.environ:
            os.environ[key] = value


def _autoload_env() -> None:
    cwd_env = Path.cwd() / ".env"
    project_env = Path(__file__).resolve().parent.parent / ".env"
    _load_dotenv_file(cwd_env)
    if project_env != cwd_env:
        _load_dotenv_file(project_env)


def _load_json_file(path: str | Path) -> dict[str, Any]:
    with Path(path).expanduser().resolve().open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _dump_payload(payload: dict[str, Any], output: str | None) -> None:
    rendered = json.dumps(payload, indent=2, ensure_ascii=False)
    if output:
        Path(output).expanduser().resolve().write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


def _dataset_from_args(args: argparse.Namespace) -> KGDataset:
    return KGDataset.load(args.kg_root, splits=args.splits)


COORDINATE_RE = re.compile(r"^-?\d+(?:\.\d+)?,-?\d+(?:\.\d+)?$")


def _naturalize_entity_name(raw_name: str) -> str:
    if raw_name.startswith("/m/"):
        return raw_name
    if COORDINATE_RE.match(raw_name):
        return raw_name

    text = raw_name
    if text.startswith("concept_"):
        body = text[len("concept_") :]
        parts = body.split("_")
        if len(parts) >= 2:
            # Drop type/category prefix for NELL-style labels.
            parts = parts[1:]
        text = " ".join(parts)
    else:
        text = text.replace("_", " ")

    words = []
    for token in text.split():
        if token.isupper() or any(ch.isdigit() for ch in token):
            words.append(token)
        else:
            words.append(token.capitalize())
    return " ".join(words)


def _format_answers(entity_ids: set[int], kg: KGDataset, limit: int | None) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for row in pretty_results(entity_ids, kg, limit=limit):
        raw_name = str(row["name"])
        natural_name = _naturalize_entity_name(raw_name)
        item: dict[str, Any] = {"id": row["id"], "name": natural_name}
        if natural_name != raw_name:
            item["raw_name"] = raw_name
        rows.append(item)
    return rows


def _print_plain_results(
    question: str | None,
    answers: list[dict[str, Any]],
    answer_count: int,
    fol: str | None = None,
) -> None:
    if question:
        print(question)
    if fol:
        print(f"FOL: {fol}")
    print(f"{answer_count} answers")
    for row in answers:
        # Prefer humanized name; include raw if it differs.
        name = row.get("name", "")
        raw = row.get("raw_name")
        if raw and raw != name:
            print(f"- {name} ({raw})")
        else:
            print(f"- {name}")


def cmd_parse(args: argparse.Namespace) -> int:
    kg = _dataset_from_args(args)
    parsed, candidates, _prompt = parse_question_to_query(
        question=args.question,
        kg=kg,
        entity_top_k=args.entity_top_k,
        relation_top_k=args.relation_top_k,
    )

    payload: dict[str, Any] = {"question": args.question, "candidates": candidates, "raw_query": parsed}
    try:
        summary = validate_query(parsed, kg, strict_kgreasoning=args.strict_kgreasoning)
        payload["normalized_query"] = summary.normalized_query
        payload["fol"] = summary.fol
        payload["inferred_family"] = summary.inferred_family
    except QueryValidationError as exc:
        payload["validation_error"] = str(exc)
    _dump_payload(payload, args.output)
    return 0


def cmd_validate(args: argparse.Namespace) -> int:
    kg = _dataset_from_args(args)
    query = _load_json_file(args.query_file)
    summary = validate_query(query, kg, strict_kgreasoning=args.strict_kgreasoning)
    payload = {
        "normalized_query": summary.normalized_query,
        "fol": summary.fol,
        "inferred_family": summary.inferred_family,
    }
    _dump_payload(payload, args.output)
    return 0


def cmd_execute(args: argparse.Namespace) -> int:
    kg = _dataset_from_args(args)
    query = _load_json_file(args.query_file)
    summary = validate_query(query, kg, strict_kgreasoning=args.strict_kgreasoning)
    answers = execute_query(summary.normalized_query, kg)
    formatted_answers = _format_answers(answers, kg, limit=args.limit)

    payload: dict[str, Any] = {
        "normalized_query": summary.normalized_query,
        "fol": summary.fol,
        "inferred_family": summary.inferred_family,
        "answer_count": len(answers),
        "answers": formatted_answers,
    }
    if args.include_intermediate:
        _dump_payload(payload, args.output)
    else:
        _print_plain_results(None, formatted_answers, len(answers), summary.fol)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    kg = _dataset_from_args(args)
    parsed, candidates, prompt = parse_question_to_query(
        question=args.question,
        kg=kg,
        entity_top_k=args.entity_top_k,
        relation_top_k=args.relation_top_k,
    )
    summary = validate_query(parsed, kg, strict_kgreasoning=args.strict_kgreasoning)
    answers = execute_query(summary.normalized_query, kg)
    formatted_answers = _format_answers(answers, kg, limit=args.limit)

    payload: dict[str, Any] = {
        "question": args.question,
        "candidates": candidates,
        "prompt": prompt if args.include_prompt else None,
        "raw_query": parsed,
        "normalized_query": summary.normalized_query,
        "fol": summary.fol,
        "inferred_family": summary.inferred_family,
        "answer_count": len(answers),
        "answers": formatted_answers,
    }
    if args.include_intermediate:
        _dump_payload(payload, args.output)
    else:
        _print_plain_results(args.question, formatted_answers, len(answers), summary.fol)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="NL-to-logic and symbolic KG execution prototype.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_dataset_args(command_parser: argparse.ArgumentParser) -> None:
        command_parser.add_argument("--kg-root", required=True, help="Path to the KG dataset root.")
        command_parser.add_argument(
            "--splits",
            type=_parse_splits,
            default=("train",),
            help="Comma-separated splits to load, for example 'train' or 'train,valid,test'.",
        )
        command_parser.add_argument(
            "--strict-kgreasoning",
            action="store_true",
            help="Require the logical form to fit a named KGReasoning-style query family.",
        )
        command_parser.add_argument("--output", help="Optional file to write JSON output to.")

    parse_parser = subparsers.add_parser("parse", help="Parse a natural-language question into logical form.")
    add_shared_dataset_args(parse_parser)
    parse_parser.add_argument("--question", required=True, help="Natural-language question to parse.")
    parse_parser.add_argument("--entity-top-k", type=int, default=8, help="Entity candidates to retrieve.")
    parse_parser.add_argument("--relation-top-k", type=int, default=12, help="Relation candidates to retrieve.")
    parse_parser.set_defaults(func=cmd_parse)

    validate_parser = subparsers.add_parser("validate", help="Validate a logical-form JSON file.")
    add_shared_dataset_args(validate_parser)
    validate_parser.add_argument("--query-file", required=True, help="Path to the JSON logical-form file.")
    validate_parser.set_defaults(func=cmd_validate)

    execute_parser = subparsers.add_parser("execute", help="Execute a logical-form JSON file symbolically.")
    add_shared_dataset_args(execute_parser)
    execute_parser.add_argument("--query-file", required=True, help="Path to the JSON logical-form file.")
    execute_parser.add_argument("--limit", type=int, default=20, help="Maximum number of answers to print.")
    execute_parser.add_argument(
        "--include-intermediate",
        action="store_true",
        help="Print intermediate JSON payload (otherwise print plain answers).",
    )
    execute_parser.set_defaults(func=cmd_execute)

    run_parser = subparsers.add_parser("run", help="Parse, validate, and execute end to end.")
    add_shared_dataset_args(run_parser)
    run_parser.add_argument("--question", required=True, help="Natural-language question to parse.")
    run_parser.add_argument("--entity-top-k", type=int, default=8, help="Entity candidates to retrieve.")
    run_parser.add_argument("--relation-top-k", type=int, default=12, help="Relation candidates to retrieve.")
    run_parser.add_argument("--limit", type=int, default=20, help="Maximum number of answers to print.")
    run_parser.add_argument(
        "--include-intermediate",
        action="store_true",
        help="Print intermediate JSON payload (otherwise print plain answers).",
    )
    run_parser.add_argument("--include-prompt", action="store_true", help="Include the LLM prompt in the output.")
    run_parser.set_defaults(func=cmd_run)

    return parser


def main() -> int:
    _autoload_env()
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
