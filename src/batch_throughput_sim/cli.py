"""CLI for batch-throughput-sim."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .simulator import ContinuousBatchingSimulator, Request


def load_requests(path: Path) -> list[Request]:
    requests: list[Request] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        try:
            row = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ValueError("line %d is not valid JSON" % lineno) from exc
        try:
            requests.append(
                Request(
                    id=str(row["id"]),
                    arrival=float(row["arrival"]),
                    prompt_tokens=int(row["prompt_tokens"]),
                    output_tokens=int(row["output_tokens"]),
                )
            )
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError("line %d needs id, arrival, prompt_tokens, and output_tokens" % lineno) from exc
    if not requests:
        raise ValueError("no requests found in %s" % path)
    return requests


def _fmt(value: float | None) -> str:
    if value is None:
        return "n/a"
    return "%.6f" % value


def format_summary(summary: dict, results: list, per_request: bool) -> str:
    lines = [
        "batch-throughput-sim",
        "requests: %d" % summary["requests"],
        "iterations: %d" % summary["iterations"],
        "makespan_seconds: %s" % _fmt(summary["makespan_seconds"]),
        "prompt_tokens: %d" % summary["prompt_tokens"],
        "output_tokens: %d" % summary["output_tokens"],
        "output_tokens_per_second: %s" % _fmt(summary["output_tokens_per_second"]),
        "total_tokens_per_second: %s" % _fmt(summary["total_tokens_per_second"]),
        "ttft_p50: %s" % _fmt(summary["ttft_p50"]),
        "ttft_p95: %s" % _fmt(summary["ttft_p95"]),
        "tpot_p50: %s" % _fmt(summary["tpot_p50"]),
        "tpot_p95: %s" % _fmt(summary["tpot_p95"]),
        "e2e_p50: %s" % _fmt(summary["e2e_p50"]),
        "e2e_p95: %s" % _fmt(summary["e2e_p95"]),
        "peak_queue: %d" % summary["peak_queue"],
        "peak_batch: %d" % summary["peak_batch"],
        "queue_saturation: %s" % _fmt(summary["queue_saturation"]),
    ]
    if per_request:
        lines.append("")
        lines.append("id\tarrival\tprompt\toutput\tttft\ttpot\te2e")
        for item in results:
            lines.append(
                "%s\t%.4f\t%d\t%d\t%s\t%s\t%s"
                % (item.id, item.arrival, item.prompt_tokens, item.output_tokens, _fmt(item.ttft), _fmt(item.tpot), _fmt(item.e2e))
            )
    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="batch-throughput-sim",
        description="Simulate continuous-batching LLM serving latency and throughput.",
    )
    parser.add_argument("trace", help="JSONL request trace")
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--chunked-prefill-budget", type=int, default=0, help="prefill tokens per iteration; 0 means unlimited")
    parser.add_argument("--prefill-rate", type=float, default=2000.0, help="prefill tokens per second")
    parser.add_argument("--decode-rate", type=float, default=40.0, help="decode sequences per second")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--per-request", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        requests = load_requests(Path(args.trace))
        sim = ContinuousBatchingSimulator(
            max_batch_size=args.max_batch_size,
            chunked_prefill_budget=args.chunked_prefill_budget,
            prefill_tokens_per_second=args.prefill_rate,
            decode_sequences_per_second=args.decode_rate,
        )
        result = sim.run(requests)
    except FileNotFoundError:
        print("batch-throughput-sim: file not found: %s" % args.trace, file=sys.stderr)
        return 2
    except ValueError as exc:
        print("batch-throughput-sim: %s" % exc, file=sys.stderr)
        return 2
    summary = result.summary()
    if args.json:
        payload = dict(summary)
        payload["per_request"] = [item.to_dict() for item in result.requests]
        json.dump(payload, sys.stdout, indent=2)
        sys.stdout.write("\n")
        return 0
    sys.stdout.write(format_summary(summary, result.requests, args.per_request))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
