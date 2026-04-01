#!/usr/bin/env python3
"""
Example: run the full agent-bench-lite benchmark.

This script demonstrates all three ways to use the benchmark:
1. With the built-in EchoAdapter (no API key needed — great for testing)
2. With the Anthropic adapter (requires ANTHROPIC_API_KEY)
3. With the OpenAI adapter (requires OPENAI_API_KEY)

Usage:
    python examples/run_benchmark.py                          # EchoAdapter demo
    python examples/run_benchmark.py --adapter anthropic      # Claude
    python examples/run_benchmark.py --adapter openai         # GPT
    python examples/run_benchmark.py --output results.json    # Save report
    python examples/run_benchmark.py --details                # Show per-task info
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure the package is importable when running from the repo root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent_bench_lite import BenchmarkRunner, EchoAdapter
from agent_bench_lite.core.runner import RunConfig


async def run_echo_demo(output: str | None = None, details: bool = False) -> None:
    """Run the benchmark with the deterministic EchoAdapter."""
    print("\n🚀 Running agent-bench-lite with EchoAdapter (demo mode)\n")

    adapter = EchoAdapter()
    config = RunConfig(
        parallel=True,
        metadata={
            "adapter": "EchoAdapter",
            "mode": "demo",
            "description": "Deterministic test adapter — no LLM calls",
        },
    )

    runner = BenchmarkRunner(adapter=adapter, config=config)
    report = await runner.run()

    report.print_summary()

    if details:
        report.print_details()

    if output:
        path = report.save_json(output)
        print(f"\n📄 JSON report saved to: {path}\n")

    return report


async def run_anthropic(
    model: str | None = None,
    output: str | None = None,
    details: bool = False,
) -> None:
    """Run the benchmark with the Anthropic Claude adapter."""
    from agent_bench_lite.adapters.anthropic_adapter import AnthropicAdapter

    model = model or "claude-sonnet-4-20250514"
    print(f"\n🚀 Running agent-bench-lite with Anthropic ({model})\n")

    adapter = AnthropicAdapter(model=model)
    config = RunConfig(
        parallel=True,
        metadata={"adapter": "Anthropic", "model": model},
    )

    runner = BenchmarkRunner(adapter=adapter, config=config)
    report = await runner.run()

    report.print_summary()
    if details:
        report.print_details()
    if output:
        path = report.save_json(output)
        print(f"\n📄 JSON report saved to: {path}\n")


async def run_openai(
    model: str | None = None,
    output: str | None = None,
    details: bool = False,
) -> None:
    """Run the benchmark with the OpenAI adapter."""
    from agent_bench_lite.adapters.openai_adapter import OpenAIAdapter

    model = model or "gpt-4o"
    print(f"\n🚀 Running agent-bench-lite with OpenAI ({model})\n")

    adapter = OpenAIAdapter(model=model)
    config = RunConfig(
        parallel=True,
        metadata={"adapter": "OpenAI", "model": model},
    )

    runner = BenchmarkRunner(adapter=adapter, config=config)
    report = await runner.run()

    report.print_summary()
    if details:
        report.print_details()
    if output:
        path = report.save_json(output)
        print(f"\n📄 JSON report saved to: {path}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run agent-bench-lite benchmark")
    parser.add_argument(
        "--adapter",
        choices=["echo", "anthropic", "openai"],
        default="echo",
        help="Which LLM adapter to use (default: echo)",
    )
    parser.add_argument("--model", default=None, help="Model name override")
    parser.add_argument("--output", "-o", default=None, help="Save JSON report to this path")
    parser.add_argument("--details", action="store_true", help="Show per-task details")
    args = parser.parse_args()

    if args.adapter == "anthropic":
        asyncio.run(run_anthropic(model=args.model, output=args.output, details=args.details))
    elif args.adapter == "openai":
        asyncio.run(run_openai(model=args.model, output=args.output, details=args.details))
    else:
        asyncio.run(run_echo_demo(output=args.output, details=args.details))


if __name__ == "__main__":
    main()
