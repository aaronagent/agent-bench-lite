"""
Tests for the evaluator, runner, and core evaluation pipeline.

These tests use the EchoAdapter so they run without any API keys and
validate that the scoring, aggregation, and reporting logic work correctly.
"""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import pytest

from agent_bench_lite.adapters.base import EchoAdapter
from agent_bench_lite.core.evaluator import DimensionScore, Evaluator
from agent_bench_lite.core.reporter import BenchmarkReport
from agent_bench_lite.core.runner import BenchmarkRunner, RunConfig
from agent_bench_lite.dimensions.base import BaseDimension, TaskResult
from agent_bench_lite.dimensions.context_retention import ContextRetentionDimension
from agent_bench_lite.dimensions.error_recovery import ErrorRecoveryDimension
from agent_bench_lite.dimensions.instruction_following import InstructionFollowingDimension
from agent_bench_lite.dimensions.multi_step_reasoning import MultiStepReasoningDimension
from agent_bench_lite.dimensions.planning import PlanningDimension
from agent_bench_lite.dimensions.tool_calling import ToolCallingDimension

# ═══════════════════════════════════════════════════════════════════════
# Evaluator unit tests
# ═══════════════════════════════════════════════════════════════════════


class TestEvaluator:
    """Tests for the Evaluator scoring logic."""

    def test_score_dimension_empty_results(self) -> None:
        """An empty result list should produce a zero score."""

        class DummyDim(BaseDimension):
            name = "dummy"
            display_name = "Dummy"

            def get_tasks(self):
                return []

            async def evaluate_task(self, task, adapter):
                return TaskResult(task_id="x", score=0, passed=False)

        evaluator = Evaluator()
        score = evaluator.score_dimension(DummyDim(), [])
        assert score.score == 0.0
        assert score.total == 0

    def test_score_dimension_perfect(self) -> None:
        """All-passing results should give a 100 score."""

        class DummyDim(BaseDimension):
            name = "dummy"
            display_name = "Dummy"

            def get_tasks(self):
                return []

            async def evaluate_task(self, task, adapter):
                return TaskResult(task_id="x", score=1.0, passed=True)

        results = [
            TaskResult(task_id="t1", score=1.0, passed=True, message="ok"),
            TaskResult(task_id="t2", score=1.0, passed=True, message="ok"),
        ]
        evaluator = Evaluator()
        score = evaluator.score_dimension(DummyDim(), results)
        assert score.score == 100.0
        assert score.passed == 2
        assert score.failed == 0

    def test_score_dimension_partial(self) -> None:
        """Mixed results should give a proportional score."""

        class DummyDim(BaseDimension):
            name = "dummy"
            display_name = "Dummy"

            def get_tasks(self):
                return []

            async def evaluate_task(self, task, adapter):
                return TaskResult(task_id="x", score=0, passed=False)

        results = [
            TaskResult(task_id="t1", score=1.0, passed=True),
            TaskResult(task_id="t2", score=0.0, passed=False),
        ]
        evaluator = Evaluator()
        score = evaluator.score_dimension(DummyDim(), results)
        assert score.score == 50.0
        assert score.passed == 1
        assert score.failed == 1

    def test_aggregate_equal_weights(self) -> None:
        """Equal-weighted scores should average evenly."""
        evaluator = Evaluator()
        scores = [
            DimensionScore("a", "A", 80.0, 4, 1, 5),
            DimensionScore("b", "B", 60.0, 3, 2, 5),
        ]
        overall = evaluator.aggregate(scores)
        assert overall == 70.0

    def test_aggregate_custom_weights(self) -> None:
        """Custom weights should be reflected in the aggregate."""
        evaluator = Evaluator(dimension_weights={"a": 3.0, "b": 1.0})

        class DummyDim(BaseDimension):
            name = "a"
            display_name = "A"

            def get_tasks(self):
                return []

            async def evaluate_task(self, task, adapter):
                return TaskResult(task_id="x", score=0, passed=False)

        scores = [
            DimensionScore("a", "A", 100.0, 5, 0, 5, weight=3.0),
            DimensionScore("b", "B", 0.0, 0, 5, 5, weight=1.0),
        ]
        overall = evaluator.aggregate(scores)
        assert overall == 75.0

    def test_aggregate_empty(self) -> None:
        """Empty score list should return 0."""
        evaluator = Evaluator()
        assert evaluator.aggregate([]) == 0.0

    def test_task_result_clamping(self) -> None:
        """Scores outside [0, 1] should be clamped."""
        r = TaskResult(task_id="x", score=1.5, passed=True)
        assert r.score == 1.0

        r2 = TaskResult(task_id="y", score=-0.3, passed=False)
        assert r2.score == 0.0


# ═══════════════════════════════════════════════════════════════════════
# Reporter tests
# ═══════════════════════════════════════════════════════════════════════


class TestReporter:
    """Tests for BenchmarkReport serialization and output."""

    def _make_report(self) -> BenchmarkReport:
        return BenchmarkReport(
            scores=[
                DimensionScore("tool_calling", "Tool Calling", 85.0, 5, 1, 6),
                DimensionScore("planning", "Planning", 70.0, 3, 1, 4),
            ],
            overall_score=77.5,
            elapsed_seconds=1.234,
            adapter_name="TestAdapter",
        )

    def test_to_dict(self) -> None:
        report = self._make_report()
        d = report.to_dict()
        assert d["overall_score"] == 77.5
        assert d["adapter"] == "TestAdapter"
        assert len(d["dimensions"]) == 2

    def test_to_json(self) -> None:
        report = self._make_report()
        j = report.to_json()
        parsed = json.loads(j)
        assert parsed["overall_score"] == 77.5

    def test_save_json(self) -> None:
        report = self._make_report()
        with tempfile.TemporaryDirectory() as tmpdir:
            path = report.save_json(Path(tmpdir) / "results.json")
            assert path.exists()
            data = json.loads(path.read_text())
            assert data["overall_score"] == 77.5

    def test_print_summary(self) -> None:
        """Smoke test — just ensure it doesn't crash."""
        import io

        report = self._make_report()
        buf = io.StringIO()
        report.print_summary(file=buf)
        output = buf.getvalue()
        assert "Tool Calling" in output
        assert "77.5" in output or "77.50" in output


# ═══════════════════════════════════════════════════════════════════════
# Dimension tests (with EchoAdapter)
# ═══════════════════════════════════════════════════════════════════════


class TestDimensionsWithEcho:
    """Integration tests: run each dimension against the EchoAdapter."""

    @pytest.fixture
    def adapter(self) -> EchoAdapter:
        return EchoAdapter()

    @pytest.mark.asyncio
    async def test_tool_calling_dimension(self, adapter: EchoAdapter) -> None:
        dim = ToolCallingDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 4

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 3, f"Expected at least 3 tasks to pass, got {passed}"

    @pytest.mark.asyncio
    async def test_planning_dimension(self, adapter: EchoAdapter) -> None:
        dim = PlanningDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 3

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 3, f"Expected at least 3 tasks to pass, got {passed}"

    @pytest.mark.asyncio
    async def test_context_retention_dimension(self, adapter: EchoAdapter) -> None:
        dim = ContextRetentionDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 4

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 3, f"Expected at least 3 tasks to pass, got {passed}"

    @pytest.mark.asyncio
    async def test_error_recovery_dimension(self, adapter: EchoAdapter) -> None:
        dim = ErrorRecoveryDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 3

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 2, f"Expected at least 2 tasks to pass, got {passed}"

    @pytest.mark.asyncio
    async def test_instruction_following_dimension(self, adapter: EchoAdapter) -> None:
        dim = InstructionFollowingDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 5

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 3, f"Expected at least 3 tasks to pass, got {passed}"

    @pytest.mark.asyncio
    async def test_multi_step_reasoning_dimension(self, adapter: EchoAdapter) -> None:
        dim = MultiStepReasoningDimension()
        tasks = dim.get_tasks()
        assert len(tasks) >= 4

        results = []
        for task in tasks:
            result = await dim.evaluate_task(task, adapter)
            results.append(result)

        passed = sum(1 for r in results if r.passed)
        assert passed >= 3, f"Expected at least 3 tasks to pass, got {passed}"


# ═══════════════════════════════════════════════════════════════════════
# Full pipeline test
# ═══════════════════════════════════════════════════════════════════════


class TestFullPipeline:
    """End-to-end test of the full benchmark pipeline."""

    @pytest.mark.asyncio
    async def test_full_run_with_echo(self) -> None:
        """Run the complete benchmark with EchoAdapter and verify the report."""
        adapter = EchoAdapter()
        config = RunConfig(parallel=True, metadata={"test": "true"})
        runner = BenchmarkRunner(adapter=adapter, config=config)

        report = await runner.run()

        assert report.overall_score >= 0
        assert report.overall_score <= 100
        assert report.elapsed_seconds >= 0
        assert len(report.scores) == 6  # All six dimensions.
        assert report.adapter_name == "EchoAdapter"

        # Every dimension should have at least one task.
        for ds in report.scores:
            assert ds.total > 0, f"Dimension {ds.dimension_name} has no tasks"

        # The overall score with EchoAdapter should be decent.
        assert report.overall_score >= 50, (
            f"Overall score {report.overall_score} is too low for EchoAdapter"
        )

    @pytest.mark.asyncio
    async def test_dimension_filter(self) -> None:
        """Only run a subset of dimensions."""
        adapter = EchoAdapter()
        config = RunConfig(dimensions=["tool_calling", "planning"])
        runner = BenchmarkRunner(adapter=adapter, config=config)
        report = await runner.run()
        assert len(report.scores) == 2
        dim_names = {s.dimension_name for s in report.scores}
        assert dim_names == {"tool_calling", "planning"}

    @pytest.mark.asyncio
    async def test_sequential_run(self) -> None:
        """Sequential mode should produce the same results."""
        adapter = EchoAdapter()
        config = RunConfig(parallel=False)
        runner = BenchmarkRunner(adapter=adapter, config=config)
        report = await runner.run()
        assert len(report.scores) == 6
        assert report.overall_score >= 50

    @pytest.mark.asyncio
    async def test_json_roundtrip(self) -> None:
        """Serialize to JSON and verify it parses back correctly."""
        adapter = EchoAdapter()
        runner = BenchmarkRunner(adapter=adapter)
        report = await runner.run()

        with tempfile.TemporaryDirectory() as tmpdir:
            path = report.save_json(Path(tmpdir) / "test_report.json")
            data = json.loads(path.read_text())

        assert data["overall_score"] == report.overall_score
        assert len(data["dimensions"]) == len(report.scores)
        for dim in data["dimensions"]:
            assert "dimension_name" in dim
            assert "score" in dim
            assert 0 <= dim["score"] <= 100
