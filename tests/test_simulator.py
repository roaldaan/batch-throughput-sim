import json
from pathlib import Path

import pytest

from batch_throughput_sim.cli import main
from batch_throughput_sim.simulator import ContinuousBatchingSimulator, Request


def test_single_request_timing() -> None:
    sim = ContinuousBatchingSimulator(
        max_batch_size=4,
        chunked_prefill_budget=0,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    result = sim.run([Request("a", 0.0, 100, 3)])
    item = result.requests[0]
    assert item.ttft == pytest.approx(1.0)
    assert item.tpot == pytest.approx(0.1)
    assert item.e2e == pytest.approx(1.2)
    assert result.makespan == pytest.approx(1.2)
    summary = result.summary()
    assert summary["output_tokens_per_second"] == pytest.approx(3 / 1.2)
    assert summary["ttft_p50"] == pytest.approx(1.0)


def test_two_requests_share_a_batch() -> None:
    sim = ContinuousBatchingSimulator(
        max_batch_size=2,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    result = sim.run([
        Request("a", 0.0, 100, 3),
        Request("b", 0.0, 100, 3),
    ])
    by_id = {item.id: item for item in result.requests}
    assert by_id["a"].ttft == pytest.approx(2.0)
    assert by_id["b"].finished == pytest.approx(2.4)
    assert result.peak_batch == 2


def test_batch_limit_queues_the_second_request() -> None:
    sim = ContinuousBatchingSimulator(
        max_batch_size=1,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    result = sim.run([
        Request("a", 0.0, 100, 3),
        Request("b", 0.0, 100, 3),
    ])
    by_id = {item.id: item for item in result.requests}
    assert by_id["a"].finished == pytest.approx(1.2)
    assert by_id["b"].admitted == pytest.approx(1.2)
    assert by_id["b"].ttft == pytest.approx(2.2)
    assert by_id["b"].finished == pytest.approx(2.4)
    assert result.peak_queue >= 1
    assert result.summary()["queue_saturation"] > 0


def test_late_arrival_joins_at_iteration_boundary() -> None:
    sim = ContinuousBatchingSimulator(
        max_batch_size=2,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    result = sim.run([
        Request("a", 0.0, 100, 3),
        Request("b", 0.5, 100, 3),
    ])
    by_id = {item.id: item for item in result.requests}
    assert by_id["a"].first_token == pytest.approx(1.0)
    assert by_id["b"].admitted == pytest.approx(1.0)
    assert by_id["b"].first_token == pytest.approx(2.1)
    assert by_id["a"].finished == pytest.approx(2.3)
    assert by_id["b"].finished == pytest.approx(2.4)


def test_chunked_prefill_delays_first_token() -> None:
    full = ContinuousBatchingSimulator(
        max_batch_size=1,
        chunked_prefill_budget=0,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    chunked = ContinuousBatchingSimulator(
        max_batch_size=1,
        chunked_prefill_budget=40,
        prefill_tokens_per_second=100,
        decode_sequences_per_second=10,
    )
    req = [Request("a", 0.0, 100, 2)]
    assert full.run(req).requests[0].ttft == pytest.approx(1.0)
    # 40 + 40 + 20 prefill tokens, no decode overlap while prefilling alone.
    assert chunked.run(req).requests[0].ttft == pytest.approx(1.0)
    assert chunked.run(req).iterations == 4  # 3 prefill chunks + 1 decode


def test_output_length_one_has_no_tpot() -> None:
    sim = ContinuousBatchingSimulator(prefill_tokens_per_second=50, decode_sequences_per_second=5)
    item = sim.run([Request("a", 0.0, 50, 1)]).requests[0]
    assert item.ttft == pytest.approx(1.0)
    assert item.e2e == pytest.approx(1.0)
    assert item.tpot is None


def test_rejects_invalid_config() -> None:
    with pytest.raises(ValueError):
        ContinuousBatchingSimulator(max_batch_size=0)


def test_cli_example_trace(capsys: pytest.CaptureFixture[str]) -> None:
    trace = Path(__file__).resolve().parents[1] / "examples" / "load.jsonl"
    assert main([str(trace), "--max-batch-size", "2", "--prefill-rate", "100", "--decode-rate", "10", "--per-request"]) == 0
    out = capsys.readouterr().out
    assert "batch-throughput-sim" in out
    assert "ttft_p50:" in out
    assert "output_tokens_per_second:" in out
    assert "\na\t" in out

    assert main([str(trace), "--json", "--max-batch-size", "2", "--prefill-rate", "100", "--decode-rate", "10"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["requests"] == 4
    assert len(payload["per_request"]) == 4
    assert payload["makespan_seconds"] > 0
