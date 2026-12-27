"""Discrete-event simulation of continuous-batching LLM serving."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable


@dataclass(frozen=True)
class Request:
    id: str
    arrival: float
    prompt_tokens: int
    output_tokens: int


@dataclass
class RequestResult:
    id: str
    arrival: float
    prompt_tokens: int
    output_tokens: int
    admitted: float
    first_token: float
    finished: float

    @property
    def ttft(self) -> float:
        return self.first_token - self.arrival

    @property
    def e2e(self) -> float:
        return self.finished - self.arrival

    @property
    def tpot(self) -> float | None:
        if self.output_tokens <= 1:
            return None
        return (self.finished - self.first_token) / (self.output_tokens - 1)

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "arrival": self.arrival,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "admitted": self.admitted,
            "first_token": self.first_token,
            "finished": self.finished,
            "ttft": self.ttft,
            "tpot": self.tpot,
            "e2e": self.e2e,
        }


@dataclass
class _Seq:
    req: Request
    admitted: float
    prefill_done: int = 0
    decoded: int = 0
    first_token: float | None = None
    finished: float | None = None
    prefill_complete: bool = False


@dataclass
class SimulationResult:
    requests: list[RequestResult]
    makespan: float
    iterations: int
    peak_queue: int
    peak_batch: int
    saturated_time: float
    busy_time: float
    output_tokens: int
    prompt_tokens: int
    config: dict = field(default_factory=dict)

    def percentile(self, values: list[float], p: float) -> float | None:
        if not values:
            return None
        ordered = sorted(values)
        if len(ordered) == 1:
            return ordered[0]
        rank = (p / 100.0) * (len(ordered) - 1)
        low = int(rank)
        high = min(low + 1, len(ordered) - 1)
        frac = rank - low
        return ordered[low] * (1.0 - frac) + ordered[high] * frac

    def summary(self) -> dict:
        ttfts = [r.ttft for r in self.requests]
        e2es = [r.e2e for r in self.requests]
        tpots = [r.tpot for r in self.requests if r.tpot is not None]
        horizon = self.makespan
        return {
            "requests": len(self.requests),
            "iterations": self.iterations,
            "makespan_seconds": horizon,
            "prompt_tokens": self.prompt_tokens,
            "output_tokens": self.output_tokens,
            "output_tokens_per_second": (self.output_tokens / horizon) if horizon > 0 else 0.0,
            "total_tokens_per_second": ((self.prompt_tokens + self.output_tokens) / horizon) if horizon > 0 else 0.0,
            "ttft_p50": self.percentile(ttfts, 50),
            "ttft_p95": self.percentile(ttfts, 95),
            "tpot_p50": self.percentile(tpots, 50),
            "tpot_p95": self.percentile(tpots, 95),
            "e2e_p50": self.percentile(e2es, 50),
            "e2e_p95": self.percentile(e2es, 95),
            "peak_queue": self.peak_queue,
            "peak_batch": self.peak_batch,
            "queue_saturation": (self.saturated_time / horizon) if horizon > 0 else 0.0,
            "config": self.config,
        }


class ContinuousBatchingSimulator:
    """Simulate iteration-level continuous batching.

    At each iteration boundary the scheduler admits waiting requests, FIFO,
    until the running batch reaches max_batch_size. Prefill work is then
    assigned in admission order, limited by chunked_prefill_budget tokens
    when that budget is positive. A non-positive budget means every remaining
    prefill token of the scheduled sequences is processed in the same
    iteration, still in admission order, with no token cap.

    The first output token is produced when a request finishes prefill, at
    the end of that iteration. Later tokens are produced by decode steps.
    A sequence already in the decode phase at the start of an iteration
    emits one token during that iteration.

    Iteration time is prefill_tokens / prefill_tokens_per_second plus
    decode_sequences / decode_sequences_per_second. Arrivals that occur
    during an iteration are considered only at the next boundary.
    """

    def __init__(
        self,
        max_batch_size: int = 8,
        chunked_prefill_budget: int = 0,
        prefill_tokens_per_second: float = 2000.0,
        decode_sequences_per_second: float = 40.0,
    ) -> None:
        if max_batch_size < 1:
            raise ValueError("max_batch_size must be >= 1")
        if chunked_prefill_budget < 0:
            raise ValueError("chunked_prefill_budget must be >= 0")
        if prefill_tokens_per_second <= 0 or decode_sequences_per_second <= 0:
            raise ValueError("prefill and decode rates must be positive")
        self.max_batch_size = max_batch_size
        self.chunked_prefill_budget = chunked_prefill_budget
        self.prefill_tokens_per_second = prefill_tokens_per_second
        self.decode_sequences_per_second = decode_sequences_per_second

    def run(self, requests: Iterable[Request]) -> SimulationResult:
        pending = sorted(requests, key=lambda r: (r.arrival, r.id))
        for req in pending:
            if req.prompt_tokens < 0 or req.output_tokens < 1 or req.arrival < 0:
                raise ValueError("requests need arrival >= 0, prompt_tokens >= 0, and output_tokens >= 1")

        waiting: list[_Seq] = []
        running: list[_Seq] = []
        done: list[RequestResult] = []
        next_arrival = 0
        time = 0.0
        iterations = 0
        peak_queue = 0
        peak_batch = 0
        saturated_time = 0.0
        busy_time = 0.0
        guard = 0

        def absorb(now: float) -> None:
            nonlocal next_arrival
            while next_arrival < len(pending) and pending[next_arrival].arrival <= now + 1e-12:
                req = pending[next_arrival]
                waiting.append(_Seq(req=req, admitted=-1.0))
                next_arrival += 1

        def admit(now: float) -> None:
            while waiting and len(running) < self.max_batch_size:
                seq = waiting.pop(0)
                seq.admitted = now
                if seq.req.prompt_tokens == 0:
                    seq.prefill_complete = True
                    seq.decoded = 1
                    seq.first_token = now
                    if seq.req.output_tokens == 1:
                        seq.finished = now
                        done.append(_result(seq))
                        continue
                running.append(seq)

        while len(done) < len(pending):
            guard += 1
            if guard > 1_000_000:
                raise RuntimeError("simulation exceeded iteration guard")
            absorb(time)
            admit(time)
            peak_queue = max(peak_queue, len(waiting))
            peak_batch = max(peak_batch, len(running))

            if not running:
                if next_arrival < len(pending):
                    time = max(time, pending[next_arrival].arrival)
                    continue
                if waiting:
                    raise RuntimeError("waiting requests could not be admitted")
                break

            prefillers = [s for s in running if not s.prefill_complete]
            decoders = [s for s in running if s.prefill_complete and s.decoded < s.req.output_tokens]
            budget = self.chunked_prefill_budget if self.chunked_prefill_budget > 0 else None
            prefill_tokens = 0
            newly_done_prefill: list[_Seq] = []
            for seq in prefillers:
                remaining = seq.req.prompt_tokens - seq.prefill_done
                if remaining <= 0:
                    continue
                if budget is None:
                    take = remaining
                else:
                    if budget <= 0:
                        break
                    take = min(remaining, budget)
                    budget -= take
                seq.prefill_done += take
                prefill_tokens += take
                if seq.prefill_done >= seq.req.prompt_tokens:
                    newly_done_prefill.append(seq)

            decode_count = len(decoders)
            if prefill_tokens == 0 and decode_count == 0:
                raise RuntimeError("scheduler made no progress")

            duration = (
                prefill_tokens / self.prefill_tokens_per_second
                + decode_count / self.decode_sequences_per_second
            )
            if len(running) >= self.max_batch_size and waiting:
                saturated_time += duration
            busy_time += duration
            time += duration
            iterations += 1

            for seq in newly_done_prefill:
                seq.prefill_complete = True
                seq.decoded = 1
                seq.first_token = time
                if seq.req.output_tokens == 1:
                    seq.finished = time

            for seq in decoders:
                seq.decoded += 1
                if seq.decoded >= seq.req.output_tokens:
                    seq.finished = time

            still: list[_Seq] = []
            for seq in running:
                if seq.finished is not None:
                    done.append(_result(seq))
                else:
                    still.append(seq)
            running = still
            peak_queue = max(peak_queue, len(waiting))

        done.sort(key=lambda r: (r.arrival, r.id))
        makespan = max((r.finished for r in done), default=0.0)
        return SimulationResult(
            requests=done,
            makespan=makespan,
            iterations=iterations,
            peak_queue=peak_queue,
            peak_batch=peak_batch,
            saturated_time=saturated_time,
            busy_time=busy_time,
            output_tokens=sum(r.output_tokens for r in done),
            prompt_tokens=sum(r.prompt_tokens for r in done),
            config={
                "max_batch_size": self.max_batch_size,
                "chunked_prefill_budget": self.chunked_prefill_budget,
                "prefill_tokens_per_second": self.prefill_tokens_per_second,
                "decode_sequences_per_second": self.decode_sequences_per_second,
            },
        )


def _result(seq: _Seq) -> RequestResult:
    assert seq.first_token is not None and seq.finished is not None
    return RequestResult(
        id=seq.req.id,
        arrival=seq.req.arrival,
        prompt_tokens=seq.req.prompt_tokens,
        output_tokens=seq.req.output_tokens,
        admitted=seq.admitted,
        first_token=seq.first_token,
        finished=seq.finished,
    )
