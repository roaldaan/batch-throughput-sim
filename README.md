# batch-throughput-sim

Zero-dependency Python discrete-event simulator for continuous-batching LLM serving: TTFT, TPOT, queue saturation, and tokens/sec under load.

## What it models

The simulator advances in scheduler iterations, which is how continuous batching admits new requests while others are decoding.

- Requests arrive with an arrival time, a prompt length, and an output length.
- At each iteration boundary, waiting requests are admitted FIFO until the running batch reaches \`--max-batch-size\`.
- Prefill tokens are assigned in admission order. \`--chunked-prefill-budget\` caps how many prefill tokens one iteration may process. A budget of 0 means no cap.
- The first output token is produced when prefill finishes. Each later token is one decode step.
- A sequence that was already decoding at the start of an iteration emits one token in that iteration.
- Iteration time is \`prefill_tokens / prefill_rate + decode_sequences / decode_rate\`.
- Arrivals during an iteration are noticed at the next boundary.

Reported metrics:

- TTFT: first-token time minus arrival, including queueing.
- TPOT: \`(finished - first_token) / (output_tokens - 1)\`, omitted when a request emits only one token.
- End-to-end latency: finish time minus arrival.
- p50 and p95 use linear interpolation on the sorted samples.
- Output tokens/sec and total tokens/sec over the makespan.
- Peak queue length, peak batch size, and queue saturation: the fraction of busy time when the batch is full and at least one request is waiting.

This is a scheduling model, not a GPU benchmark. The rates are inputs you choose. It does not report measured model scores.

## Install

\`\`\`bash
git clone https://github.com/roaldaan/batch-throughput-sim.git
cd batch-throughput-sim
python -m pip install .
\`\`\`

## Usage

Each JSONL line is one request:

\`\`\`json
{"id": "a", "arrival": 0.0, "prompt_tokens": 100, "output_tokens": 3}
\`\`\`

\`\`\`bash
batch-throughput-sim examples/load.jsonl --max-batch-size 2 --prefill-rate 100 --decode-rate 10 --per-request
batch-throughput-sim examples/load.jsonl --chunked-prefill-budget 64 --json
\`\`\`

## Example output

\`examples/load.jsonl\` is a tiny self-contained example trace, not a production workload. Running the command above printed:

\`\`\`text
batch-throughput-sim
requests: 4
iterations: 7
makespan_seconds: 4.000000
prompt_tokens: 320
output_tokens: 12
output_tokens_per_second: 3.000000
total_tokens_per_second: 83.000000
ttft_p50: 2.200000
ttft_p95: 3.080000
tpot_p50: 0.200000
tpot_p95: 0.200000
e2e_p50: 2.500000
e2e_p95: 3.450000
peak_queue: 2
peak_batch: 2
queue_saturation: 0.100000

id	arrival	prompt	output	ttft	tpot	e2e
a	0.0000	100	3	2.000000	0.200000	2.400000
b	0.0000	100	3	2.000000	0.200000	2.400000
c	0.4000	40	4	3.200000	0.133333	3.600000
d	1.2000	80	2	2.400000	0.200000	2.600000
\`\`\`

## Library

\`\`\`python
from batch_throughput_sim import ContinuousBatchingSimulator, Request

sim = ContinuousBatchingSimulator(
    max_batch_size=2,
    chunked_prefill_budget=0,
    prefill_tokens_per_second=100,
    decode_sequences_per_second=10,
)
result = sim.run([
    Request("a", 0.0, 100, 3),
    Request("b", 0.4, 40, 4),
])
print(result.summary()["ttft_p95"], result.summary()["output_tokens_per_second"])
\`\`\`

## Tests

\`\`\`bash
python -m pip install pytest
python -m pytest -q
\`\`\`

## License

MIT
