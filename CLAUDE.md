# Project context

Portfolio project for applying to startup jobs that involve deploying LLMs to the cloud.
Goal: show serving, reliability, observability, evals and cost awareness on a small budget.
Owner prefers brief answers, no hype, and likes debugging small mistakes himself (learning).

## Stack (current)
- FastAPI app (`app/`), served by uvicorn. `/chat` (streaming + non-streaming), `/health`, `/metrics`.
- API-key auth (`X-API-Key`), in-memory per-key rate limit, Prometheus metrics
  (latency, time-to-first-token, tokens, errors).
- Model backend is any OpenAI-compatible server, set only by env vars
  (`LLM_BASE_URL`, `LLM_CHAT_MODEL`, `LLM_API_KEY`) -- swapping models needs no code change.
- Local: docker-compose with Ollama (`mistral:7b` stand-in, NVIDIA GPU working), Prometheus, Grafana.
  `docker-compose.override.yml` mounts `./app` and runs uvicorn `--reload` for live code changes.
- Tests mock the LLM (no GPU in CI). GitHub Actions: ruff + pytest + docker build.

## Target cloud model
- Mistral-Small-3.2-24B-Instruct-2506 (dense transformer with vision, Apache 2.0, NOT Mamba).
  Serve with vLLM; use /v1/chat/completions (not /v1/responses). Mistral suggests temperature 0.15
  and always setting a system prompt.
- Memory: BF16 ~48 GB (80 GB card or 2 GPUs), FP8 ~24 GB (48 GB card, L40S/H100 for fast FP8),
  4-bit ~14 GB (24 GB card).
- Hosting plan: Modal for the scale-to-zero always-available demo (free Starter credits; L40S);
  RunPod or Vast.ai for hourly benchmarking sessions. Cache weights (e.g. Modal Volume) for cold starts.

## App idea: "Mind Meld" / same-word game between two LLMs
- Both players say a word simultaneously; each turn, both try to say a word linking the previous two;
  no reusing words; goal is to say the same word.
- Prior work: "Word Synchronization Challenge" (Cazalets & Dambre, 2025, arXiv 2502.08312) and an
  ACL 2025 short paper on human-AI adaptation using the same game. Cite in README.
- Why it fits: built-in eval (convergence rate, turns to converge), concurrent requests show vLLM
  batching, needs structured output (one valid unused word -> guided decoding).
- Possible twists: human vs LLM mode, cross-model pairs, show each model's reasoning, leaderboard.
- Open design question: players see only word history, or also a private "why I picked it" note.

## Roadmap
1. Mind Meld game logic + API endpoints (keep state out of memory eventually; reloads reset it).
2. Batch runner + eval metrics.
3. Modal app running vLLM for the 24B model; switch env to `.env.cloud.example`.
4. Benchmarks (BF16 vs FP8 vs 4-bit: speed, cost, convergence) + README with architecture diagram
   and demo video.
5. Later: Redis for rate limiting/state, Terraform or Modal code as infra-as-code, maybe switch to uv.
