# FALCON H1 blind evaluation: prepared, not submitted

Submitting to EvalAI is an external action and needs the author's explicit approval (`docs/PHASE3_8_PROTOCOL.md`).

Contents: `neuroshift_decoder.py` (FALCON `BCIDecoder` implementation of the frozen decoder + ungated running normalisation), `decode.py` (entry point), `Dockerfile`.

Steps after approval:
1. `docker build -t neuroshift_h1 -f submission/falcon/Dockerfile .` and run the local minival check (`bash test_docker_local.sh --docker-name neuroshift_h1` from the falcon-challenge repo).
2. `evalai push neuroshift_h1:latest --phase few-shot-test-2319 --private` (phase name from the EvalAI submission tab).
3. Record the returned scores verbatim in `results/external/`, with the image digest and commit.

Only the static decoder and U are submitted: those are the methods the reserved evaluation supports. The decoder weights are the frozen ones from `results/final/20261204T192257Z_h1_final/decoder.npz`.
