"""Entry point inside the evaluator container (mirrors falcon-challenge decoder_demos/sklearn_sample.py)."""

import argparse

from falcon_challenge.config import FalconConfig, FalconTask
from falcon_challenge.evaluator import FalconEvaluator
from neuroshift_decoder import NeuroShiftH1Decoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--evaluation", choices=["local", "remote"], required=True)
    ap.add_argument("--model-path", default="data/decoder.npz")
    ap.add_argument("--phase", choices=["minival", "test"], default="minival")
    ap.add_argument("--batch-size", type=int, default=1)
    a = ap.parse_args()
    cfg = FalconConfig(task=FalconTask.h1)
    dec = NeuroShiftH1Decoder(cfg, a.model_path, a.batch_size)
    FalconEvaluator(eval_remote=a.evaluation == "remote", split="h1").evaluate(dec, phase=a.phase)


if __name__ == "__main__":
    main()
