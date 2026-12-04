# NeuroShift FALCON H1 submission image. PREPARED, NOT BUILT OR SUBMITTED.
# Build from the repository root after approval:
#   docker build -t neuroshift_h1 -f submission/falcon/Dockerfile .
FROM pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel
RUN /bin/bash -c "python3 -m pip install falcon_challenge --upgrade"
ENV PREDICTION_PATH "/submission/submission.csv"
ENV PREDICTION_PATH_LOCAL "/tmp/submission.pkl"
ENV GT_PATH "/tmp/ground_truth.pkl"
ENV EVALUATION_LOC remote
# Frozen decoder from the reserved evaluation (trained on held-in S0-S5 only)
ADD ./results/final/20261204T192257Z_h1_final/decoder.npz data/decoder.npz
ADD ./submission/falcon/neuroshift_decoder.py neuroshift_decoder.py
ADD ./submission/falcon/decode.py decode.py
ENV PHASE "minival"
ENV BATCH_SIZE 1
ENV EVAL_DATA_PATH "/dataset/evaluation_data"
CMD ["/bin/bash", "-c", "python decode.py --evaluation $EVALUATION_LOC --model-path data/decoder.npz --phase $PHASE --batch-size $BATCH_SIZE"]
