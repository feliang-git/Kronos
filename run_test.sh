#!/bin/bash
cd finetune

TORCHRUN="torchrun"

echo "Running with TE=False..."
sed -i 's/self.use_transformer_engine = True/self.use_transformer_engine = False/' config.py
$TORCHRUN --standalone --nproc_per_node=1 /workspace/Kronos-forked/finetune/train_predictor.py > /workspace/logs/run_te_false.log 2>&1

echo "Running with TE=True..."
sed -i 's/self.use_transformer_engine = False/self.use_transformer_engine = True/' config.py
$TORCHRUN --standalone --nproc_per_node=1 /workspace/Kronos-forked/finetune/train_predictor.py > /workspace/logs/run_te_true.log 2>&1

echo "Done."
