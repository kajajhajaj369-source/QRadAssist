# Stage 2: fresh-optimizer fine-tuning

This is a new fine-tuning stage, not an exact resume of the interrupted epoch-2 full-cohort experiment. It initializes from `experiments/pneumonia_recall/full_cohort/best_weighted_full_cohort.pt` (SHA-256 `cca1a599e45f4b37f3c9180fe59c666345a121c9fda0ea039063a6b0f4a8db93`). The original `experiments/full_gpu/best_full_model.pt` and previous weighted candidate are preserved.

The run creates a new Adam optimizer and cosine annealing scheduler, uses learning rate 2e-6, batch size 8, and plans two epochs. Training gradients use only `data/splits/train_manifest.csv`. A deterministic 5% patient-disjoint slice of that training partition is reserved for epoch selection; it is excluded from gradient updates. Positive weights are calculated only on gradient-update patients with the prior square-root capped rule. `data/splits/val_manifest.csv` is reserved for one controlled candidate comparison; `valid.csv` is not used during training or selection.

Every 250 batches the run atomically stores model, optimizer, scheduler, epoch, next batch, the epoch permutation and Python/NumPy/PyTorch/CUDA RNG states in `latest_full_state.pt`, allowing this stage to resume exactly. Best candidate weights and epoch metrics are separate artifacts.

Status at launch: training active; exact checkpoint last saved at epoch 1, batch 1500 of 20435 (next batch 1500). No model result or promotion decision is available yet.
