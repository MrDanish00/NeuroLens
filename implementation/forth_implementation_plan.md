FINE-TUNING IMPLEMENTATION PLAN

Goal: unfreeze the top layers of the MobileNetV2 backbone and retrain at a low learning rate so the model learns actual MRI features instead of relying only on frozen ImageNet weights, improving Glioma/Meningioma recall without risking your current working model.

**Step 1: Protect the current model first**

Before anything else, back it up:
```bash
Copy-Item models\neurolens_mri_model.keras models\neurolens_mri_model_backup.keras
```
Do this before running anything. If fine-tuning goes wrong or produces worse results, your current app keeps working from the backup.

**Step 2: Modify `build_cnn_model()` / training script to support fine-tuning**

- Load the existing frozen model (or rebuild the architecture and load weights), then unfreeze the top N layers of the MobileNetV2 backbone. A common and safe choice: unfreeze the last 30-40 layers, counting from the end of the backbone, leaving the earlier layers (which learn generic edges/textures) frozen.
- **Critical detail:** keep all `BatchNormalization` layers inside the unfrozen portion in inference mode (`layer.trainable = False` specifically for BatchNorm layers, even inside the unfrozen range). This is the single most common bug in fine-tuning MobileNetV2 — if BatchNorm layers update during fine-tuning with small batch sizes, training destabilizes badly. The agent should loop through the unfrozen layers and explicitly keep any `BatchNormalization` instance frozen.
- Recompile the model after changing `trainable` flags (`trainable` changes only take effect after `model.compile()` is called again).
- Use a much lower learning rate than the original training: `5e-5` (half or a third of your original `1e-4`). This prevents the pretrained weights from being wrecked by large gradient steps.

**Step 3: Training configuration for the fine-tuning run**

- Max epochs: 10-12 (fine-tuning converges faster than training from scratch since the backbone already has useful features).
- `EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)` — shorter patience than before since epochs are slower.
- `ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2)`.
- Keep the same augmentation settings you already have (flip, ±5% rotation/zoom, contrast) — no need to change these for fine-tuning.
- **Save to a different filename**, not the original: `models/neurolens_mri_model_finetuned.keras`. This is mandatory — never let the fine-tuning script overwrite the working model file.
- Also save new training curves separately: `results/training/training_curves_finetuned.png`, so you don't lose the original ones for comparison.

**Step 4: Add a CLI flag to control this, so you don't need two separate scripts**

Add an argument like `--finetune` to `train_model.py`:
```bash
.\.venv\Scripts\python.exe training/train_model.py --finetune
```
When this flag is passed: load the existing saved model as a starting point (not rebuild from scratch), unfreeze top layers as above, use the lower learning rate, and save to the `_finetuned` filename. Without the flag, behavior stays exactly as before (trains from scratch with frozen backbone) — this protects your existing working pipeline.

**Step 5: Evaluation script must support testing the new model separately**

Add the same kind of flag to `evaluate_model.py`:
```bash
.\.venv\Scripts\python.exe training/evaluate_model.py --model_path models/neurolens_mri_model_finetuned.keras
```
Save its output to a separate file: `results/testing/evaluation_metrics_finetuned.json` and `results/testing/confusion_matrix_finetuned.png`, so you can directly compare old vs new side by side without overwriting the original results you already have documented.

**Step 6: Decision rule for which model to actually use in the app**

Only switch `pages/1_MRI_Classifier.py` and `modules/mri_classifier.py` to load the finetuned file if **both**:
- overall test accuracy improves by at least ~3 percentage points, AND
- Glioma and Meningioma recall both improve (not just overall accuracy, since overall accuracy can hide a worse confusion pattern)

If it doesn't meet this bar, keep the current model in production and simply report the fine-tuning experiment and its result in your report as a tested-but-not-adopted approach — that's still a legitimate, reportable finding, not a failure to hide.

**Step 7: If you use the finetuned model, these also need to be re-verified**

- Grad-CAM: re-run `make_gradcam` on a few sample images with the new model — if the backbone's layer names changed in any way, the backbone-finding logic in `gradcam.py` may need its layer name check adjusted (should still match `mobilenetv2` but check this is still true after reloading).
- Calibration (temperature scaling) must be **redone from scratch** on the new model's logits — temperature is model-specific. Don't reuse the old T value.

**Step 8: Time safety net**

Given your CPU timing earlier (90-600 seconds/epoch when image size was 224x224 with MobileNetV2), estimate **10 epochs x ~5-10 minutes each = roughly 1-2 hours**, possibly more if early epochs are slower. Start this running in the background while you work on documentation, the presentation, or testing the Gemini explainer, rather than waiting idle.

**Prompt to send your coding agent:**

> Add fine-tuning support to train_model.py via a --finetune CLI flag. When set: load the existing saved model from models/neurolens_mri_model.keras as the starting point instead of rebuilding from scratch. Locate the nested MobileNetV2 backbone layer and unfreeze its last 35 layers, but explicitly keep any BatchNormalization layer within that unfrozen range set to trainable=False regardless of position. Recompile the model after changing trainable flags using Adam with learning_rate=5e-5, same loss and metrics as before. Train for up to 12 epochs with EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True) and ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2). Keep existing augmentation unchanged. Save the result to models/neurolens_mri_model_finetuned.keras (never overwrite the original file) and save training curves to results/training/training_curves_finetuned.png. Without the --finetune flag, behavior must stay exactly as it currently is. Also add a --model_path CLI argument to evaluate_model.py so it can evaluate any given model file, saving its output to results/testing/evaluation_metrics_finetuned.json and results/testing/confusion_matrix_finetuned.png when a non-default path is given, without overwriting the existing default evaluation outputs. Do not run anything — I will run the commands myself.

**Before you run it**, make sure you've backed up the current model file as described in Step 1. Then run:
```bash
.\.venv\Scripts\python.exe training/train_model.py --finetune
```

Let it run in the background and keep working on other things. Come back when it finishes or hits early stopping, and share the epoch logs — I'll tell you whether it's worth switching to.

Confirm the same data split was used in both runs (ask the agent directly — this is the one thing that could undermine the comparison, so don't skip it).
Get the confusion matrix numbers (the raw grid, like you shared for the original model) so we can see exactly where the remaining Glioma→Meningioma errors are landing.
Switch the app to this model and re-verify Grad-CAM, if not already done.
Recalibrate temperature scaling fresh on this model.

<!-- NeuroLens AI -->
