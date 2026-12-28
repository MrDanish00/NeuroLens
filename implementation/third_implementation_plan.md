GRAD-CAM IMPLEMENTATION PLAN

Goal: after a prediction, show the MRI next to a heatmap overlay of the regions that drove the decision, in a clean, presentable layout on the Streamlit page. No retraining is needed. It works on whatever model file is currently saved.

Step 1: New module modules/gradcam.py

make_gradcam(model, img_array, class_index=None) returns a 2D heatmap in the range 0 to 1, plus the class index used.
Your MobileNetV2 is nested inside your model as one layer, which is the usual place Grad-CAM breaks in Keras 3. The reliable approach:
Find the MobileNetV2 layer in the model (the layer whose name starts with "mobilenetv2").
Build a feature extractor from that layer's input to its out_relu layer, which is the last convolutional feature map (7x7x1280).
Run the forward pass manually inside tf.GradientTape: apply any layers before the backbone (the Rescaling layer), then the feature extractor, call tape.watch on the feature map, then apply the remaining head layers (pooling, dropout, dense) in order with training=False.
Take the gradient of the chosen class score with respect to the feature map, average it over the spatial dimensions to get channel weights, multiply the weights into the feature map, sum over channels, apply ReLU, and normalize to 0 to 1.
Use the pre-softmax score if possible; if the model ends with softmax, the post-softmax score still works for a student project.
Default to the predicted class, but let the caller pass any class index so the user can see the heatmap for the second-most-likely class too.
Add overlay_heatmap(original_image, heatmap, alpha=0.4): resize the heatmap to the image size with OpenCV, apply the JET or INFERNO colormap, convert BGR to RGB, and blend with the original. Return a uint8 RGB image.
Include docstrings and a short comment block explaining the method, citing Selvaraju et al. 2017 in REFERENCES.md.
Wrap everything in try/except so a Grad-CAM failure never breaks classification; the page just hides the heatmap and shows a small note.

Step 2: Wire it into pages/1_MRI_Classifier.py

After the prediction runs, compute the heatmap using the same preprocessed array that went to the model, and store the heatmap and overlay in the per-scan entry in st.session_state.mri_scans. That way switching between scans doesn't recompute anything.
Use @st.cache_resource for model loading if it isn't already cached, so Grad-CAM doesn't reload the model.

Step 3: Layout so it looks good

Three columns in a result card: Original MRI, Grad-CAM overlay, and heatmap alone. Each with a small caption underneath.
A toggle or slider in the sidebar or above the images: "Heatmap opacity" from 0.2 to 0.8 (default 0.4). Because the overlay is cheap to recompute from the stored heatmap, the slider updates instantly.
A selectbox "Explain class:" with the four classes (default is the predicted one), so the user can see what evidence supported each class.
A color legend under the overlay: a thin gradient bar labeled "Lower influence" to "Higher influence".
Keep the existing probability bars and confidence text. Put the heatmap section directly below the prediction, inside an st.expander or a clearly titled section: "Where did the model look?".
A short interpretation note below it: "Warm colors mark regions that most increased the score for the selected class. A heatmap shows model attention, not a diagnosis. If the highlighted area is outside the brain or on image borders or text, the prediction should not be trusted."
Keep the disclaimer visible. Use the same dark/light theme colors the app already uses; don't hard-code backgrounds.

Step 4: Optional polish (only if time)

Contour mode: draw an outline around the top 20% most influential region instead of a full color wash. Cleaner for slides.
A "Download result" button that saves the side-by-side image (original, overlay, prediction text) as PNG.
A confidence-aware caption: if confidence is under 60%, show "Low confidence: heatmap may be diffuse."

Step 5: Tests (tests/test_gradcam.py)

Heatmap shape is 2D and values lie in 0 to 1.
Overlay output has the same height and width as the input image and dtype uint8.
A tiny model built in the test (no trained file needed) runs through make_gradcam without error. Keep this test free of the real model so it runs anywhere.

Step 6: Verification

Run the app and test on four images: one training, one test, and two internet images. Check the heatmap lands on the brain and, for tumor classes, on a plausible region.
Take screenshots for your report. Include at least one case where the heatmap looks wrong, such as your internet Pituitary image that was classified as No Tumor, and discuss it honestly. That's a strong "explainability found a failure" example.

Prompt to send to Anti-Gravity

Implement Grad-CAM for the MRI classifier. Create modules/gradcam.py with make_gradcam(model, img_array, class_index=None) and overlay_heatmap(image, heatmap, alpha). The model has a nested MobileNetV2 backbone, so locate that layer, build a feature extractor ending at out_relu, and run the forward pass manually inside tf.GradientTape through the Rescaling layer, backbone, then the head layers with training=False. Return a 0 to 1 heatmap and blend it with the original using the OpenCV JET colormap. Then update pages/1_MRI_Classifier.py: after prediction, show three columns (Original, Grad-CAM overlay, heatmap only) with captions, a heatmap opacity slider (0.2 to 0.8, default 0.4), an "Explain class" selectbox defaulting to the predicted class, a small color legend, and an interpretation note saying the heatmap shows model attention and not a diagnosis. Store heatmaps in the per-scan session state so switching scans does not recompute. Wrap Grad-CAM in try/except so failures never break classification. Add tests/test_gradcam.py using a tiny synthetic model. Add the Selvaraju et al. 2017 Grad-CAM reference to REFERENCES.md. Do not run training.

Got it — let's stay focused. Order is: Gemini explainer for MRI first, then fine-tuning. Deployment can wait.

**Gemini Explainer for MRI — what it should do**

Take the classification result (predicted class, confidence, full probability distribution) and optionally the Grad-CAM region description, then have Gemini generate a plain-language explanation — similar to what you're planning for Module B's lab reports, but now for the MRI side too. This also ties your two modules together under one shared explanation layer, which is a good thing to say in your presentation.

**What to send Gemini (structured input only, no raw image)**

```json
{
  "predicted_class": "Meningioma",
  "confidence": 59.8,
  "probabilities": {
    "Glioma": 22.6,
    "Meningioma": 59.8,
    "No Tumor": 9.2,
    "Pituitary": 8.4
  },
  "is_uncertain": false
}
```

Sending only this small JSON (not the image) keeps it fast, cheap, and avoids any patient-image privacy concern.

**What you want back**

A short, careful, non-diagnostic explanation: what the predicted category generally means in plain terms, why the confidence is at that level (e.g. "the model also saw some signal for Glioma, which can look similar"), and a reminder to consult a radiologist. Force it to avoid diagnostic language ("you have," "this means you") and always include the disclaimer.

**Implementation plan**

1. `modules/llm_explainer.py` — new module:
   - `explain_mri_result(predicted_class, confidence, probabilities, api_key)` → calls Gemini API (`gemini-2.5-flash`), sends a system-style instruction plus the JSON above, returns plain text.
   - Strict system prompt: no diagnosis, no treatment advice, always mention "consult a radiologist," keep to 3-4 sentences.
   - If no API key is set or the call fails/times out, fall back to a local rule-based template (reuse the pattern from your existing lab report explainer).
2. API key handling: read from `st.secrets["GEMINI_API_KEY"]` or an environment variable, never hard-coded. Add a sidebar field as a fallback for local testing.
3. In `pages/1_MRI_Classifier.py`: add an expander "AI Explanation" below the Grad-CAM section, call `explain_mri_result(...)`, show a small spinner while waiting, and show which mode produced it ("Generated by Gemini" vs "Local explanation" as a small caption).
4. Add a basic retry/timeout (5-8 seconds) so a slow API call doesn't freeze the page.
5. Add `tests/test_llm_explainer.py` testing the fallback path only (no real API key needed in tests).

**Prompt to send your coding agent:**

> Create `modules/llm_explainer.py` with `explain_mri_result(predicted_class, confidence, probabilities, api_key=None)`. If api_key is provided, call the Gemini API (model gemini-2.5-flash) sending a system instruction that forbids diagnostic language, forbids treatment advice, requires mentioning consulting a radiologist, and asks for a 3-4 sentence plain-language explanation of the prediction and confidence. Pass predicted_class, confidence, and the full probabilities dict as structured input. Add an 8-second timeout and catch all exceptions. If no api_key is given or the call fails, fall back to a local rule-based template function in the same file that produces a similar but simpler explanation using string formatting (no external call). In pages/1_MRI_Classifier.py, add an "AI Explanation" expander below the Grad-CAM section that calls this function, reading the API key from st.secrets["GEMINI_API_KEY"] if present, otherwise an optional sidebar text input. Show a small caption indicating whether the explanation was Gemini-generated or local-fallback. Add tests/test_llm_explainer.py testing only the fallback path. Do not run anything, and do not hardcode any API key in code.

Do you already have a Gemini API key, or do you need help getting one from Google AI Studio first?

<!-- NeuroLens AI -->
