# NeuroLens AI — References and Acknowledgements

This document lists all external datasets, libraries, and resources used in the
development of NeuroLens AI.  Academic integrity requires proper attribution.

---

## Datasets

### Brain Tumor MRI Dataset (Primary Training Dataset)

- **Compiled by:** Masoud Nickparvar
- **Kaggle link:** https://www.kaggle.com/datasets/masoudnickparvar/brain-tumor-mri-dataset
- **License:** Community Data License Agreement – Sharing, Version 1.0
- **Original sources:**

  1. **Figshare / Cheng et al. (2015)**
     - Cheng, J. (2015). Brain tumor dataset. figshare.
     - https://figshare.com/articles/dataset/brain_tumor_dataset/1512427
     - Classes: Meningioma, Glioma, Pituitary

  2. **SARTAJ Dataset**
     - Bhuvaji, S. et al. (2020). Brain Tumor Classification (MRI).
     - https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
     - License: CC BY 4.0

  3. **Br35H — Brain Tumor Detection 2020**
     - Hamada, A. (2020). Br35H :: Brain Tumor Detection 2020.
     - https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection
     - License: CC BY-NC-SA 4.0

---

## Python Libraries

| Library | Version Used | Purpose | Link |
|---|---|---|---|
| TensorFlow | ≥ 2.13 | Deep learning framework | https://www.tensorflow.org |
| Keras | (bundled with TF) | Model building API | https://keras.io |
| Scikit-learn | ≥ 1.3 | Metrics, data splitting | https://scikit-learn.org |
| OpenCV | ≥ 4.8 | Image reading and preprocessing | https://opencv.org |
| Pillow | ≥ 10.0 | Image I/O | https://pillow.readthedocs.io |
| NumPy | ≥ 1.24 | Numerical operations | https://numpy.org |
| Pandas | ≥ 2.0 | Data manipulation | https://pandas.pydata.org |
| Matplotlib | ≥ 3.7 | Training curve visualisation | https://matplotlib.org |
| Seaborn | ≥ 0.12 | Confusion matrix heatmap | https://seaborn.pydata.org |
| Streamlit | ≥ 1.28 | Web interface | https://streamlit.io |
| pytesseract | ≥ 0.3.10 | Tesseract Python wrapper | https://github.com/madmaze/pytesseract |
| pdf2image | ≥ 1.16 | PDF to image conversion | https://github.com/Belval/pdf2image |
| pytest | ≥ 7.4 | Unit testing | https://pytest.org |

---

## External Tools

| Tool | Purpose | Link |
|---|---|---|
| Tesseract OCR 5.x | Optical character recognition | https://github.com/tesseract-ocr/tesseract |
| Poppler | PDF rendering for pdf2image | https://poppler.freedesktop.org |

---

## Academic References

1. Cheng, J., Huang, W., Cao, S., Yang, R., Yang, W., Yun, Z., Wang, Z., & Feng, Q. (2015).
   Enhanced performance of brain tumor classification via tumor region augmentation and partition.
   *PLOS ONE*, 10(10), e0140381.

2. LeCun, Y., Bengio, Y., & Hinton, G. (2015).
   Deep learning. *Nature*, 521, 436–444.

3. Simonyan, K., & Zisserman, A. (2015).
   Very deep convolutional networks for large-scale image recognition.
   *ICLR 2015*. (Architecture influence on design decisions.)

4. Ioffe, S., & Szegedy, C. (2015).
   Batch normalization: Accelerating deep network training by reducing internal covariate shift.
   *ICML 2015*.

5. Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & Salakhutdinov, R. (2014).
   Dropout: A simple way to prevent neural networks from overfitting.
   *Journal of Machine Learning Research*, 15(1), 1929–1958.

6. Lin, M., Chen, Q., & Yan, S. (2014).
   Network in network. *ICLR 2014*. (Global Average Pooling reference.)

7. Smith, R. (2007).
   An overview of the Tesseract OCR engine.
   *Ninth International Conference on Document Analysis and Recognition (ICDAR 2007)*.

8. Harrison's Principles of Internal Medicine, 20th Edition.
   McGraw-Hill Education. (Reference for clinical laboratory reference intervals.)

9. Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017).
   Grad-CAM: Visual explanations from deep networks via gradient-based localization.
   *IEEE International Conference on Computer Vision (ICCV 2017)*, 618–626.

---

## Notes on Originality

- This project was developed independently for a university Machine Learning course.
- Code architecture, processing logic, and user interface are original implementations.
- Established open-source libraries are used where appropriate and are acknowledged above.
- The dataset is publicly available and properly attributed.
- No patient data was used or collected.

<!-- NeuroLens AI -->
