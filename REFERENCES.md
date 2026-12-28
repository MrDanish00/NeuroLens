# NeuroLens AI — References and Acknowledgements

This document lists all external datasets, libraries, and resources used in the
development of NeuroLens AI.  Academic integrity requires proper attribution.

---

## Datasets

### Brain MRI Classification Datasets (`data/Data_Clean/`, `7,515` unique images)

| Dataset | Source / Author | Classes / Categories |
|---|---|---|
| **Brain Tumor MRI Dataset** (Figshare / Cheng et al., 2015; SARTAJ; Br35H) | Masoud Nickparvar (Kaggle), Cheng (2015), Bhuvaji et al. (2020), Hamada (2020) | Glioma, Meningioma, No Tumor, Pituitary |
| **BRISC 2025** (`brisc2025/classification_task`) | Public Benchmark | Glioma, Meningioma, No Tumor, Pituitary |
| **Epic and CSCR Hospital Dataset** | Clinical Hospital Scans | Glioma, Meningioma, No Tumor, Pituitary |
| **Brain Cancer MRI Dataset** | Public Dataset | Glioma, Healthy (No Tumor), Meningioma, Pituitary Macroadenoma |
| **Brain_Dataset (4-Client Federated Split)** | Public Dataset | Glioma, Meningioma, No Tumor, Pituitary |
| **Brain_Tumor_MRI_Dataset_Final** | Public Dataset | Glioma, Meningioma, No Tumor, Pituitary |

### NeuroLens MRI Guard Datasets (`data/Data_Guard/`, `12,775` unique images)

| Dataset | Role | Classes / Categories |
|---|---|---|
| **Merged Brain MRI (`data/Data_Clean/`)** | Positive Class (`1 = Brain MRI`, `7,276` images) | Glioma, Meningioma, No Tumor, Pituitary |
| **Intel Image Classification Dataset** | Negative Class (`0 = Not Brain MRI`, `5,500` sampled) | Buildings, Forest, Glacier, Mountain, Sea, Street |
| **Generalized Medical Image Modality Dataset** | Negative Class (`0 = Not Brain MRI`, `1,500` sampled) | CT, X-ray, Ultrasound (`MRI` folder excluded) |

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
   *PLOS ONE*, 10(10), e0140381. https://doi.org/10.1371/journal.pone.0140381

---

## Notes on Originality

- This project was developed independently for a university Machine Learning course.
- Code architecture, processing logic, and user interface are original implementations.
- Established open-source libraries are used where appropriate and are acknowledged above.
- The dataset is publicly available and properly attributed.
- No patient data was used or collected.
