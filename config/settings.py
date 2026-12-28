
import os

                                                                     
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET_DIR = os.path.join(PROJECT_ROOT, "data", "Data_Clean")

                                     
MRI_IMAGE_SIZE = (224, 224)

                                                                     
MRI_CHANNELS = 3

                                                    
MRI_CLASSES = ["Glioma", "Meningioma", "No Tumor", "Pituitary"]

                                                                         
MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "neurolens_mri_model_finetuned.keras")

                               
MRI_ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "bmp", "tiff"]
REPORT_ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png", "pdf"]

                                   
TESSERACT_PSM = 6

                                                             
TRAIN_BATCH_SIZE = 32
TRAIN_EPOCHS = 15                                                         
TRAIN_LEARNING_RATE = 1e-4
TRAIN_VALIDATION_SPLIT = 0.15                                                  
TRAIN_TEST_SPLIT = 0.15                                                        
RANDOM_SEED = 42                                            

                      
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
RESULTS_TRAINING_DIR = os.path.join(RESULTS_DIR, "training")
RESULTS_TESTING_DIR = os.path.join(RESULTS_DIR, "testing")
CONFUSION_MATRIX_PATH = os.path.join(RESULTS_TESTING_DIR, "confusion_matrix.png")
TRAINING_CURVES_PATH = os.path.join(RESULTS_TRAINING_DIR, "training_curves.png")
METRICS_PATH = os.path.join(RESULTS_TESTING_DIR, "evaluation_metrics.json")

         
LOG_LEVEL = "INFO"
