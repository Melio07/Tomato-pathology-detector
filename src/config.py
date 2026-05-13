from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
OUTPUTS_DIR = BASE_DIR / "outputs"

PROJECT_TITLE = "Tomato Leaf Pathology Detector"
PROJECT_SUBTITLE = "Development of a Deep Learning Model for Real-Time Detection of Leaf Pathologies in Tomatoes"
STUDENT_NAME = "Itepu Godspower Ekhagbai"
MATRIC_NUMBER = "22/SCI/083"
DEPARTMENT = "Department of Computer Science"
FACULTY = "Faculty of Science"
UNIVERSITY = "Afe Babalola University"
SUPERVISOR_NAME = "Mr Adisa O. Oluwaseun"
SESSION = "2025/2026"

DEFAULT_CLASSES = [
    "Bacterial Spot",
    "Early Blight",
    "Healthy",
    "Late Blight",
    "Leaf Mold",
    "Mosaic Virus",
    "Septoria Leaf Spot",
    "Spider Mites",
    "Target Spot",
    "Yellow Leaf Curl Virus",
]

RAW_TO_DISPLAY_CLASS_NAMES = {
    "Tomato___Bacterial_spot": "Bacterial Spot",
    "Tomato__Bacterial_spot": "Bacterial Spot",
    "Tomato_Bacterial_spot": "Bacterial Spot",
    "Tomato___Early_blight": "Early Blight",
    "Tomato__Early_blight": "Early Blight",
    "Tomato_Early_blight": "Early Blight",
    "Tomato___healthy": "Healthy",
    "Tomato__healthy": "Healthy",
    "Tomato_healthy": "Healthy",
    "Tomato___Late_blight": "Late Blight",
    "Tomato__Late_blight": "Late Blight",
    "Tomato_Late_blight": "Late Blight",
    "Tomato___Leaf_Mold": "Leaf Mold",
    "Tomato__Leaf_Mold": "Leaf Mold",
    "Tomato_Leaf_Mold": "Leaf Mold",
    "Tomato___Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato__Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato_Septoria_leaf_spot": "Septoria Leaf Spot",
    "Tomato___Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato__Spider_mites Two-spotted_spider_mite": "Spider Mites",
    "Tomato_Spider_mites_Two_spotted_spider_mite": "Spider Mites",
    "Tomato___Target_Spot": "Target Spot",
    "Tomato__Target_Spot": "Target Spot",
    "Tomato___Tomato_mosaic_virus": "Mosaic Virus",
    "Tomato__Tomato_mosaic_virus": "Mosaic Virus",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": "Yellow Leaf Curl Virus",
    "Tomato__Tomato_Yellow_Leaf_Curl_Virus": "Yellow Leaf Curl Virus",
    "Tomato__Tomato_YellowLeaf__Curl_Virus": "Yellow Leaf Curl Virus",
}

IMAGE_SIZE = 224
SEQUENCE_LENGTH = 8

DISEASE_DETAILS = {
    "Bacterial Spot": {
        "display_name": "Tomato Bacterial Spot",
        "summary": "A bacterial disease that causes small dark lesions on leaves and can reduce foliage quality and fruit yield.",
    },
    "Early Blight": {
        "display_name": "Tomato Early Blight",
        "summary": "A fungal disease often recognized by brown leaf spots with concentric ring patterns and gradual yellowing.",
    },
    "Healthy": {
        "display_name": "Healthy Tomato Leaf",
        "summary": "No visible pathology is detected by the model in this sample.",
    },
    "Late Blight": {
        "display_name": "Tomato Late Blight",
        "summary": "A destructive disease that can spread rapidly, causing dark water-soaked lesions and tissue collapse.",
    },
    "Leaf Mold": {
        "display_name": "Tomato Leaf Mold",
        "summary": "A fungal disease that often appears as pale patches on the upper leaf surface and olive mold underneath.",
    },
    "Mosaic Virus": {
        "display_name": "Tomato Mosaic Virus",
        "summary": "A viral disease associated with mottled leaf coloration, distortion, and reduced plant vigor.",
    },
    "Septoria Leaf Spot": {
        "display_name": "Tomato Septoria Leaf Spot",
        "summary": "A fungal leaf disease characterized by many small circular spots with dark borders.",
    },
    "Spider Mites": {
        "display_name": "Tomato Spider Mite Damage",
        "summary": "Leaf damage linked to mite infestation, often causing stippling, bronzing, and gradual leaf decline.",
    },
    "Target Spot": {
        "display_name": "Tomato Target Spot",
        "summary": "A fungal disease that forms necrotic lesions that expand and may merge across the leaf surface.",
    },
    "Yellow Leaf Curl Virus": {
        "display_name": "Tomato Yellow Leaf Curl Virus",
        "summary": "A viral disease commonly associated with curled leaves, yellowing, and stunted plant growth.",
    },
}
