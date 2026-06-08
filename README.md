# Elephant Seals Detection Web App

<p align="center">
  <img src="./images/app.png" alt="Elephant Seals Detection App" width="600">
</p>

---

## 🚀 Overview

This web app automatically detects and counts central coast elephant seals in aerial images.

- Multi-image upload (JPEG and PNG)  
- Real-time detection via Roboflow + custom “de-clumpifier”  
- Interactive carousel, zoom, and pan UI  
- Downloadable CSV of results  

---

## 🛠 Prerequisites

Before you begin, ensure your system has:

- **Python 3.8 – 3.12**  
- **pip** package manager  
- A **Roboflow API Key** (free at https://roboflow.com)

---

## 🐍 Installing Python

If you don't already have Python:

1. Visit the official download page: https://www.python.org/downloads/  
2. Choose a version between 3.8 and 3.12 for your operating system.  
3. Download and run the installer.  
   - **Windows users:** check “Add Python to PATH” before installing.  
4. Verify in a terminal:
   ```bash
   python --version
   # Expected output: Python 3.x.x
   ```

---

## 📥 Cloning & Installing Dependencies

Open a terminal and run these copy‑and‑paste commands:

```bash
# 1) Clone the repo to your local machine
git clone https://github.com/yourusername/elephant-seals-detection.git

# 2) Change into the project directory
cd elephant-seals-detection

# 3) Create a Python virtual environment (isolated workspace)
python -m venv .venv

# 4) Activate the virtual environment:
# macOS/Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

# 5) Upgrade pip and install requirements
pip install --upgrade pip
pip install -r requirements.txt
```

---

## 🔧 Configuration

Create a `.env` file in the project root to supply your Roboflow key:

```bash
# while in the repository root:
echo "ROBOFLOW_API_KEY=YOUR_API_KEY_HERE" > .env
```

---

## ▶️ Running the Web App

```bash
# 1) Enter the source directory
cd src

# 2) Launch the Flask server
python app.py
```

Open your browser to **http://localhost:5000** to access the app.

---

## 🖥️ Using the CLI Tool


Check out our legacy (2025) CLI tool for model building and evaluation: [Elephant Seals CLI Tool](https://github.com/brandonhjkim/elephant-seals-CLI)

### Overview
The Command Line Interface (CLI) module allows biologists and researchers to batch-process large directories of aerial beach imagery (mosaics or individual drone shots) without utilizing the graphical Web-UI. 

By leveraging the exact same PyTorch classification and YOLOv11 inference engines as the Web-UI (`src/process.py`), the CLI guarantees consistent mathematical outputs while enabling "headless" execution. This allows users to process thousands of images automatically, generating detailed CSV reports for statistical analysis.

---

### How to Run the CLI

You can run the CLI either inside the isolated Docker container (recommended to avoid dependency conflicts) or directly on your local machine.

#### Option A: Running via Docker (Highly Recommended)
If you are using the containerized version of this project, you can execute the CLI directly through Docker. This method guarantees that all models and libraries work flawlessly, regardless of your computer's operating system.

1. Ensure your target images are located in a folder inside the main project directory (e.g., create a folder named `my_beach_images/` and put your photos inside).
2. Open your terminal at the root of the project directory.
3. Run the following command to mount your local folder and execute the script inside the container:
   ```bash
   docker run -it -v $(pwd):/app elephant-seal-ui python src/cli.py
   
#### Option B: Running Locally (Native Python)

If you prefer to run the script natively without Docker, you must ensure your local Python environment is configured correctly.

**1. Install Python**
Ensure you have Python 3.10 or newer installed on your machine.

**2. Open your Terminal**
Navigate your terminal or command prompt to the root directory of the project.

**3. Install Dependencies**
Install the exact required dependencies to prevent version conflicts by running:
```bash
    pip install -r requirements.txt
```

---

## 🤝 Contributing

Contributions are welcome, however this project is currently not accepting pull requests. If you have suggestions or improvements, please open an issue.


## Scripts 

### To Extract Individual Seal or Clump Bounding Boxes:
extracting_clumps_images.ipynb - use this file for extracting individual images of clump and individual seal bounding boxes. These images are organized and labelled by beach, date, and unique identifiers for each image. 


### To Test Model Performance of Individual Seal Bounding Boxes by Beach (These scripts can be adopted for clump testing):
image_extraction_by_beach.ipynb - This script takes a folder of beach images categorized by beach and outputs individual seal images for each beach which is output to a new folder. Additionally, a csv file is made which contains each individual seal image as observations, and a column Seal Type, where ground truth labels can be added. This allows for tagging of the individual seal image observations which can be used for testing and evaluating performance or increasing training data size for a model. 

 individual_model_eval.ipynb - This script takes as input the two outputs from image_extraction_by_beach.ipynb (csv of individual beach images and labels, and folder of individual seal images). The script then connects to Roboflow and will test the desired individual seal classification models predictions against the ground truth labels provided in the csv file. 

### Clump Sex Classification - Model Training & Evaluation (Currently Works for LS Beach. Modify to Build Models for Different Beaches.)

**`clump_sex_classif.ipynb`** * **Purpose:** The primary model architecture and training loop.
  * **Functionality:** This notebook contains the custom `SealClumpDataset` class. It ingests the raw images, applies deterministic geometric augmentations (rotations, horizontal flips) and color jittering, and formats the images using a custom `PadToSquare` function to prevent convolution distortion. It handles the epoch training loop and exports the final model weights as a `.pth` file.
* **`clump_classif_model_testing.ipynb`**
  * **Purpose:** The isolated evaluation and inference loop.
  * **Functionality:** This notebook is strictly for testing the locked-in `.pth` model against unseen data. It loads the `SealClumpDataset` with the safeguard flag `is_training=False` (disabling augmentations) to evaluate real-world inference accuracy against the ground-truth counts of the balanced test set.
 
* **`clump_images_train_augmented_balanced_LS.csv`**
  * The primary training dataset for the LS beach. This file contains the mathematically balanced dataset, expanding the baseline images to over 2,100 training samples. It includes the critical `augments` column, which dictates the precise number of deterministic geometric rotations needed to overcome historical class imbalances (specifically addressing the Mother-Pup overrepresentation). To achieve this for additional beaches, use the image_extraction_by_beach.ipynb notebook to extract a base spreadsheet of the images for the beach of interest. Split this list into two distinct training and testing csv files. For the training csv file, assess the number of observations for each category (male-only, mother-pup pair, etc.) and based on the number of augments each category will need, assign this number to a given observation based on its augment. For example, suppose there are 10 female-only images and 2 male-only images. If we want the smae number of male images and female images, then assign a 0 under the augments column for every female-only observation and assign a 5 under the augments column for every male-only observation. 
* **`clump_images_test_balanced_LS.csv`**
  * The isolated testing manifest. Contains 18 highly balanced ground-truth images that the model has never seen during training. This is strictly used by the testing notebook to generate the final accuracy percentages.
 
* **`clump_model_train_images_LS/`** * Contains the raw `.tif` cropped bounding boxes of seal clumps for the LS beach. These images were developed using the extrqacting_clumps_images.ipynb notebook and this process can easily be replicated for any of the other beaches, assuming complete beach images are passed as input. The PyTorch dataloader dynamically pulls from this folder based on the filenames listed in the CSV manifests. *(Note: This folder is intentionally excluded from the Docker build via the `.dockerignore` file).*

Augmentation Process: Given the large class imbalances that typically exist within our observed beaches, augmentations to boost training size will have to vary by class to create a balanced training set. By default, if a given class (male only, mother-pup pair, etc.) requires more than 8 augmentations, the first 8 augmentations will be achieved through rotations, and flips, and the remaining augmentations will be carried out through a combination of rotations, flips, saturation jitter, and increasing/decreasing image brightness. 

## Deploying Pipeline onto Server

### Step 1: Clone the Repository
Open your terminal and pull the project files from the team repository:

Bash
git clone https://github.com/Data-452-Elephant-Seals-Project/2026-Team-WebUI.git
cd 2026-Team-WebUI

### Step 2: Build the Docker Image
Compile the container. This reads the Dockerfile, downloads the CPU-optimized version of PyTorch, and isolates the environment so it won't conflict with any existing Python packages on your machine. (Note: This may take a few minutes the first time it runs).

Bash
docker build -t elephant-seal-ui .

### Step 3: Run the Application
Boot up the container and map it to your local network:

Bash
docker run -p 5000:5000 elephant-seal-ui

Access the Web-UI:

Once the terminal says the server is running, open your web browser (Chrome, Safari, etc.) and go to:
http://localhost:5000

# For Future Students

1. clone github repository to local machine.
2. gain access to roboflow project and obtain api key. add this key to your repository in .env file. do not share keys on github.
2. 



