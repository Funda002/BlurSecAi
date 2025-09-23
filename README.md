# Intelligent Document Understanding using Graph Neural Networks

This project tackles the fundamental limitation of standard Optical Character Recognition (OCR). While OCR can extract text from a document, it acts as a "digital shredder," destroying the relational context that gives the information meaning.

This framework moves beyond simple text extraction to achieve true **document understanding**. It uses a Graph Neural Network (GNN) to programmatically reconstruct the lost semantic structure of any structured document, treating the document not as a bag of words, but as an interconnected graph.

The primary application demonstrated is a critical one: **automated, privacy-preserving data redaction**.

## From Raw Image to Intelligent Graph

The system transforms a document image into a fully interactive semantic graph, correctly identifying and linking related pieces of information.

| **Input Image**                                                                                           | **1. OCR Detection**                                                                                               | **2. Final Semantic Graph**                                                                                                                                                                                                                                                                  |
| :-------------------------------------------------------------------------------------------------------- | :----------------------------------------------------------------------------------------------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| <img src="https://github.com/Funda002/BlurSecAi/blob/main/payslip15.png"> | <img src="https://github.com/Funda002/BlurSecAi/blob/main/ocr_visualization.png"> | <img src="https://github.com/Funda002/BlurSecAi/blob/main/Screenshot%202025-09-21%20180639.png">                                                                                                                                                             |
| A standard payslip image is the input.                                                                    | The OCR engine detects all text blocks and their precise locations.                                                | The GNN predicts the function of each text block (e.g., Key, Value) and a semantic graph is built. *Red nodes are keys, light green are their corresponding values, and blue are headers or other metadata.* |

## Key Features

-   **Automated OCR Pipeline**: Extracts text and bounding boxes from entire directories of document images (`PaddleOCR`, `EasyOCR`).
-   **AI-Powered Annotation**: Leverages the multimodal capabilities of **Google's Gemini Pro Vision** to create a high-quality, labeled training dataset automatically, saving hundreds of hours of manual work.
-   **Graph-Based Learning**: Models documents as graphs to understand layout and context, a significant leap beyond simple text classification.
-   **Hybrid Feature Engineering**: Creates a sophisticated feature vector for each text node by combining rule-based clues (e.g., is it a date? is it a currency?) with powerful semantic word embeddings from `Sentence-Transformers`.
-   **Intelligent GNN Model**: A `GraphSAGE` model learns the complex spatial and semantic patterns of document layouts to predict the function of each text block.
-   **Privacy-First Application**: The reconstructed graph and bounding box data enable the automated redaction (blurring or blacking out) of sensitive information like names, salaries, and bank details.
-   **Interactive Visualization**: Generates a dynamic and interactive HTML graph of the document's recovered structure using `Pyvis` and `NetworkX`.

## Technology Stack

-   **Core AI/ML**: Python, PyTorch, PyTorch Geometric
-   **Natural Language Processing**: Sentence-Transformers (`all-MiniLM-L6-v2`)
-   **Computer Vision / OCR**: PaddleOCR, EasyOCR
-   **Graph Tools**: NetworkX, Pyvis
-   **AI Annotation API**: Google Generative AI (Gemini 1.5 Flash)

## The AI Pipeline Explained

The project is a modular pipeline where the output of one stage becomes the input for the next.

**`Dataset Images`** -> **1. OCR** -> **2. AI Annotation** -> **3. Graph Prep** -> **4. Feature Eng.** -> **5. Model Training** -> **`Trained Model`** -> **6. Inference**

1.  **Phase 1: OCR Processing**
    -   `run_ocr.py`: The bulk-processing script. It iterates through all images in the `dataset/` folder and saves the raw text and coordinate data as JSON files in `labeled_json_outputs/`.
    -   `ocr_image.py`: A utility for processing a single image. It returns a JSON file and a visualized image with bounding boxes drawn on it.

2.  **Phase 2: AI-Powered Annotation**
    -   `ocr_gemini_dataset_creation.py`: The core of the data labeling process. This script takes the raw OCR output and the corresponding image, sends them to the Gemini API, and asks the AI to assign a semantic label (e.g., `EMPLOYEE_NAME_KEY`, `NET_SALARY_VALUE`) to each text block. The high-quality labeled output is saved in `label_value_json/`.

3.  **Phase 3: Graph Construction**
    -   `feature_engineering_final.py`: Consolidates all the individual labeled JSON files from `label_value_json/` into a single master `nodes.json` file.
    -   `edge_definition_final.py`: Creates a master `edges.json` file by programmatically connecting key-value pairs based on their labels and spatial proximity.

4.  **Phase 4: ML Data Preparation**
    -   `training_data_preparation.py` (`trained_data_predition.py` in your files): This is the final preparation step. It reads the nodes and edges, generates the **hybrid feature vectors** for every node, and saves the entire dataset as a list of `PyTorch Geometric` graph objects in `processed_graph_data.pt`.

5.  **Phase 5: GNN Model Training**
    -   `gnn_model.py`: Defines the `GraphSAGE` neural network architecture.
    -   `train_model_final.py`: Loads the `processed_graph_data.pt`, trains the GNN model, and saves the final trained weights to `trained_payslip_gnn.pth`.

6.  **Phase 6: Inference on New Documents**
    -   This is a clean, two-step process:
        1.  First, run `python ocr_image.py new_payslip.png` to get the OCR data.
        2.  Then, run `python predit_from_ocr.py new_payslip_ocr_output.json` to load the trained model, predict labels, and generate the final interactive `predicted_graph_visualization.html`.

## Setup and Installation

1.  **Clone the Repository**
    ```bash
    git clone https://github.com/your-username/your-repo-name.git
    cd your-repo-name
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
    ```

3.  **Install Dependencies**
    -   Create a `requirements.txt` file with the following content:
        ```
        torch
        torchvision
        torchaudio
        torch_geometric
        paddlepaddle-gpu # Or paddlepaddle for CPU
        paddleocr
        easyocr
        sentence-transformers
        networkx
        pyvis
        google-generativeai
        python-dotenv
        tqdm
        numpy
        Pillow
        ```
    -   Install the packages:
        ```bash
        pip install -r requirements.txt
        ```
    > **Note:** For GPU support with PyTorch and PaddleOCR, ensure your CUDA drivers are installed and compatible with the library versions.

4.  **Set Up Environment Variables**
    -   Create a file named `.env` in the root directory.
    -   Add your Google API key to this file:
        ```
        GOOGLE_API_KEY="YOUR_GEMINI_API_KEY_HERE"
        ```

## How to Run the Full Pipeline

Follow these steps in order to replicate the project from scratch.

1.  **Place Your Data**: Add your `.png` payslip images to the `dataset/` folder.

2.  **Run OCR on All Images**:
    ```bash
    python run_ocr.py
    ```

3.  **Generate AI-Labeled Data with Gemini**:
    > **Warning**: This will make many API calls. For 300+ documents, this may incur costs or take a significant amount of time depending on API rate limits.
    ```bash
    python ocr_gemini_dataset_creation.py
    ```

4.  **Prepare the Graph Data**:
    -   First, create the master node and edge files:
        ```bash
        python feature_engineering_final.py
        python edge_definition_final.py
        ```
    -   Then, create the ML-ready dataset with hybrid features:
        ```bash
        python training_data_preparation.py # Or your equivalent script name
        ```

5.  **Train the GNN Model**:
    ```bash
    python train_model_final.py
    ```
    This will create the `trained_payslip_gnn.pth` file.

6.  **Predict on a New Image**:
    -   Place a new image (e.g., `new_payslip.png`) in the root directory.
    -   First, run OCR on it:
        ```bash
        python ocr_image.py new_payslip.png
        ```
    -   This will create `new_payslip_ocr_output.json`. Now, run the prediction:
        ```bash
        python predit_from_ocr.py new_payslip_ocr_output.json
        ```
    -   Open the generated `predicted_graph_visualization.html` in your browser to see the results!

## Future Work

-   **Multi-Page Document Support**: Extend the graph model to connect nodes across multiple pages.
-   **Explicit Table Recognition**: Add a dedicated module to understand row/column structures within tables for even more precise linking.
-   **Generalization**: Fine-tune the model on other types of structured documents like invoices, purchase orders, and tax forms.
-   **Deployment**: Package the inference pipeline into a REST API using a framework like FastAPI or Flask for easy integration into other applications.
-   **increase more accuracy**: train it on more dataset.
-   **enhance it more on redaction which was the ultimate aim**
