import os
import json
from paddleocr import PaddleOCR
from tqdm import tqdm
import numpy as np # We need numpy to handle the bounding box format

# --- Configuration ---
INPUT_FOLDER_NAME = 'dataset'
OUTPUT_FOLDER_NAME = 'labeled_json_outputs'

# --- Main Script ---
print("Initializing PaddleOCR...")
# Use the modern parameter name to avoid the warning
ocr_reader = PaddleOCR(use_textline_orientation=True, lang='en')
print("PaddleOCR initialized.")

# 2. Define the absolute paths for your folders
project_root = os.path.abspath('.') 
image_directory = os.path.join(project_root, INPUT_FOLDER_NAME)
output_directory = os.path.join(project_root, OUTPUT_FOLDER_NAME)

# 3. Create the output folder if it doesn't exist
if not os.path.exists(output_directory):
    os.makedirs(output_directory)
    print(f"Created output directory: {output_directory}")

# 4. Get a list of all PNG images in the input folder
image_files = [f for f in os.listdir(image_directory) if f.lower().endswith('.png')]
print(f"Found {len(image_files)} images to process.")

# 5. Process each image with a progress bar
for image_filename in tqdm(image_files, desc="Processing Images"):
    image_path = os.path.join(image_directory, image_filename)
    
    # Use the .predict() method directly, with no extra arguments
    result = ocr_reader.predict(image_path)
    structured_output = []
    
    # --- THIS IS THE FINAL CORRECTED PART ---
    # Based on your successful debug run, the result is a list with one dictionary-like object
    ocr_result_dict = result[0] if result and result[0] else None

    if ocr_result_dict:
        # Get the data from the dictionary using the correct keys
        boxes = ocr_result_dict.get('rec_polys', [])
        texts = ocr_result_dict.get('rec_texts', [])
        scores = ocr_result_dict.get('rec_scores', [])

        # Iterate through the results using an index
        for i in range(len(boxes)):
            # Convert the numpy bounding box to a standard Python list for JSON
            bounding_box_list = np.array(boxes[i]).astype(np.int32).tolist()

            structured_output.append({
                "text": texts[i],
                "bounding_box": bounding_box_list,
                "confidence": float(scores[i])
            })
            
    # Create the name for the output JSON file
    json_filename = os.path.splitext(image_filename)[0] + '.json'
    json_filepath = os.path.join(output_directory, json_filename)
    
    # Save the structured data to the JSON file
    with open(json_filepath, 'w', encoding='utf-8') as f:
        json.dump(structured_output, f, ensure_ascii=False, indent=4)

print("\n-------------------------------------------")
print(f"Successfully processed all {len(image_files)} images.")
print(f"JSON outputs are saved in: {output_directory}")
print("-------------------------------------------")