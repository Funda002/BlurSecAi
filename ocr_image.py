# ====================================================================
# Final OCR Script for Local VS Code Usage
# ====================================================================

# --------------------------------------------------------------------
# 1. INSTALLATION (Assumed to be done via terminal)
# --------------------------------------------------------------------
# Make sure you have run the following in your terminal:
# pip install easyocr torch torchvision torchaudio Pillow numpy

# --------------------------------------------------------------------
# 2. IMPORTS AND SETUP
# --------------------------------------------------------------------
import json
from pathlib import Path
import easyocr
import traceback
from PIL import Image, ImageDraw, ImageFont
import numpy as np
import os # Import the os module for file operations

print("✅ All modules imported.")


# --------------------------------------------------------------------
# 3. HELPER FUNCTIONS
# --------------------------------------------------------------------
def safe_int(value):
    """Safely convert a value to an integer, returning 0 on failure."""
    try:
        return int(float(value))
    except (ValueError, TypeError):
        return 0

def safe_float(value):
    """Safely convert a value to a float, returning 0.0 on failure."""
    try:
        return float(value)
    except (ValueError, TypeError):
        return 0.0


# --------------------------------------------------------------------
# 4. THE MAIN OCR AND OUTPUT GENERATION FUNCTION
# --------------------------------------------------------------------
def run_ocr_and_generate_outputs(image_path_str):
    """
    Performs OCR on a local image and saves the results as a JSON file
    and a visualized image.
    """
    image_path = Path(image_path_str)
    # Define output filenames based on the input image name
    output_json_filename = f"{image_path.stem}_ocr_output.json"
    output_image_filename = f"{image_path.stem}_ocr_visualization.png"

    # Check if the image file exists
    if not image_path.is_file():
        print(f"❌ Error: The file '{image_path_str}' was not found.")
        return

    print("\n⏳ Initializing easyocr engine... (This may take a moment on the first run)")
    try:
        # Set gpu=False if you don't have a compatible NVIDIA GPU or CUDA installed
        reader = easyocr.Reader(['en'], gpu=True)
        print("✅ Engine initialized.")
    except Exception as e:
        print(f"❌ Failed to initialize easyocr Engine: {e}")
        traceback.print_exc()
        return

    # Prepare the image for drawing on
    original_image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(original_image)
    try:
        # This font path works on many Linux systems. You might need to change it.
        # For Windows, a common path is "C:/Windows/Fonts/arial.ttf"
        # For macOS, try "/System/Library/Fonts/Supplemental/Arial.ttf"
        font = ImageFont.truetype("arial.ttf", 15)
    except IOError:
        print("⚠️ Font 'arial.ttf' not found. Using default font.")
        font = ImageFont.load_default()

    print(f"\n⏳ Performing OCR on {image_path.name}...")
    result = reader.readtext(str(image_path), detail=1)

    clean_ocr_data = []
    if result:
        print(f"✅ OCR Successful. Found {len(result)} text blocks. Generating outputs...")
        for (box, text, confidence) in result:
            # --- For the JSON file ---
            safe_bounding_box = [[safe_int(p[0]), safe_int(p[1])] for p in box]
            clean_ocr_data.append({
                "bounding_box": safe_bounding_box,
                "text": text,
                "confidence": safe_float(confidence)
            })

            # --- For the Visualization Image ---
            draw_box = [tuple(p) for p in box]
            draw.polygon(draw_box, outline="red", width=2)
            # Adjust text position to be slightly above the top-left corner of the box
            text_position = (box[0][0], box[0][1] - 20)
            draw.text(text_position, text, fill="blue", font=font)
    else:
        print("OCR failed to find any text.")
        return

    # Save both output files in the same directory as the script
    with open(output_json_filename, 'w') as f:
        json.dump(clean_ocr_data, f, indent=4)
    original_image.save(output_image_filename)

    print(f"\n--- SUCCESS! ---")
    print(f"1. JSON data saved to: '{os.path.abspath(output_json_filename)}'")
    print(f"2. Visualized image saved to: '{os.path.abspath(output_image_filename)}'")


# --------------------------------------------------------------------
# 5. EXECUTION: SPECIFY FILE AND RUN
# --------------------------------------------------------------------
if __name__ == "__main__":
    print("\n" + "="*50)
    # --- IMPORTANT ---
    # Replace "your_image_name.png" with the actual path to your image file.
    # The image should be in the same folder as this Python script,
    # or you should provide the full path to it.
    # Example for Windows: "C:\\Users\\YourUser\\Documents\\payslip.jpg"
    # Example for macOS/Linux: "/home/user/images/payslip.png"

    image_to_process = "new_payslip_to_test.png"  # <--- CHANGE THIS LINE

    run_ocr_and_generate_outputs(image_to_process)