import json
from pathlib import Path

# --- Step 1: Find all the input files ---
# Define the path to the folder containing our Gemini-labeled JSON files.
INPUT_DIR = Path("label_value_json")

# Define the name of the final output file.
OUTPUT_FILE = Path("nodes.json")

def create_master_node_list():
    """
    Reads all labeled JSON files, creates a uniquely identified node for each
    text block, and saves them into a single master list.
    """
    
    # --- Step 2: Prepare a place to store our results ---
    # This list will hold every single node from every file.
    all_nodes = []
    
    # Get a list of all JSON files in the input directory.
    # We sort the list to ensure the processing order is always the same.
    labeled_json_paths = sorted(list(INPUT_DIR.glob("*.json")))
    
    if not labeled_json_paths:
        print(f"Error: No JSON files found in the '{INPUT_DIR}' directory. Please check the path.")
        return

    print(f"Found {len(labeled_json_paths)} labeled JSON files to process.")

    # --- Step 3: Process each file one-by-one ---
    for json_path in labeled_json_paths:
        print(f"Processing file: {json_path.name}")
        
        # --- Step 4: For each file... ---
        
        # Open the file and read its contents.
        with open(json_path, 'r') as f:
            labeled_data = json.load(f)

        # Loop through each labeled text block in the file.
        # We use enumerate to get both the index (node_index) and the data (text_block).
        for node_index, text_block in enumerate(labeled_data):
            
            # Create a unique ID for this specific node.
            # We use the file's name without the extension (the "stem").
            # Example ID: "abbreviated_payslip_1_final_node_0"
            unique_node_id = f"{json_path.stem}_node_{node_index}"
            
            # Create our new, well-structured node dictionary.
            # We add our new unique ID to the existing data.
            node = {
                "uid": unique_node_id,
                "text": text_block.get("text"),
                "label": text_block.get("label"),
                "bounding_box": text_block.get("bounding_box"),
                "confidence": text_block.get("confidence"),
                "source_file": json_path.name # It's good practice to track the source.
            }
            
            # Add the newly created node to our master list.
            all_nodes.append(node)
            
    # --- Step 5: Save the final result ---
    print(f"\nProcessed all files. Total nodes created: {len(all_nodes)}")
    
    # Save the entire list of nodes to our output file.
    # The 'indent=4' makes the JSON file human-readable.
    with open(OUTPUT_FILE, 'w') as f:
        json.dump(all_nodes, f, indent=4)
        
    print(f"Successfully created the master node file: {OUTPUT_FILE}")


if __name__ == "__main__":
    create_master_node_list()