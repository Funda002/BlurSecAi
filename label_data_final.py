import os
import json
from dotenv import load_dotenv
import google.generativeai as genai
import time

# --- Configuration ---

# Load variables from the .env file into the environment
load_dotenv()

# Get the API key from the environment variables
GOOGLE_API_KEY = os.getenv('GOOGLE_API_KEY')

# Check if the API key is loaded
if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found. Make sure it's set in your .env file.")

genai.configure(api_key=GOOGLE_API_KEY)

# --- Define the Master Label List ---
# (This is the same comprehensive list as before)
MASTER_PAYSLIP_LABELS = {
    "COMPANY_INFO": "The name or logo of the company.",
    "COMPANY_ADDRESS": "The physical address of the company.",
    "DOCUMENT_TITLE": "The title of the document.",
    "EMPLOYEE_NAME_KEY": "The text label for the employee's name.",
    "EMPLOYEE_NAME_VALUE": "The employee's actual name.",
    "EMPLOYEE_ID_KEY": "The text label for the employee's ID.",
    "EMPLOYEE_ID_VALUE": "The employee's actual ID number.",
    "DESIGNATION_KEY": "The text label for the employee's job title.",
    "DESIGNATION_VALUE": "The employee's actual job title.",
    "DEPARTMENT_KEY": "The text label for the department.",
    "DEPARTMENT_VALUE": "The name of the department.",
    "TAX_ID_KEY": "The text label for a tax identifier.",
    "TAX_ID_VALUE": "The actual tax identification number.",
    "PAY_PERIOD_KEY": "The text label for the pay period.",
    "PAY_PERIOD_VALUE": "The actual date range or month.",
    "PAY_DATE_KEY": "The text label for the specific date the salary was paid.",
    "PAY_DATE_VALUE": "The actual date of payment.",
    "JOINING_DATE_KEY": "The text label for the employee's start date.",
    "JOINING_DATE_VALUE": "The employee's actual start date.",
    "WORKING_DAYS_KEY": "The text label for days worked.",
    "WORKING_DAYS_VALUE": "The number of days.",
    "EARNINGS_HEADER": "A major title for the entire earnings section.",
    "EARNINGS_KEY": "The text label for a specific type of standard earning.",
    "EARNINGS_VALUE": "The actual monetary amount for that specific earning.",
    "REIMBURSEMENT_KEY": "The text label for a non-taxable reimbursement.",
    "REIMBURSEMENT_VALUE": "The monetary amount of the reimbursement.",
    "HOURLY_RATE_KEY": "The text label for the rate of pay.",
    "HOURLY_RATE_VALUE": "The actual rate itself.",
    "HOURS_WORKED_KEY": "The text label for hours worked.",
    "HOURS_WORKED_VALUE": "The number of hours or units.",
    "DEDUCTIONS_HEADER": "A major title for the entire deductions section.",
    "DEDUCTIONS_KEY": "The text label for a specific type of deduction.",
    "DEDUCTIONS_VALUE": "The actual monetary amount for that specific deduction.",
    "EMPLOYER_CONTRIBUTION_HEADER": "A major title for the section of company contributions.",
    "EMPLOYER_CONTRIBUTION_KEY": "The text label for a contribution paid by the company.",
    "EMPLOYER_CONTRIBUTION_VALUE": "The monetary amount of the company's contribution.",
    "GROSS_SALARY_KEY": "The text label for the total earnings before any deductions.",
    "GROSS_SALARY_VALUE": "The total monetary amount of all earnings.",
    "GROSS_YTD_KEY": "The text label for the Year-to-Date gross pay.",
    "GROSS_YTD_VALUE": "The Year-to-Date gross amount.",
    "TOTAL_DEDUCTIONS_KEY": "The text label for the sum of all deductions.",
    "TOTAL_DEDUCTIONS_VALUE": "The total monetary amount of all deductions.",
    "NET_SALARY_KEY": "The text label for the final take-home pay.",
    "NET_SALARY_VALUE": "The final monetary amount after deductions.",
    "SALARY_IN_WORDS": "The net salary written out in words.",
    "LEAVE_BALANCE_HEADER": "The title for the leave balance section.",
    "LEAVE_TYPE_KEY": "The text label for a specific type of leave.",
    "LEAVE_BALANCE_VALUE": "The number of days/hours of leave available.",
    "BANK_DETAILS_KEY": "The text label for bank information.",
    "BANK_DETAILS_VALUE": "The actual bank account number or name.",
    "TABLE_HEADER": "Any general column header in a table.",
    "OTHER": "A 'catch-all' for anything that doesn't fit the above."
}


def get_gemini_label(text_to_label, labels):
    """Uses the Gemini API to get a label for a given text."""
    model = genai.GenerativeModel('gemini-1.5-flash')
    label_options = "\n".join(labels.keys())
    prompt = f"""
    Based on the following categories, assign the single best category to the text.
    Only return the category name and nothing else.

    Categories:
    {label_options}

    Text to categorize: "{text_to_label}"

    Category:
    """
    try:
        response = model.generate_content(prompt)
        label = response.text.strip()
        if label in labels:
            return label
        else:
            print(f"Warning: Model returned an invalid label '{label}' for text '{text_to_label}'. Defaulting to 'OTHER'.")
            return "OTHER"
    except Exception as e:
        print(f"An error occurred with the Gemini API: {e}. Defaulting to 'OTHER'.")
        return "OTHER"

def process_payslips(input_dir, output_dir):
    """Processes all JSON files, adds Gemini-powered labels, and saves them."""
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    json_files = [f for f in os.listdir(input_dir) if f.endswith('.json')]

    for json_file in json_files:
        input_path = os.path.join(input_dir, json_file)
        with open(input_path, 'r') as f:
            data = json.load(f)

        print(f"--- Processing {json_file} ---")
        updated_data = []
        for item in data:
            text = item.get("text", "")
            if text:
                label = get_gemini_label(text, MASTER_PAYSLIP_LABELS)
                item["label"] = label
                print(f"  - Text: '{text[:30]}...' -> Label: {label}")
                # Respect the 60 requests/minute free tier limit, adding a small delay.
                time.sleep(1.1)
            else:
                item["label"] = "OTHER"
            updated_data.append(item)

        base_name = os.path.splitext(json_file)[0]
        new_filename = f"{base_name}_labeled.json"
        output_path = os.path.join(output_dir, new_filename)
        with open(output_path, 'w') as f:
            json.dump(updated_data, f, indent=4)
        print(f"Successfully saved labeled file to: {output_path}\n")

# --- Main Execution ---
if __name__ == "__main__":
    INPUT_JSON_DIR = "labeled_json_outputs"
    OUTPUT_JSON_DIR = "label_json_final"
    process_payslips(INPUT_JSON_DIR, OUTPUT_JSON_DIR)
    print("--- All files processed! ---")