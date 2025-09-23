import os
import json
from paddleocr import PaddleOCR

def _xyxy_from_bbox(bbox):
    xs = [point[0] for point in bbox]
    ys = [point[1] for point in bbox]
    return [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]

def _normalize_result(result: list) -> list:
    tokens = []
    if not result or not result[0]:
        return tokens

    page_result = result[0]
    texts = page_result.get("rec_texts", [])
    scores = page_result.get("rec_scores", [])
    boxes = page_result.get("rec_polys", [])

    for text, score, box in zip(texts, scores, boxes):
        bbox = _xyxy_from_bbox(box)
        tokens.append({"text": text, "score": float(score), "bbox": bbox})

    return tokens

def run_ocr(image_path: str) -> list:
    print("--- Initializing PaddleOCR ---")
    ocr_instance = PaddleOCR(use_angle_cls=True, lang='en')
    result = ocr_instance.predict(image_path)
    print("--- PaddleOCR analysis complete. ---")
    return _normalize_result(result)

if __name__ == "__main__":
    sample = "new_payslip_to_test.png"
    output_file = "ocr_output.json"

    if not os.path.exists(sample):
        print(f"⚠️ Place a sample image at {sample} and re-run.")
    else:
        toks = run_ocr(sample)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(toks, f, ensure_ascii=False, indent=2)
        print(json.dumps(toks, indent=2, ensure_ascii=False))
        print(f"✅ Extracted {len(toks)} tokens total and saved to {output_file}.")
