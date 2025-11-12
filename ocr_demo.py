import easyocr
import cv2
import os
from pathlib import Path
import numpy as np
from roboflow import Roboflow

def setup_roboflow(download_dataset=False, version_number=2):
    """
    Initialize Roboflow and optionally download dataset
    
    Args:
        download_dataset: If True, downloads the dataset to local directory
        version_number: The version number to use (default: 2)
    
    Returns:
        tuple: (model, dataset_path)
    """
    print("Setting up Roboflow...")
    rf = Roboflow(api_key=os.getenv("ROBOFLOW_KEY"))
    project = rf.workspace("fieldsync-computer-vision").project("site-signage-nn933")
    print(f"Loading version: {version_number}")
    version = project.version(version_number)
    print("Loading model...")
    try:
        model = version.model
        print(f"Model loaded successfully (RF-DETR Nano)")
        print(f"  mAP@50: 87.8%")
        print(f"  Precision: 91.7%")
        print(f"  Recall: 75.0%")
    except Exception as e:
        print(f"Error: Could not load model: {e}")
        model = None
    
    # Optionally download dataset
    dataset_path = None
    if download_dataset:
        print("Downloading dataset...")
        dataset = version.download("coco")
        dataset_path = dataset.location
        print(f"Dataset downloaded to: {dataset_path}")
    
    return model, dataset_path

def get_images_from_dataset(dataset_path, split="train"):
    """
    Get list of images from downloaded Roboflow dataset
    
    Args:
        dataset_path: Path to downloaded dataset
        split: Dataset split ('train', 'valid', 'test')
    
    Returns:
        List of image paths
    """
    if dataset_path is None:
        print("No dataset path provided")
        return []  
    image_folder = Path(dataset_path) / split   
    if not image_folder.exists():
        print(f"Warning: {image_folder} does not exist")
        return []  
    # Get all image files
    image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.bmp']
    image_paths = []
    
    for ext in image_extensions:
        image_paths.extend(list(image_folder.glob(ext)))
    
    print(f"Found {len(image_paths)} images in {split} split")
    return image_paths

def get_administrative_signs(model, image_path, confidence_threshold=0.4):
    """
    Detect signs in image and filter for administrative signs
    
    Args:
        model: Roboflow model
        image_path: Path to input image
        confidence_threshold: Minimum confidence for detection
    
    Returns:
        List of bounding boxes for administrative signs
    """
    # Convert Path object to string
    image_path = str(image_path)
    
    # Check and resize image if needed to avoid 413 error
    image = cv2.imread(image_path)
    max_dimension = 1024  # Maximum dimension for API
    
    height, width = image.shape[:2]
    if max(height, width) > max_dimension:
        # Calculate scale factor
        scale = max_dimension / max(height, width)
        new_width = int(width * scale)
        new_height = int(height * scale)
        
        # Resize image
        resized_image = cv2.resize(image, (new_width, new_height))
        
        # Save temporarily
        temp_path = str(Path(image_path).parent / f"temp_{Path(image_path).name}")
        cv2.imwrite(temp_path, resized_image)
        
        print(f"  Resized image from {width}x{height} to {new_width}x{new_height}")
        prediction_path = temp_path
        scale_factor = scale
    else:
        prediction_path = image_path
        scale_factor = 1.0
    
    # Run inference
    print(f"Running sign detection on {Path(image_path).name}...")
    predictions = model.predict(prediction_path, confidence=confidence_threshold).json()
    
    # Clean up temp file
    if prediction_path != image_path:
        os.remove(prediction_path)
    
    # Filter for administrative signs - use exact class name from your dataset
    admin_classes = ['administrative_sign']  # Changed to match your dataset
    admin_signs = []
    
    for prediction in predictions.get('predictions', []):
        sign_class = prediction.get('class', '').lower()
        
        # Check if this is an administrative sign
        if sign_class in admin_classes or 'administrative' in sign_class:
            # Scale bounding box back to original size
            admin_signs.append({
                'class': prediction['class'],
                'confidence': prediction['confidence'],
                'x': prediction['x'] / scale_factor,
                'y': prediction['y'] / scale_factor,
                'width': prediction['width'] / scale_factor,
                'height': prediction['height'] / scale_factor
            })
    
    print(f"  Found {len(predictions.get('predictions', []))} total signs")
    print(f"  Filtered to {len(admin_signs)} administrative signs")
    
    return admin_signs

def extract_sign_region(image, bbox):
    """
    Extract sign region from image using bounding box
    
    Args:
        image: OpenCV image
        bbox: Bounding box dict with x, y, width, height
    
    Returns:
        Cropped image region
    """
    # Convert center coordinates to top-left corner
    x_center, y_center = int(bbox['x']), int(bbox['y'])
    width, height = int(bbox['width']), int(bbox['height'])
    
    x1 = max(0, x_center - width // 2)
    y1 = max(0, y_center - height // 2)
    x2 = min(image.shape[1], x_center + width // 2)
    y2 = min(image.shape[0], y_center + height // 2)
    
    return image[y1:y2, x1:x2], (x1, y1, x2, y2)

def run_ocr_on_signs(reader, image_path, admin_signs, confidence_threshold=0.5):
    """
    Run OCR on administrative sign regions
    
    Args:
        reader: EasyOCR reader
        image_path: Path to original image
        admin_signs: List of administrative sign bounding boxes
        confidence_threshold: Minimum OCR confidence
    
    Returns:
        List of OCR results with original image coordinates
    """
    # Convert Path to string
    image_path = str(image_path)
    image = cv2.imread(image_path)
    all_ocr_results = []
    
    for idx, sign_bbox in enumerate(admin_signs):
        # Extract sign region
        sign_region, (x1, y1, x2, y2) = extract_sign_region(image, sign_bbox)
        
        print(f"  Running OCR on sign {idx + 1}/{len(admin_signs)}...")
        
        # Run OCR on this region
        ocr_results = reader.readtext(sign_region)
        
        # Convert coordinates back to original image space
        for detection in ocr_results:
            bbox, text, confidence = detection
            
            if confidence >= confidence_threshold:
                # Adjust bounding box coordinates to original image
                adjusted_bbox = [[int(point[0] + x1), int(point[1] + y1)] for point in bbox]
                
                all_ocr_results.append({
                    'bbox': adjusted_bbox,
                    'text': text,
                    'confidence': confidence,
                    'sign_class': sign_bbox['class'],
                    'sign_bbox': sign_bbox
                })
    
    return all_ocr_results

def draw_annotated_image(image_path, ocr_results, output_folder="annotated_images"):
    """
    Draw bounding boxes for both signs and OCR text
    
    Args:
        image_path: Path to input image
        ocr_results: List of OCR results with bounding boxes
        output_folder: Output folder for annotated images
    
    Returns:
        Path to saved annotated image
    """
    # Convert Path to string
    image_path = str(image_path)
    
    # Read image
    image = cv2.imread(image_path)
    
    # Create output folder
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    
    # Draw sign bounding boxes (blue)
    drawn_signs = set()
    for result in ocr_results:
        sign_bbox = result['sign_bbox']
        sign_key = (sign_bbox['x'], sign_bbox['y'])
        
        if sign_key not in drawn_signs:
            x_center, y_center = int(sign_bbox['x']), int(sign_bbox['y'])
            width, height = int(sign_bbox['width']), int(sign_bbox['height'])
            
            x1 = x_center - width // 2
            y1 = y_center - height // 2
            x2 = x_center + width // 2
            y2 = y_center + height // 2
            
            # Draw sign bounding box
            cv2.rectangle(image, (x1, y1), (x2, y2), (255, 0, 0), 3)
            
            # Add sign class label
            cv2.putText(
                image,
                f"{result['sign_class']}",
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (255, 0, 0),
                2
            )
            
            drawn_signs.add(sign_key)
    
    # Draw OCR text bounding boxes (green)
    for result in ocr_results:
        points = result['bbox']
        
        # Draw text bounding box
        cv2.polylines(image, [np.array(points)], True, (0, 255, 0), 2)
        
        # Text background
        top_left = points[0]
        text = result['text']
        text_size = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
        
        cv2.rectangle(
            image,
            (top_left[0], top_left[1] - text_size[1] - 10),
            (top_left[0] + text_size[0], top_left[1]),
            (0, 255, 0),
            -1
        )
        
        # Draw text
        cv2.putText(
            image,
            text,
            (top_left[0], top_left[1] - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 0, 0),
            2
        )
        
        # Confidence score
        confidence_text = f"{result['confidence']:.1%}"
        cv2.putText(
            image,
            confidence_text,
            (top_left[0], points[2][1] + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (0, 255, 0),
            1
        )
    
    # Save annotated image
    input_filename = Path(image_path).stem
    output_path = os.path.join(output_folder, f"{input_filename}_annotated.png")
    cv2.imwrite(output_path, image)
    
    return output_path

def process_images(image_paths, output_folder="annotated_images", ocr_confidence=0.5, sign_confidence=0.4, roboflow_model=None):
    """
    Process multiple images through the pipeline
    
    Args:
        image_paths: List of image paths or single image path
        output_folder: Output folder for annotated images
        ocr_confidence: Minimum OCR confidence threshold
        sign_confidence: Minimum sign detection confidence
        roboflow_model: Pre-initialized Roboflow model (optional)
    """
    # Handle single image path
    if isinstance(image_paths, str):
        image_paths = [image_paths]
    
    # Initialize models
    print("Initializing models...")
    if roboflow_model is None:
        print("Error: Roboflow model not provided and initialization failed")
        return
    
    print("Initializing EasyOCR reader...")
    ocr_reader = easyocr.Reader(['en'])
    
    results_summary = []
    
    # Process each image
    for image_path in image_paths:
        print(f"\n{'='*60}")
        print(f"Processing: {Path(image_path).name}")
        print(f"{'='*60}")
        
        # Step 1: Detect administrative signs
        admin_signs = get_administrative_signs(roboflow_model, image_path, sign_confidence)
        
        if not admin_signs:
            print(f"  ⚠ No administrative signs found in {Path(image_path).name}")
            continue
        
        # Step 2: Run OCR on administrative signs
        print(f"Running OCR on administrative signs...")
        ocr_results = run_ocr_on_signs(ocr_reader, image_path, admin_signs, ocr_confidence)
        
        # Step 3: Draw and save annotated image
        print(f"Creating annotated image...")
        output_path = draw_annotated_image(image_path, ocr_results, output_folder)
        
        # Print results
        print(f"\n  📄 OCR Results:")
        for result in ocr_results:
            print(f"    Text: {result['text']}")
            print(f"    Confidence: {result['confidence']:.2%}")
            print(f"    Sign Type: {result['sign_class']}")
            print(f"    {'-'*50}")
        
        print(f"\n  ✓ Saved: {output_path}")
        
        results_summary.append({
            'image': Path(image_path).name,
            'admin_signs': len(admin_signs),
            'ocr_detections': len(ocr_results),
            'output': output_path
        })
    
    # Final summary
    print(f"\n{'='*60}")
    print(f"PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"Processed {len(results_summary)} images")
    print(f"Total administrative signs: {sum(r['admin_signs'] for r in results_summary)}")
    print(f"Total OCR detections: {sum(r['ocr_detections'] for r in results_summary)}")
    print(f"Annotated images saved to: {output_folder}/")

def main():
    # Option 1: Process images from Roboflow dataset
    use_roboflow_dataset = True  # Set to True to use Roboflow images
    
    if use_roboflow_dataset:
        print("Downloading and using Roboflow dataset...")
        model, dataset_path = setup_roboflow(download_dataset=True)
        
        if model is None:
            print("Error: Failed to initialize Roboflow model")
            return
        
        if dataset_path:
            # Get images from dataset (you can choose 'train', 'valid', or 'test')
            image_paths = get_images_from_dataset(dataset_path, split="train")
            
            if image_paths:
                # Process first 5 images as example (remove [:5] to process all)
                process_images(
                    image_paths[:5], 
                    ocr_confidence=0.5, 
                    sign_confidence=0.4,
                    roboflow_model=model
                )
            else:
                print("No images found in dataset")
        else:
            print("Failed to download dataset")
    
    else:
        # Option 2: Process single local image
        image_path = r"C:\Users\LucyKien\Pictures\Screenshots\Screenshot 2025-11-11 083541.png"
        model, _ = setup_roboflow(download_dataset=False)
        process_images(image_path, ocr_confidence=0.5, sign_confidence=0.4, roboflow_model=model)
    
    # Option 3: Batch process local images (uncomment to use)
    # image_folder = r"C:\Users\LucyKien\Desktop\easyOCRDemo\images"
    # image_paths = list(Path(image_folder).glob("*.png")) + list(Path(image_folder).glob("*.jpg"))
    # process_images(image_paths, ocr_confidence=0.5, sign_confidence=0.4)

if __name__ == "__main__":
    main()