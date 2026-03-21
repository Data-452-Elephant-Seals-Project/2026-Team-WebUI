import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import cv2
from pathlib import Path
from collections import Counter
import pandas as pd
from joblib import load
import tempfile
import os
import requests
import base64
import sys
from datetime import datetime
#from app import predict_with_full_confidence

#Tara's Code Modification 3/12/2026: Connor Helper function to get proportions
def predict_with_full_confidence(image_path, project_name, version):
    #img = mpimg.imread(image_path)
    # plt.figure(figsize=(4, 4))
    # plt.imshow(img)
    # plt.axis('off')
    # plt.show()
    api_key = os.environ.get("ROBOFLOW_API_KEY", "input_api_key")

    with open(image_path, "rb") as image_file:
        encoded_image = base64.b64encode(image_file.read()).decode("ascii")

    url = f"https://classify.roboflow.com/{project_name}/{version}"
    params = {
        "api_key": api_key,
        "confidence": "0.01"  # confidence threshold
    }

    print(f"--- Full Confidence Distribution ---")
    response = requests.post(url, params=params, data=encoded_image,
                             headers={"Content-Type": "application/x-www-form-urlencoded"})

    if response.status_code != 200:
        print(f"API Error: {response.text}")
        return

    data = response.json()
    predictions = data.get("predictions", [])

    final_scores = {
        "young_seal": 0.0,
        "adultmale": 0.0,
        "adultfemale": 0.0
    }

    for pred in predictions:
        seal_class = pred["class"]
        confidence = pred["confidence"] #Tara's Modification to Code
        #if seal_class in final_scores:
        #    final_scores[seal_class] = pred["confidence"]
        #else:
        #    final_scores[seal_class] = pred["confidence"]
        if seal_class == "Adult Female":
            final_scores["adultfemale"] = confidence
        if seal_class == "Adult Male":
            final_scores["adultmale"] = confidence
        if seal_class == "young_seal":
            final_scores["young_seal"] = confidence

    return final_scores
# Get Individual Seals and Clumps
def get_indivs_and_clumps(model, path, seal_conf_lvl, clump_conf_lvl, overlap):
    """
    Processes a single image path and returns:
      - clump_imgs_dct: dict mapping image key to list of clump sub-images
      - ind_seals_dct: dict mapping image key to number of individual seals
      - seal_boxes_dct: dict mapping image key to list of individual seal boxes
      - clump_boxes_dct: dict mapping image key to list of clump boxes
    """
    clump_imgs_dct = {}
    ind_seals_dct = {}
    seal_boxes_dct = {}
    clump_boxes_dct = {}

    def intersects(seal, clump):
        sx1 = seal['x'] - seal['width'] / 2
        sx2 = seal['x'] + seal['width'] / 2
        sy1 = seal['y'] - seal['height'] / 2
        sy2 = seal['y'] + seal['height'] / 2
        cx1 = clump['x'] - clump['width'] / 2
        cx2 = clump['x'] + clump['width'] / 2
        cy1 = clump['y'] - clump['height'] / 2
        cy2 = clump['y'] + clump['height'] / 2
        return not (sx2 <= cx1 or sx1 >= cx2 or sy2 <= cy1 or sy1 >= cy2)

    # Load image and get predictions
    image = Image.open(path)
    preds = model.predict(
        path,
        confidence=min(seal_conf_lvl, clump_conf_lvl),
        overlap=overlap
    ).json().get('predictions', [])

    # Split out seals vs. clumps
    seals = [p for p in preds if p['class']=='seals' and p['confidence']>seal_conf_lvl/100]
    clumps = [p for p in preds if p['class']=='clump' and p['confidence']>clump_conf_lvl/100]

    # Filter out seals that lie within any clump region
    filtered_seals = [s for s in seals if not any(intersects(s, c) for c in clumps)]

    key = Path(path).stem
    ind_seals_dct[key] = len(filtered_seals)

    # Build seal‐box list
    seal_boxes = []
    for s in filtered_seals:
        x1 = s['x'] - s['width']/2
        y1 = s['y'] - s['height']/2
        x2 = s['x'] + s['width']/2
        y2 = s['y'] + s['height']/2
        seal_boxes.append((x1, y1, x2, y2))
    seal_boxes_dct[key] = seal_boxes

    # Build clump‐box list and crop subimages
    clump_boxes = []
    subimages = []
    for c in clumps:
        x1 = c['x'] - c['width']/2
        y1 = c['y'] - c['height']/2
        x2 = c['x'] + c['width']/2
        y2 = c['y'] + c['height']/2
        box = (x1, y1, x2, y2)
        clump_boxes.append(box)
        subimages.append(image.crop(box))
    clump_boxes_dct[key] = clump_boxes
    clump_imgs_dct[key] = subimages

    return clump_imgs_dct, ind_seals_dct, seal_boxes_dct, clump_boxes_dct

# Get Heuristics from Clump Images


def get_heuristics(dct):
    widths = []
    heights = []
    avg_r = []
    sd_r = []
    avg_g = []
    sd_g = []
    avg_b = []
    sd_b = [] 

    keys = []

    for key, clump_lst in dct.items():

        for idx, clump in enumerate(clump_lst): 
        
            width, height = clump.size

            widths.append(width)
            heights.append(height)

            img_array = np.array(clump)

            avg_r.append(np.mean(img_array[1, :, :]))
            sd_r.append(np.std(img_array[1, :, :]))
            avg_g.append(np.mean(img_array[:, 1, :]))
            sd_g.append(np.std(img_array[:, 1, :]))
            avg_b.append(np.mean(img_array[:, :, 1]))
            sd_b.append(np.std(img_array[:, :, 1]))

            keys.append(key)

    return pd.DataFrame({'key': keys, 'width': widths,
                        'height': heights, 'avg_r': avg_r, 
                        'sd_r': sd_r, 'avg_g': avg_g,
                        'sd_g': sd_g,'avg_b': avg_b,
                        'sd_b': sd_b})

# Processing for a Cropped Image (no preprocessing)
def process_cropped_image(image_path, model, seal_conf_lvl, clump_conf_lvl, overlap, two_prong_thresh):
    """
    Processes a single cropped image using Roboflow inference and CLI logic.
    It saves the image to a temporary file, runs prediction on it, downloads the annotated image,
    and then uses the CLI functions to count clumps and individual seals and predict a final seal count.
    """

    image = Image.open(image_path).convert("RGB")
    # Keep original image
    base_image = image.copy()
    draw = ImageDraw.Draw(image)
    try:
        font = ImageFont.truetype("arial.ttf", 300)
    except IOError:
        font = ImageFont.load_default()

    # Use CLI logic to get clump and individual counts on this single image.
    # We simulate a list of one image path.
    clump_imgs_dct, ind_seals_dct, seal_boxes_dct, clump_boxes_dct = get_indivs_and_clumps(
        model, 
        image_path,
        seal_conf_lvl=seal_conf_lvl,
        clump_conf_lvl=clump_conf_lvl,
        overlap=overlap
    )
    
    clump_imgs_dct = {key: value for key, value in clump_imgs_dct.items() if len(value) >= two_prong_thresh}

    # Get heuristics from the clump images
    if clump_imgs_dct:
        df_heur = get_heuristics(clump_imgs_dct)
        # Load the pre-trained model to predict clump counts.
        clump_model = load('assets/random_forest_mod1.joblib')
        X = df_heur.drop(columns=['key'])

        df_heur['pred_y'] = clump_model.predict(X)
        counts = df_heur['pred_y'].tolist()
        
        clump_sums = df_heur.groupby('key')['pred_y'].sum().to_dict()
    else:
        clump_sums = {}
        counts = None

    # Combine individual seal counts with clump predictions
    final_counts = dict(Counter(ind_seals_dct) + Counter(clump_sums))
    total_seals = sum(final_counts.values())

    stats_dict = {
        # "clumps": clump_sums.get(Path(temp_image_path).stem, 0),
        "seals": round(total_seals, 2),
        "males": 0,
        "females": 0,
        "pups": 0
    }
    print(
        f"Total seals: {stats_dict['seals']}")
    sys.stdout.flush()

    # Define key for drawing boxes
    key = Path(image_path).stem
    boxes = clump_boxes_dct[key]

    #Tara's Modification: Update Site Column Counts Initialization
    adultMale_total = 0
    adultFemale_total = 0
    youngSeal_total = 0
    pup_total = 0
    weaner_total = 0
    juvenile_total = 0

    # Draw boxes around individual seals in blue
    for box in seal_boxes_dct.get(key, []):         #loops through every seal bounding box
        #original: outline = "white"
        draw.rectangle(box, outline="blue", width=8) #draws visual bounding box on image
        x1,y1,x2,y2 = map(int, box) #Tara's Code Modification 3/12/2026: convert bounding box coordinate to integers
        seal_crop = base_image.crop((x1,y1,x2,y2)) #Tara's Code Modification 3/12/2026: extracts cropped seal image from the mosaic

        with tempfile.NamedTemporaryFile(suffix=".jpg",delete=False) as tmp:  #Tara's Modification: temporarily saving the cropped image
            seal_crop.save(tmp.name)
            crop_path = tmp.name

        scores = predict_with_full_confidence(crop_path,project_name="individual-classification",version="1") #Tara's Modification
        print(f"Seal box {x1, y1, x2, y2} → {scores}")
        sys.stdout.flush()
        adultMale_total += scores['adultmale'] #Tara's modification
        adultFemale_total += scores['adultfemale'] #Tara's modification
        youngSeal_total += scores['young_seal'] #Tara's Modification
        totalSeals = adultMale_total + adultFemale_total + youngSeal_total

    stats_dictAgeClass = {
        # "clumps": clump_sums.get(Path(temp_image_path).stem, 0),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seals": round(totalSeals,4),
        "adultmale": round(adultMale_total,4),
        "adultfemale": round(adultFemale_total,4),
        "pup": 0,
        "weaner" :0,
        "juvenile": 0,
        "youngseal" : round(youngSeal_total,4)
    }

    # Draw clump rectangles and large labels using OpenCV
    cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    for idx, box in enumerate(boxes):
        x1, y1, x2, y2 = map(int, box)
        
        if counts is not None:
            # Use the count from the heuristic model
            count = counts[idx]
        else:
            count = 0
        
        # Draw rectangle (thickness 4) in BGR (yellow)
        cv2.rectangle(cv_img, (x1, y1), (x2, y2), (0,255,255), thickness=4)
        
        # Choose font params for large text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.0
        thickness = 4
        
        # Determine text size
        text = str(count)
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)
        
        # Position text inside the top-left corner of the box with a margin
        tx, ty = x1 + 10, y1 + th + 10
        
        # Draw black outline
        # cv2.putText(cv_img, text, (tx, ty), font, font_scale, (0,0,0), thickness+2, cv2.LINE_AA)
        
        # Draw yellow fill
        #Tara's code modification: excluding the yellow box titles FROM LAST YEAR for now
        #cv2.putText(cv_img, text, (tx, ty), font, font_scale, (0,255,255), thickness, cv2.LINE_AA)
        
        # print(f"Clump {idx+1}: {count} seals")
        # sys.stdout.flush()
    
    # Convert back to PIL Image for return
    image = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    boxed_image = image
    return base_image, boxed_image, stats_dictAgeClass




