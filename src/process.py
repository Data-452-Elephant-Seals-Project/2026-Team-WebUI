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
import math
#from app import predict_with_full_confidence

import torch
import torch.nn as nn
from torchvision import models
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
import torchvision.transforms.functional as F
import torch.nn.functional as FF

#Tara's Code Modification 4/12/2026: fixing big image size encounter to handle biologist mosaic images:
Image.MAX_IMAGE_PIXELS = None

#Tara's Code Modification 5/18/2026:
indiv_evals_transforms = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor()
])

#Tara's Code Modification 5/18/2026:
def load_optimized_individual_model():

    #Recreate Daniel Resnet-50 Architecture Schedule
    model = models.resnet50(weights=None) #weights=none because we are loading in our own weights
    num_features = model.fc.in_features

    #match daniel exact classification head setup
    #out_features = 4 if daniel script outputted 4 classes
    model.fc = nn.Linear(num_features, 3)

    #Map correct computing device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    #inject daniel trained weight file
    #copy daniel .pth file into my own folder
    model.load_state_dict(torch.load("individual_classifier_resnet50_augmented.pth", map_location=device))
    model.eval()

    return model,device

#initializing at server level
individ_classif_model, device = load_optimized_individual_model()






#Tara's Code Modification 5/10/2026
class PadToSquare:
    def __call__(self, img):
        w, h = img.size
        max_wh = max(w, h)
        hp = int((max_wh - w) / 2)
        vp = int((max_wh - h) / 2)
        padding = (hp, vp, max_wh - w - hp, max_wh - h - vp)
        return F.pad(img, padding, 0, 'constant')

base_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

color_jitter = transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2)
padder = PadToSquare()

#Tara's Code Modification 5/10/2026: incorporating Build Proportional Clump Model Function : See ipad for notes on how this works
def build_proportional_clump_model():
    model = models.resnet18(weights=None) #loading in our own weights
    num_ftrs = model.fc.in_features
    model.fc = nn.Sequential(nn.Linear(num_ftrs,4), nn.Softmax(dim=1))
    return model

#Tara's Code Modification 5/10/2026: part of last code chunk, see ipad for notes on how this works
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
clump_classif_model = build_proportional_clump_model().to(device)
clump_classif_model.load_state_dict(torch.load('LS_clump_proportional_model.pth', map_location=device))
clump_classif_model.eval()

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
        "adultfemale": 0.0,
        "Other" : 0.0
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
        if seal_class == "Other":
            final_scores["Other"] = confidence #tara's code modification 4/4/2026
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
    width, height = image.size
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

    #Tara's Code Mod 5/12/26: moving the expected total count by age/sex class above so clump counts can now be incorporated
    adultMale_total = 0
    adultFemale_total = 0
    youngSeal_total = 0
    pup_total = 0
    weaner_total = 0
    juvenile_total = 0
    other_total = 0
    totalSeals = 0

    totalIndividalExpectedSealCount = 0
    totalClumpExpectedSealCount = 0



    #Tara's Code Mod 5/10/2026:
    #total sex age proportion classification breakdown among ALL CLUMP IN MOSAIC initialization
    adultMale_totalCLUMP = 0
    adultFemale_totalCLUMP = 0
    weaner_totalCLUMP = 0
    pup_totalCLUMP = 0

    all_clump_female_counts = []


    # Get heuristics from the clump images
    if clump_imgs_dct:       #clump_imgs_dct is a dictionary -> pairing  key: beach image filename value: list of cropped out clump images
        df_heur = get_heuristics(clump_imgs_dct) #gathers heuristic data on all clump images in dictionary and places it in a pandas table
        # Load the pre-trained model to predict clump counts.
        clump_model = load('assets/random_forest_mod1.joblib') #loads the random forests model
        X = df_heur.drop(columns=['key'])     #X is cleaned up table: key which is beach image filename is removed so purely heuristics are stored in datatable

        df_heur['pred_y'] = clump_model.predict(X)  #the random forest predicted count of seals inside every clump is stored under 'pred_y' column in heuristics table
        counts = df_heur['pred_y'].tolist()     #converting the table of cropped seal image counts in a clump to a list: list purely only has count of seals in the clumps in mosaic
        
        clump_sums = df_heur.groupby('key')['pred_y'].sum().to_dict()  #provides subtotal value for all clumped seals in mosaic for corresponding beach file name (key)

        #Tara's Code Mod 5/10/2026:
        clump_list = clump_imgs_dct[Path(image_path).stem] #grabs list of clump images from clump image dictionary
        for subimage in clump_list: #iterates through all clump images
            input_tensor = base_transform(subimage).unsqueeze(0).to(device) #apply base transform to every clump image to convert to 224 x 224 size
            with torch.no_grad():
                proportions = clump_classif_model(input_tensor) #pass input tensor into model to get proportion for clump
                #print(f"DEBUG - Raw Proportions Tensor: {proportions}")
            clump_total_count = counts[clump_list.index(subimage)] #records manual count of seals in clump
            #print(f"DEBUG - Clump Total Count: {clump_total_count}")

            #raw age-sex class proportion:
            rawPropAdultMaleInClump = proportions[0][0].item()
            rawPropAdultFemaleInClump = proportions[0][1].item()
            rawPropWeanerInClump = proportions[0][2].item()
            rawPropPupInClump = proportions[0][3].item()
            rawTotalProportionClump = rawPropAdultMaleInClump + rawPropAdultFemaleInClump + rawPropWeanerInClump + rawPropPupInClump

            #multiplies %age-sex class by clump_total_count (total number of seals in clump image) and store in variable
            propAdultMaleInClump = rawPropAdultMaleInClump * clump_total_count
            propAdultFemaleInClump = rawPropAdultFemaleInClump * clump_total_count
            propWeanerInClump = rawPropWeanerInClump * clump_total_count
            propPupInClump = rawPropPupInClump * clump_total_count

            all_clump_female_counts.append(propAdultFemaleInClump)
            print(f"SUBIMAGE Clump Expected Total Females {clump_list.index(subimage)} is : {propAdultFemaleInClump}")

            # debugging: print raw classification proportion for every age-sex class for each clump image mosaic
            print("--FULL CONFIDENCE DISTRIBUTION--")
            print("RAW PROPORTIONS: ")
            print(f"Raw Prop Adult Male in Clump: {rawPropAdultMaleInClump}")
            print(f"Raw Prop Adult Female in Clump: {rawPropAdultFemaleInClump}")
            print(f"Raw Prop Weaner in Clump: {rawPropWeanerInClump}")
            print(f"Raw Prop Pup in Clump: {rawPropPupInClump}")
            print(f"Raw Total Proportion in Clump: {rawTotalProportionClump}")
            print("                                                                ")
            #debugging: print classification proportion for every age-sex class for each clump image mosaic
            print("EXPECTED COUNT PROPORTIONS")
            print(f"Clump Total Count: {clump_total_count}")    #found from last year random forest model
            print(f"--- LOGIC CHECK: Clump {clump_list.index(subimage)} total is {clump_total_count}")   #debug ensuring that total seal count in clump are matching up to drawing
            print(f"Prop Adult Male in Clump: {propAdultMaleInClump}")
            print(f"Prop Adult Female in Clump: {propAdultFemaleInClump}")
            print(f"Prop Weaner in Clump: {propWeanerInClump}")
            print(f"Prop Pup in Clump: {propPupInClump}")

            print("                                                                 ")

            #cumulative total for total seals in every category among ALL CLUMPS IN MOSAIC
            adultMale_totalCLUMP += propAdultMaleInClump
            adultFemale_totalCLUMP += propAdultFemaleInClump
            weaner_totalCLUMP += propWeanerInClump
            pup_totalCLUMP += propPupInClump

    else:
        clump_sums = {}
        counts = None

    totalClumpExpectedSealCount = adultMale_totalCLUMP + adultFemale_totalCLUMP + weaner_totalCLUMP + pup_totalCLUMP
    print(f"Total Number of Seals in Clumps : {totalClumpExpectedSealCount}")
    adultMale_total += adultMale_totalCLUMP
    adultFemale_total += adultFemale_totalCLUMP
    weaner_total += weaner_totalCLUMP
    pup_total += pup_totalCLUMP
    #totalSeals += totalClumpSeals


    #printing total seal count by age-sex classification for CLUMPS
    print("                                                          ")
    print("--Clump Totals by age / sex:                              ")
    print(f"total adult males among CLUMPS: {adultMale_totalCLUMP}")
    print(f"total adult females among CLUMPS: {adultFemale_totalCLUMP}")
    print(f"total weaners among CLUMPS: {weaner_totalCLUMP}")
    print(f"total pups among CLUMPS: {pup_totalCLUMP}")

    # Combine individual seal counts with clump predictions (last year)?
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

    clump_metaData = []

    # 4/6/2026: Drawing clumped yellow boxes on the mosaic first
    # Draw clump rectangles and large labels using OpenCV
    cv_img = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
    current_female_count = 0.0
    for idx, box in enumerate(boxes):

        if idx < len(all_clump_female_counts):
            current_female_count = all_clump_female_counts[idx]
        else:
            current_female_count = 0.0


        x1, y1, x2, y2 = map(int, box)

        if counts is not None:
            # Use the count from the heuristic model
            count = counts[idx]
        else:
            count = 0

        # Draw rectangle (thickness 4) in BGR (yellow)
        cv2.rectangle(cv_img, (x1, y1), (x2, y2), (0, 255, 255), thickness=4) #original yellow color and thickness
        #cv2.rectangle(cv_img, (x1, y1), (x2, y2), (128, 128, 128), thickness=2) #Tara's code mod 4/6/24: grey outline for bounding box

        # Choose font params for large text
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = 2.0
        thickness = 4

        # Determine text size
        text = str(count)
        print(f"--- DRAW CHECK: Box {idx} total is {count}")  #debug statement
        expectedFemaleCounts = current_female_count
        print(f"---BOX Clump Expected Female Counts {expectedFemaleCounts}")
        (tw, th), baseline = cv2.getTextSize(text, font, font_scale, thickness)

        # Position text inside the top-left corner of the box with a margin
        tx, ty = x1 + 10, y1 + th + 10

        clump_cx = x1 + (x2-x1) // 2
        clump_cy = y1 + (y2-y1) // 2


        clump_metaData.append({
            "x1" : x1,
            "y1" : y1,
            "x2" : x2,
            "y2" : y2,
            "center_x" : clump_cx,
            "center_y" : clump_cy,
            "expected_female_count" : expectedFemaleCounts
        })

        #clump_hover_payload = {
           # "x1": x1,
           # "y1": y1,
           # "x2": x2,
           # "y2": y2,
           # "scores ": {
           #     "expected_female": float(expectedFemaleCounts)
           # }
        #}

        #seal_metadata.append(clump_hover_payload)

        # Draw black outline
        #cv2.putText(cv_img, text, (tx, ty), font, font_scale, (0,0,0), thickness+2, cv2.LINE_AA)

        # Draw yellow fill
        # Tara's code modification: excluding the yellow box titles FROM LAST YEAR for now
        #cv2.putText(cv_img, text, (tx, ty), font, font_scale, (0,255,255), thickness, cv2.LINE_AA)

        # print(f"Clump {idx+1}: {count} seals")
        # sys.stdout.flush()
    image = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)) #tara's code mod 4/6/2026
    draw = ImageDraw.Draw(image) #tara's code mod 4/6/2026


    #Tara's Modification: Update Site Column Counts Initialization
    #adultMale_total = 0
    #adultFemale_total = 0
    #youngSeal_total = 0
    #pup_total = 0
    #weaner_total = 0
    #juvenile_total = 0
    #other_total = 0
    #totalSeals=0




    #text font intialization here
    # Tara's Code Mod 4/12/2026: moving code to calculate the scaling BEFORE THE FOR LOOP
    img_w, img_h = base_image.size
    scale = max(1, int(math.sqrt(img_w // 1000)))

    # This forces a built-in font to be a specific size if the .ttf fails
    dynamic_font_size = int(60 * scale)
    try:
        font_main = ImageFont.truetype("arial.ttf", dynamic_font_size)
    except:
        # If the above fails, use this to at least see SOME text
        font_main = ImageFont.load_default(size=dynamic_font_size)  # Only works in newer Pillow versions

    #Tara's Code Modification: 4/5/2026 intializing arrays storing the centers of boxes for adult female and young seal classes on mosaic


    #Tara's code mod 4/28/2026:
    seal_metadata = []

    adultMaleIndiv_total = 0
    adultFemaleIndiv_total =0
    pup_Indiv_total = 0
    weaner_Indiv_total = 0
    youngSealIndiv_total = 0
    otherIndiv_total =0

    # Draw boxes around individual seals in blue
    for box in seal_boxes_dct.get(key, []):         #loops through every seal bounding box
        #original: outline = "white"
        #draw.rectangle(box, outline="blue", width=8) #draws visual bounding box on image
        x1,y1,x2,y2 = map(int, box) #Tara's Code Modification 3/12/2026: convert bounding box coordinate to integers
        seal_crop = base_image.crop((x1,y1,x2,y2)) #Tara's Code Modification 3/12/2026: extracts cropped seal image from the mosaic

        #img_w, img_h = base_image.size

        #Tara's Code Mod 4/12/2026: Calculate a scale factor (based on standard "1000px" width)
        #scale = max(1, img_w // 1000)
        draw.rectangle(box, outline="blue", width=8*scale)  # 4/12/2026: code moved here ~ draws visual bounding box on image

        with tempfile.NamedTemporaryFile(suffix=".jpg",delete=False) as tmp:  #Tara's Modification: temporarily saving the cropped image
            seal_crop.save(tmp.name)
            crop_path = tmp.name

        #Tara's code mod 5/18/2026:
        input_tensor = indiv_evals_transforms(seal_crop).unsqueeze(0).to(device)

        sealAgeSexClassNames = ["Adult Female", "Adult Male", "Young Seal"]
        max_ageSexClassification = ""
        sealClass_boxLabel = ""

        #Tara's code mod 5/18/2026:
        #running inference with daniels model:
        with torch.no_grad():
            outputs = individ_classif_model(input_tensor)
            probabilities = FF.softmax(outputs, dim=1)
            pure_proportions = probabilities.cpu().numpy()[0]
            rounded_proportions = np.round(pure_proportions)
            _, pred = torch.max(outputs, 1)
            predicted_class_idx = pred.item()
            max_ageSexClassification = sealAgeSexClassNames[predicted_class_idx]
            print(f"---Pure Proportions: {pure_proportions} | Maximum Age Sex Class: {max_ageSexClassification}")
            #updating the adult female, adult male, and young seal proportion count
            adultFemaleIndiv_total += pure_proportions[0]
            adultMaleIndiv_total += pure_proportions[1]
            #youngSealIndiv_total += pure_proportions[2]

            #Tara's Code Mod 5/21/26
            if max_ageSexClassification == sealAgeSexClassNames[0] :
                sealClass_boxLabel = "AF";
            elif max_ageSexClassification == sealAgeSexClassNames[1] :
                sealClass_boxLabel = "AM";
            else:
                sealClass_boxLabel = "YS";
            print(f"New Individual Model: Seal class box label {x1, y1, x2, y2} → {sealClass_boxLabel}")




            # Print the pure, raw logits and the final winning index to the terminal console
            #print(f"--- Raw Model Outputs (Logits): {outputs.cpu().numpy()} | Winner Index: {predicted_class_idx} ---")

        #tara's code mod 5/21/2026:
        updated_scores = {'adultfemale': float(pure_proportions[0]),
                          'adultmale':float(pure_proportions[1]),
                          'young_seal': float(pure_proportions[2]),
                          'other:': 0.0}

        #old individual model code delete this line eventually
        scores = predict_with_full_confidence(crop_path,project_name="individual-classification",version="1") #Tara's Modification: grabbing scores (proportions of every seal class) for each individual seal box

        #Tara's Code Mod 4/28/26
        seal_metadata.append({"x1": x1,"y1": y1, "x2": x2,"y2": y2, "scores": updated_scores})

        #Tara's Modification 4/4/2026: Printing Scores for every seal box
        print(f"Seal box {x1, y1, x2, y2} → {scores}")
        #Tara's Modification 4/4/2026: finding the key (age/sex classification) with the maximum score returned by the model
        #originalMax_ageSexClassification = max(scores, key=scores.get)
        #originalMax_ClassificationProportion = max(scores.values())
        #if originalMax_ClassificationProportion == 0.0:
        #    originalMax_ageSexClassification = 'Unknown'
        #print("Original Individual Model: class with maximum proportion outputted is " + originalMax_ageSexClassification)




        #Tara's Code Modification 4/5/2025 SFO Airport
        #Calculating Center Points of the Current Seal Box
        center_x = x1 + (x2-x1)//2
        center_y = y1 + (y2-y1)//2

        #Tara's modification 4/5/2026: Labelling every individual seal box based on Maximum Class Proportion

        #if max_ageSexClassification == "adultfemale":
            #sealClass_boxLabel = "AF"
            #af_centers.append((center_x,center_y))
       # elif max_ageSexClassification == "adultmale":
            #sealClass_boxLabel = "AM"
        #elif max_ageSexClassification == "young_seal":
           # sealClass_boxLabel = "YS"
            #ys_centers.append((center_x, center_y))
        #elif max_ageSexClassification == "Other":
            #sealClass_boxLabel = "O"
        #else:
            #sealClass_boxLabel = "U"
        #print("Seal Class Box Label:  " + sealClass_boxLabel)
        #print("X Center: " + str(center_x) + "  Y Center: " + str(center_y))



        # Tara's Code Modification 4/5/2026: displaying the seal label text above the boxes
        display_name = sealClass_boxLabel
        # 2. Setup colors and visibility (avoiding red/tiny text)
        text_main_color = (0, 0, 255)  # Red
        text_bg_color = (0, 0, 0, 160)  # Semi-transparent Black box for contrast
        # 3. Choose a different label font if needed (e.g., Bold)
        current_font = font_main
        # 4. Determine text size (needed for alignment)
        text_box = draw.textbbox((0, 0), display_name, font=current_font)
        text_w = text_box[2] - text_box[0]
        text_h = text_box[3] - text_box[1]
        # 5. --- INTENSIVE CLASH DETECTION & POSITIONING ---
        text_margin = 15 * scale  # Space between text and seal box
        # Initial guess: Placed ABOVE the box
        initial_ty = y1 - (text_h + text_margin)
        #VERTICAL CHECK:
        # We must respect the top edge of the entire image to prevent crop-off!
        IMAGE_PADDING_LIMIT = 30 * scale  # Pixels from top edge
        if initial_ty < IMAGE_PADDING_LIMIT:
            # CRASH at the top detected! Move label BELOW the box instead.
            current_ty = y2 + text_margin
            current_tx = x1 + (x2 - x1 - text_w) // 2  # Center horizontally
        else:
            # No top clash. Placement: Top, Centered
            current_ty = initial_ty
            current_tx = x1 + (x2 - x1 - text_w) // 2  # Center horizontally

        #HORIZONTAL CHECK
        # 1. Get image width (to prevent right-side crop off)
        # (Assumes img_w has been initialized from base_image.size above this)
        RIGHT_EDGE_LIMIT = img_w - (50 * scale)

        # 3. Prevent Left Edge crop-off (Corrects the "Initial Guess" made above)
        if current_tx < 10:
            current_tx = x1 + 5  # Align to left edge of box instead of centered

        # 4. Prevent Right Edge crop-off (Corrects the "Initial Guess" made above)
        if (current_tx + text_w) > RIGHT_EDGE_LIMIT:
            current_tx = x2 - text_w - 5  # Align to right edge of box
        # Final Position (tx, ty)
        text_pos = (current_tx, current_ty)
        # 6. --- CONTRASTING BACKGROUND BOX (High Visibility) ---
        # Define a slightly larger semi-transparent box for the text to sit in
        bg_margin = 8 * scale
        label_bg_box = [
            (text_pos[0] - bg_margin, text_pos[1] - bg_margin),
            (text_pos[0] + text_w + bg_margin, text_pos[1] + text_h + bg_margin + 5)
        ]
        # 7. --- DRAW FINAL TEXT ---
        draw.text(text_pos, display_name, fill=text_main_color, font=current_font)

        sys.stdout.flush()
        #cumulating total statistics by age and sex class
        #adultMaleIndiv_total += scores['adultmale'] #Tara's modification
        #adultFemaleIndiv_total += scores['adultfemale'] #Tara's modification
        #youngSealIndiv_total += scores['young_seal'] #Tara's Modification
        #otherIndiv_total += scores['Other'] #Tara's Modification 4/5/2026

    adultMale_total += adultMaleIndiv_total
    adultFemale_total += adultFemaleIndiv_total
    youngSeal_total += youngSealIndiv_total
    other_total += otherIndiv_total

    totalIndividalExpectedSealCount = adultMaleIndiv_total + adultFemaleIndiv_total + youngSealIndiv_total #Tara's Code Mod 5/12/2026
    print(f"Total Count of Individual Seals: {totalIndividalExpectedSealCount}")
    totalSeals = totalIndividalExpectedSealCount +  totalClumpExpectedSealCount      #Tara's Code Mod 5/12/26


    #seal_metaData and Clump_metaData are defined now
    adultFemale_centers = []  # Adult Female Array
    youngSeal_centers = []  # Young Seal Array
    cx = 0.0
    cy = 0.0

    #6/2/2026: Tara's Code Mod for Edges
    adultFemale_FourPoints = []
    youngSeal_FourPoints = []

    distance_threshold = 185.0

    for box in seal_metadata:

        #6/2/26 Tara's Code Mod
        x1 = box['x1']
        x2 = box['x2']
        y1 = box['y1']
        y2 = box['y2']

        scores = box['scores']
        max_class = max(scores, key = scores.get)

        if max_class == "young_seal":
            cx = box['x1'] + (box['x2'] - box['x1']) // 2
            cy = box['y1'] + (box['y2'] - box['y1']) // 2
            youngSeal_centers.append({"x": cx, "y": cy})

            youngSeal_FourPoints.append({"x1": x1, "x2": x2, "y1": y1, "y2": y2})
        elif max_class == "adultfemale":
            cx = box['x1'] + (box['x2'] - box['x1']) // 2
            cy = box['y1'] + (box['y2'] - box['y1']) // 2
            adultFemale_centers.append({"x": cx, "y": cy})

            adultFemale_FourPoints.append({"x1": x1, "x2": x2, "y1": y1, "y2": y2})
    #print(f"INDIVIDUAL box ADULT FEMALE centers: {adultFemale_centers}")
    #print(f"Individual box YOUNG SEAL centers: {youngSeal_centers}")




    for clumpBox in clump_metaData:
        clumpX1 = clumpBox['x1']
        clumpX2 = clumpBox['x2']
        clumpY1 = clumpBox['y1']
        clumpY2 = clumpBox['y2']
        expectedFemaleCount = clumpBox['expected_female_count']
        if expectedFemaleCount >= 0.75:
            cx = clumpBox['x1'] + (clumpBox['x2'] - clumpBox['x1']) // 2
            cy = clumpBox['y1'] + (clumpBox['y2'] -clumpBox['y1']) // 2
            adultFemale_centers.append({"x":cx, "y":cy})

            adultFemale_FourPoints.append({"x1": clumpX1, "x2": clumpX2, "y1": clumpY1, "y2": clumpY2})

    print(f"ADULT FEMALE 4 Points: {adultFemale_FourPoints}")
    print(f"INDIVIDUAL box Young Seal 4 Points: {youngSeal_FourPoints}")

    #Tara's Code Mod 6/2/26 Edge Distance Computation:
    assigned_label = ""
    for YSBox in youngSeal_FourPoints:

        #initializing start and end points for the young seal line:
        best_start = (0,0)
        best_end = (0,0)

        ys_x1 = YSBox["x1"]
        ys_x2 = YSBox["x2"]
        ys_y1 = YSBox["y1"]
        ys_y2 = YSBox["y2"]
        minPythagoreanDistance = 9999
        closest_afBox = None

        for AFBox in adultFemale_FourPoints:
            af_x1 = AFBox["x1"]
            af_x2 = AFBox["x2"]
            af_y1 = AFBox["y1"]
            af_y2 = AFBox["y2"]


            max_x1 = max(ys_x1, af_x1)
            min_x2 = min(ys_x2, af_x2)
            xDiff = max_x1 - min_x2
            deltaX = max(0,xDiff)

            max_y1 = max(ys_y1, af_y1)
            min_y2 = min(ys_y2, af_y2)
            yDiff = max_y1 - min_y2
            deltaY = max(0,yDiff)


            pythagoreanDistance = ((deltaX**2) + (deltaY**2)) ** 0.5
            if pythagoreanDistance < minPythagoreanDistance:
                minPythagoreanDistance = pythagoreanDistance
                closest_afBox = AFBox

                #finding center points of the lines
                ys_cx = (ys_x1 + ys_x2) // 2
                ys_cy = (ys_y1 + ys_y2) // 2

                #finding closest x coordinate of each box
                line_start_x = max(ys_x1, min(ys_cx, ys_x2))
                line_end_x = max(af_x1, min(ys_cx, af_x2))

                if ys_x2 < af_x1:  #pup is LEFT of the mother
                    line_start_x, line_end_x = ys_x2, af_x1
                elif af_x2 < ys_x1: #pup is to the RIGHT of the mother
                    line_start_x, line_end_x = ys_x1, af_x2

                #finding closest y coordinate of each box
                line_start_y = max(ys_y1, min(ys_cy, ys_y2))
                line_end_y = max(af_y1, min(ys_cy, af_y2))

                if ys_y2 < af_y1: #pup is completely above the mother
                    line_start_y, line_end_y = ys_y2, af_y1
                elif af_y2 < ys_y1: #pup is completely BELOW the mother
                    line_start_y, line_end_y = ys_y1, af_y2

                best_start = (int(line_start_x), int(line_start_y)) #start point
                best_end = (int(line_end_x), int(line_end_y))    #end point

                #calculating the midpoint of the lines
                #mid_x = (start_point[0] + end_point[0]) // 2
                #mid_y = (start_point[1] + end_point[1]) // 2




        if closest_afBox is not None:
            print(f"Closest Pythagorean Edge Distance for Young Seal calculated is {minPythagoreanDistance}")

            start_point = best_start
            end_point = best_end
            draw.line([start_point, end_point], fill=(255, 0, 0), width=int(10 * scale))

            mid_x = (start_point[0] + end_point[0]) // 2
            mid_y = (start_point[1] + end_point[1]) // 2

            display_distanceLabel = f"{minPythagoreanDistance:.1f} px"
            draw.text((mid_x, mid_y - (80 * scale)), display_distanceLabel, fill="black", font=font_main)



            if minPythagoreanDistance <= distance_threshold:
                assigned_label = "Pup"
                pup_Indiv_total += 1
                pup_total += 1
                print("classified as pup")
            else:
                assigned_label = "Weaner"
                weaner_Indiv_total += 1
                weaner_total += 1
                print("classified as weaner")



    #assigned_label = "";
    #for YSCenter in youngSeal_centers:
        #ysCenterX = YSCenter["x"]
        #ysCenterY = YSCenter["y"]
        #minEuclidianDistance = 9999
        #closest_af = None
        #for AFCenter in adultFemale_centers:
            #afCenterX = AFCenter["x"]
            #afCenterY = AFCenter["y"]
            #euclidianDistance = math.sqrt((ysCenterX - afCenterX) ** 2 + (ysCenterY - afCenterY) ** 2)
            #if euclidianDistance < minEuclidianDistance:
                #minEuclidianDistance = euclidianDistance
                #closest_af = AFCenter

        #if closest_af is not None:
            #minEuclidianDistance = round(math.sqrt((ysCenterX - afCenterX) ** 2 + (ysCenterY - afCenterY) ** 2), 2)
            #print(
                #f"DEBUG: Distance calculated is {minEuclidianDistance} (Type: {type(minEuclidianDistance)}). Threshold is {distance_threshold}")
            #if minEuclidianDistance <= distance_threshold:
                #assigned_label = "Pup"
                #pup_Indiv_total += 1
                #pup_total += 1
                #print("classified as pup")
            #else:
                #assigned_label = "Weaner"
                #weaner_Indiv_total += 1
                #weaner_total += 1
                #print("classified as weaner")
            #start_point = (ysCenterX, ysCenterY)
            #end_point = (closest_af["x"], closest_af["y"])

            #draw.line([start_point, end_point], fill=(255, 0, 0), width=int(10*scale))

            #calculating midpoints for text label center over line
            #mid_x = (ysCenterX + closest_af["x"]) // 2
            #mid_y = (ysCenterY + closest_af["y"]) // 2

            #displaying distance label over the line:
            #display_distanceLabel = f"{minEuclidianDistance:.1f} px"
            #draw.text(xy=(mid_x,mid_y-int(80*scale)), text=display_distanceLabel, fill="black", font=font_main)
    pupAndweanerTotal = pup_Indiv_total + weaner_Indiv_total
    totalIndividalExpectedSealCount += pupAndweanerTotal
    totalSeals = totalIndividalExpectedSealCount + totalClumpExpectedSealCount
    #totalSeals += pupAndweanerTotal














    #Tara's Code Modification 4/5/2025: euclidian distance and line drawing from YS to AF
    #euclidDistance = 0.0 #initialize euclidian distance to 0.0
    #proximity_threshold = 4000 * scale #initialize proximity threshold to 4000 (min prox threshold found was 3300)
    #for ys_pt in ys_centers: #iterate through EVERY YOUNG SEAL
        #closest_af = None #initialize closest adult female point to none
        #min_dist = 99999 #initialize minimum distance point to large value
        #for af_pt in af_centers: #iterate through every adult female

            #calculate distance between YS and AF:
            #euclidDistance = ((ys_pt[0] - af_pt[0]) ** 2 + (ys_pt[1] - af_pt[1]) ** 2) ** 0.5

            #if euclidDistance < min_dist: #finding the AF with minimum distance to Young Seal Here
                #min_dist = euclidDistance
                #closest_af = af_pt

        #prints nearest Adult Female to Young Seal
        #print(f"Young Seal at {ys_pt} | Nearest Female is {min_dist:.1f} pixels away")

        #draw line if closest adult female exists and closest adult female is within the proximity threshold:
        #if closest_af and min_dist < proximity_threshold:
            #Drawing line from Young Seal to Adult Female
            #draw.line([ys_pt, closest_af], fill=(255, 0, 0), width=10*scale)

            #calculating the mid point of the line drawn between the YS and AF
            #mid_x = (ys_pt[0] + closest_af[0]) // 2
            #mid_y = (ys_pt[1] + closest_af[1]) // 2

            #displaying the euclidian distance text above the lines
            #display_distanceLabel = f"{min_dist:.1f} px"
            #draw.text((mid_x, mid_y - (80*scale)), display_distanceLabel, fill="black", font=font_main)

    #print(f" Original Total Seals:  {total_seals} ")

    stats_dictAgeClass = {
        # "clumps": clump_sums.get(Path(temp_image_path).stem, 0),
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "seals": round(totalSeals,2),
        "adultmale": round(adultMale_total,2),
        "adultfemale": round(adultFemale_total,2),
        "pup": round(pup_total,2),
        "weaner" : round(weaner_total,2),
        "juvenile": 0,
        "youngseal" : round(youngSeal_total,2),
        #"other": round(other_total, 2)
    }

    
    # Convert back to PIL Image for return
    #image = Image.fromarray(cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB))
    boxed_image = image
    return base_image, boxed_image, stats_dictAgeClass, seal_metadata, clump_metaData, width, height






























