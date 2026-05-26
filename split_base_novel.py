import orjson
from tqdm import tqdm
import argparse
import os

# 60 base classes for FSOD, selected from COCO 80 classes
BASE_CLASSES = [
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", 
    "truck", "boat", "traffic light", "fire hydrant", "stop sign", 
    "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", 
    "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella", 
    "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", 
    "sports ball", "kite", "baseball bat", "baseball glove", "skateboard", 
    "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", 
    "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange", 
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", 
    "couch", "potted plant", "bed", "dining table", "toilet", "tv", 
    "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave", 
    "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", 
    "scissors", "teddy bear", "hair drier", "toothbrush"
]

# 20 novel classes for FSOD, compatible with PASCAL VOC
NOVEL_CLASSES = [
    "airplane", "bicycle", "bird", "boat", "bottle", "bus", "car", "cat", 
    "chair", "cow", "dining table", "dog", "horse", "motorcycle", "person", 
    "potted plant", "sheep", "couch", "train", "tv"
]

def create_label_split_datasets(input_json, output_base_json, output_novel_json):
    print(f"Loading {input_json}...")
    with open(input_json, 'rb') as f:
        data = orjson.loads(f.read())

    base_category_ids = set()
    novel_category_ids = set()
    base_categories = []
    novel_categories = []
    
    all_categories_by_name = {cat['name']: cat for cat in data['categories']}
    
    for name in BASE_CLASSES:
        if name in all_categories_by_name:
            cat = all_categories_by_name[name]
            if cat['name'] not in NOVEL_CLASSES:
                base_category_ids.add(cat['id'])
                base_categories.append(cat)

    for name in NOVEL_CLASSES:
        if name in all_categories_by_name:
            cat = all_categories_by_name[name]
            novel_category_ids.add(cat['id'])
            novel_categories.append(cat)

    print(f"Base Categories: {len(base_category_ids)}")
    print(f"Novel Categories: {len(novel_category_ids)}")

    base_annotations = []
    novel_annotations = []
    print("Splitting annotations...")
    for ann in tqdm(data['annotations']):
        if ann['category_id'] in base_category_ids:
            base_annotations.append(ann)
        elif ann['category_id'] in novel_category_ids:
            novel_annotations.append(ann)

    # Create Base dataset
    valid_base_image_ids = set(ann['image_id'] for ann in base_annotations)
    base_images = [img for img in data['images'] if img['id'] in valid_base_image_ids]

    base_data = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": base_images,
        "annotations": base_annotations,
        "categories": base_categories
    }

    output_dir_base = os.path.dirname(output_base_json)
    if output_dir_base:
        os.makedirs(output_dir_base, exist_ok=True)
    with open(output_base_json, 'wb') as f:
        f.write(orjson.dumps(base_data))
    print(f"Saved {len(base_annotations)} base annotations and {len(base_images)} images to {output_base_json}")

    # Create Novel dataset
    valid_novel_image_ids = set(ann['image_id'] for ann in novel_annotations)
    novel_images = [img for img in data['images'] if img['id'] in valid_novel_image_ids]

    novel_data = {
        "info": data.get("info", {}),
        "licenses": data.get("licenses", []),
        "images": novel_images,
        "annotations": novel_annotations,
        "categories": novel_categories
    }

    output_dir_novel = os.path.dirname(output_novel_json)
    if output_dir_novel:
        os.makedirs(output_dir_novel, exist_ok=True)
    with open(output_novel_json, 'wb') as f:
        f.write(orjson.dumps(novel_data))
    print(f"Saved {len(novel_annotations)} novel annotations and {len(novel_images)} images to {output_novel_json}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Split COCO dataset into Base and Novel sets for FSOD")
    parser.add_argument("-i", "--input", type=str, required=True, default='annotations/instances_train2017.json', help="Path to original instances_train2017.json")
    parser.add_argument("-b", "--output-base", type=str, required=True, default='annotations/instances_train2017_base.json', help="Path to output base dataset json")
    parser.add_argument("-n", "--output-novel", type=str, required=True, default='annotations/instances_train2017_novel.json', help="Path to output novel dataset json")
    
    args = parser.parse_args()
    create_label_split_datasets(args.input, args.output_base, args.output_novel)