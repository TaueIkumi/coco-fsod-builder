import orjson
import random
import argparse
from collections import defaultdict
import os
import matplotlib.pyplot as plt
import pandas as pd
from tqdm import tqdm

def create_k_shot_dataset(input_json, output_json, shots, seed, visualize):
    print(f"Loading annotations from {input_json}...")
    with open(input_json, 'rb') as f:
        coco_data = orjson.loads(f.read())

    random.seed(seed)

    cat_to_anns = defaultdict(list)
    print("Processing annotations...")
    for ann in tqdm(coco_data['annotations']):
        cat_to_anns[ann['category_id']].append(ann)

    selected_annotations = []
    selected_image_ids = set()

    print(f"Sampling {shots} shots per category (Seed: {seed})...")
    for cat_id, anns in tqdm(cat_to_anns.items()):
        random.shuffle(anns)
        
        sampled_anns = anns[:shots]
        selected_annotations.extend(sampled_anns)
        
        for ann in sampled_anns:
            selected_image_ids.add(ann['image_id'])

    selected_images = [
        img for img in coco_data['images'] 
        if img['id'] in selected_image_ids
    ]

    fsod_data = {
        "info": coco_data.get("info", {}),
        "licenses": coco_data.get("licenses", []),
        "images": selected_images,
        "annotations": selected_annotations,
        "categories": coco_data['categories']
    }

    output_dir = os.path.dirname(output_json)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    print(f"Saving to {output_json}...")
    with open(output_json, 'wb') as f:
        f.write(orjson.dumps(fsod_data))
    
    print(f"Saved {len(selected_annotations)} annotations and {len(selected_images)} images to {output_json}")

    if visualize:
        print("Generating category distribution plot...")
        cat_id_to_name = {cat['id']: cat['name'] for cat in coco_data['categories']}
        
        counts = defaultdict(int)
        for ann in selected_annotations:
            counts[ann['category_id']] += 1
            
        cat_names = [cat_id_to_name.get(cat_id, 'Unknown') for cat_id in counts.keys()]
        
        df = pd.DataFrame({
            'Category': cat_names,
            'Count': list(counts.values())
        })
        
        df = df.sort_values('Count', ascending=False)
        
        plt.figure(figsize=(20, 10))
        plt.bar(df['Category'], df['Count'])
        plt.xlabel("Category")
        plt.ylabel("Number of instances")
        plt.title("Number of instances per category in the generated dataset")
        plt.xticks(rotation=90)
        plt.tight_layout()
        
        output_plot_path = os.path.splitext(output_json)[0] + "_distribution.png"
        plt.savefig(output_plot_path)
        print(f"Saved category distribution plot to {output_plot_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate K-shot COCO dataset for FSOD")
    parser.add_argument("-i", "--input", type=str, required=True, help="Path to original instances_train2017.json")
    parser.add_argument("-o", "--output", type=str, required=True, help="Path to output json")
    parser.add_argument("-k", "--shots", type=int, default=10, help="Number of instances per category (e.g., 10)")
    parser.add_argument("-s", "--seed", type=int, default=42, help="Random seed for reproducibility")
    parser.add_argument("-v", "--visualize", action="store_true", help="Visualize category distribution")
    
    args = parser.parse_args()
    create_k_shot_dataset(args.input, args.output, args.shots, args.seed, args.visualize)