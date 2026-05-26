# coco-fsod-builder
A toolkit to extract exact K-shot (N-way) subsets from the COCO dataset for Few-Shot Object Detection (FSOD) pipelines.

## Coco Data Download
```bash
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip

unzip annotations_trainval2017.zip
```

## Env
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Create BASE and NOVEL datasets
```bash
python split_base_novel.py \
    -i annotations/instances_train2017.json \
    -b annotations/instances_train2017_base.json \
    -n annotations/instances_train2017_novel.json
```
## Generate k-shot dataset
```bash
python generate_k_shot.py \
    -i annotations/instances_train2017_novel.json \
    -o annotations/instances_train2017_10shot_novel.json \
    -k 10 \
    -v
```
