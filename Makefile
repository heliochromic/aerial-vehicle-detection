.PHONY: sync frames label label-grounding-dino label-sam3 label-yolo convert view train prune val finetune

# install dependencies from uv.lock into .venv
sync:
	uv sync

# make frames VIDEO_DIR=data/videos/test IMGS_DIR=data/imgs/test STRIDE=12
frames:
	uv run avd frames --video-dir "$(VIDEO_DIR)" --imgs-dir "$(IMGS_DIR)" --stride "$(STRIDE)"

label-grounding-dino label-sam3 label-yolo: IMGS_DIR = data/imgs
label-grounding-dino label-sam3 label-yolo: DATASETS_DIR = data/datasets
label-grounding-dino label-sam3 label-yolo: SPLITS = train test
label-grounding-dino label-sam3 label-yolo: DEBUG = 1
label-grounding-dino label-sam3 label-yolo: SLICE_WIDTH = 640
label-grounding-dino label-sam3 label-yolo: SLICE_HEIGHT = 360
label-grounding-dino label-sam3 label-yolo: OVERLAP = 0.5
label-grounding-dino label-sam3 label-yolo: NAME = $(LABELER)$(if $(SAHI),-sahi)

label-grounding-dino: LABELER = grounding-dino
label-grounding-dino: MODEL = IDEA-Research/grounding-dino-base
label-grounding-dino: PROMPT = vehicle.
label-grounding-dino: BOX_THRESHOLD = 0.2
label-grounding-dino: TEXT_THRESHOLD = 0.25

label-sam3: LABELER = sam3
label-sam3: MODEL = facebook/sam3
label-sam3: PROMPT = motorcycle. car. truck. bus.
label-sam3: BOX_THRESHOLD = 0.3

label-yolo: LABELER = yolo
label-yolo: MODEL = yolo26l.pt
label-yolo: PROMPT = bicycle. motorcycle. car. bus. truck.
label-yolo: BOX_THRESHOLD = 0.25

label-grounding-dino label-sam3 label-yolo: label

# make label-grounding-dino | label-sam3 | label-yolo [SAHI=1]
label:
	uv run avd label --labeler "$(LABELER)" --imgs-dir "$(IMGS_DIR)" --datasets-dir "$(DATASETS_DIR)" --splits $(SPLITS) \
		--model "$(MODEL)" --prompt "$(PROMPT)" \
		--box-threshold "$(BOX_THRESHOLD)" $(if $(TEXT_THRESHOLD),--text-threshold "$(TEXT_THRESHOLD)") $(if $(NAME),--name "$(NAME)") \
		$(if $(SAHI),--sahi --slice-width "$(SLICE_WIDTH)" --slice-height "$(SLICE_HEIGHT)" --overlap "$(OVERLAP)") \
		$(if $(DEBUG),--debug)

# make view DATASET_DIR=data/datasets/sam3-multiclass-dev SPLITS="train test" [PORT=8080]
view:
	uv run avd view --dataset-dir "$(DATASET_DIR)" --splits $(SPLITS) $(if $(PORT),--port "$(PORT)")

# SINGLE_CLASS=1 merges them all into `vehicle`
# make convert DATASET_DIR=data/datasets/sam3-multiclass OUT_DIR=data/datasets/sam3-multiclass-dev MIN_CONFIDENCE=0.5 STEP=2 [SINGLE_CLASS=1] [VAL=8968356]
convert:
	uv run avd convert --dataset-dir "$(DATASET_DIR)" --out-dir "$(OUT_DIR)" --min-confidence "$(MIN_CONFIDENCE)" --step "$(STEP)" $(if $(SINGLE_CLASS),--single-class) $(if $(VAL),--val "$(VAL)")

# distance metrics: DJI Mavic medium tele camera (diagonal FOV) and real class lengths in metres
train val finetune: DFOV = 35
train val finetune: LENGTHS = motorcycle=2.1 car=4.5 truck=8.0 bus=12.0

# make train DATASET_YAML=data/datasets/sam3-multiclass-dev/dataset.yaml
train: MODEL = $(CURDIR)/models/yolo11.yaml
train: PRETRAINED = $(if $(filter %.yaml,$(MODEL)),yolo11n.pt)
train: EPOCHS = 100
train: BATCH = 8
train: SCALE = 1.0 2.0
train: DEVICE = 0
train: OUT_DIR = runs
train:
	uv run avd train --dataset-yaml "$(DATASET_YAML)" --model "$(MODEL)" $(if $(PRETRAINED),--pretrained "$(PRETRAINED)") --epochs "$(EPOCHS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") \
		--batch "$(BATCH)" --scale $(SCALE) --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS)

# make prune WEIGHTS=runs/sam3-multiclass-dev/20261201125754Z/train/weights/best.pt OUT=runs/sam3-multiclass-dev/20261201125754Z/train/weights/pruned.pt [KEEP="9 12"]
prune: MAX_PARAMS = 500000
prune:
	uv run avd prune --weights "$(WEIGHTS)" --out "$(OUT)" --max-params "$(MAX_PARAMS)" $(if $(KEEP),--keep $(KEEP))

# make val DATASET_YAML=data/datasets/sam3-multiclass-dev/dataset.yaml WEIGHTS=runs/.../pruned.pt
val: BATCH = 8
val: DEVICE = 0
val: OUT_DIR = runs
val:
	uv run avd val --dataset-yaml "$(DATASET_YAML)" --weights "$(WEIGHTS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") --batch "$(BATCH)" --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS)

# make finetune DATASET_YAML=data/datasets/sam3-multiclass-dev/dataset.yaml WEIGHTS=runs/.../pruned.pt
finetune: EPOCHS = 100
finetune: BATCH = 8
finetune: SCALE = 1.0 2.5
finetune: DEVICE = 0
finetune: OUT_DIR = runs
finetune:
	uv run avd train --pruned --dataset-yaml "$(DATASET_YAML)" --model "$(WEIGHTS)" --epochs "$(EPOCHS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") \
		--batch "$(BATCH)" --scale $(SCALE) --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS)
