.PHONY: sync frames label label-grounding-dino label-sam3 label-yolo debug-to-dev view

# install dependencies from uv.lock into .venv
sync:
	uv sync

# make frames VIDEO_DIR=data/videos/val IMGS_DIR=data/imgs/val STRIDE=6
frames:
	uv run avd frames --video-dir "$(VIDEO_DIR)" --imgs-dir "$(IMGS_DIR)" --stride "$(STRIDE)"

label-grounding-dino label-sam3 label-yolo: IMGS_DIR = data/imgs
label-grounding-dino label-sam3 label-yolo: DATASETS_DIR = data/datasets
label-grounding-dino label-sam3 label-yolo: SPLITS = train val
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
label-sam3: PROMPT = vehicle.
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

# make view DATASET_DIR=data/datasets/sam3 SPLITS="train val" [PORT=8080]
view:
	uv run avd view --dataset-dir "$(DATASET_DIR)" --splits $(SPLITS) $(if $(PORT),--port "$(PORT)")

# make debug-to-dev DATASET_DIR=data/datasets/sam3 OUT_DIR=data/datasets/sam3-filtered MIN_CONFIDENCE=0.5 STEP=5
debug-to-dev:
	uv run avd filter --dataset-dir "$(DATASET_DIR)" --out-dir "$(OUT_DIR)" --min-confidence "$(MIN_CONFIDENCE)" --step "$(STEP)"
