.PHONY: sync tile frames label label-grounding-dino label-sam3 label-yolo convert view train cv final val predict demo

sync:
	uv sync

# 2x2 tiled copy of a video: every frame is four half-size copies, so vehicles look twice as far
# make tile VIDEO=data/videos/test/13722963_1080_1920_30fps.mp4
tile:
	uv run avd tile --video "$(VIDEO)"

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

# make view DATASET_DIR=data/datasets/sam3-multiclass-no-val SPLITS="train test" [PORT=8080]
view:
	uv run avd view --dataset-dir "$(DATASET_DIR)" --splits $(SPLITS) $(if $(PORT),--port "$(PORT)")

# make convert DATASET_DIR=data/datasets/sam3-multiclass OUT_DIR=data/datasets/sam3-multiclass-no-val MIN_CONFIDENCE=0.3 STEP=1 [SINGLE_CLASS=1 merges all classes into `vehicle`] [VAL=8968356]
convert:
	uv run avd convert --dataset-dir "$(DATASET_DIR)" --out-dir "$(OUT_DIR)" --min-confidence "$(MIN_CONFIDENCE)" --step "$(STEP)" $(if $(SINGLE_CLASS),--single-class) $(if $(VAL),--val "$(VAL)")

# distance metrics: DJI Mavic medium tele camera (diagonal FOV) and real class lengths in metres
train cv val: DFOV = 35
train cv val: LENGTHS = motorcycle=2.1 car=4.5 truck=8.0 bus=12.0

# make train DATASET_YAML=data/datasets/sam3-multiclass-no-val/dataset.yaml
train: MODEL = $(CURDIR)/models/yolo11-new-scales.yaml
train: PRETRAINED = $(if $(filter %.yaml,$(MODEL)),yolo11n.pt)
train: EPOCHS = 50
train: BATCH = 16
train: SCALE = 1.5 4.0
train: DEVICE = 0
train: OUT_DIR = runs
train:
	uv run avd train --dataset-yaml "$(DATASET_YAML)" --model "$(MODEL)" $(if $(PRETRAINED),--pretrained "$(PRETRAINED)") --epochs "$(EPOCHS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") \
		--batch "$(BATCH)" --scale $(SCALE) --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS)

# leave-one-clip-out over the train clips; the test split is not used
# make cv DATASET_YAML=data/datasets/sam3-multiclass-no-val/dataset.yaml [SCALE="0.8 2.5"]
cv: MODEL = $(CURDIR)/models/yolo11-new-scales.yaml
cv: PRETRAINED = yolo11n.pt
cv: EPOCHS = 50
cv: BATCH = 16
cv: SCALE = 1.5 4.0
cv: SEED = 0
cv: DEVICE = 0
cv: OUT_DIR = runs
cv:
	uv run avd cv --dataset-yaml "$(DATASET_YAML)" --model "$(MODEL)" $(if $(PRETRAINED),--pretrained "$(PRETRAINED)") --epochs "$(EPOCHS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") \
		--batch "$(BATCH)" --scale $(SCALE) --seed "$(SEED)" --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS)

# train on all clips with the settings and threshold of a cv run, then evaluate test
# make final CV=runs/sam3-multiclass-no-val/<time>/cv.json
final: DEVICE = 0
final:
	uv run avd final --cv "$(CV)" --device "$(DEVICE)"

# make val DATASET_YAML=data/datasets/sam3-multiclass-no-val/dataset.yaml WEIGHTS=runs/.../best.pt
val: BATCH = 16
val: DEVICE = 0
val: OUT_DIR = runs
val:
	uv run avd val --dataset-yaml "$(DATASET_YAML)" --weights "$(WEIGHTS)" $(if $(IMGSZ),--imgsz "$(IMGSZ)") --batch "$(BATCH)" --device "$(DEVICE)" --out-dir "$(OUT_DIR)" --dfov "$(DFOV)" --lengths $(LENGTHS) $(if $(CONF),--conf "$(CONF)")

# copy of a video with the detections drawn
# make predict SOURCE=data/videos/test/13722963_1080_1920_30fps.mp4 WEIGHTS=runs/.../last.pt CONF=0.064 OUT=runs/predict.mp4
predict:
	uv run avd predict --source "$(SOURCE)" --weights "$(WEIGHTS)" --conf "$(CONF)" --out "$(OUT)"

# `predict`, then downscaled and compressed with ffmpeg into assets/demo.mp4
# make demo SOURCE=data/videos/test/13722963_1080_1920_30fps.mp4 WEIGHTS=runs/.../last.pt CONF=0.064
demo: OUT = assets/demo.mp4
demo: WIDTH = 540
demo:
	uv run avd predict --source "$(SOURCE)" --weights "$(WEIGHTS)" --conf "$(CONF)" --out "$(OUT).raw.mp4"
	ffmpeg -y -loglevel error -i "$(OUT).raw.mp4" -vf "scale=$(WIDTH):-2" -c:v libx264 -crf 30 -pix_fmt yuv420p -movflags +faststart "$(OUT)"
	rm "$(OUT).raw.mp4"
