.PHONY: sync frames label view

# install dependencies from uv.lock into .venv
sync:
	uv sync

# make frames VIDEO_DIR=data/videos/val IMGS_DIR=data/imgs/val STRIDE=6
frames:
	uv run avd frames --video-dir "$(VIDEO_DIR)" --imgs-dir "$(IMGS_DIR)" --stride "$(STRIDE)"

# make label IMGS_DIR=data/imgs DATASETS_DIR=data/datasets SPLITS="train val" MODEL=IDEA-Research/grounding-dino-base PROMPT="car. truck. bus. motorcycle." CLASS_NAME=vehicle BOX_THRESHOLD=0.3 TEXT_THRESHOLD=0.25 [NAME=demo] [CONFIDENCE=1] [SAHI=1 SLICE_WIDTH=640 SLICE_HEIGHT=360 OVERLAP=0.25]
# make label IMGS_DIR=data/imgs DATASETS_DIR=data/datasets SPLITS="train val" MODEL=IDEA-Research/grounding-dino-base PROMPT="car. truck. bus. motorcycle." CLASS_NAME=vehicle BOX_THRESHOLD=0.3 TEXT_THRESHOLD=0.25 [NAME=demo] [CONFIDENCE=1]
label:
	uv run avd label --imgs-dir "$(IMGS_DIR)" --datasets-dir "$(DATASETS_DIR)" --splits $(SPLITS) \
		--model "$(MODEL)" --prompt "$(PROMPT)" --class-name "$(CLASS_NAME)" \
		--box-threshold "$(BOX_THRESHOLD)" --text-threshold "$(TEXT_THRESHOLD)" $(if $(NAME),--name "$(NAME)") $(if $(CONFIDENCE),--confidence) \
		$(if $(SAHI),--sahi --slice-width "$(SLICE_WIDTH)" --slice-height "$(SLICE_HEIGHT)" --overlap "$(OVERLAP)")

# make view DATASET_DIR=data/datasets/vehicles_conf SPLITS="train val" [PORT=8080]
view:
	uv run avd view --dataset-dir "$(DATASET_DIR)" --splits $(SPLITS) $(if $(PORT),--port "$(PORT)")
