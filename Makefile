.PHONY: sync frames

# install dependencies from uv.lock into .venv
sync:
	uv sync

# make frames VIDEO_DIR=data/videos/train IMGS_DIR=data/imgs/train STRIDE=12
frames:
	uv run avd frames --video-dir "$(VIDEO_DIR)" --imgs-dir "$(IMGS_DIR)" --stride "$(STRIDE)"
