# Aerial vehicle detection

A vehicle detector with fewer than 500k parameters for drone footage, trained on model-generated labels.

p.s. this is a slightly updated readme file. i know about the 8 hours rule, but i reread it with a fresh mind the day after sending it, and i didn't like some parts and the lack of explanations, so i added them. if this is really a matter of principle, please look at the previous commit ([ae9b9bd](https://github.com/heliochromic/aerial-vehicle-detection/tree/ae9b9bd8ef20eb3497d0ac3f5cfc1d64cce71f80)) instead. it is almost the same, as i haven't changed the code or other assets, so the updated readme only has a bit more detail on my decisions.

p.s.2 i also forgot to mention that all videos were downloaded in 1920 × 1080 (and validation in 1920 × 1080) to keep the resolution consistent across images and to spend less time on inference. also, your company's only available daylight camera, the svitlych-662, has full hd resolution, so i took this into account

p.s.3 i had another fresh look at the metrics, and it is my mistake that i didn't do it during the 8 hours of the task. lowering back the min scale of the augmentation helped the model see small cars. the details are in the [Augmentation](#augmentation) section. the version made in the 8 hours is still in commit ([ae9b9bd](https://github.com/heliochromic/aerial-vehicle-detection/tree/ae9b9bd8ef20eb3497d0ac3f5cfc1d64cce71f80)).

## Setup

I installed [uv](https://docs.astral.sh/uv/) on my computer, and it manages Python 3.14 and all dependencies from `uv.lock`. I built and ran the whole pipeline on a RunPod pod with an NVIDIA L4 GPU. `make demo` also needs `ffmpeg`.

```bash
make sync
```

Put the Pexels clips into `data/videos/train/` and `data/videos/test/`.

## Data

| Role | Pexels clips | Frames (every 12th) |
|---|---|---|
| Train | 8968356, 5382494, 8457857, 3405804 | 207 |
| Eval | 13722963, plus a 2x2 tiled copy of it | 154 (77 + 77) |

I keep every 12th frame in both sets. This was a conscious decision. Neighboring frames are nearly identical, so using all of them would add little new information for the detector but would make training much slower. There is also no downstream multi-object tracking (MOT) here that would need consecutive frames. With more time, I would replace the fixed stride with an embedding-distance filter that keeps a frame only if it differs enough from those already kept.

The test video only has boxes at 0–200 m. `make tile` puts four half-size copies of each frame into one, to add data for the 200–400 m band in the test set.

```bash
make frames VIDEO_DIR=data/videos/train IMGS_DIR=data/imgs/train STRIDE=12
make tile VIDEO=data/videos/test/13722963_1080_1920_30fps.mp4
make frames VIDEO_DIR=data/videos/test IMGS_DIR=data/imgs/test STRIDE=12
```

## Labels

I tried 3 auto-labeling models and spent a lot of time getting them all to work. The task does not allow ready-made drone datasets, so I did not use them, not even to test auto-labeling. If I could, I would run all 3 models on such a labeled dataset and pick the best one based on the results. Without it, I had to compare them by eye, which makes it hard to know which one is really the best. 

I chose **SAM 3 without SAHI**, because the other models produced more false positives. SAHI did not improve boxes much, added more false positives and took much more time to inference. There are few enough samples to correct by hand. At scale, I would tune the prompt, confidence thresholds and SAHI parameters on a labeled set, if available.

| Labeler | Model | Score threshold | Boxes, full frame | Boxes, SAHI |
|---|---|---|---:|---:|
| Grounding DINO | `grounding-dino-base` | box 0.2, text 0.25 | 3755 | 4487 |
| SAM 3 | `facebook/sam3` | 0.3 | 3576 | 4862 |
| YOLO (COCO) | `yolo26l` | 0.25 | 613 | 2440 |

Box counts are raw output on the same 104 train frames, so they do not measure quality. SAHI uses 640x360 tiles with 50% overlap, plus the full frame.

SAM 3 is an open-vocabulary model driven by text prompts, so instead of a single `vehicle` prompt I used the 4 classes seen in the train videos: car, motorcycle, bus and truck. This helped improve the labels (especially for the motorcycle class, as motorcycles were detected poorly with the `vehicle` prompt, but with multiple classes SAM 3 started to see them with much higher confidence) and estimate distance, since vehicle lengths differ. The final YOLO11n-based detector merges them into one `vehicle` class.

| Single `vehicle` prompt | 4 class prompts |
|:---:|:---:|
| <img src="assets/singleclass.jpg" alt="Labels with a single vehicle prompt" width="450"> | <img src="assets/multiclass.jpg" alt="Labels with four class prompts" width="450"> |

This produced 9112 raw boxes on 207 train frames. Of overlapping boxes (IoU > 0.5), only the highest-scoring one is kept.

```bash
make label-sam3 NAME=sam3-multiclass
```

### Review and correction


I used FiftyOne to review the labels clip by clip.

I added a `--debug` flag for the `make label-sam3` command, which adds a confidence score to each bbox prediction. This helped me use the FiftyOne UI to select the most accurate threshold I could find by eye. I decided to stop at 0.3, because I would rather get more false positives and remove them than set a high confidence threshold and miss some vehicles in rural areas.

- **Confidence 0.3:** at this SAM 3 threshold, 3405804 and 5382494 had 1–2 false positives per frame. I removed them by hand in FiftyOne. On a dataset this small it was faster than improving the auto-labeling pipeline, which I could not even measure without a labeled set.
- **3405804 (urban intersection):** motorcycles were the hardest. At a high confidence threshold many of them were missed, and at a low one their boxes started to merge.
- **5382494 (rural highway, light traffic):** false positives in the rural surroundings.
- **8457857 (simple highway, top-down):** some trucks still get two boxes instead of one large box, and roadside equipment was labeled as a truck.

  ![Two boxes on one truck](assets/two-bboxes-per-truck.jpg)

- **8968356 (highway interchange):** labels were fine, even for the many small objects. The only issue was the model switching between truck and bus across frames, which matters little because the final detector has one class.
- **Test video:** SAM 3 worked very well, and I found no problems.

In total, I removed about 220 boxes of the 9112 raw ones on the train clips, added about 20, and fixed about 40 (changed the class or the size). I did not change anything on the test video. I counted this by comparing the raw SAM 3 labels with the final ones, so the numbers are approximate.

`make convert` turns the raw SAM 3 output, which has a confidence score for each box, into a regular YOLO dataset, so it drops boxes below `MIN_CONFIDENCE`
```bash
make convert DATASET_DIR=data/datasets/sam3-multiclass OUT_DIR=data/datasets/sam3-multiclass-no-val MIN_CONFIDENCE=0.3 STEP=1
make view DATASET_DIR=data/datasets/sam3-multiclass-no-val SPLITS="train test"
```

## Eval setup

The clips have no distance information, so I estimate it for every ground-truth box from its size in pixels, and use it to put the box into 0–200 m or 200–400 m. Boxes farther than 400 m are not counted.

I assume a pinhole camera. The real camera is unknown, so I assumed it is a DJI Mavic with a medium tele camera, which has a diagonal field of view (DFOV) of 35°. The focal length is `f = diagonal_px / (2 · tan(DFOV / 2))`, about 3493 px, and the distance is

`distance = f · real_length / box_px`,

where `box_px` is the long side of the box. The length comes from the SAM 3 class, with assumed sizes: motorcycle 2.1 m, car 4.5 m, truck 8 m, bus 12 m. For example, a car with a 100 px box is about 157 m away. A on eval false positive has no class, so I treat it as a car.

The original test video has almost no vehicles at 200–400 m (222 boxes in the first band, 8 in the second). So I added a copy where every frame is four half-size copies of itself (`make tile`). The vehicles are half the size, so the estimated distance doubles. Together, the test set has 797 boxes in 0–200 m, 300 in 200–400 m (292 from the tiled copy), and 30 farther. The bands depend on the assumed FOV, and the tiled copy only imitates distance. It has no real long-range details, and every vehicle appears 4 times.

A detection is a true positive if its IoU with a ground-truth box is at least 0.5, and each box can be matched only once. It goes to the band of that box. A detection without a match is a false positive, and a box without one is missed. Time to first detection is the time from the first vehicle appearing in a band to the first correct detection in it, averaged over the two test clips (the original and the tiled one). Frames are 0.4 s apart, so it cannot be more precise than that. I count false alarms per minute of the source video, not per evaluated frame: I take every 12th frame, so each one stands for 12 / fps seconds, and the formula is `FP × 60 × fps / (N_frames × step)`. The task's `FP × 60 / N_frames` would treat every frame as one second.

## Training

Fine-tuning a model on only 4 videos, where most of the frames look the same, is not easy. A random train/validation split would put similar frames from one sequence in both sets, which is data leakage. A split into 3 train and 1 validation sequences is also not an option, because the sequences differ in object size, gimbal angle and camera position, and the result would depend on which one I pick. So, in the best tradition of Kaggle competitions with limited data, I used cross-validation.. I hold out each sequence once as validation and train on the other 3.

All folds use the same settings and number of epochs, and I take the last checkpoint, so nothing is selected on the held-out sequence. It is also the validation split, so I can follow the training curves on it. Then each model predicts its held-out sequence at a very low confidence, I pool the predictions of all 4 folds, and I choose the threshold with the best F1 over all boxes, at any distance. It is chosen only on train sequences, so the test video takes no part in it. Finally, I train a new model on all 4 sequences with the same settings and evaluate it on the test video with this threshold.

At first I ran all of this with the original YOLO11n config, which has 2,590,035 parameters with one class, far above the 500k limit. I tried to generate structured pruning code, but in the limited time I could not make it work properly and understand it. So I reduced the size by hand, in a copy of the config, `models/yolo11-new-scales.yaml`:

| | Original | New |
|---|---:|---:|
| Width multiplier | 0.25 | 0.1875 |
| Max channels | 1024 | 256 |
| Depth multiplier | 0.50 | 0.50 |
| Parameters | 2,590,035 | 436,347 |

For reference, the first run with the original 2.6M model gave these results on the test video, at the confidence threshold of 0.038 chosen by CV:

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Detection rate, TP / (TP + FN) | 0.99 | 0.94 |
| Precision, TP / (TP + FP) | 0.83 | 0.30 |
| False alarms / min of source video | 159.74 | 643.83 |
| Time to first detection, s | 0.00 | 0.40 |
| mAP@0.5 | 0.98 | 0.83 |
| TP / FP / ground truth | 791 / 164 / 797 | 281 / 661 / 300 |

We can see poor precision on small objects, as at 200–400 m only about 3 detections in 10 are correct, so increasing the confidence threshold might help to find a better balance. It would remove many false positives, but some weak true detections would be lost too. The new threshold should still be chosen on train data only, for example with a metric that gives precision more weight than F1, but this is kind of cherry picking, so the best solution is still to play more with data, in my opinion.

The architecture is the same, just narrower. I still start from the COCO `yolo11n.pt`, but only about 28% of the weights have the same shape in the narrower network, so most of it trains from scratch. I then reran CV and the final training with this model.

```bash
make cv DATASET_YAML=data/datasets/sam3-multiclass-no-val/dataset.yaml MODEL=models/yolo11-new-scales.yaml
make final CV=runs/sam3-multiclass-no-val/<time>/cv.json
```

Training without CV is also possible: `make convert` with `VAL=<clip>` holds out one train sequence as validation, and `make train` keeps the best epoch and chooses the threshold on it. It is faster, but the result depends on which sequence I hold out, which is why I used CV.

```bash
make convert DATASET_DIR=data/datasets/sam3-multiclass OUT_DIR=data/datasets/sam3-multiclass-val MIN_CONFIDENCE=0.3 STEP=1 VAL=8968356
make train DATASET_YAML=data/datasets/sam3-multiclass-val/dataset.yaml
```

### Augmentation

I kept the default Ultralytics augmentations except the scale. After the first CV run, on the held-out train sequences and not on the test video, I saw that the model struggles with the many small objects, especially when the data it trains on has few bigger examples of vehicles. So I replaced the default scale range of 0.5–1.5x with 1.5–4x, which only enlarges the images. Vehicles in the training data are already hard to see, so making them even smaller would not help, while enlarged copies give the model bigger examples with a shape that is easier to learn. If a person can't see a vehicle in a frame, in most cases no model will find it there with high confidence either. No setting was chosen by looking at the test video.

Later, after another fresh look at the metrics (see p.s.3), I tried lowering the min scale from 1.5 to 0.5 (`SCALE="0.5 4.0"`), so the model also sees shrunk copies of the frames. On the CV fold where 8968356 is the validation clip, the 1.5–4 model found almost no cars, while the 0.5–4 model sees many of the small ones and with higher confidence. At the last epoch mAP@0.5 went from 0.0002 to 0.029 and precision from 0.0006 to 0.16. The threshold chosen by CV went up from 0.064 to 0.147.

| CV fold 8968356, scale 1.5–4 | CV fold 8968356, scale 0.5–4 |
|:---:|:---:|
| <img src="assets/val_batch1_pred_8968356_scale_1.5-4.jpg" alt="Fold 8968356 predictions, scale 1.5-4" width="450"> | <img src="assets/val_batch1_pred_8968356_scale_0.5-4.jpg" alt="Fold 8968356 predictions, scale 0.5-4" width="450"> |

## Results

Parameters: 436,347. Confidence threshold: 0.064, chosen by CV. Weights: [Google Drive](https://drive.google.com/drive/folders/1z5Yifg1EL0ktqcLFpSf3VkdUt93W08Pw?usp=drive_link). Architecture: [`models/yolo11-new-scales.yaml`](models/yolo11-new-scales.yaml), a narrower YOLO11n.

| Metric | 0–200 m | 200–400 m |
|---|---:|---:|
| Detection rate, TP / (TP + FN) | 0.93 | 0.86 |
| Precision, TP / (TP + FP) | 0.46 | 0.11 |
| False alarms / min of source video | 854.22 | 2100.00 |
| Time to first detection, s | 0.00 | 0.00 |
| mAP@0.5 (bonus) | 0.60 | 0.24 |
| TP / FP / ground truth | 745 / 877 / 797 | 258 / 2156 / 300 |

The model finds most of the vehicles in both bands, but with many false alarms, especially at 200–400 m, where only 1 detection in 9 is correct. The reason is the low confidence threshold that CV gave. It keeps recall high but ruins precision, so it is definitely not the best trade-off. I did not change it after seeing these numbers, because the threshold must be chosen on train data only, not on the test video. As well we can improve results by selecting augmentations, but without looking at test it's hard to pick the right ones, so I skipped this step, on CV I can't highlight the definite problems I can fix with them.

Examples from the test video, with the ground truth on the left and the predictions on the right:

| Ground truth | Predictions |
|:---:|:---:|
| <img src="assets/val_batch1_labels.jpg" alt="Ground truth on test frames" width="320"> | <img src="assets/val_batch1_pred.jpg" alt="Predictions on test frames" width="320"> |

The detector running on the whole test video, at the same confidence threshold: [assets/demo.mp4](assets/demo.mp4).

```bash
make demo SOURCE=data/videos/test/13722963_1080_1920_30fps.mp4 WEIGHTS=<weights> CONF=0.0635
```

### Additional: scale 0.5–4

Test video metrics of the final models with both scale ranges (see [Augmentation](#augmentation)), each at its own CV threshold. The 1.5–4 columns repeat the [Results](#results) above. The two runs have slightly different ground-truth counts, so the comparison is not exact.

| Metric | 1.5–4, 0–200 m | 1.5–4, 200–400 m | 0.5–4, 0–200 m | 0.5–4, 200–400 m |
|---|---:|---:|---:|---:|
| Confidence threshold | 0.064 | 0.064 | 0.147 | 0.147 |
| Detection rate, TP / (TP + FN) | 0.93 | 0.86 | 0.40 | 0.79 |
| Precision, TP / (TP + FP) | 0.46 | 0.11 | 0.70 | 0.17 |
| False alarms / min of source video | 854.22 | 2100.00 | 134.42 | 1134.74 |
| Time to first detection, s | 0.00 | 0.00 | 0.80 | 0.40 |
| mAP@0.5 | 0.60 | 0.24 | 0.60 | 0.18 |
| TP / FP / ground truth | 745 / 877 / 797 | 258 / 2156 / 300 | 321 / 138 / 801 | 232 / 1165 / 293 |

The 0.5–4 detector running on the whole test video, at its confidence threshold of 0.147: [assets/demo_with_small_scales.mp4](assets/demo_with_small_scales.mp4).

## What's next

Here are a few improvements I would make:

1. Implement structured pruning. Instead of just reducing the channels and the width of all layers equally, it would remove the least important ones, which should keep the performance higher at the same size. I read that it should work, but in this task I did not have the skills to get it working the first time. Also this would allow to ship this solution for every model, no matter is this yolo5n or yolo26n
2. Evaluate the auto-labeling pipelines on labeled data. I understand where this task will be read, and I realize that a big labeled set may not be available when dealing with military-related data. However, measuring each solution on a close domain would make the choice more confident and better justified, and it seems better to me than choosing by eye and fixing the labels by hand.
3. Use an embedding-distance filter to choose the frames. Now the stride of 12 is just my guess, and the filter would allow me to build a dataset with higher variance in the embeddings.
4. Smooth the detections over time, for example with tracking, to remove false alarms that appear for only one frame.
5. Add more videos to the train and validation sets to make the data more diverse. There are only 4 train clips now, and they differ a lot in object size, gimbal angle and camera position.

### AI usage

I used Claude mainly to help write code and to quickly prototype different approaches. I tried to keep the code clean, easy to understand and easy to maintain. I also used it to fix the grammar and the logic of this README. 
