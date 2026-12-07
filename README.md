# ReVisionLLM
[ReVisionLLM: Recursive Vision-Language Model for Temporal Grounding in Hour-Long Videos](https://arxiv.org/pdf/2411.14901) 

Tanveer Hannan Md Mohaiminul Islam  Jindong Gu Thomas Seidl Gedas Bertasius

Accepted by **CVPR 2025**

[[Website](https://sites.google.com/view/revisionllm)] [[Paper](https://arxiv.org/pdf/2411.14901)]

[//]: # (Official PyTorch implementation of the paper "RGNet: A Unified Clip Retrieval and Grounding Network for Long Videos".)


---

## CS 547 project fork

This repository is a fork of the [official ReVisionLLM implementation](https://github.com/Tanveer81/ReVisionLLM), created for a Computer Vision & Image Processing class project at SUNY Polytechnic.

**Team:** Anthony DeMatteo

**Project modifications:** Added MAD prediction-log auditing and metric recomputation for Experiment 1, plus an offline, video-split confidence-threshold cascade evaluator for Experiment 2. The model architecture and pretrained model weights were not modified.

---

## :loudspeaker: Latest Updates
- **Mar-03**: The trained models weights are available [here](https://drive.google.com/drive/folders/19wqQ5QWijClP8XaWd031eAK6hGQA_7mX?usp=share_link) 
- **Mar-03**: Released the training and evaluation code.
- **Feb-27**: ReVisionLLM is accepted to CVPR 2025! :fire::fire:
---

## ReVisionLLM Overview :bulb:

ReVisionLLM is a recursive vision-language model designed to locate events in hour-long videos. Inspired by human search strategies, our model initially targets broad segments of interest, progressively revising its focus to pinpoint exact temporal boundaries. Our model can seamlessly handle videos of vastly different lengths, from minutes to hours. We also introduce a hierarchical training strategy that starts with short clips to capture distinct events and progressively extends to longer videos. ReVisionLLM is the first VLM capable of temporal grounding in hour-long videos.

[//]: # (![framework]&#40;images/main.png&#41;)
<img src="method.png" alt="drawing" width="1000"/>

---

## Contributions :trophy:

- We extend the existing VLMs to enable temporal grounding capabilities in hour-long videos.
- We propose a vision-language model that recursively processes hour-long videos for effective and efficient hourlong video processing.
- We propose a progressive training strategy, where the model is first trained to identify events in short video segments, then progressively scales to hour-long videos, enabling it to effectively handle longer, more complex video
sequences.
- Our model significantly outperforms previous state-ofthe-art approaches, surpassing specialized models and
other Vision-Language Models (VLMs) on multiple datasets by a substantial margin. 

---

## Installation :wrench:
We recommend setting up a conda environment for the project:
```shell
conda create --name=revisionllm python=3.10
conda activate revisionllm

git clone https://github.com/Tanveer81/ReVisionLLM.git
cd ReVisionLLM
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.6 -c pytorch -c nvidia
pip install -r requirements.txt
```
Additionally, install additional packages for training cases.
```shell
pip install ninja
pip install flash-attn==2.5.6 --no-build-isolation
```
These two packages are only needed for training. They are not required to run the prediction-log analyses below or to evaluate already-generated predictions. For training, ensure the CUDA toolkit used by `nvcc` matches the CUDA version used to build PyTorch before installing FlashAttention!

## Process MAD Dataset:
- MAD access is restricted. You can technically request access through the [MAD project](https://github.com/Soldelli/MAD), then follow [RGNet](https://github.com/Tanveer81/RGNet) to download the dataset and prepare its extracted features (though personal attempts at requesting access were unsuccessful). The original ReVisionLLM scripts expect the data under `/data/mad/`; update their data paths if using a different location.
- Run the following commands to extract more features
```shell
python revisionllm/data/mad/mad_to_activitynet.py
python revisionllm/data/feature_extraction/mad_clip_text_extractor.py
```
## Process VidChapters-7M Dataset:
- Follow [VidChapters-7M](https://github.com/antoyang/VidChapters) to download the VidChapters-7M Dataset and put that in /data/chapters/ folder.
- Run the following commands to extract features
```shell
python revisionllm/data/feature_extraction/chapters_clip_text_extractor.py
python revisionllm/data/vidchap7m/chapters_clip_extractor.py
python revisionllm/data/vidchap7m/chapters_test_to_activitynet.py
python revisionllm/data/vidchap7m/chapters_to_activitynet.py
```

[//]: # (## Process MSRVTT Dataset:)

[//]: # (- Follow [CLIP4Clip]&#40;https://github.com/ArrowLuo/CLIP4Clip&#41; to download the MSRVTT Dataset and put that in /data/chapters/ folder.)

[//]: # (- Run the following commands to extract features)

[//]: # (```shell)

[//]: # (python revisionllm/data/retrieval/msrvtt/msrvtt_retrieval_to_activitynet.py)

[//]: # (python revisionllm/data/retrieval/msrvtt/msrvtt_clip_extractor.py)

[//]: # (python revisionllm/data/feature_extraction/msrvtt_clip_text_extractor.py)

[//]: # (```)

## Download Encoder And LLM Weights
Follow [VTimeLLM](https://github.com/huangb23/VTimeLLM/blob/main/docs/train.md) to download CLIP, Vicuna-v1.5, Stage-1 and Stage-2 weights and place them in /checkpoints folder.

## Training on MAD Dataset:
```shell
sh scripts/mad/stage1_dense.sh
sh scripts/mad/stage1_sparse.sh
sh scripts/mad/stage2_long_33.sh
sh scripts/mad/stage2_long_100.sh
```

## Inference on MAD Dataset:
```shell
bash scripts/mad/eval_stage1_dense.sh
bash scripts/mad/eval_stage2_33.sh
bash scripts/mad/eval_stage2_100.sh
python revisionllm/eval/metric_retrieval_forward.py
```

## Training on VidChapters7M Dataset:
```shell
sh scripts/chapters/stage1_dense.sh
sh scripts/chapters/stage1_sparse.sh
sh scripts/chapters/stage2_long_100.sh
```

## Inference on VidChapters7M Dataset:
```shell
bash scripts/chapters/eval_loop_stage1_dense.sh
bash scripts/chapters/eval_stage2_100.sh
python revisionllm/eval/metric_retrieval_forward_chapters.py
```

## CS 547 experiments

Both experiments use prediction logs from the original experiments on the MAD dataset; no additional dataset was used. The analyses below use the authors' released prediction artifacts and do not require the original movie files, a dGPU, Vicuna, or CLIP. 

### Obtain the prediction artifacts

Download the released MAD checkpoints/artifacts from the [ReVisionLLM shared folder](https://drive.google.com/drive/folders/19wqQ5QWijClP8XaWd031eAK6hGQA_7mX?usp=share_link). For the analyses below, make sure the prediction shards are available in these directories:

```text
checkpoints/mad_stage1_dense/predictions/
checkpoints/mad_stage2_long_100/predictions/
```

Each directory should contain files named `predictions_streaming_<shard>.txt`. If the released artifacts do not include these prediction shards, generate them by preparing the MAD annotations/features and following the inference instructions above. The Experiment 1 recomputation also supports the Stage-2-100 artifacts (Stage-2-33 is audited but not used in the reported metric comparison).

### Environment and commands

The artifact-analysis scripts require Python 3.10 or later and use the Python standard library. Activate an environment with Python available, change to the repository root, and run:

```shell
conda activate revisionllm
python analysis/experiment1/recompute_metrics.py
python analysis/experiment2/evaluate_cascade.py
```

Experiment 1 writes `analysis/experiment1/recomputed_metrics.md` and `.json`. Experiment 2 writes `analysis/experiment2/cascade_results.json`. The Experiment 2 defaults use `mean_entropy`, a deterministic 50/50 split by video ID, and seed 42. To change the input paths or options, see:

```shell
python analysis/experiment2/evaluate_cascade.py --help
```

These commands analyze existing predictions; they do not train or run ReVisionLLM inference. To (theoretically) run model inference or training, install the full project dependencies above, acquire the MAD data/features and pretrained/base model weights, and follow the corresponding MAD instructions and scripts. Inference scripts may need their cluster paths and Slurm launch commands adapted for the local machine.

### Experiment 1: artifact-based result recomputation

The released Stage-1 dense and Stage-2-100 prediction logs were evaluated with the repository's grounding metrics. The Stage-2-100-only filter is not 1:1 to the paper's complete recursive configuration.

| Evaluation | mIoU | R1@0.5 |
|---|---:|---:|
| Stage-1 dense | 7.92% | 6.73% |
| Stage-1 + Stage-2-100 filter | 6.60% | 5.59% |

Full results and the evaluation details are in [the Experiment 1 report](analysis/experiment1/recomputed_metrics.md); prediction-shard integrity findings are in [the audit report](analysis/experiment1/audit_report.md).

### Experiment 2: offline confidence-threshold cascade

The added evaluator tunes a `mean_entropy` threshold on validation videos and tests a policy that applies the Stage-2-100 filter only to queries meeting that threshold; other queries retain Stage-1 predictions. The split is deterministic (56 validation and 56 test videos).

| Test policy | mIoU | R1@0.5 |
|---|---:|---:|
| Stage-1 dense | 7.63% | 6.34% |
| Hard Stage-2-100 filter | 6.41% | 5.36% |
| Threshold cascade | 7.63% | 6.34% |

The validation-selected threshold was `863.6131`. It trusted Stage 2 for only 2 of 35,304 test queries, and the held-out metrics were unchanged from Stage 1; therefore, this experiment unfortunately did not demonstrate an improvement. The full metrics, split details, and trusted-query count are in [the Experiment 2 results](analysis/experiment2/cascade_results.json).

## Qualitative Analysis :mag:

A Comprehensive Evaluation of ReVisionLLM's Performance on MAD Datasets.

[//]: # (![framework]&#40;images/main.png&#41;)
<img src="qual.png" alt="drawing" width="1000"/>

---


## Acknowledgements :pray:

We are grateful for the following awesome projects our ReVisionLLM arising from:

* [LLaVA](https://github.com/haotian-liu/LLaVA): Large Language and Vision Assistant
* [FastChat](https://github.com/lm-sys/FastChat): An Open Platform for Training, Serving, and Evaluating Large Language Model based Chatbots
* [Video-ChatGPT](https://github.com/mbzuai-oryx/Video-ChatGPT): Towards Detailed Video Understanding via Large Vision and Language Models
* [LLaMA](https://github.com/facebookresearch/llama): Open and Efficient Foundation Language Models
* [VTimeLLM](https://github.com/huangb23/VTimeLLM): Video moment understanding and reasoning model.
* [VidChapters7M](https://github.com/antoyang/VidChapters): A large-scale dataset of user-chaptered videos
* [MAD](https://github.com/Soldelli/MAD): A Scalable Dataset for Language Grounding in Videos from Movie Audio Descriptions

If you're using ReVisionLLM in your research or applications, please cite using this BibTeX:
```bibtex
@article{hannan2024revisionllm,
  title={ReVisionLLM: Recursive Vision-Language Model for Temporal Grounding in Hour-Long Videos},
  author={Hannan, Tanveer and Islam, Md Mohaiminul and Gu, Jindong and Seidl, Thomas and Bertasius, Gedas},
  journal={arXiv preprint arXiv:2411.14901},
  year={2024}
}
```

## License :scroll:
<a rel="license" href="https://creativecommons.org/licenses/by-nc-nd/4.0/"><img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-nd/4.0/80x15.png" /></a> 

This work is licensed under a <a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/">Creative Commons Attribution-NonCommercial-NoDerivs 4.0 International License</a>.


Looking forward to your feedback, contributions, and stars! :star2:

