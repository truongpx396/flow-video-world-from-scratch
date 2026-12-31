# Resources: build a video world model from scratch

Source material for a zero-to-pro guide on flow-matching video transformers, autoregressive world models, and joint audio-video generation.

**Last checked: 2026-12-24.** Paper titles were checked against arXiv, repositories and licenses against GitHub, and weights and datasets against Hugging Face. None of the code has been run yet. ⭐ marks the best starting point in each section.

## Contents

1. [The short version](#1-the-short-version)
2. [What the field really looks like](#2-what-the-field-really-looks-like)
3. [Suggested learning path](#3-suggested-learning-path)
4. [Foundations](#4-foundations)
5. [Flow matching](#5-flow-matching)
6. [Diffusion transformers](#6-diffusion-transformers)
7. [Video: VAEs, 3D tokens, and full models](#7-video-vaes-3d-tokens-and-full-models)
8. [Autoregressive video and world models](#8-autoregressive-video-and-world-models)
9. [Joint audio and video](#9-joint-audio-and-video)
10. [Mixture-of-Experts](#10-mixture-of-experts)
11. [Efficiency: train and sample faster](#11-efficiency-train-and-sample-faster)
12. [Data](#12-data)
13. [Evaluation](#13-evaluation)
14. [What training costs](#14-what-training-costs)
15. [License traps](#15-license-traps)
16. [Gaps this guide can fill](#16-gaps-this-guide-can-fill)
17. [Staying current](#17-staying-current)

## 1. The short version

If you only open seven things, open these, in this order:

| # | Resource | Why |
|---|---|---|
| 1 | [MIT 6.S184: Flow Matching and Diffusion Models (2026)](https://diffusion.csail.mit.edu/2026/) | Notes, slides, and three labs that end with a latent diffusion model built from scratch |
| 2 | [philippmoehl/video-dit](https://github.com/philippmoehl/video-dit) | A tiny video transformer with flow matching. Trains on an Apple M4 in about 8.5 hours |
| 3 | [Wan technical report](https://arxiv.org/abs/2503.20314) | How a real open video model is put together: VAE, transformer, data, training |
| 4 | [Diffusion Forcing](https://arxiv.org/abs/2407.01392) | The idea that connects next-token prediction with diffusion |
| 5 | [WDDQ](https://github.com/PLAN-Lab/WDDQ) | A Minecraft world model that responds to player actions, trained from scratch in under 50 hours on one GPU |
| 6 | [MiniWorld](https://github.com/Zhao-Yian/MiniWorld) | A readable causal video transformer recipe for robot actions and camera control |
| 7 | [LTX-2 paper](https://arxiv.org/abs/2601.03233) | The clearest open description of joint audio-video generation |

## 2. What the field really looks like

Some common claims about these models need adjusting before they go into a guide.

| Common claim | What the sources show |
|---|---|
| "Wan 3.0 is an open model" | No open weights were found. The official Hugging Face organization has none, and the [Wan 3.0 GitHub page](https://github.com/AlibabaCloud-Official/Wan3.0) is a product README. **Use Wan 2.1 or 2.2 for teaching** (both Apache 2.0). |
| "We know how Veo, Kling, and Seedance work" | Only partly. We found no architecture report for Veo 3.1, Kling 4.0, or Seedance 2.5. ByteDance has published reports for [Seedance 1.5 pro](https://arxiv.org/abs/2512.13507) and [Seedance 2.0](https://arxiv.org/abs/2604.14148). Teach from open models instead. |
| "Flow matching replaces step-by-step denoising" | Sampling still takes several steps. Flow matching trains the network to predict a *velocity* along a simple path from noise to data. Few-step sampling usually comes from a separate distillation stage. See [Diffusion Meets Flow Matching](https://diffusionflow.github.io/). |
| "Older U-Net models worked on pixels, transformers work on patches" | These are two separate choices. [Latent diffusion](https://arxiv.org/abs/2112.10752) already used a U-Net on compressed latents. Most modern video models use a transformer on compressed latents. |
| "Top video models use Mixture-of-Experts" | Some do, and "MoE" means different things. Wan 2.2 switches between two whole networks by noise level. LingBot-Video routes individual tokens. MiniMax H3 (33B) is fully dense. See [section 10](#10-mixture-of-experts). |
| "Audio and video share attention blocks" | There are two designs. LTX-2, Ovi, and MOVA use two streams joined by cross-attention. MiniMax H3 uses one shared stream. See [section 9](#9-joint-audio-and-video). |

## 3. Suggested learning path

Each stage produces something the learner can see working. The hardware column is a planning estimate unless a source is named.

| Stage | Build | Main resources | Hardware |
|---|---|---|---|
| 0 | Attention and a small transformer | Karpathy, Illustrated Transformer | Laptop |
| 1 | Flow matching on 2D points | MIT labs 1 and 2, `flow_matching` examples | Laptop |
| 2 | Image transformer on MNIST or CIFAR-10 | minRF, DiT, MIT lab 3 | Laptop or free Colab |
| 3 | **Video transformer on Moving MNIST** | video-dit | About 8.5 h on an M4 (per its README) |
| 4 | Move to latents with a pretrained video VAE | Wan VAE, TAEHV, Latte | One consumer GPU |
| 5 | Make it causal: block-causal mask, per-chunk noise, KV cache | Diffusion Forcing, MiniWorld | One GPU, small model |
| 6 | **World model with actions** | WDDQ | Under 50 h on one GH200 (per the paper) |
| 7 | Few-step, real-time sampling | Self Forcing, Causal Forcing, minWM | Several large GPUs |
| 8 | Add synchronized sound | LTX-2, Ovi, MOVA | Toy scale first |
| 9 | Pro: MoE, sparse attention, Muon, sharded training | LingBot-Video, FastVideo, Ultra-Scale Playbook | Cluster, or read only |

Stages 0 to 3 suit a learner with only a laptop. MiniWorld does not support macOS or CPU-only machines, and WDDQ needs an NVIDIA GPU, so stage 5 is where most people need to rent one.

## 4. Foundations

**Neural networks and transformers**

- ⭐ [Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html): Karpathy builds up to GPT in code. Best starting point for beginners.
- [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/): the standard visual explanation of attention.
- [Omni-from-Scratch](https://github.com/truongpx396/Omni-from-scratch) (Apache 2.0): the sibling course and the structural reference for this project. Its finished attention chapter is a good model for tone and depth.
- [nanoGPT](https://github.com/karpathy/nanoGPT) (MIT): a good model for how small and readable teaching code can be.
- [Understanding Deep Learning](https://udlbook.github.io/udlbook/): free textbook for filling gaps.
- [RoFormer / RoPE](https://arxiv.org/abs/2104.09864): the position encoding that video models extend to time, height, and width.

**Diffusion**

- ⭐ [What are Diffusion Models?](https://lilianweng.github.io/posts/2021-07-11-diffusion-models/) by Lilian Weng: the reference overview with full derivations.
- [Perspectives on diffusion](https://sander.ai/2023/07/20/perspectives.html) by Sander Dieleman: several ways of seeing the same idea.
- [Hugging Face Diffusion Course](https://huggingface.co/learn/diffusion-course): hands-on notebooks.
- [fast.ai Part 2](https://course.fast.ai/Lessons/part2.html): builds Stable Diffusion from the foundations.
- Papers: [DDPM](https://arxiv.org/abs/2006.11239), [score-based SDEs](https://arxiv.org/abs/2011.13456), [EDM](https://arxiv.org/abs/2206.00364), [classifier-free guidance](https://arxiv.org/abs/2207.12598), [latent diffusion](https://arxiv.org/abs/2112.10752).

## 5. Flow matching

The core idea fits in one line: mix data with noise, `x_t = (1 - t) * noise + t * data`, and train the network to predict `data - noise`. Some codebases run `t` in the opposite direction, which is a common source of bugs.

**Learn**

- ⭐ [MIT 6.S184 (2026)](https://diffusion.csail.mit.edu/2026/) and its [lecture notes](https://arxiv.org/abs/2506.02070): the best single course for this project.
- [An introduction to flow matching](https://mlg.eng.cam.ac.uk/blog/2024/01/20/flow-matching.html) (Cambridge): careful, illustrated derivation.
- [A visual dive into conditional flow matching](https://dl.heeere.com/conditional-flow-matching/blog/conditional-flow-matching/): the best pictures for building intuition.
- [Diffusion Meets Flow Matching](https://diffusionflow.github.io/): shows the two are closely related, which clears up a lot of confusion.

**Code**

- [facebookresearch/flow_matching](https://github.com/facebookresearch/flow_matching): Meta's library, with a [guide paper](https://arxiv.org/abs/2412.06264) and [examples](https://github.com/facebookresearch/flow_matching/tree/main/examples). License is CC BY-NC.
- [TorchCFM](https://github.com/atong01/conditional-flow-matching) (MIT): a permissively licensed alternative.
- [minRF](https://github.com/cloneofsimo/minRF) (Apache 2.0): a minimal rectified flow transformer.

**Papers**

- [Flow Matching for Generative Modeling](https://arxiv.org/abs/2210.02747) and [Rectified Flow](https://arxiv.org/abs/2209.03003): the originals.
- [Stochastic Interpolants](https://arxiv.org/abs/2303.08797): the unifying theory, for advanced readers.
- [Scaling Rectified Flow Transformers (SD3)](https://arxiv.org/abs/2403.03206): introduces practical timestep sampling and the MMDiT block.

## 6. Diffusion transformers

- ⭐ [DiT paper](https://arxiv.org/abs/2212.09748) and [code](https://github.com/facebookresearch/DiT): the starting architecture. Short and readable. The repo is archived and CC BY-NC.
- [SiT paper](https://arxiv.org/abs/2401.08740) and [code](https://github.com/willisma/SiT) (MIT): the same backbone with flow matching. The permissive license makes it the better base.
- [REPA](https://arxiv.org/abs/2410.06940) and [code](https://github.com/sihyun-yu/REPA) (MIT): speeds up training by aligning features with a pretrained vision encoder.
- [Representation Autoencoders](https://arxiv.org/abs/2510.11690) and [code](https://github.com/bytetriper/RAE) (MIT), then [the 2026 follow-up](https://arxiv.org/abs/2605.18324): replace the usual VAE with a pretrained vision encoder. Most of the evidence is on images, not video.
- [JiT: Back to Basics](https://arxiv.org/abs/2511.13720) and [code](https://github.com/LTH14/JiT) (MIT): plain transformers on pixels, with no VAE. Good for teaching with fewer moving parts.
- [Micro-budget diffusion training](https://arxiv.org/abs/2407.15811) and [code](https://github.com/SonyResearch/micro_diffusion) (Apache 2.0): practical tricks for training cheaply.

## 7. Video: VAEs, 3D tokens, and full models

**Learn**

- ⭐ [Diffusion Models for Video Generation](https://lilianweng.github.io/posts/2024-04-12-diffusion-video/) by Lilian Weng: the best overview, though it predates the 2025-26 models.
- [Generative modelling in latent space](https://sander.ai/2025/04/15/latents.html) by Sander Dieleman: why we compress first, and what makes a good latent.
- [Video generation models as world simulators](https://openai.com/index/video-generation-models-as-world-simulators/): the Sora post that popularized space-time patches.

**Small and readable code**

- ⭐ [philippmoehl/video-dit](https://github.com/philippmoehl/video-dit) (MIT): 3D RoPE, adaLN-Zero, and flow matching on 32x32 clips. It is brand new with almost no users, so review it closely. Its README is honest about weak spots: only 1 of 100 samples followed perfectly correct motion.
- [text2video-from-scratch](https://github.com/FareedKhan-dev/text2video-from-scratch) (MIT): step-by-step, but an older diffusion design. Useful for comparison.
- [Latte](https://github.com/Vchitect/Latte) (Apache 2.0): compares ways to split attention across space and time.

**Full open models**

| Model | Size | License | Training code | Best used for |
|---|---|---|---|---|
| ⭐ [Wan 2.1](https://github.com/Wan-Video/Wan2.1) | 1.3B, 14B | Apache 2.0 | Through third-party tools | Studying and fine-tuning. The 1.3B size is the usual research base |
| [Wan 2.2](https://github.com/Wan-Video/Wan2.2) | 5B dense, 27B MoE | Apache 2.0 | Through third-party tools | The VAE and the noise-level MoE |
| [Open-Sora 2.0](https://github.com/hpcaitech/Open-Sora) | 11B | Apache 2.0 | Yes | A full pipeline with a [cost breakdown](https://arxiv.org/abs/2503.09642) |
| [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) | 8.3B | Restricted by region | Yes, with Muon | Reading a modern training script |
| [LTX-2.5](https://github.com/Lightricks/LTX-2) | 22B | Code Apache 2.0, weights custom | LoRA trainer | Speed, audio |
| [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) | 33B | Restricted by region | None in the repo | The single-stream design, with audio |
| [LingBot-Video](https://github.com/Robbyant/lingbot-video) | 1.3B dense, 30B MoE | Apache 2.0 | None in the repo | Token-level MoE |
| [Cosmos 3](https://github.com/NVIDIA/cosmos) | 4B and up | OpenMDW 1.1 | Yes, in [cosmos-framework](https://github.com/NVIDIA/cosmos-framework) | Robotics and physical AI |

**Technical reports worth reading in full:** [Wan](https://arxiv.org/abs/2503.20314), [HunyuanVideo](https://arxiv.org/abs/2412.03603) and [1.5](https://arxiv.org/abs/2511.18870), [Movie Gen](https://arxiv.org/abs/2410.13720), [CogVideoX](https://arxiv.org/abs/2408.06072), [LTX-Video](https://arxiv.org/abs/2501.00103), [Step-Video-T2V](https://arxiv.org/abs/2502.10248), [Seaweed-7B](https://arxiv.org/abs/2504.08685).

**Video VAEs:** for a course, reuse a pretrained one, because training a good VAE is a project of its own. The [Wan 2.2 VAE](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) is what MiniWorld uses. [TAEHV](https://github.com/madebyollin/taehv) (MIT) offers tiny decoders for fast previews.

## 8. Autoregressive video and world models

**The ideas, in the order they build on each other**

1. **Teacher forcing**: train on clean past frames. Simple, but errors pile up when the model has to use its own output.
2. [**Diffusion Forcing**](https://arxiv.org/abs/2407.01392) ([code](https://github.com/buoyancy99/diffusion-forcing)): give each frame its own noise level, so the model learns to cope with imperfect history. Follow-up: [History-Guided Video Diffusion](https://arxiv.org/abs/2502.06764) ([code](https://github.com/kwsong0113/diffusion-forcing-transformer), MIT).
3. [**CausVid**](https://arxiv.org/abs/2412.07772) ([code](https://github.com/tianweiy/CausVid), non-commercial): turns a slow bidirectional model into a fast causal one.
4. [**Self Forcing**](https://arxiv.org/abs/2506.08009) ([code](https://github.com/guandeh17/Self-Forcing), Apache 2.0): trains on the model's own rollouts, closing the train-test gap.
5. [**Causal Forcing**](https://arxiv.org/abs/2602.02214) and [**Causal Forcing++**](https://arxiv.org/abs/2605.15141) ([code](https://github.com/thu-ml/Causal-Forcing), Apache 2.0): fix how the few-step student is initialized. Now a common recipe.
6. [**Causal-rCM**](https://arxiv.org/abs/2606.25473) ([code](https://github.com/NVlabs/rcm), Apache 2.0): combines teacher forcing and self forcing in one codebase.

**Train from scratch**

- ⭐ [WDDQ](https://github.com/PLAN-Lab/WDDQ) ([paper](https://arxiv.org/abs/2612.06312), [project](https://plan-lab.github.io/wddq)): autoencoder (138M) plus world model (696M) for Minecraft, trained on about 500 hours of gameplay. A [community fork](https://github.com/Shandelier/WDDQ) adds live play in the browser at about 20 FPS on an NVIDIA A10. Released this month, so expect rough edges. No license file.
- ⭐ [MiniWorld](https://github.com/Zhao-Yian/MiniWorld) ([paper](https://arxiv.org/abs/2608.01127), [project](https://zhao-yian.github.io/MiniWorld/)): sizes from 0.12B to 3B, trained in several days on 8 GPUs. Has a single-GPU option with smaller batches. No license file in the repo.
- [DIAMOND](https://github.com/eloialonso/diamond) ([paper](https://arxiv.org/abs/2405.12399), MIT): a diffusion world model for Atari. Older, but small and well documented.

**Convert an existing video model**

- ⭐ [minWM](https://github.com/shengshu-ai/minWM) ([paper](https://arxiv.org/abs/2605.30263), Apache 2.0 framework): written as a tutorial. Covers data, training, distillation, and inference on Wan 2.1 and HunyuanVideo 1.5.
- [SolarWM](https://github.com/Junchao-cs/SolarWM) ([paper](https://arxiv.org/abs/2609.02886), Apache 2.0 code): the largest open data and training release here, with 1.43M clips and models from 5B to 33B. Updated very recently.

**Long video and memory**

- [FramePack](https://github.com/lllyasviel/FramePack) ([paper](https://arxiv.org/abs/2504.12626), Apache 2.0): compresses older frames so the context stays a fixed size.
- [LongLive](https://github.com/NVlabs/LongLive) ([1.0](https://arxiv.org/abs/2509.22622), [2.0](https://arxiv.org/abs/2605.18739), Apache 2.0): real-time long video, with training code.
- [Rolling Forcing](https://github.com/TencentARC/RollingForcing) ([paper](https://arxiv.org/abs/2509.25161)): denoises a sliding window of frames together to reduce drift.
- [Self-Forcing++](https://arxiv.org/abs/2510.02283): pushes the approach to minute-scale video.
- [SkyReels-V2](https://github.com/SkyworkAI/SkyReels-V2) ([paper](https://arxiv.org/abs/2504.13074)): diffusion forcing at film scale.

**Interactive worlds to study**

- [LingBot-World](https://github.com/Robbyant/lingbot-world) ([paper](https://arxiv.org/abs/2601.20540)): real-time world model with minute-level memory. The weights of the first version are Apache 2.0. The [version 2 weights](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast) are CC BY-NC-SA 4.0, so not for commercial use.
- [Matrix-Game](https://github.com/SkyworkAI/Matrix-Game) (MIT): version 4.0 lets a game engine handle rules and physics while the model handles visuals. A useful contrast to learning everything.
- [HY-WorldPlay](https://github.com/Tencent-Hunyuan/HY-WorldPlay): Tencent's real-time version. License is restricted by region.
- [Genie](https://arxiv.org/abs/2402.15391) and [GameNGen](https://arxiv.org/abs/2408.14837): the papers that made this area popular. No official code.

**Explainer:** [From Teacher Forcing to Self-Forcing++](https://medium.com/@aminfadaeinejad.edu/from-teacher-forcing-to-self-forcing-a-tutorial-on-autoregressive-video-generation-fb20b1ac72ad) covers the training methods in tutorial form. Medium blocked our automated check, so open it by hand before citing it.

## 9. Joint audio and video

| Design | How it works | Examples |
|---|---|---|
| **Two streams** | Separate audio and video transformers exchange information through cross-attention | LTX-2, Ovi, MOVA |
| **One stream** | All tokens go through the same layers, with small per-modality parts | MiniMax H3 |

Two streams are easier to teach: a learner can take a working video model, add a small audio model, and connect them.

- ⭐ [LTX-2 paper](https://arxiv.org/abs/2601.03233) and [code](https://github.com/Lightricks/LTX-2): 14B video stream plus 5B audio stream, with shared time positions to keep them in sync.
- [Ovi](https://github.com/character-ai/Ovi) ([paper](https://arxiv.org/abs/2510.01284), Apache 2.0): two matching backbones. The simplest version of the idea, with inference code.
- [MOVA](https://github.com/OpenMOSS/MOVA) ([paper](https://arxiv.org/abs/2602.08794), Apache 2.0): 32B total, 18B active. Includes LoRA training code, which makes it the most practical to experiment with.
- [JavisDiT](https://github.com/JavisVerse/JavisDiT) ([paper](https://arxiv.org/abs/2503.23377), Apache 2.0): research code focused on sync.
- [MMAudio](https://github.com/hkchengrex/MMAudio) ([paper](https://arxiv.org/abs/2412.15322), MIT code): adds sound to finished video. A good stepping stone before joint generation.
- [OmniForcing](https://arxiv.org/abs/2603.11647): streaming, real-time audio and video.
- Audio basics: [EnCodec paper](https://arxiv.org/abs/2210.13438) and [AudioCraft](https://github.com/facebookresearch/audiocraft) (MIT code) for turning sound into compact latents.

## 10. Mixture-of-Experts

Two different ideas share this name, and the guide should keep them apart.

| Type | How it routes | Active / total | Example |
|---|---|---|---|
| **By noise level** | One network for noisy early steps, another for clean late steps | 14B / 27B | [Wan 2.2](https://github.com/Wan-Video/Wan2.2) |
| **By token** | Each token picks a few experts inside each layer | 3B / 30B | [LingBot-Video](https://github.com/Robbyant/lingbot-video) ([paper](https://arxiv.org/abs/2607.07675)) |

- ⭐ Start with the noise-level version. It is just two models and one `if` statement on the timestep.
- [DiT-MoE](https://arxiv.org/abs/2407.11633) and [code](https://github.com/feizc/DiT-MoE): token-level routing for images. The easiest token-level code to read. No license stated.

MoE pays off at large scale. For the small models in this guide, treat it as an advanced exercise.

## 11. Efficiency: train and sample faster

**Training**

- ⭐ [Muon explained](https://kellerjordan.github.io/posts/muon/) and [code](https://github.com/KellerJordan/Muon) (MIT): an optimizer now used by HunyuanVideo 1.5 and MiniWorld, with a variant in WDDQ. See also [Scaling Muon for Diffusion Transformers](https://arxiv.org/abs/2608.20818) and [CMuon](https://arxiv.org/abs/2608.02502), which covers a stability problem specific to these models.
- [Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook) and [How to Scale Your Model](https://jax-ml.github.io/scaling-book/): the best guides to multi-GPU training.
- [Stanford CS336](https://cs336.stanford.edu/): building language models from scratch. The systems lessons carry over.
- [PyTorch FSDP tutorial](https://docs.pytorch.org/tutorials/intermediate/FSDP_tutorial.html) and [FlexAttention](https://pytorch.org/blog/flexattention/), which makes block-causal masks easy to write.

**Fewer sampling steps**

- [Consistency Models](https://arxiv.org/abs/2303.01469), [DMD2](https://arxiv.org/abs/2405.14867) ([code](https://github.com/tianweiy/DMD2), non-commercial), and [rCM](https://arxiv.org/abs/2510.08431): distill a slow teacher into a fast student.
- [Shortcut Models](https://arxiv.org/abs/2410.12557) ([code](https://github.com/kvfrans/shortcut-models), MIT) and [MeanFlow](https://arxiv.org/abs/2505.13447) ([code](https://github.com/Gsunshine/meanflow), MIT): few-step models trained directly, with no teacher. Simpler for a course.

**Cheaper attention**

- [SANA-Video](https://arxiv.org/abs/2509.24695) ([code](https://github.com/NVlabs/Sana), Apache 2.0): linear attention with a constant-size memory for long video.
- [Radial Attention](https://arxiv.org/abs/2506.19852) ([code](https://github.com/mit-han-lab/radial-attention)) and [Sparse VideoGen](https://github.com/svg-project/Sparse-VideoGen), both Apache 2.0: skip attention that matters little.
- [TeaCache](https://arxiv.org/abs/2411.19108): reuses results between similar steps, with no retraining.

**Tools**

- ⭐ [FastVideo](https://github.com/hao-ai-lab/FastVideo) (Apache 2.0): fine-tuning, distillation, self forcing, and fast inference.
- [DiffSynth-Studio](https://github.com/modelscope/DiffSynth-Studio) (Apache 2.0): full and LoRA training for many open models.
- [Diffusers](https://github.com/huggingface/diffusers) and [finetrainers](https://github.com/huggingface/finetrainers) (both Apache 2.0): the standard model library and its training toolkit.
- [musubi-tuner](https://github.com/kohya-ss/musubi-tuner): LoRA training with memory-saving options.

## 12. Data

Start small. Synthetic clips make mistakes easy to see, because the correct motion is known.

| Dataset | What it is | Use it for | License notes |
|---|---|---|---|
| ⭐ [Moving MNIST](https://www.cs.toronto.edu/~nitish/unsupervised_video/) | Bouncing digits. Can also be generated in code | Stage 3 | Generate your own to avoid the question |
| ⭐ [OpenAI VPT](https://github.com/openai/Video-Pre-Training) | Minecraft play with keyboard and mouse actions | Stage 6 | Repo is MIT. Check its README for the data terms |
| [RealEstate10K](https://google.github.io/realestate10k/) | Camera paths for home tour videos | Camera control | Lists trajectories only. Videos are on YouTube |
| [DROID](https://droid-dataset.github.io/) | Robot arm video with actions | Robot world models | Check the project page |
| [OpenVid-1M](https://huggingface.co/datasets/nkp37/OpenVid-1M) | 1M captioned clips | Text to video | Tagged CC BY 4.0, but source datasets add their own terms |
| [VideoUFO](https://huggingface.co/datasets/WenhaoWang/VideoUFO) | 1.09M captioned clips | Text to video | CC BY 4.0, from CC-licensed YouTube videos |
| [FineVideo](https://huggingface.co/datasets/HuggingFaceFV/finevideo) | YouTube videos with rich metadata | Text to video | CC, sign-in required |
| [Koala-36M](https://huggingface.co/datasets/Koala-36M/Koala-36M-v1) | 36M clips with detailed captions | Large scale | No license tag |
| [Sekai](https://huggingface.co/datasets/Lixsp11/Sekai-Project) | First-person exploration video | World models | Check the card |
| [SolarWM-Data](https://huggingface.co/datasets/junchaoh-cs/SolarWM-Data) | 1.43M clips with camera annotations, about 25 TB | Long-horizon world models | Tagged Apache 2.0, built from other datasets |

**Preparation tools:** [PySceneDetect](https://github.com/Breakthrough/PySceneDetect) (BSD) splits videos at cuts. [NeMo Curator](https://github.com/NVIDIA-NeMo/Curator) (Apache 2.0) handles filtering at scale. [WebDataset](https://github.com/webdataset/webdataset) (BSD) streams large datasets.

**Biggest practical win:** encode videos to latents once and save them. WDDQ and HunyuanVideo 1.5 both support this.

## 13. Evaluation

- ⭐ [VBench](https://github.com/Vchitect/VBench) ([paper](https://arxiv.org/abs/2311.17982), Apache 2.0): the standard suite for text to video. [VBench-2.0](https://arxiv.org/abs/2503.21755) adds physics, common sense, and control.
- [FVD](https://arxiv.org/abs/1812.01717): the classic score. Read [On the Content Bias in FVD](https://arxiv.org/abs/2404.12391) too, since FVD favors good-looking frames over good motion.
- [Synchformer](https://github.com/v-iashin/Synchformer) ([paper](https://arxiv.org/abs/2401.16423), MIT): measures audio-video sync.
- [T2AV-Compass](https://arxiv.org/abs/2512.21094) and [Do Joint Audio-Video Models Understand Physics?](https://arxiv.org/abs/2605.07061): newer audio-video tests.

For small models, simple checks teach more than benchmarks: does the digit keep its shape, does the ball bounce correctly, does the world look the same when you turn around and back? The `evaluate.py` script in video-dit is a good example.

## 14. What training costs

Figures come from the linked sources. Hardware differs, so compare orders of magnitude only.

| Project | Result | Reported compute |
|---|---|---|
| [video-dit](https://github.com/philippmoehl/video-dit) | 32x32 digits, 8 frames | About 8.5 h on an Apple M4 |
| [WDDQ](https://arxiv.org/abs/2612.06312) | 640x360 Minecraft world | Under 50 h on one GH200 |
| [MiniWorld](https://arxiv.org/abs/2608.01127) | 240x320 robot or camera world | Several days on 8 GPUs |
| [SANA-Video](https://arxiv.org/abs/2509.24695) | 720p text to video | 12 days on 64 H100s (about 18,400 GPU hours) |
| [Open-Sora 2.0](https://arxiv.org/abs/2503.09642) | 11B text to video | $200k |
| [Seaweed-7B](https://arxiv.org/abs/2504.08685) | 7B text to video | 665,000 H100 hours |

The realistic promise to learners: they can train a **narrow** world model from scratch on a small budget. A general text-to-video model is far beyond an individual, so for that they fine-tune an open one.

## 15. License traps

Not legal advice. Read the license before building on anything below.

- **No license file:** the MiniWorld, WDDQ, and DiT-MoE code repositories. (MiniWorld's weights are tagged Apache 2.0 on Hugging Face, but that does not clearly cover the code.) Without a license, you have no clear permission to copy the code. Link to it and write your own version, or ask the authors.
- **Restricted by region:** HunyuanVideo 1.5 and HY-WorldPlay exclude the EU, UK, and South Korea. [MiniMax H3](https://huggingface.co/MiniMaxAI/MiniMax-H3/blob/main/LICENSE) excludes those plus the United States, and needs approval above $20M yearly revenue.
- **Code and weights differ:** LTX-2 code is Apache 2.0, but the weights use a custom license with commercial terms for companies at $10M or more in yearly revenue. SolarWM code is Apache 2.0, but its LTX and H3 versions carry the base model's terms.
- **Non-commercial:** Meta's `flow_matching`, DiT, CausVid, and DMD2. Also the weights of LingBot-World version 2 (checked on 2026-12-27), although the first version is Apache 2.0.
- **Safest base for a public course:** Wan 2.1 or 2.2, SiT, TorchCFM, minRF, Self Forcing, Causal Forcing, and FastVideo. All are MIT or Apache 2.0.

## 16. Gaps this guide can fill

We did not find a good public resource for any of these:

1. **One connected path.** Existing material covers flow matching, video transformers, or world models, but nothing found takes a beginner through all three in one codebase.
2. **The step from bidirectional to causal.** Papers explain it for researchers. A side-by-side view of masks, noise levels, and the KV cache on Moving MNIST would help.
3. **Tiny joint audio-video training.** Open models start at billions of parameters. One idea is synthetic clips of bouncing balls with a sound at each impact, where sync is easy to check.
4. **Tiny distillation.** Few-step training is nearly always shown on models of 1.3B or more.
5. **Debugging.** Loss curves say little about video quality. minWM's list of failure modes is a good seed.

## 17. Staying current

- [Awesome-Video-Diffusion](https://github.com/showlab/Awesome-Video-Diffusion): the broadest list.
- [Awesome-Interactive-World-Model](https://github.com/liujiuming123/Awesome-Interactive-World-Model): companion to a survey of interactive world models.
- [Awesome-AR-Video-Memory](https://github.com/HaroldChen19/Awesome-AR-Video-Memory): companion to a survey of memory in long video.
- [Video Models as Generative Renderers](https://arxiv.org/abs/2612.02428): a December 2026 overview.

This field moves monthly. Recheck sections 7, 8, and 15 before publishing each chapter.
