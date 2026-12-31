# Appendix C: A map of open production models

You have built small versions of everything. Large models use the same ideas, but in thousands of lines of code. This page shows you where to look.

All links and licenses were checked on 2026-12-27. This field changes every month, so check again before you build on a model.

## 1. How to read a large model in an hour

1. **Find the transformer first.** Look for a file with `model` or `transformer` in its name. Then look for a class with `Block` in its name.
2. **Read one block.** You know its parts: attention, the text, the thinking part, and scale, shift, and gate.
3. **Write down the shapes.** Where does time go, and where do the channels go?
4. **Find the direction of time.** Search for `sigma` or `timestep`. Is 1 the noise or the data? Most mistakes with a new model come from here.
5. **Read the sampling last.** Now you know what the model expects, so the loop is easy to read.

Skip everything about several graphics cards, saving, and logging at first. It is often more than half of the code.

## 2. Where is the idea of my chapter?

Each row is one place in open code that shows the idea. The box "In real models" of the chapter says what is the same and what differs.

| Idea | Chapter | Where to look | Search for |
|---|---|---|---|
| The straight path from noise to data | 02 | [SiT, path.py](https://github.com/willisma/SiT/blob/main/transport/path.py) | `ICPlan` |
| Guidance | 03 | [Wan 2.2, text2video.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py) | `noise_pred_uncond` |
| The transformer block | 04 | [DiT, models.py](https://github.com/facebookresearch/DiT/blob/main/models.py) | `DiTBlock` |
| Positions in time and space | 05 | [Wan 2.2, model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py) | `rope_apply` |
| The autoencoder for video | 07 | [Wan 2.2, vae2_2.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/vae2_2.py) | `Wan2_2_VAE` |
| Splitting videos at the cuts | 09 | [Open-Sora 1.2, scene_detect.py](https://github.com/hpcaitech/Open-Sora/blob/v1.2.0/tools/scene_cut/scene_detect.py) | `AdaptiveDetector` |
| Listening to the text | 10 | [Wan 2.2, model.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/modules/model.py) | `WanCrossAttention` |
| Notes about the past | 11 | [Self Forcing, causal_model.py](https://github.com/guandeh17/Self-Forcing/blob/main/wan/modules/causal_model.py) | `kv_cache` |
| Its own noise for each frame | 12 | [Diffusion Forcing Transformer, dfot_video.py](https://github.com/kwsong0113/diffusion-forcing-transformer/blob/main/algorithms/dfot/dfot_video.py) | `_get_training_noise_levels` |
| Training on its own videos | 13 | [Self Forcing, self_forcing_training.py](https://github.com/guandeh17/Self-Forcing/blob/main/pipeline/self_forcing_training.py) | `inference_with_trajectory` |
| Few steps with a teacher | 14 | [Self Forcing, dmd.py](https://github.com/guandeh17/Self-Forcing/blob/main/model/dmd.py) | `_compute_kl_grad` |
| Compressing sound | 15 | [Descript Audio Codec, dac.py](https://github.com/descriptinc/descript-audio-codec/blob/main/dac/model/dac.py) | `Encoder` |
| Picture and sound together | 16 | [LTX-2, transformer.py](https://github.com/Lightricks/LTX-2/blob/main/packages/ltx-core/src/ltx_core/model/transformer/transformer.py) | `BasicAVTransformerBlock` |
| Experts by noise | 17 | [Wan 2.2, text2video.py](https://github.com/Wan-Video/Wan2.2/blob/main/wan/text2video.py) | `_prepare_model_for_timestep` |
| Small add-on tables | 19 | [peft, layer.py](https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py) | `reset_lora_parameters` |
| Reusing work between steps | 20 | [diffusers, first_block_cache.py](https://github.com/huggingface/diffusers/blob/main/src/diffusers/hooks/first_block_cache.py) | `_should_compute_remaining_blocks` |

You may read all of this code. You may not copy all of it: DiT is for non-commercial use only. [Appendix H](../appH_licenses/README.md) explains the difference.

## 3. Open video models

"Weights" is the number of weights in billions. The last column is about the **weights**, and not about the code.

| Model | Weights | What makes it special | License of the weights |
|---|---|---|---|
| [Wan 2.1](https://github.com/Wan-Video/Wan2.1) | 1.3 or 14 | The usual base for research. The small one fits on a home computer | Apache-2.0 |
| [Wan 2.2](https://github.com/Wan-Video/Wan2.2) | 5, or two times 14 | A strong autoencoder, and experts by noise | Apache-2.0 |
| [Open-Sora 2.0](https://github.com/hpcaitech/Open-Sora) | 11 | Training code, and a report about its cost | Apache-2.0 |
| [LingBot-Video](https://github.com/Robbyant/lingbot-video) | 1.3 or 30 | Experts by token | Apache-2.0 |
| [HunyuanVideo 1.5](https://github.com/Tencent-Hunyuan/HunyuanVideo-1.5) | 8.3 | Training code with a modern optimizer | own license. Not for the EU, the UK, and South Korea |
| [Cosmos 3](https://github.com/NVIDIA/cosmos) | 4 and more | Made for robots, and for the physical world | OpenMDW 1.1 |

**With sound:**

| Model | Weights | Design | License of the weights |
|---|---|---|---|
| [LTX-2.5](https://github.com/Lightricks/LTX-2) | 22 | two linked streams | own license. Extra terms for companies with a yearly revenue of US$10 million or more |
| [Ovi](https://github.com/character-ai/Ovi) | 11 | two streams of the same kind | Apache-2.0 |
| [MOVA](https://github.com/OpenMOSS/MOVA) | 32, and 18 work at a time | two streams, with training code | Apache-2.0 |
| [MiniMax H3](https://github.com/MiniMax-AI/MiniMax-H3) | 33 | one shared stream | own license. Not for the EU, the UK, South Korea, and the United States |

## 4. Open world models

| Model | What you can learn from it | License of the weights |
|---|---|---|
| [Self Forcing](https://github.com/guandeh17/Self-Forcing) | How Wan 2.1 with 1.3 billion weights becomes causal and fast | Apache-2.0 |
| [minWM](https://github.com/shengshu-ai/minWM) | The whole way from a video model to a steerable world, as a tutorial | MIT for its own. The models it starts from keep their terms |
| [LingBot-World](https://github.com/Robbyant/lingbot-world), first version | A real-time world with a long memory | Apache-2.0 |
| [LingBot-World, version 2](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast) | The next version of it | **CC BY-NC-SA 4.0: not for commercial use** |
| [Matrix-Game 4.0](https://github.com/SkyworkAI/Matrix-Game) | A game engine keeps the rules, and the model draws | Apache-2.0 |

Look at the two rows of LingBot-World. The name is the same, and the code of the first version is free to use. But the new weights are not. So check the license of **each version**.

## 5. Closed models

These companies sell access, but do not publish the weights. We write only what they have said in public. Everything else is **unknown**, whatever you read elsewhere.

| Model | What the company has published | Unknown |
|---|---|---|
| Seedance 1.5 pro and 2.0 | Technical reports: [1.5 pro](https://arxiv.org/abs/2512.13507) and [2.0](https://arxiv.org/abs/2604.14148) | Everything that these reports leave out |
| Sora, first version | [An article](https://openai.com/index/video-generation-models-as-world-simulators/): a diffusion transformer on patches of compressed video | Size, data, and cost |
| Veo 3.1 | We found no report about how it is built | How it is built, size, data, and cost |
| Kling 4.0 | We found no report about how it is built | How it is built, size, data, and cost |
| Wan 3.0 | [A product page](https://github.com/AlibabaCloud-Official/Wan3.0). We found no weights | If it is built like Wan 2.2 |

A company can also publish a good report about a model and keep the weights. Then you can learn from it, but you cannot build on it.

## 6. Which one should I start with?

| You want to | Start with | Why |
|---|---|---|
| read clear code | SiT, then Wan 2.1 | Few files, and names that you know |
| tune a model on one graphics card | Wan 2.1 with 1.3 billion weights | Small, free to use, and many tools support it |
| build a steerable world | minWM | It explains each stage |
| add sound | Ovi or MOVA | Two streams, as in chapter 16, and a free license |

[Appendix G](../appG_practitioner/README.md) does the second and a part of the third.

## 7. Exercise

Choose a model from section 3 that you have not seen in a chapter. Follow the five steps of section 1, and write down four things. Which class is the block? In which order are time, height, width, and channels? Is 1 the noise or the data? And what does the arrow point to?
