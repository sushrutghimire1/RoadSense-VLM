# RoadScene VLM: Fine-Tuning SmolVLM2-2.2B and OpenFlamingo-3B for Road Scene Captioning and Navigation Cues

### Prepared by:
Sushrut Ghimire & Aditya Mallik 

## Overview

This repository focuses on building, training, and evaluating Vision-Language Models (VLMs) for generating descriptive captions and navigation cues (e.g., obstacle detection, deviating corrections) from road scene images. We leverage two efficient, open-source VLMs: **SmolVLM2-2.2B** (Hugging Face's compact multimodal series) and **OpenFlamingo-3B** (an autoregressive reproduction of Flamingo). These models will be fine-tuned on road scene datasets to produce outputs like "A pedestrian crossing ahead—slow down and deviate right" or "Clear lane; maintain speed."

Both models support interleaved image-text inputs, enabling in-context learning for tasks like few-shot obstacle prompting. SmolVLM2-2.2B excels in resource-efficient inference (<4GB GPU), while OpenFlamingo-3B shines in few-shot adaptation.

### Model Comparison

| Model                  | Parameter Size                  | Key Strengths for Road Scenes                  | Evaluation Metrics (Adapted for Road Tasks) | Training Datasets (Base) |
|------------------------|---------------------------------|------------------------------------------------|---------------------------------------------|--------------------------|
| **SmolVLM2-2.2B**     | 2.2B (428M SigLIP-SO400M + 1.7B SmolLM2) | Low-memory video handling; aggressive token compression for high-res road images. | OpenCompass Avg. (Image/Video): 0.55; CIDEr (Captioning): 0.58; VQA Acc.: 0.60; Video-MME: 0.52. Expected fine-tuning on road data: +15% on obstacle VQA (e.g., BDD100K). | Mammoth (multimodal instructions); FineWeb-Edu/DCLM (text); Dolma/The Stack (long-context). |
| **OpenFlamingo-3B**   | 3B (CLIP ViT-L/14 + MPT-1B)    | Strong in-context learning (up to 32 examples); interleaved sequences for multi-obstacle cues. | 85% of Flamingo-3B; COCO Captioning: 82%; VQA-v2 Acc.: 75%. Expected fine-tuning: +12% on navigation QA (e.g., nuScenes). | LAION-2B (image-text pairs); MMC4 (interleaved sequences); ChatGPT-generated (synthetic diversity). |

Metrics from original papers, adapted via fine-tuning on road benchmarks (BDD100K, nuScenes, Cityscapes). Both achieve <5s inference on A100 for 512×512 road images.

Resources: [SmolVLM2 Weights](https://arxiv.org/pdf/2504.05299); [OpenFlamingo Weights](https://arxiv.org/abs/2308.01390);

## Model Architectures

### SmolVLM2-2.2B
Self-attention architecture: Visual features from SigLIP-SO400M encoder are pixel-shuffled (r=2–4 for compression) and projected via MLP into SmolLM2's 16k-token context. Images split into sub-images for high-res roads; videos use uniform frame sampling (no averaging). Tokens interleaved with text for joint processing.

Key for road scenes: Efficient handling of dynamic frames (e.g., 8-frame clips for deviating detection).

### OpenFlamingo-3B
Autoregressive decoder (frozen MPT-1B) with cross-attention (every 1st layer) to CLIP ViT-L/14 features, resampled via trainable Perceiver (64 tokens/image). Inputs: `<image>` markers + `<|endofchunk|>` after text. Supports arbitrary interleaving for few-shot road demos (e.g., "Prior obstacle: deviate left").

Key for road scenes: In-context examples improve cue accuracy (e.g., 32 demos boost detection by 20%).

## Fine-Tuning Dataset Preparation

We will fine-tune both models on road scene data (e.g., BDD100K for images/videos with annotations) using supervised fine-tuning (SFT) for captioning ("Describe the road scene.") and navigation ("Detect obstacles and suggest corrections."). We will use Hugging Face Transformers for compatibility.

### Required Input Format
- **Shared Structure**: JSONL/HF Dataset with `{"messages": [{"role": "user", "content": "prompt with <image>"}], "images": [paths/PIL], "videos": [paths/frames]}`. For navigation: Include cues in assistant responses.
- **Road-Specific**: Annotate with bounding boxes/labels (e.g., "car ahead"); format as interleaved: `<image> Road scene. <|endofchunk|> Caption: ... Navigation: ...`

### Preprocessing Steps
1. **Media Handling**:
   - **SmolVLM2-2.2B**: Resize images to 512×512, split if >1k tokens; sample 4–8 video frames (224×224). Encode with SigLIP.
   - **OpenFlamingo-3B**: Resize to 224×224 (CLIP); resample to 64 tokens. Truncate to 2048 tokens.
   - Augment road data: Add weather/lighting variations.

2. **Tokenization**:
   - **SmolVLM2**: SmolLM2 tokenizer; pixel shuffle (r=4); mask prompts.
   - **OpenFlamingo**: MPT tokenizer; insert `<image>`/`<|endofchunk|>`.
   - Mix: 70% captions, 30% navigation; include 5–10% few-shot examples.

3. **Data Mix**: Base + road-specific (e.g., 50k BDD100K samples). Filter CLIP similarity ≥0.28.


Example: `"<image> Road ahead. </image> Obstacle: pedestrian left. -> deviate right to avoid."`

## Integrating Object-Direction Annotations

For road navigation, we will integrate annotations from our dataset as structured JSON in prompts, conditioning captions/cues on detections (e.g., sidewalk objects, positions). We will use in-context learning: Append after `<image>`; fine-tune 20% of data with examples.

### Approach
- Serialize form data post-image: "Using road annotations: [JSON], generate caption and cue."
- **SmolVLM2**: Leverages video for temporal cues (e.g., approaching obstacle).
- **OpenFlamingo**: Use 4–8 demos for few-shot deviating.
- Handles presence checks: If "object_present": "No", omit objects_on_sidewalk.

### JSON Schema (Extracted from Annotation Form)
```json
{
  "type": "object",
  "properties": {
    "image": {
      "type": "string"
    },
    "sidewalk_pos": {
      "type": "string",
      "enum": ["Left", "Center", "Right", "Outside"]
    },
    "road_pos": {
      "type": "string",
      "enum": ["Not present", "Left", "Front", "Right"]
    },
    "object_present": {
      "type": "string",
      "enum": ["No", "Yes"]
    },
    "objects_on_sidewalk": {
      "type": "object",
      "properties": {
        "bicycle": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "car": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "person": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "traffic_sign": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "traffic_light": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "obstacle": {
          "type": "array",
          "items": {
            "type": "string",
            "enum": ["not present", "Left", "Center", "Right"]
          }
        },
        "grass": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "plants": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "trees": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        }
      }
    },
    "object_present_outside": {
      "type": "string",
      "enum": ["No", "Yes"]
    },
    "objects_outside_sidewalk": {
      "type": "object",
      "properties": {
        "bicycle": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "car": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "person": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "traffic_sign": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "traffic_light": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "obstacle": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "grass": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "plants": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        },
        "trees": {
          "type": "string",
          "enum": ["not present", "Left", "Center", "Right"]
        }
      }
    }
  },
  "required": ["image", "sidewalk_pos", "road_pos", "object_present", "object_present_outside"]
}
```

### Concrete JSON Example
```json
{
  "image": "0001.jpg",
  "sidewalk_pos": "Center",
  "road_pos": "Left",
  "object_present": "Yes",
  "objects_on_sidewalk": {
    "bicycle": "not present",
    "car": "not present",
    "person": "not present",
    "traffic_sign": "not present",
    "traffic_light": "not present",
    "obstacle": ["Left", "Right"],
    "grass": "not present",
    "plants": "not present",
    "trees": "not present"
  },
  "object_present_outside": "No"
}
```

**Prompt Example**: `<image> Road scene. </image> Annotations: [JSON]. Caption and navigate. -> Urban road with center sidewalk and left road. Obstacle on sidewalk right and left, move straight.`

## LoRA/QLoRA Fine-Tuning Support

- **SmolVLM2-2.2B**: Fully supported via PEFT (r=16 on q_proj/v_proj). QLoRA viable with 4-bit quantization (~2GB RAM).
- **OpenFlamingo-3B**: No native support; adapt via PEFT on cross-attention layers. QLoRA possible but test for stability (use bitsandbytes).

Both: Reduces params to 1–5%; ideal for road fine-tuning on consumer GPUs.

## Additional Information

### Known Limitations
- **SmolVLM2**: Struggles with >16k tokens in crowded scenes; OCR fails on signs without positions.
- **OpenFlamingo**: No native video; single-image focus limits dynamic deviating (use frame sampling).
- Shared: Web data biases (e.g., urban over rural roads); fine-tune on diverse scenes.

### Typical Failure Cases
- Over-aggressive compression loses small obstacles (e.g., distant potholes).
- Few-shot overload: >32 demos degrade cues in OpenFlamingo.
- Low-light roads: CLIP/SigLIP sensitivity drops detection 10–15%.