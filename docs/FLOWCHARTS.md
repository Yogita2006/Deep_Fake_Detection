# DeepGuard 2.0 flowcharts

These Mermaid diagrams render on GitHub. `architecture.png` is the same
structure as a picture (`python docs/make_architecture.py` redraws it).

## 1. Request flow (POST /detect)

```mermaid
flowchart TD
    A[POST /detect<br/>file + mode] --> B{file present,<br/>known extension,<br/>mode valid?}
    B -- no --> E400[400 with message]
    B -- yes --> C{models loaded?}
    C -- checkpoints missing --> E503[503: run setup / download weights]
    C -- yes --> D{image or video?}
    D -- image --> I1[decode with PIL<br/>corrupt -> 422]
    D -- video --> V1[save to temp file<br/>always deleted in finally]
    I1 --> M{mode}
    V1 --> M
    M -- legacy --> L1[original pipeline<br/>7-model ensemble, full frame, 0.5]
    M -- enhanced --> N1[DeepGuard 2.0 detector]
    L1 --> R1[original Gemini prompt + parser<br/>random fallback labelled]
    N1 --> R2[Gemini explains measured numbers only<br/>or plain fallback text]
    R1 --> O[charts + OpenCV heatmaps<br/>JSON with all original fields]
    R2 --> O
```

## 2. Enhanced image analysis

```mermaid
flowchart LR
    X[RGB image] --> L[Full image -> 380x380 -> 7 x B7<br/>mean logit -> sigmoid = P_legacy]
    X --> F{face detector<br/>available and face found?}
    F -- no --> W1[use whole image + warning]
    F -- face box >= 45% of width --> W2[image is already a face crop]
    F -- smaller face --> W3[square crop, 1.9 x box]
    W1 --> R[face region]
    W2 --> R
    W3 --> R
    R --> E[B7 #1 pooled features<br/>reused from the legacy pass when region = image]
    R --> T[texture features at 256x256]
    E --> HE[embedding head]
    T --> HT[texture head]
    HE --> FU[fusion LR + Platt = P_gan]
    HT --> FU
    FU --> D{P_gan > 0.5 or P_legacy > 0.5}
    L --> D
    D --> OUT[label, P = max, decided_by,<br/>uncertain if 0.35 <= P <= 0.65, warnings]
```

## 3. Video

```mermaid
flowchart TD
    V[video file] --> O{opens and has frames?}
    O -- no --> E[422 VideoError]
    O -- yes --> M{mode}
    M -- legacy --> L[every 30th frame<br/>fewer than 30 frames -> clear 422]
    M -- enhanced --> A[about 1 frame per second<br/>min 3, max 8 numpy / 32 torch]
    L --> LA[mean P over sampled frames]
    A --> AA[per-frame analysis -> mean P,<br/>frames above threshold,<br/>most suspicious 3-frame window]
```

## 4. Training and evaluation

```mermaid
flowchart TD
    Z[real.zip + fake.zip] --> P[prepare_data.py<br/>audit, MD5 + pHash duplicates,<br/>balanced, group-aware 70/15/15]
    P --> S[(split.csv + manifest)]
    S --> FX[extract_features.py<br/>B7 features, texture features,<br/>augmented copies for train/val only]
    FX --> EXP[experiments: grouped 5-fold CV on train,<br/>validation for choices<br/>experiment_log.jsonl]
    EXP --> LOCK[config.json locked]
    LOCK --> TH[train_heads.py<br/>heads on train, fusion on out-of-fold logits,<br/>Platt on validation]
    TH --> EV[evaluate.py<br/>test split once]
    S -.test split untouched until here.-> EV
```
