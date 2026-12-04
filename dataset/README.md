# UrbanSound8K Dataset Setup

This project uses the official **UrbanSound8K** dataset (8,732 labeled sound excerpts <= 4s across 10 urban sound classes, organized into 10 pre-defined folds to prevent source-recording data leakage).

## Download Instructions

1. Visit the official dataset page:  
   https://urbansounddataset.weebly.com/urbansound8k.html
2. Download `UrbanSound8K.tar.gz` (approx. 6 GB).
3. Extract the archive into this `dataset/` folder so the directory structure matches:

```text
dataset/
└── UrbanSound8K/
    ├── audio/
    │   ├── fold1/
    │   ├── fold2/
    │   ├── ...
    │   └── fold10/
    └── metadata/
        └── UrbanSound8K.csv
```

## Classes Included

| classID | Dataset Key | Display Label |
|---|---|---|
| 0 | `air_conditioner` | Air Conditioner |
| 1 | `car_horn` | Car Horn |
| 2 | `children_playing` | Children Playing |
| 3 | `dog_bark` | Dog Bark |
| 4 | `drilling` | Drilling |
| 5 | `engine_idling` | Engine Idling |
| 6 | `gun_shot` | Gun Shot |
| 7 | `jackhammer` | Jackhammer |
| 8 | `siren` | Siren |
| 9 | `street_music` | Street Music |

> **Important Note**: UrbanSound8K labels generic acoustic classes such as `siren` and `car_horn`. A `siren` prediction indicates an AI-detected siren-like sound event, not a confirmed ambulance or verified road emergency.
