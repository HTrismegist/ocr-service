# OCR Service (FastAPI + PaddleOCR)

Microservice OCR **CPU** exposant une API HTTP pour lire du texte dans des images (complètes ou via ROI en pixels ou en ratios). Pensé pour être appelé depuis **n8n** (node HTTP Request).

## Prérequis

- Docker

## Build

```bash
docker build -t ocr-service .
```

## Run

```bash
docker run -p 9888:9888 ocr-service
```

### Variante GPU (Paddle + RapidOCR sur CUDA)

```bash
docker compose -f docker-compose.gpu.yaml build
docker compose -f docker-compose.gpu.yaml up -d
```

Par défaut le compose expose **`http://localhost:9889`** (port **9889** → 9888 dans le conteneur) pour limiter les conflits avec une instance CPU sur 9888. Pour utiliser 9888 : remplacer `9889:9888` par `9888:9888` dans `docker-compose.gpu.yaml`.

L’image **`Dockerfile.gpu`** part d’un tag **Paddle GPU** récent sur Docker Hub, installe **`onnxruntime-gpu`** à la place du paquet **`onnxruntime`** (CPU) tiré par RapidOCR, et vérifie que Paddle reste compilé **CUDA** (sinon réinstallation **`paddlepaddle-gpu`** depuis l’index officiel cu126). **Important :** RapidOCR garde `use_cuda: false` dans sa config par défaut ; le service active **`det_use_cuda` / `cls_use_cuda` / `rec_use_cuda`** lorsque CUDA est réellement utilisable (voir `GET /health` → **`onnxruntime.rapidocr_will_use_cuda`** et **`device`**).

Vérifier après démarrage : `GET /health` → champs **`paddle`** (`backend` **gpu**, `cuda_device_count` ≥ 1 si `--gpus all`) et **`onnxruntime`** (`CUDAExecutionProvider`, `device` **GPU**, `rapidocr_will_use_cuda: true`).

**Benchmark** (temps total HTTP) : `curl.exe -w "\n%{time_total}s\n" -o NUL -sS "http://127.0.0.1:9889/health"` puis `POST /ocr/captcha?fast=true` avec la même image sur CPU vs GPU pour comparer (le 1er appel inclut encore téléchargements de modèles si le cache volume est vide).

## Endpoints

### Santé — `GET /health`

```bash
curl http://localhost:9888/health
```

Réponse minimale : `{"status":"ok"}`. La réponse inclut aussi **`paddle`** (backend CPU/GPU), **`onnxruntime`** (`available_providers`, `device`, **`rapidocr_will_use_cuda`**) pour diagnostiquer CUDA / RapidOCR.

### OCR image complète — `POST /ocr`

- **Body** : `multipart/form-data`, champ `file` (image).

```bash
curl -X POST "http://localhost:9888/ocr" \
  -F "file=@image.png"
```

Réponse JSON : `filename`, `crop` (`null`), `text` (toutes les lignes jointes par des sauts de ligne `\n`), `lines` (tableau avec `text`, `confidence`, `box` en coordonnées relatives à l’image traitée).

### Captcha (MTCaptcha / vote) — `POST /ocr/captcha`

- **Body** : `multipart/form-data`, champ `file` (capture d’écran).
- Détecte la zone entre **« Confidentialité »** (ou similaire) et **« texte de l’image »** / **« Entrer »** grâce à un premier OCR page entière (`lang=fr`), puis applique un **crop**, un **prétraitement** (taille max raisonnable, contraste, netteté) et un second OCR **`lang=en`** sur la zone (meilleur sur les chaînes latines courtes).
- Réponse : `filename`, `crop` (pixels effectifs, `roi_method`, `pipeline` `fast`|`full`, `rapidocr_enrichment` si [RapidOCR](https://github.com/RapidAI/RapidOCR) ONNX a été utilisé), **`captcha_text`**, **`captcha_match_key`** (alphanum minuscule pour le matching insensible à la casse), `lines`.
- **Plus rapide** : query **`?fast=true`** ou variable d’environnement **`OCR_CAPTCHA_FAST=1`** — une seule OCR page entière, une passe crop (XL + seuils sensibles), **sans** RapidOCR ni passes multiples (fiabilité un peu moindre). **`?fast=false`** force le mode complet même si `OCR_CAPTCHA_FAST` est défini.

```bash
curl -X POST "http://localhost:9888/ocr/captcha?fast=true" \
  -F "file=@capture.jpg"
```

Mode complet (défaut si `OCR_CAPTCHA_FAST` absent) :

```bash
curl -X POST "http://localhost:9888/ocr/captcha?fast=false" \
  -F "file=@capture.jpg"
``` ou à faible contraste peuvent encore échouer (ex. caractère « V » confondu avec le voisin) : dans ce cas, ajuster le crop (`/ocr/debug-crop` + `/ocr/roi`) ou traiter l’image en amont.

### OCR avec ROI en pixels — `POST /ocr/roi`

- **Body** : `file`, `x`, `y`, `width`, `height` (entiers).
- **Option** : `absolute_boxes` — en query (`?absolute_boxes=false`) ou en champ form du même nom (`true` / `false`). **Défaut : `true`**. Si activé, chaque ligne inclut `box_absolute` (même format que `box`) dans le repère de l’image **originale** (décalage du crop). Les `box` restent relatives à l’image rognée.

```bash
curl -X POST "http://localhost:9888/ocr/roi" \
  -F "file=@image.png" \
  -F "x=120" \
  -F "y=80" \
  -F "width=500" \
  -F "height=180"
```

Exemple sans boîtes absolues :

```bash
curl -X POST "http://localhost:9888/ocr/roi?absolute_boxes=false" \
  -F "file=@image.png" \
  -F "x=120" \
  -F "y=80" \
  -F "width=500" \
  -F "height=180"
```

Le champ `crop` contient notamment : `mode` (`pixels`), `x`, `y`, `width`, `height` (zone effective après clamp), `image_width`, `image_height`.

### OCR avec ROI en ratios — `POST /ocr/roi-ratio`

- **Body** : `file`, `x_ratio`, `y_ratio`, `w_ratio`, `h_ratio` (flottants entre **0** et **1**), avec `x_ratio + w_ratio ≤ 1` et `y_ratio + h_ratio ≤ 1`.
- Même option **`absolute_boxes`** (query ou form, défaut `true`).
- Le champ `crop` utilise le même schéma qu’en ROI pixels (`mode: "pixels"`), les coordonnées étant calculées à partir des ratios puis clampées.

```bash
curl -X POST "http://localhost:9888/ocr/roi-ratio" \
  -F "file=@image.png" \
  -F "x_ratio=0.2" \
  -F "y_ratio=0.1" \
  -F "w_ratio=0.5" \
  -F "h_ratio=0.2"
```

### Debug du crop — `POST /ocr/debug-crop`

Retourne **directement** l’image PNG rognée (pas de JSON), pour vérifier visuellement la zone avant l’OCR.

```bash
curl -X POST "http://localhost:9888/ocr/debug-crop" \
  -F "file=@image.png" \
  -F "x=120" \
  -F "y=80" \
  -F "width=500" \
  -F "height=180" \
  --output crop.png
```

## Erreurs HTTP

- **400** : fichier invalide ou illisible, ROI invalide, ratios hors plage ou sommes incohérentes, `absolute_boxes` non booléen.
- **500** : échec interne de l’OCR.
- **503** : moteur OCR non initialisé (cas exceptionnel).

## n8n — HTTP Request

- **Method** : `POST`
- **URL** : `http://host.docker.internal:9888/ocr/roi` (Docker Desktop sur la même machine) ou `http://IP_DU_SERVEUR:9888/ocr/roi`
- **Body Content Type** : `Form-Data`
- **file** : type *Binary File*, **Binary Property** : `data` (ou le nom de la propriété binaire de votre workflow)
- **x**, **y**, **width**, **height** : nombres
- Optionnel : champ **`absolute_boxes`** = `true` ou `false` (défaut `true` si omis)

## Notes techniques

- PaddleOCR est initialisé **une seule fois** au démarrage du conteneur.
- Options `use_doc_orientation_classify` et `use_doc_unwarping` sont activées **si** la version installée de PaddleOCR les supporte ; sinon seuls `lang="fr"` et `use_angle_cls=True` sont garantis.
- Les fichiers temporaires sont supprimés après chaque requête (`tempfile` + nettoyage en `finally`).
- Les modèles PaddleOCR sont téléchargés au premier usage (réseau requis).
- **CPU Docker** : PaddlePaddle 3.3.x + oneDNN peut provoquer une erreur interne ; le service force `enable_mkldnn=False` à l’init PaddleOCR pour utiliser le mode d’inférence « paddle » (contournement documenté pour l’issue Paddle #77340).
- Image Docker : bibliothèques `libgl1`, `libglib2.0-0`, `libgomp1` (requis par Paddle sur CPU Linux).

## Mémoire Docker

Les modèles PaddleOCR / Paddle peuvent être gourmands en RAM. En cas de problème, vous pouvez augmenter la mémoire du conteneur (ex. `--memory=4g` selon votre environnement).
