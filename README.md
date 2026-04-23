# Extract Assets

Small Python tool for cropping game assets from sprite sheets and exporting clean PNG files for Unity.

## Features

- Crops assets using per-image boxes configured in `scripts/extract_assets.py`
- Keeps original transparency when the source image already has alpha
- Removes flat sheet backgrounds for non-transparent crops
- Exports consistent filenames such as `grass_01.png`
- Saves raw crops and debug masks for review

## Project Structure

```text
extract_assets/
|- input/
|- output/
|  |- crops_raw/
|  |- crops_clean/
|  `- debug/
|- scripts/
|  `- extract_assets.py
|- requirements.txt
`- README.md
```

## Setup

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Run

```powershell
python .\scripts\extract_assets.py
```

The script writes output to:

- `output/crops_raw/<image_name>/`
- `output/crops_clean/<image_name>/`
- `output/debug/<image_name>/`

## Adding New Images

1. Put the image into `input/`
2. Add a matching entry in `BOXES` inside `scripts/extract_assets.py`
3. Run the script again

For a single transparent image that should be exported as one asset, add one full-image box, for example:

```python
"rich_home.png": [
    (0, 0, 1096, 976),
],
```

## Notes

- `output/` is ignored by git except for `.gitkeep`
- `venv/`, `.tmp/`, and local model/cache folders are ignored
- If a generated PNG looks blank in VS Code, close and reopen the preview tab to refresh it
