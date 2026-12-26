"""python 7_alerts_on_rejected.py gate.npz

How often a rejected unrelated photo would also show the cancer alert. Uses only the COCO images held out by step 5
(coco_test.json), never those used to fit the gate or set its threshold. Original files, no phone compression."""
import json, os, sys
from pathlib import Path
R = Path(os.environ['DERMA_DATA'])
sys.path.insert(0, str(R / 'skin-disease-backend/src'))
from PIL import Image, ImageOps
from skin_disease.api.alert_rule import malignant_in_top3
from skin_disease.api.dinov2_service import DinoV2SkinService, default_mode_specs

service = DinoV2SkinService(default_mode_specs(), 'cuda', Path(sys.argv[1])); service.load()
out = {}
for mode, names in json.load(open('coco_test.json')).items():
    rejected = alerts = 0
    for name in names:
        with Image.open(R / 'coco_val2017/val2017' / name) as image:
            r = service.predict(ImageOps.exif_transpose(image).convert('RGB'), mode)
        if not r['input_check']['accepted']: rejected += 1; alerts += malignant_in_top3(mode, r['top_predictions'])
    out[mode] = {'test_images': len(names), 'rejected': rejected, 'cancer_alert': alerts, 'pct_of_rejected': round(100 * alerts / rejected, 2)}
    print(mode, out[mode], flush=True)
json.dump(out, open('alerts_on_rejected.json', 'w'), indent=1)
