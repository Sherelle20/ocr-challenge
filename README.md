# OCR Challenge – Sherelle Kana submission

### Pour exécuter suivre les instructions suivantes 

```bash
#clone mon repo github

git clone https://github.com/Sherelle20/ocr-challenge.git
cd ocr-challenge
```

```bash
pip install -r sherelle-kana/requirements.txt

# 1. Convert the sample into page images + ground truth text
python starter_kit/prepare_sample.py --pdf sample/sample.pdf --docx sample/sample_ground_truth.docx --out sample/


# 3. Score 
python  starter_kit/evaluate.py --submission sherelle-kana/ --data sample/ --out results.json
```


