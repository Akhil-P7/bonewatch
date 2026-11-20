# Getting and checking each dataset

Facts below were read from the dataset pages and the Arak preprint (Nov 2026). Anything marked **VERIFY** could not be
confirmed from the text; check it yourself and record it in the workbook (Dataset_Registry / Dataset_Audit).

## D-01 Knee X-ray Osteoporosis Database (Wani & Arora, Mendeley, DOI 10.17632/fxjm8fb6mw.2)
- **Licence:** CC BY 4.0 (free to use with attribution).
- **Get it:** open the page, click *Download All*, unzip into `data/raw/D-01/`.
- **What the description says it contains:** knee X-rays **and** clinical factors per participant (age, gender, menopause age,
  diabetes, thyroid disease, fracture history, lifestyle factors) **and** T-scores from a Quantitative Ultrasound (QUS) system.
- **Why this matters:** if the clinical table links to the images by participant, D-01 is a source of **real paired
  image + tabular data** for the fusion experiments (hypothesis H3), and may carry numeric T-scores (decision DEC-02).
- **VERIFY:** the folder layout, which file holds the table, whether numeric T-scores exist, how images link to rows,
  number of images per participant. Profile the table: `python -m bonewatch.data.profile_table <file>`.

## D-02 Multi-Class Knee Osteoporosis X-ray Dataset (Kaggle, 1,947 images)
- **Get it:** browser download, or `kaggle datasets download -d mohamedgobara/multi-class-knee-osteoporosis-x-ray-dataset -p data/raw/D-02 --unzip`
  (needs a free Kaggle account and an API token).
- **Do not train on it yet.** Its description names D-01 and D-03 as sources, and D-03 is labelled with osteoarthritis
  grades, not osteoporosis. Audit checks 2 and 6 decide whether it is usable.
- **How to test the D-03 suspicion:** run the inventory on both D-02 and D-03 and compare `sha256` / `phash`. If many D-02
  images match D-03 images, record which D-02 class each D-03 grade ended up in.

## D-03 Digital Knee X-ray Images (Gornale & Patravali, Mendeley)
- Kellgren-Lawrence osteoarthritis grades (0-4), 1,650 images. **Not osteoporosis labels.** Keep only to trace D-02.
- **VERIFY:** licence on the page.

## D-04 Arak Bone Densitometry Dataset (medRxiv 2025.01.25.24319689)
What the preprint states:
- One centre in Arak, Iran; scans from 9 May 2019 to 15 Jan 2023; one DXA device. 3,643 patients (the text also says 3,644
  once; use the file count). 3,232 women, 411 men.
- Two parts: a **17-column table** (one row per patient) and **4,020 PNG images in a folder called `Image`**, named by the
  patient key `IDENTIFY1` (extra images of the same patient get a suffix). So **patient-level splitting is possible**.
- Regions: spine (L1-L4), femoral neck, total hip, forearm. Class shares (normal / osteopenia / osteoporosis): hip neck
  28 / 52 / 20 %, spine 26 / 44 / 30 %, total hip 50 / 41 / 9 %.
- The images are **recorded by the DXA device's software**, and the measurement regions are marked on them.
- **Get it:** the preprint text we could read does not contain the download link. Look in the medRxiv page's data-availability
  section or supplementary files; if dead, ask your supervisor to email the corresponding author. **Mirror it the day you find it.**
- **Two risks to check before using it as model input:** (1) the images are DXA-scanner pictures, not routine radiographs, so they
  do not match the opportunistic-screening premise; (2) marked regions or printed numbers on the image could reveal the label
  (a shortcut). Audit check 7: look at 30 images per class for text, numbers and boxes. Use it as an **external check**
  (DEC-04) unless you can show the images are clean.
- **VERIFY:** licence, whether sites other than the hip neck have separate images, columns of the 17-column table.

## D-05 OSSEUS (Zenodo, DOI 10.5281/zenodo.14259374)
- **Licence:** CC BY 4.0. One CSV, 669 rows, 31 attributes, missing values present.
- **Get it:** `python -m bonewatch.data.download D-05` (checks md5 `a5a4580cf03ef4e2d787968805df4323`).
- **Fields:** gender, age, weight, height, ethnicity, alcohol, smoking, activity, milk, calcium, vitamin D, falls, parental
  osteoporosis, corticosteroids (3 months or longer), arthritis, comorbidities, menopause, testosterone, a finger-device
  signal, and DXA standard-deviation scores (spine, femur, body, forearm, worst). Target: normal / osteoporosis / low BMD.
- **Use:** calibrate the synthetic EHR generator (how common each factor is, how they correlate). No images.

## D-06 Osteoarthritis Initiative (NIH NDA)
Needs registration and an institutional signing official. Ask Ms. Tyagi to start it. Not on the critical path.

## How the datasets map to the project
| Need | Dataset | Caveat |
|---|---|---|
| Image model training and baselines | D-01 (QUS labels), D-02 only after audit | QUS is not DXA; heel measurement vs knee image |
| Real paired image + tabular (fusion, H3) | D-01 clinical table, D-04 table | confirm linkage (D-01); D-04 images are DXA output |
| DXA-grounded external check | D-04 | image type and shortcut risk |
| Calibrating the EHR generator | D-05, plus the D-01 and D-04 tables | single-region cohorts |
| Guideline corpus (RAG) | WHO / ISCD / AACE documents | check redistribution terms |
