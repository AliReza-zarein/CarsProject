# 🚗 Car Logo Image Retrieval

> Retrieve visually similar front-view vehicle images using a cropped car logo.

---

# 🇺🇸 English

## Overview

This project retrieves front-view vehicle images based on a user-provided car logo image.

The system first detects the logo region (using a YOLO model when possible), extracts visual features from the detected logo, and searches a database of vehicle images for the most similar logos.

The application includes a simple web interface built with Streamlit.

---

## Features

- Logo detection using YOLO (with fallback detector)
- Logo preprocessing
- Deep feature extraction
- Image similarity search
- Streamlit web interface
- Easy to replace feature extractor or detector

---

## Project Structure

```
.
├── app.py
├── build_database.py
├── build_embeddings.py
├── config.py
├── requirements.txt
├── src/
│   ├── detectors/
│   ├── preprocessing.py
│   ├── feature_extractor.py
│   ├── retriever.py
│   ├── database.py
│   └── ...
├── dataset/
├── database/
└── models/
```

---

## Dataset

Car Front Face Dataset

https://github.com/aretsnom/Car-front-face-datasets

Place the dataset inside:

```
dataset/
    Car-front-face-datasets/
```

---

## Installation

```bash
git clone <repository>

cd Car-Logo-Retrieval

pip install -r requirements.txt
```

---

## Build Database

```bash
python build_database.py
```

---

## Build Embeddings

```bash
python build_embeddings.py
```

---

## Run

```bash
streamlit run app.py
```

---

## Future Improvements

- DINOv2 feature extractor
- FAISS indexing
- Better logo detector
- Brand-aware retrieval
- Multiple logo proposals
- Faster search

---

# 🇮🇷 فارسی

## معرفی پروژه

این پروژه با دریافت تصویر لوگوی یک خودرو، تصاویر خودروهایی را که لوگوی مشابهی در نمای جلوی آن‌ها وجود دارد، از میان تصاویر دیتاست بازیابی می‌کند.

ابتدا لوگو توسط مدل تشخیص داده می‌شود (در صورت عدم موفقیت از روش جایگزین استفاده می‌شود)، سپس ویژگی‌های تصویری استخراج شده و تصاویر مشابه نمایش داده می‌شوند.

رابط کاربری پروژه با Streamlit پیاده‌سازی شده است.

---

## قابلیت‌ها

- تشخیص لوگوی خودرو
- استخراج ناحیه لوگو
- پیش‌پردازش تصویر
- استخراج ویژگی
- جستجوی تصاویر مشابه
- رابط کاربری تحت وب با Streamlit

---

## دیتاست

Car Front Face Dataset

https://github.com/aretsnom/Car-front-face-datasets

پس از دانلود، ساختار پوشه به شکل زیر باشد:

```
dataset/
    Car-front-face-datasets/
```

---

## نصب

```bash
pip install -r requirements.txt
```

---

## ساخت دیتابیس

```bash
python build_database.py
```

---

## ساخت بردارهای ویژگی

```bash
python build_embeddings.py
```

---

## اجرای برنامه

```bash
streamlit run app.py
```

---

## توسعه‌های آینده

- استفاده از DINOv2
- استفاده از FAISS
- بهبود تشخیص لوگو
- افزایش دقت رتبه‌بندی نتایج
- پشتیبانی از تصویر کامل خودرو