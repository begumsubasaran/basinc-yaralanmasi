# Basınç Yaralanması Evreleme ve Tedavi Önerisi Sistemi

Yara fotoğrafından basınç yaralanmasının evresini tahmin eden ve tahmine göre tedavi önerileri sunan bir **klinik karar destek** sistemi.

Sistem, 5 katlı çapraz doğrulama (5-fold cross validation) ile eğitilmiş **5 adet VGG16 modelinden oluşan bir topluluk (ensemble)** kullanır. Modellerin olasılık çıktılarının ortalaması alınır, en yüksek olasılıklı sınıf tahmin olarak seçilir ve `treatment_rules.json` dosyasındaki kurallara göre öneri üretilir.

> ⚠️ **Klinik sorumluluk uyarısı:** Bu sistem yalnızca karar desteği amacıyla geliştirilmiştir. Nihai tanı ve tedavi kararı sağlık profesyoneli tarafından verilmelidir.

## Sınıflar

| Sınıf | Açıklama |
|---|---|
| `evre_1` | Evre 1 |
| `evre_2` | Evre 2 |
| `evre_3` | Evre 3 |
| `evre_4` | Evre 4 |
| `derin_doku_hasari` | Derin doku hasarı |
| `evrelendirilemez` | Evrelendirilemeyen yara |

## Proje Yapısı

```
├── predict_and_recommend.py   # Tek fotoğraftan tahmin + rapor (komut satırı)
├── api.py                     # FastAPI web servisi
├── rule_engine.py             # Tahmine göre tedavi önerisi seçimi
├── treatment_rules.json       # Tedavi önerisi kuralları
├── evaluate_ensemble_only.py  # Model yapısı, sınıf adları, ensemble test değerlendirmesi
├── requirements.txt
└── models/                    # Model dosyaları (repoda yok, aşağıdan indirin)
```

## Kurulum

Python 3.12 ile test edilmiştir.

```bash
git clone https://github.com/begumsubasaran/basinc-yaralanmasi.git
cd basinc-yaralanmasi

python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate

pip install -r requirements.txt
```

> NVIDIA GPU ile çalıştırmak için PyTorch'u [pytorch.org](https://pytorch.org/get-started/locally/) adresindeki CUDA'lı kurulum komutuyla kurun. GPU yoksa kod otomatik olarak CPU'da çalışır.

## Model Dosyaları

Model ağırlıkları boyutları nedeniyle (her biri ~800 MB) repoya eklenmemiştir. Bu reponun [Releases](https://github.com/begumsubasaran/basinc-yaralanmasi/releases) bölümünden aşağıdaki 5 dosyayı indirip `models/` klasörüne koyun:

```
models/
├── vgg16_fold1.pth
├── vgg16_fold2.pth
├── vgg16_fold3.pth
├── vgg16_fold4.pth
└── vgg16_fold5.pth
```

Model dosyaları toplam ~4 GB bellek (RAM veya GPU belleği) kullanır.

## Kullanım

Komutları proje klasörünün içinden çalıştırın.

### Komut satırından tahmin

```bash
python predict_and_recommend.py "yol/yara_fotografi.jpg"
```

Örnek çıktı:

```
=========================================
PRESSURE INJURY ASSESSMENT REPORT
=========================================

Predicted Stage:
EVRE 2

Confidence:
51.06%

Confidence Level:
Düşük Güven

Recommended Treatment:

1. Yara bölgesi serum fizyolojik ile nazikçe temizlenir.
...
```

Rapor ayrıca `reports/` klasörüne `.txt` olarak kaydedilir.

**Güven düzeyleri:** ≥ %70 Yüksek, %60–70 Orta, < %60 Düşük. Düşük güvenli tahminlerde rapora uzman doğrulaması uyarısı eklenir.

### Web API

```bash
uvicorn api:app --reload
```

Tarayıcıda `http://127.0.0.1:8000/docs` adresini açıp `/predict` uç noktasına `.jpg`, `.jpeg` veya `.png` fotoğraf yükleyin.

Örnek yanıt:

```json
{
  "prediction": "evre_2",
  "confidence": 0.5106,
  "confidence_percent": 51.06,
  "confidence_level": "Düşük Güven",
  "recommendations": ["..."]
}
```

## Sonuçlar

### VGG16 5 katlı çapraz doğrulama

| Fold | Doğrulama doğruluğu |
|---|---|
| Fold 1 | 0.8755 |
| Fold 2 | 0.8419 |
| Fold 3 | 0.8498 |
| Fold 4 | 0.8557 |
| Fold 5 | 0.8538 |
| **Ortalama** | **0.8553** |

### VGG16 ensemble test sonuçları

| Accuracy | Precision | Recall | F1-Score | Macro F1 |
|---|---|---|---|---|
| **0.8673** | 0.8924 | 0.8695 | 0.8794 | 0.8794 |

Sınıf bazlı sonuçlar:

| Sınıf | Precision | Recall | F1-Score |
|---|---|---|---|
| Evre 1 | 0.9474 | 0.9310 | 0.9391 |
| Evre 2 | 0.8594 | 0.8462 | 0.8527 |
| Evre 3 | 0.8116 | 0.8116 | 0.8116 |
| Evre 4 | 0.8028 | 0.9048 | 0.8507 |
| Derin Doku Hasarı | 1.0000 | 0.9000 | 0.9474 |
| Evrelendirilemez | 0.9333 | 0.8235 | 0.8750 |

### Modellerin karşılaştırılması

Aynı test kümesinde değerlendirilen modellerin sonuçları:

| Model | Accuracy | Macro F1 | Weighted F1 |
|---|---|---|---|
| **VGG16** | **0.8673** | **0.8794** | **0.8679** |
| EfficientNet-B3 | 0.8382 | 0.8477 | 0.8368 |
| ResNet50 | 0.8317 | 0.8439 | 0.8318 |
| EfficientNet-B4 | 0.7929 | 0.7978 | 0.7911 |

En yüksek başarıyı VGG16 gösterdiği için sistemde VGG16 ensemble modeli kullanılmıştır.
