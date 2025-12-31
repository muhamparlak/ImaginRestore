# Image Restoration Project

Bu proje, eski ve yıpranmış fotoğrafları restore etmek için geliştirilmiş yapay zeka tabanlı bir web uygulamasıdır. Pix2Pix (U-Net) mimarisini kullanarak görüntüleri iyileştirir.

## Özellikler

*   **Yapay Zeka Destekli Restorasyon:** Eski fotoğraflardaki gürültüyü, hasarı ve bozulmaları giderir.
*   **Kullanıcı Dostu Arayüz:** Sürükle-bırak veya dosya seçme yöntemiyle kolay fotoğraf yükleme.
*   **İnteraktif İnceleme:** Orijinal ve restore edilmiş görüntüyü yakınlaştırma (Zoom) ve detaylı inceleme araçları.
*   **Hızlı İşleme:** FastAPI backend sayesinde hızlı model çıkarımı ve sonuç döndürme.

## Kurulum

1.  Gerekli kütüphaneleri yükleyin:
    ```bash
    pip install torch torchvision fastapi uvicorn python-multipart Pillow
    ```

2.  Projeyi çalıştırın:
    ```bash
    python main.py
    ```
    Veya uvicorn ile:
    ```bash
    uvicorn main:app --reload
    ```

3.  Tarayıcıda `http://127.0.0.1:8000` adresine gidin.

## Proje Yapısı

*   `main.py`: FastAPI sunucusu ve model entegrasyonu.
*   `model.py`: U-Net Generator ve Discriminator model tanımları.
*   `static/`: CSS ve JavaScript dosyaları (Arayüz).
*   `inspect_checkpoint.py`: Model ağırlıklarını kontrol etmek için yardımcı araç.

## Model

Model, Pix2Pix mimarisine dayanmaktadır ve özel bir veri seti üzerinde eğitilmiştir.
