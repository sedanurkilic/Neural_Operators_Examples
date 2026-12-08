# MP-PDE: Burgers E1 deney kaydı

[Message Passing Neural PDE Solvers](https://arxiv.org/abs/2202.03376) çalışmasındaki E1 örneğini kullanarak, bir modelin kendi tahminlerinden devam ederken nerede hata yaptığını araştırdık. Eğitim ve tahmin NVIDIA RTX 3090 üzerinde çalıştı. Bu kayıt pilot deneyleri kapsıyor.

## Veri ve model

E1, periyodik bir çizgideki dış kuvvetli, difüzyonsuz Burgers denklemi. Yazarların veri üreticisi WENO ve Dopri45 ile referans yörüngelerini üretti. Eğitim yörüngelerinde 0–4 saniye arasında 250 kayıt var. 200 noktalı referansı, modelin tahmin yaptığı 100 noktalı ızgaraya indirdik. Doğrudan 100 noktada üretilen klasik çözümü karşılaştırma için kullandık.

Her model çağrısı 25 geçmiş çözüm dilimini alır ve sonraki 25 dilimi üretir. Her ızgara noktası bir graf düğümüdür. Encoder veriyi 128 boyutlu düğüm vektörlerine çevirir, altı GNN katmanı komşu bilgilerini işler, decoder tahmini üretir. Uzun testte ilk 50 kayıt referanstan gelir, sonraki çağrılar kendi tahminleriyle devam eder.

## Ne denedik?

| Deney | Değişiklik | Sonuç |
|---|---|---|
| GPU veri üretimi | Yazarların E1 üreticisini RTX 3090 üzerinde çalıştırdık | 8 eğitim, 4 doğrulama, 4 test yörüngesi. Çözücü girdileri ve sonuçları CUDA üzerinde doğrulandı. |
| İlk pushforward pilotu | Aynı mimariyle pushforward kapalı ve açık, 4 epoch | 200 tahmin adımındaki hata 83,59 → 71,06. İlk uzun testte %10 eşiğinin medyan aşımı 2,11 → 2,05 sn. |
| Daha büyük pilot | 32 eğitim, 16 doğrulama, 16 kısa test yörüngesi, 8 epoch | Pushforward kısa test hatasını 24,36 → 20,26 düşürdü. Uzun testte medyan eşik aşımı 2,50 → 2,66 sn. |
| Periyodik graf | Pushforward sabitken karşı uç komşularını ekledik ve periyodik mesafe kullandık | 2. saniyede sınır hatası yaklaşık %34 azaldı, kısa test hatası yaklaşık %31 arttı. |
| İki pencereli eğitim | Standart grafla, iki ardışık pencerenin hatasını birlikte optimize ettik ve gradyanı iki çağrıdan da geçirdik | Kısa hata yaklaşık %8 düştü, uzun hata yaklaşık %27 arttı. |

Pushforward açıkken eğitimde bir ara tahmin üretilip sonraki pencereye girdi olur. Standart uygulama bu ara çağrıda gradyan kaydını kapatır. İki pencereli deneyde ana değişiklik, iki pencerenin kare hatalarını ortalayıp kaybı geriye yaymaktır. Bu koşu, kayıp ve gradyan akışı değişikliklerinin ayrı ayrı katkısını ölçmez.

## Ölçümler ve karşılaştırma

- **Kısa tahmin:** 200 tahmin adımında, uzamsal noktalar ve yörüngeler üzerinden ortalanmış birikimli kare hata. Tabloda son epoch ağırlıkları kullanıldı.
- **Uzun tahmin:** 16 saniyeye yayılan 1.000 kayıt, 16 yeni E1 test yörüngesi ve 50 referans kaydından sonra 950 model tahmini. Birikimli kare hataya ek olarak, ortalama mutlak hatanın o andaki referansın maksimum mutlak değerine oranı ilk kez %10'u aştığında zamanı kaydettik.
- **Sınır hatası:** Yaklaşık 2. saniyede, her uçtaki ilk üç nokta için ortalama mutlak hata. Fiziksel profil çizimleri konum, genlik ve şekil sapmalarını incelemek için kullanıldı.

| Koşu | Kısa birikimli hata ↓ | Uzun birikimli hata ↓ | %10 eşiğine kadar medyan ↑ |
|---|---:|---:|---:|
| Standart graf, pushforward kapalı | 24,36 | — | 2,50 sn |
| Standart graf, pushforward açık | 20,26 | 2.485,30 | 2,66 sn |
| Periyodik graf, pushforward açık | 26,48 | 2.446,54 | 2,74 sn |
| Standart graf, iki pencereli eğitim | 18,60 | 3.157,06 | 2,54 sn |

Periyodik graf 16 yörüngenin 8'inde eşiği geciktirdi, 8'inde öne çekti. İki pencereli eğitim eşiği 4 yörüngede geciktirdi, 9'unda öne çekti ve 3'ünde değiştirmedi. Büyük pilotun kısa testinde klasik WENO'nun hatası 1,98 idi. Uzun testte klasik WENO'nun 16 yörüngesi de eşik altında kaldı. Modellerin uzun ufukta belirgin doğruluk açığı var.

İlk pilotta gerçek geçmişi her pencereye yeniden verdiğimizde birikimli hata 0,295 (kapalı) ve 0,334 (açık) oldu. Aynı yerlerde kendi tahminleriyle ilerlerken 83,59 ve 71,06 ölçtük. Uzun profil incelemesinde keskin geçişlerin konumu kaydı ve yapay tepeler oluştu. Bu bulgular, kısa pencere doğruluğu ve uzun vadeli kararlılığı ayrı ölçmemizin nedenini gösteriyor.

## Dosyalar ve yeniden üretim

[Deney paketi](GitHub-MP-PDE.zip), deney bazında JSON sonuçlarını, kararlılık ve fiziksel profil grafiklerini, Python betiklerini ve yeniden üretim adımlarını içerir. Arşivi açtıktan sonra `experiments/mp-pde-e1/REPRODUCIBILITY.md` dosyasına bakın.

[Yazarların kodu, kullanılan revizyon](https://github.com/brandstetter-johannes/MP-Neural-PDE-Solvers/tree/8415c5f6b6044749582bd9ebff7ecd8045ad81b2)

**Sınırlar.** Bu deneyler tek eğitim tohumu ve bir çözünürlükte yapıldı. Uzun test, eğitimdeki 4 saniyelik zaman normalizasyonunu koruyor. Makalenin tam eğitim ölçeği ve tüm Şekil 5 kolları burada ölçülmedi. Ortak akı mimarisi sonraki araştırma adımı olarak önerildi, bu kayıtta deney sonucu bulunmuyor.

