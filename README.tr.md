# PROJECT L6

*English version: [README.md](README.md)*

PROJECT L6 deneysel bir uyumluluk çalışma zamanıdır. Burada yalnızca **Project L6** diye anılan tek bir oyunun konsol
derlemesini yükler ve görüntü motorunu Windows PC'de Vulkan üzerinden çalıştırır. Hiçbir oyun dosyası, anahtar ya da
koruma aşma yöntemi içermez: oyunun yasal yollarla edinilmiş kendi kopyanız gerekir.

> **Durum: araştırma aşamasında, oynanabilir değil.** Oyun açılıyor, ilk ara sahnesine ulaşıyor ve test makinesinde
> sahneleri saniyede yaklaşık bir karede çiziyor, ama görüntü doğru olmaktan hâlâ uzak: ten, zeminin büyük kısmı ve
> başka yüzeyler siyah çıkıyor; bellek kullanımı hedefin yaklaşık iki katı.

## İçindekiler

- [Hedefler](#hedefler)
- [Şu anki durum](#şu-anki-durum)
- [Zaman ve bellek nereye gidiyor](#zaman-ve-bellek-nereye-gidiyor)
- [Bilinen sorunlar](#bilinen-sorunlar)
- [Yol haritası](#yol-haritası)
- [Depo düzeni](#depo-düzeni)
- [Derleme](#derleme)
- [Çalıştırma](#çalıştırma)
- [PROJECT L6 Paneli](#project-l6-paneli)
- [Klasörler ve ayarlar](#klasörler-ve-ayarlar)
- [DLSS](#dlss)
- [Lisans](#lisans)

## Hedefler

| | Hedef | Şu an ölçülen (test makinesi) |
|---|---|---|
| Sistem belleği | **16 GB RAM**'li bir makine (bütçe: süreç için ~12 GB, kalanı Windows'a) | ~28-30 GB çalışma kümesi, ~30-32 GB ayrılmış |
| Ekran kartı belleği | **8 GB**'lık bir kart, sürücü bütçesi içinde (~7 GB kullanılabilir) | 6,9 GB bütçenin ~6,7 GB'ı kullanılıyor; ~3,5 GB'ı sürücünün kendisinin |
| Görüntü | konsolun düşük çözünürlüklü profili: 1280x720 iç çözünürlük, 1920x1080 çıkış | kısmen doğru: geometri, gökyüzü, ışıklar ve giysiler çiziliyor; ten, zeminin büyük kısmı ve başka yüzeyler siyah (bkz. [Bilinen sorunlar](#bilinen-sorunlar)) |
| Hız | önce **10 fps**, sonra kararlı **30 fps** | ilk ara sahnede ~0,7-1,5 fps (kare başına 1,25-1,4 sn) |

Çalışma sırası sabittir: önce doğru görüntü (atlanan çizim yok, atlanan shader yok, düzeltme diye sunulan yer tutucu
renk yok), sonra hız.

Test makinesi: Windows 11, NVIDIA RTX 4060 Laptop GPU (8 GB), 64 GB RAM. Başka bir yapılandırma denenmedi. 64 GB
yalnızca ölçüm içindir; tasarım sınırı 16 GB'lık bir makinedir.

## Şu anki durum

Çalışanlar:

- Çalıştırılabilir dosya yükleniyor, konsol grafik arayüzü Vulkan üzerinde çalışıyor. Oyun ilk ara sahnesine
  ulaşıyor ve standart test yapılandırmasında 15 dakika ve daha uzun süre çökmeden ilerliyor.
- Geometri, gökyüzü, sis, şehir ışıkları, giysi ve saç dokuları, yazılar ve altyazılar çiziliyor. Başka birçok
  yüzey çizilmiyor: aşağıya bakın.
- Shader çevirici, oyunun ilk sahnelerde kullandığı her shader'ı işliyor. 32 şeritli alt gruplara sahip ekran
  kartlarında 64 şeritli dalgaların birebir öykünmesi de buna dahil.
- Oyunun kendi ölçekleyicisinin yerine, isteğe bağlı ve yerelde derlenen bir köprü üzerinden DLSS kullanılıyor (bkz.
  [DLSS](#dlss)).
- Shader boru hatları bir kez önceden derleniyor ve açılışlar arasında saklanıyor. Boru hattı önbelleği tam
  yükleniyor (son ölçülen açılışta 1912 kayıttan 1912'si); sahne açılıştan ~2,5 dakika sonra başlıyor.
- İşlemci tarafında komut gönderimi kare başına ~100 ms (önceden ~1,9 sn).

Henüz çalışmayanlar (inceleniyor):

- **Siyah ten; siyah zemin ve başka yüzeyler.** Gece sahnelerinde görüntünün çoğu karanlık, açıktaki ten her sahnede
  siyah. Şimdiye kadar iki neden ölçüldü:
  - Verisi oyunun belleğinde hazır olan akış dokuları ekran kartına hiç aktarılmıyor, çünkü aktarma geçişi her
    seferinde aynı yerden başlıyor. Adil bir aktarma sırası ölçümlerde ten dokularını düzeltti, ama iki açılışın
    ikisinde de oyunu dondurdu; donma anlaşılana kadar kapalı.
  - Oyun serbest bıraktığı bir bellek aralığına yeni bir doku koyduğunda, hâlâ kullandığı doku atılıyor. İlk düzeltme
    (henüz bu depoda değil) bu durumların yalnızca bir kısmını kapsıyor; ten onunla da siyah.
- **Bazı yüzeylerde yanlış ışık rengi:** bazı gece çekimlerinde zeminde ve yakındaki nesnelerde parlak bir eflatun
  bant çıkıyor.

## Zaman ve bellek nereye gidiyor

Rakamlar, ilk ara sahnedeki standart test açılışından ve çalışma zamanının kendi sayaçlarından
(`PROJECTL6_FRAME_TIMES` ve kayıttaki bellek raporu) alınmıştır.

**Bir kare (işlemci tarafında ~1,3 sn):**

| Bölüm | Kare başına maliyet | Ne olduğu |
|---|---|---|
| Doku aktarımı | ~610 ms | dokuların oyunun belleğinden ekran kartına kopyalanması, ~290 kopya |
| Boru hattı hazırlığı | ~115 ms | o karede ilk kez kullanılan boru hatları |
| Komut kaydı | ~100 ms | oyunun komut listelerinin Vulkan komutlarına çevrilmesi |
| Kuyruğa gönderim | ~100 ms | ~380 Vulkan gönderimi, ~70'i yalnızca sinyal için |
| Yazma takibi | ~900 sayfa hatası | oyunun ekran kartı sayfalarından hangilerini işlemcinin değiştirdiğini bulmak |

**Sistem belleği (~30 GB):**

| Bölüm | Boyut | Neden |
|---|---|---|
| Oyunun ekran kartı belleğinin yansısı | ~16 GB | konsolda işlemci ve ekran kartı tek belleği paylaşır. Burada ekran kartının gördüğü her sayfa, ekran kartının PCIe üzerinden okuduğu sistem belleğinde durur |
| Büyük çalışma zamanı ayırmaları | ~6 GB | doku gölgeleri, sayfa havuzları, aktarma tamponları |
| Orta boy ayırmalar | ~4 GB | tanımlayıcılar, komut verisi |
| Oyunun kendi işlemci yığını | ~3 GB | konsoldaki gibi |

**Ekran kartı belleği (~6,7 GB):**
- ~3,3 GB'ında çalışma zamanının yerleştirdiği dokular ve tamponlar duruyor.
- ~3,5 GB'ını sürücü kendisi için tutuyor; çoğu derlenmiş compute boru hatları için. En büyük çevrilmiş compute
  shader'ların her biri onlarca MB tutuyor: 1395 compute boru hattında toplam 4,1 GB.

**Darboğazlar, önem sırasıyla:**

1. **Birleşik bellek modeli.** Konsol, işlemci ile ekran kartı arasında tek bir bellek paylaşır. Bunun yansıtılması
   yukarıdaki 16 GB'a, aktarma kopyalarına ve yazma takibine mal oluyor. Plan: oyunun yalnızca ekran kartının
   kullandığı tamponları ekran kartı belleğinde tutmak, yalnızca işlemcinin gerçekten dokunduğu kısmı kopyalamak.
2. **İşlemcide doku aktarımı** kare başına ~600 ms tutuyor. Artımlı olmalı (yalnızca değişen sayfalar) ve karenin
   kritik yolundan çıkmalı.
3. **Çok sayıda küçük gönderim:** kare başına ~380; birkaç taneye toplanmalı.
4. **Çevrilmiş shader boyutu.** En büyük compute shader'lar, dalga öykünmesi ve tanımlayıcı aramaları yüzünden
   gerekenden kat kat büyük. Bu, ekran kartı süresine, sürücü belleğine ve ilk derlemede saatlere mal oluyor.
5. **Compute shader'larda ekran kartı süresi.** Bu shader'lar oyunun belleğini ekran kartı belleği yerine PCIe
   üzerinden okuyor. Daha önceki ölçümde kare başına ~0,9 sn, bunun %70-80'i compute.

## Bilinen sorunlar

- Siyah ten, siyah zemin ve başka siyah yüzeyler (bkz. [Şu anki durum](#şu-anki-durum)); gece bazı yüzeylerde
  eflatun bir bant.
- Yerel ışıklar görünüyor ama çevrelerindeki yüzeyleri aydınlatmıyor.
- Bazı karakter ve nesnelerde blok biçimli bozulmalar.
- 3B (hacim) dokular henüz ekran kartına aktarılmıyor.
- Yükleme sırasında ara sıra, oyunun kendi bellek ayırıcısının içinde çökme. Zamanlamaya duyarlı; nedeni bulunmadı.
- Oyun bir kez de ekran kartı boştayken dondu; nedeni bulunmadı.
- Üç doku seçeneği (`PROJECTL6_FALLBACK_GREY`, `PROJECTL6_LAYOUT_RECHECK`, `PROJECTL6_UPLOAD_BEFORE_USE`) açılışları
  kararsız yaptı. Hatalı olan bulunana kadar kapalı kalıyorlar.
- Tüm shader'ların ilk ön derlemesi, birkaç yüz çok büyük çevrilmiş modül yüzünden saatler sürüyor.

## Yol haritası

Görüntü:

1. Doku ömrü düzeltmesini bitirmek (siyah ten ve zemin) ve 3B dokuları aktarmak.
2. Yüzeylerde yerel ve dolaylı aydınlatma.
3. Blok biçimli bozulmalar.
4. Ekran kartının yazdığı dokuları, oyunun işlemcide okuduğu yerlerde oyunun belleğine geri yazmak.

Bellek ve hız (16 GB RAM / 8 GB VRAM ve 10 fps hedefine doğru):

1. Yalnızca ekran kartının kullandığı tamponları ekran kartı belleğinde tutmak, yalnızca işlemcinin gördüğü
   sayfaları yansıtmak. İlk sürüm yazıldı, henüz ölçülmedi.
2. Doku aktarımını artımlı yapıp kritik yoldan çıkarmak; gönderimleri toplamak.
3. Daha küçük çevrilmiş modüller (daha az öykünme turu, daha ucuz tanımlayıcı araması): daha az ekran kartı süresi,
   daha az sürücü belleği, daha kısa derleme.
4. Oyunun artık kullanmadığı dokuları sabit bir bütçe içinde serbest bırakmak.

Proje:

1. Windows'a özgü kodu `runtime/platform/` arkasında toplamak.
2. Kalan büyük sınıfları bölmek; teşhis kodunu ana yoldan ayırmak.
3. Açıklaması olmayan anahtarları belgelemek, ölü olanları gözden geçirip kaldırmak.
4. Başarısız 21 birim testini düzeltmek.

## Depo düzeni

| Klasör | İçerik |
|---|---|
| `runtime/` | Çalışma zamanı (C++); `projectl6rt.exe`'yi üretir. |
| `runtime/loader/` | Konsol çalıştırılabilir dosyasını yükler, içe aktarımlarını çözer, açılışı yürütür. |
| `runtime/d3d12/` | Vulkan üzerinde konsol grafik arayüzü: `vk/` (aygıt), `com/` (COM nesneleri), `xs/` (konsola özgü uzantılar), `pso/` (boru hatları ve shader kütüphanesi), `dxgi/` (sunum), `gfx10/` (GPU biçimleri ve döşeme), `upscale/`. |
| `runtime/vk/` | Vulkan yardımcıları: bellek havuzları, yeniden oynatma, kuyruklar, yerleşik shader'lar. |
| `runtime/xbox/` | Konsol sistem kütüphaneleri: bellek, dosyalar ve DirectStorage, giriş, ses, görev kuyrukları, doku açma. |
| `runtime/diag/` | Teşhis: kare dökümleri, donma dökümleri, zamanlamalar, sayımlar. Bir anahtarla açılmadıkça kapalıdır. |
| `runtime/test/` | Birim testleri ve elle yazılmış test shader'ları. |
| `runtime/pl6_switches.h` | Her `PROJECTL6_*` anahtarının kaydı: ad, tür, varsayılan, açıklama. |
| `translator/` | Shader çevirici (Rust): konsol GPU shader ikilileri → SPIR-V. Panel de buradadır (`crates/pl6-panel`). |
| `tools/pl6/` | `pl6` komut satırı aracı (Rust): derleme yardımcıları, TLS boyutu denetimi. |
| `scripts/` | `build.ps1`, `play.ps1`, `precompile.ps1`, `retranslate.ps1`, ortak yardımcılar. |
| `docs/` | Tasarım notları ve inceleme kayıtları. |
| `third_party/` | Kendi lisanslarıyla gelen üçüncü taraf kaynaklar. |

Oyun verisi, çevrilmiş shader'lar, boru hattı önbellekleri, kayıtlar ve yakalamalar deponun dışında durur ve asla
depoya eklenmez (bkz. `.gitignore`).

## Derleme

Gerekenler:

- Windows 10 veya 11, x64
- "Desktop development with C++" iş yüküyle Visual Studio 2022 (Windows SDK 10.0.26100 veya yenisi)
- Vulkan SDK (1.4 veya yenisi)
- CMake ve Ninja (`PATH` üzerinde ya da Visual Studio'nun içindekiler)
- Rust araç zinciri (`rustup`, kararlı sürüm, MSVC hedefi)

```powershell
git clone <bu depo> ProjectL6
cd ProjectL6
scripts\build.ps1                # pl6'yı ve çalışma zamanını derler, TLS'i denetler, .\install'a kurar
scripts\build.ps1 -Translator    # shader çeviriciyi de derler
```

Derleme için ayar gerekmez. Script'ler Visual Studio'yu (vswhere), Vulkan SDK'yı (`VULKAN_SDK`) ve CMake/Ninja'yı
kendileri bulur; Opus ve SDL3'ü ilk derlemede CMake indirir.

Çalıştırılabilir dosyanın TLS ham veri boyutu `0x5BE` değilse derleme kurulum yapmaz, çünkü yükleyici buna bağlıdır.
Çalışma zamanına asla `thread_local` değişken eklemeyin.

## Çalıştırma

1. Oyun kopyanızın nerede olduğunu script'lere bir kez söyleyin. Ya her açılışta verin:

   ```powershell
   scripts\play.ps1 -SeriesS -GameDir 'D:\Games\title' -GameExe 'title.exe'
   ```

   ya da `scripts\paths.example.psd1`'i `local\paths.psd1` olarak kopyalayıp `GameDir` ve `GameExe`'yi orada
   yazın.
2. Shader'ları `data\shaders` içine çevirin (bkz. `translator/README.md` ve `scripts\retranslate.ps1`).
3. Boru hatlarını önceden derleyin. İsteğe bağlı ama şiddetle önerilir; ilk tam derleme saatler sürer.

   ```powershell
   scripts\precompile.ps1 -Threads 18
   ```

4. Oyunu başlatın:

   ```powershell
   scripts\play.ps1 -SeriesS
   ```

**Anahtarlar:**
- Tüm davranış anahtarları `PROJECTL6_*` adlı ortam değişkenleridir. `runtime/pl6_switches.h` her birini türü ve
  varsayılanıyla listeler; bilinmeyen bir `PROJECTL6_*` değişkeni açılışta bildirilir.
- `play.ps1 -Extra "PROJECTL6_A=1;PROJECTL6_B=0"` tek bir açılışa anahtar ekler.
- Çevirici anahtarlarının adı `RC_*` biçimindedir.
- F9, o anki karenin dökümünü `data\scratch\fd<N>` içine yazar.

## PROJECT L6 Paneli

`pl6-panel.exe` küçük bir masaüstü penceresidir (Rust, egui). Projenin üç uzun işini başlatır, izler ve hiçbir
zaman aynı anda çalışmamalarını sağlar:

- **Çeviri:** shader çeviriciyi tüm ağaç ya da bir liste üzerinde, deneme ya da kurulum kipinde çalıştırır.
  İlerlemeyi, hızı, kalan süreyi, en yüksek bellek kullanımını ve değişen / değişmeyen / yedeğe düşen sayılarını
  gösterir; raporu açar.
- **Ön derleme:** boru hattı ön derlemesini başlatır; yalnızca oyunun kullandıkları, grafik + küçük compute ya da
  hepsi için. Dakikadaki modül sayısını, işlenen büyük modülleri, son önbellek kaydını ve belleği gösterir. "Kaydet
  ve durdur" önbelleği kaybetmeden temiz bir şekilde bitirir.
- **Oyun:** standart anahtarlarla bir test açılışı başlatır (`scripts\play.ps1 -SeriesS`) ve kaydını izler. Kayıtlı
  oyunlara ve ayarlara asla dokunmaz.
- **Genel ve kayıt:** boş disk alanı ve RAM, neyin çalıştığı (panel dışında başlatılan işler dahil) ve kayıtların
  canlı görünümü.

Çeviri, ön derleme ya da derleme çalışırken oyunu başlatmayı reddeder. Yönetici yetkisi ya da ağ gerektirmez.
Arayüzü Türkçe ve İngilizcedir.

```powershell
cargo build --release --manifest-path translator\Cargo.toml -p pl6-panel
translator\target\release\pl6-panel.exe
```

Panel depoyu kendi konumundan (ya da `PROJECTL6_TOP`'tan) bulur ve script'lerle aynı `local\paths.psd1`'i okur.
Ayarları `%LOCALAPPDATA%\ProjectL6\panel.json` içinde durur.

## Klasörler ve ayarlar

Her klasörün bir varsayılanı vardır. `local\paths.psd1` (isteğe bağlı, git takip etmez) ya da bir script parametresi
bunu geçersiz kılar. `paths.psd1` içindeki göreli bir yol, depo klasörüne göredir.

| Anahtar | Varsayılan | İçerik |
|---|---|---|
| `GameDir`, `GameExe` | yok; **zorunlu** | oyun kopyanız |
| `DataRoot` | `<depo>\data` | shader ağaçları, kayıtlar, kare dökümleri |
| `ShaderTree` | `<DataRoot>\shaders` | çevrilmiş shader ağacı (`spirv\`) |
| `InstallDir` | `<depo>\install` | kurulu çalışma zamanı |
| `PsoDir` | `%LOCALAPPDATA%\ProjectL6\pso` | boru hattı önbelleği ve günlüğü |
| `SaveDir` | `%LOCALAPPDATA%\ProjectL6\saves` | kayıt profili |
| `VcVars`, `VulkanSdk`, `CMakeBin`, `Ninja` | kendiliğinden bulunur | derleme araçları |

Tam liste `scripts\paths.example.psd1` ve `scripts\common.ps1` içindedir.

## DLSS

DLSS desteği isteğe bağlıdır. Ayrı derlenen ve yalnızca `PROJECTL6_DLSS=1` olduğunda yüklenen küçük bir köprü
kütüphanesindedir.

NVIDIA SDK bu deponun parçası değildir ve depoya eklenmemelidir: lisansı, dağıtılan bir işte açık kaynak lisanslı
kodla birleştirilmesine izin vermez. Köprüyü kendi SDK kopyanıza karşı yerelde derleyin
(`-DPL6_BUILD_DLSS_BRIDGE=ON`) ve sonucu dağıtmayın.

## Lisans

PROJECT L6, başka açık kaynak öykünme ve çeviri projelerini referans noktası alarak yola çıktı. Kodun neredeyse
tamamı (yaklaşık %95) bu proje için yazıldı; başka bir projeden türetilen bir bölüm varsa, o dosya özgün notunu
korur.

PROJECT L6, GNU Genel Kamu Lisansı sürüm 3 ile dağıtılır (bkz. `LICENSE`). Üçüncü taraf bileşenler kendi lisanslarını korur.

Bu proje, herhangi bir oyunun geliştiricisi ya da yayıncısıyla bağlantılı değildir, onlar tarafından onaylanmamıştır.
