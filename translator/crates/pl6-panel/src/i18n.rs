//! Every UI string of the panel, Turkish and English, in one table keyed by [`S`]; plus the language choice and
//! the per-language number and duration formatting. Lines copied from the tools' logs are never translated.
//!
//! A text may hold placeholders `{0}` .. `{9}`, filled by [`S::f`]; both languages of a key use the same ones (a
//! unit test checks it).

use std::fmt::Display;

/// The UI language.
#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum Lang {
    /// Türkçe.
    Tr,
    /// English.
    En,
}

impl Lang {
    /// Turkish when Windows' UI language is Turkish, else English.
    pub fn detect() -> Lang {
        if windows_ui_language().is_some_and(|l| l.to_ascii_lowercase().starts_with("tr")) {
            Lang::Tr
        } else {
            Lang::En
        }
    }
}

/// Windows' UI language tag (`tr-TR`), read from the registry with reg.exe (no unsafe code, no admin rights).
fn windows_ui_language() -> Option<String> {
    use std::os::windows::process::CommandExt;
    let q = |key: &str, value: &str| -> Option<String> {
        let out = std::process::Command::new("reg.exe")
            .args(["query", key, "/v", value])
            .creation_flags(0x0800_0000)
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&out.stdout).into_owned();
        let line = text.lines().find(|l| l.trim_start().starts_with(value))?;
        let v = line.split_whitespace().nth(2)?.to_string();
        Some(v.split("\\0").next().unwrap_or(&v).to_string())
    };
    q(r"HKCU\Control Panel\Desktop", "PreferredUILanguages")
        .or_else(|| q(r"HKCU\Control Panel\Desktop\MuiCached", "MachinePreferredUILanguages"))
        .or_else(|| {
            q(r"HKLM\SYSTEM\CurrentControlSet\Control\Nls\Language", "InstallLanguage")
                .map(|id| if id.eq_ignore_ascii_case("041F") { "tr-TR".into() } else { "en-US".into() })
        })
}

macro_rules! strings {
    ($($k:ident => $tr:literal, $en:literal;)*) => {
        /// A UI string's id.
        #[allow(missing_docs)]
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub enum S { $($k),* }

        /// Every id (for the tests).
        #[cfg_attr(not(test), allow(dead_code))]
        pub const ALL: &[S] = &[$(S::$k),*];

        impl S {
            /// The text in `l`.
            pub fn t(self, l: Lang) -> &'static str {
                match (self, l) {
                    $((S::$k, Lang::Tr) => $tr, (S::$k, Lang::En) => $en,)*
                }
            }
        }
    };
}

strings! {
    LangTr => "TR", "TR";
    LangEn => "EN", "EN";
    LangTip => "Arayüz dili", "Interface language";
    DiskFree => "C: {0} boş", "C: {0} free";
    RamFree => "RAM: {0} boş / {1}", "RAM: {0} free / {1}";
    JobTranslate => "Çeviri", "Translation";
    JobPrecompile => "Ön derleme", "Precompile";
    JobGame => "Oyun", "Game";
    JobBuild => "Derleme ({0})", "Build ({0})";
    WaitTr => "Şu an beklenen: çeviri ({0}) {1}/{2}{3}", "Waiting for: translation ({0}) {1}/{2}{3}";
    EtaSuffix => ", kalan ~{0}", ", ~{0} left";
    WaitPre => "Şu an beklenen: ön derleme ({0}) {1}/{2}{3}{4}", "Waiting for: precompile ({0}) {1}/{2}{3}{4}";
    StopSuffix => " — kaydedip duruyor", " — saving and stopping";
    WaitGame => "Şu an beklenen: oyun — {0}", "Waiting for: game — {0}";
    WaitNone => "Şu an çalışan iş yok; beklenen bir şey yok.", "No job is running; nothing to wait for.";
    Starting => "başlatılıyor…", "starting…";
    Stopping => "durduruluyor…", "stopping…";
    ConfirmAgain => "{0}: emin misiniz? (tekrar tıklayın)", "{0}: are you sure? (click again)";
    Start => "Başlat", "Start";
    Stop => "Durdur", "Stop";
    CannotStart => "başlatılamaz: {0}", "cannot start: {0}";
    Running => "çalışıyor", "running";
    Pid => "pid {0}", "pid {0}";
    Idle => "boşta", "idle";
    ScopeUsed => "Yalnızca oyunun kullandıkları", "Only what the game used";
    ExtraListHint => "ek liste dosyası (isteğe bağlı)", "extra list file (optional)";
    ScopeAll => "Tüm ağaç", "Whole tree";
    ScopeList => "Liste dosyası...", "List file...";
    ListHint => "C:\\...\\liste.txt (sub/name satırları)", "C:\\...\\list.txt (sub/name lines)";
    Mode => "Kip:", "Mode:";
    DryRun => "Deneme", "Dry run";
    Install => "Kur", "Install";
    Threads => "iş parçacığı", "threads";
    Note => "Not:", "Note:";
    StopAnyway => "Kurulum sürüyor, yine de durdur", "Install in progress, stop anyway";
    WhatIfStop => "Durdurursam ne olur?", "What happens if I stop it?";
    WhatIfStopText => "Çeviri ve doğrulama sırasında: kurulu ağaca hiçbir şey yazılmamıştır (değişen modüller <ağaç>\\.pl6_staging_<pid> klasöründe bekler; durdurunca bu klasör geride kalır ve silinebilir). Kur kipinde en sondaki kurulum aşamasında: her .spv tek tek atomik değişir (geçici dosya + yeniden adlandırma), ama bir klasörün index.json'u o klasörün bütün modüllerinden sonra, CHANGED_S.txt satırları ve manifest en sonda yazılır. Bu aşamada durdurmak yeni .spv'leri eski index girdileriyle ve CHANGED listesinde görünmeden bırakabilir; tutarlı değildir. Kurulum aşaması kısa sürer: bitmesini bekleyin.",
        "During translation and validation nothing has been written to the installed tree yet (changed modules wait in <tree>\\.pl6_staging_<pid>; a stop leaves that folder behind, it can be deleted). In the install phase at the very end (install mode): every .spv is replaced atomically on its own (temporary file + rename), but a folder's index.json is written after all of that folder's modules, and the CHANGED_S.txt rows and the manifest at the very end. Stopping in this phase can leave new .spv files with old index entries and missing from the CHANGED list: not consistent. The install phase is short: let it finish.";
    NoTrLog => "Çeviri kaydı yok (panelden başlatılan çeviriler izlenir).", "No translation log (translations started from the panel are followed).";
    ExternalTr => "Panel dışında başlatılmış bir çeviri çalışıyor, ama ilerleme dosyası yazmıyor (eski çevirici kopyası): yalnızca komut satırı, süre ve işlemci süresi biliniyor. Yeni çevirici sürümleri ilerlemeyi her saniye %LOCALAPPDATA%\\ProjectL6\\retranslate\\<pid>.json dosyasına yazar.", "A translation started outside the panel is running, but it writes no progress file (an older translator copy): only its command line, run time and CPU time are known. Newer translators write their progress every second to %LOCALAPPDATA%\\ProjectL6\\retranslate\\<pid>.json.";
    PhaseProgress => "{0}: {1}/{2}", "{0}: {1}/{2}";
    Counts => "Değişen / aynı / geri dönüş", "Changed / unchanged / fallback";
    CountsVal => "{0} / {1} / {2}", "{0} / {1} / {2}";
    Rate => "Hız", "Rate";
    RateTr => "{0} program/sn", "{0} programs/s";
    Left => "Kalan", "Left";
    Elapsed => "Geçen", "Elapsed";
    LastDone => "Son biten", "Last finished";
    PeakMem => "En yüksek bellek", "Peak memory";
    MbVal => "{0} MB", "{0} MB";
    OpenReport => "Raporu aç (retranslate_report.json)", "Open the report (retranslate_report.json)";
    ExitOk => "bitti (çıkış 0)", "finished (exit 0)";
    ExitErr => "hata (çıkış {0})", "failed (exit {0})";
    ExitKilled => "sonlandırıldı", "terminated";
    PhEnumerate => "listeleme", "enumerate";
    PhPrefilter => "ön süzgeç", "prefilter";
    PhTranslate => "çeviri", "translate";
    PhValidate => "doğrulama", "validate";
    PhInstall => "kurulum", "install";
    PhDone => "bitti", "done";
    PhStart => "başlangıç", "starting";
    ModeUsed => "Kullanılanlar", "Used only";
    ModeGfx => "Grafik + küçük hesap", "Graphics + small compute";
    ModeAll => "Tümü", "Everything";
    SaveStop => "Kaydet ve durdur", "Save and stop";
    SaveStopTip => "precompile.stop dosyasını yazar: yeni derleme başlamaz, önbellek kaydedilir, sürenler bitince çıkar", "Writes precompile.stop: no new compiles start, the cache is saved, it exits once the running ones end";
    ForceStop => "Zorla durdur", "Force stop";
    SavingStopping => "kaydedip duruyor…", "saving and stopping…";
    NoPreLog => "precompile.log yok", "no precompile.log";
    ReadingLog => "kayıt okunuyor…", "reading the log…";
    PreFinished => "Son ön derleme bitti.", "The last precompile finished.";
    PreNotRunning => "Çalışmıyor; son kaydın durumu:", "Not running; state of the last log:";
    Giants => "devler {0}/{1}", "giants {0}/{1}";
    InFlight => "Sürmekte", "In flight";
    InFlightVal => "{0} ({1} dev)", "{0} ({1} giants)";
    PreRate => "{0} modül/dk, {1} dev/dk", "{0} modules/min, {1} giants/min";
    Unknown => "bilinmiyor", "unknown";
    RunTime => "Çalışma süresi", "Running for";
    LastSave => "Son önbellek kaydı", "Last cache save";
    NotYet => "henüz yok", "none yet";
    SaveVal => "{0} ({1} sn sürdü)", "{0} (took {1} s)";
    SaveAtMin => ", aşamanın {0}. dakikası", ", minute {0} of the phase";
    Ago => "{0} önce", "{0} ago";
    Loaded => "Açılışta yüklenen", "Loaded at start";
    Failed => "Başarısız", "Failed";
    MemWs => "çalışma kümesi {0} MiB", "working set {0} MiB";
    MemCommit => "ayrılmış (commit) {0} MiB", "committed {0} MiB";
    MemFree => "boş {0} / {1} MiB", "free {0} / {1} MiB";
    JournalSum => "journal: {0}", "journal: {0}";
    DeferredSum => "deferred: {0}", "deferred: {0}";
    RecentTitle => "Son biten modüller ({0} kayıtta)", "Last finished modules ({0} in the log)";
    Words => "{0} ({1} kelime)", "{0} ({1} words)";
    Compiled => "derlendi", "compiled";
    Cached => "önbellek", "cached";
    RunNo => "Koşu no:", "Run no.:";
    LastSaved => "(son saklanan: {0})", "(last saved: {0})";
    Auto => "otomatik", "auto";
    ShaderTree => "Shader ağacı (veri klasöründeki klasör adı):", "Shader tree (a folder of the data root):";
    ExtraEnv => "Ek ortam (K=V;K=V):", "Extra environment (K=V;K=V):";
    KeepFlag => "Kayıtlar ve ayarlar her zaman korunur (play.ps1 onlara dokunmaz)", "Saves and settings are always kept (play.ps1 never touches them)";
    Close => "Kapat", "Close";
    KeepLog => "Kaydı sakla (seriess{0})", "Save the log (seriess{0})";
    KeepLogTip => "play.log -> play.log.seriess<N>.txt (var olanın üstüne yazmaz)", "play.log -> play.log.seriess<N>.txt (never over an existing one)";
    KeepLogExists => "bu numarayla bir kayıt zaten var", "a log with this number already exists";
    NoPlayLog => "play.log yok", "no play.log";
    GameNotRunning => "Oyun çalışmıyor; son koşunun kaydı:", "Game not running; log of the last run:";
    Fps => "Kare hızı", "Frame rate";
    FpsVal => "{0} fps (son 5 sn)", "{0} fps (last 5 s)";
    GameClock => "Oyun saati", "Game clock";
    InGameCompiles => "Oyun içi derleme", "In-game compiles";
    CompilesVal => "{0} hesap ({1} ilk kullanımda)", "{0} compute ({1} at first use)";
    Pipelines => "Pipeline (toplam)", "Pipelines (total)";
    Draws => "Hazırlanan çizim", "Draws prepared";
    LastHang => "Son takılma dökümü", "Last hang dump";
    DeviceLostTitle => "Cihaz kaybı (VK_ERROR_DEVICE_LOST)", "Device lost (VK_ERROR_DEVICE_LOST)";
    StateHint => "Durum bir tahmindir: menü/sahne ayrımı hazırlanan çizim sayısına göre yapılır.", "The state is an estimate: menu and scene are told apart by the number of draws prepared.";
    StBoot => "Başlıyor: henüz kare yok", "Starting: no frame yet";
    StIntro => "Açılış ekranları / menü: {0} kare/sn", "Intro screens / menu: {0} frames/s";
    StLoading => "Yükleme ekranı", "Loading screen";
    StEntering => "Sahneye giriyor: {0} shader önbellekten yükleniyor (kalan {1})", "Entering a scene: {0} shaders loading from the caches ({1} left)";
    StThreads => "{0} iş parçacığı, ", "{0} threads, ";
    StLast => "; son: {0} {1}", "; last: {0} {1}";
    StCompiling => "Derleniyor: {0} ({1} yeni, en uzun {2})", "Compiling: {0} ({1} new, longest {2})";
    GfxPipeline => "grafik pipeline", "a graphics pipeline";
    StFirstUse => "Oyun ilk kez kullanılan {0} pipeline'ı bekliyor{1}, süre {2}{3}. Donma değil: hazır olunca devam eder.", "The game waits for {0} pipelines at their first use{1}, for {2}{3}. Not a hang: it goes on once they are built.";
    StFirstUseNoTime => "Oyun ilk kez kullanılan {0} pipeline'ı bekliyor{1}{2}. Donma değil: hazır olunca devam eder.", "The game waits for {0} pipelines at their first use{1}{2}. Not a hang: it goes on once they are built.";
    StFirstUseRunning => "; sürücüde {0} oluşturma sürüyor", "; {0} creations running in the driver";
    StCacheLoading => "Önbellekten yükleniyor ({0} / ~{1}): shader derlenmiyor", "Loading from the caches ({0} / ~{1}): nothing compiles";
    StCacheLoadingN => "Önbellekten yükleniyor ({0} pipeline): shader derlenmiyor", "Loading from the caches ({0} pipelines): nothing compiles";
    StWaiting => "Bekliyor: {0} sn'dir kare yok", "Waiting: no frame for {0} s";
    StScene => "Sahnede (oyun ya da ara sahne): {0} kare/sn", "In a scene (gameplay or a cutscene): {0} frames/s";
    StLost => "Cihaz kaybı: {0}{1}", "Device lost: {0}{1}";
    LossRead => "geçersiz adres okuma {0}", "read of an invalid address {0}";
    LossWrite => "geçersiz adres yazma {0}", "write to an invalid address {0}";
    LossTimeout => "zaman aşımı (adres yok, ekran kartı bir komutta takıldı)", "timeout (no address, the GPU got stuck on a command)";
    LossNoAddr => "adres bildirilmedi (0 adres)", "no address reported (0 addresses)";
    LossUnknown => "türü bilinmiyor", "kind not known";
    LossDraw => " ({0} çizimi)", " (drawing {0})";
    LossOther => " ({0})", " ({0})";
    LossKindL => "Tür", "Kind";
    LossPipeline => "O an çalışan komut", "Command in flight";
    LossWhere => "Adres nerede", "Where the address is";
    LossInside => "bir içe aktarımın İÇİNDE (INSIDE)", "INSIDE an import";
    LossOutside => "içe aktarımların DIŞINDA (sonlarının ötesinde ya da hiçbirinde)", "OUTSIDE the imports (past their ends or in none)";
    LossVerdict => "Adres geçmişi (PROJECTL6_VA_HISTORY)", "Address history (PROJECTL6_VA_HISTORY)";
    LossBand => "VA bantları (PROJECTL6_VA_BAND)", "VA bands (PROJECTL6_VA_BAND)";
    LossSceneSecs => "Sahneye girdikten sonra (sn)", "Seconds into the scene";
    LossTip => "Tür, kayıttaki arıza raporundan tahmin edilir: okuma/yazma adresi varsa adres hatası; adres yok ve çok sayıda 'instruction pointer unknown address' satırı varsa zaman aşımı; '0 addresses' ise adres bildirilmemiş.", "The kind is estimated from the fault report in the log: a read/write address means an address fault; no address and many 'instruction pointer unknown address' lines mean a timeout; '0 addresses' means none was reported.";
    CopySummary => "Özeti panoya kopyala", "Copy the summary to the clipboard";
    Copied => "panoya kopyalandı", "copied to the clipboard";
    HowBoot => "Tahmin: kayıtta henüz kare (PresentX) yok ve oyun penceresinin başlığında kare hızı görünmüyor.", "Estimate: no frame (PresentX) in the log yet and no frame rate in the game window's title.";
    HowScene => "Tahmin: kareler geliyor; menü ile sahne, hazırlanan çizim sayısına göre ayrılır (16384 üstü: sahne). Ara sahne ile oyun ayrılamaz.", "Estimate: frames come; menu and scene are told apart by the draws prepared (over 16384: a scene). A cutscene and gameplay cannot be told apart.";
    HowWaiting => "Tahmin: kare gelmiyor ve derleme yok; süre oyun penceresinin başlığından (yoksa kayıttaki PresentX satırlarından).", "Estimate: no frames and no compiling; the time comes from the game window's title (else from the log's PresentX lines).";
    HowEntering => "Tahmin: pencere başlığı shader sayıyor ama son 15 sn içinde derleme satırı yok: pipeline'lar önbellekten geliyor.", "Estimate: the window title counts shaders but no compile line came in the last 15 s: the pipelines come from the caches.";
    HowCompiling => "Tahmin: kare gelmiyor ve son 15 sn içinde gerçek bir derleme oldu ('compiled into the side cache' satırı).", "Estimate: no frames, and a real compile happened within the last 15 s (a 'compiled into the side cache' line).";
    HowFirstUse => "Tahmin: kare gelmiyor ve bir gönderim ilk kullanımdaki pipeline'ları bekliyor ya da sürücü hâlâ pipeline oluşturuyor ('STILL RUNNING' satırları).", "Estimate: no frames, and a submission waits for pipelines at their first use, or the driver is still creating pipelines ('STILL RUNNING' rows).";
    HowCacheLoading => "Tahmin: kare gelmiyor; son 15 sn içinde pipeline'lar önbellekten oluşturuldu, hiçbiri gerçekten derlenmedi. ~toplam: önceki açılışın sayısı.", "Estimate: no frames; pipelines were created from the caches within the last 15 s and none was really compiled. ~total: the previous run's count.";
    HowLost => "Kayıtta VK_ERROR_DEVICE_LOST var; ayrıntılar arıza raporundan.", "The log has VK_ERROR_DEVICE_LOST; the details come from the fault report.";
    PhBoot => "açılış", "boot";
    PhIntro => "menü", "menu";
    PhLoading => "yükleme", "loading";
    PhEntering => "sahneye giriş", "entering";
    PhCompiling => "derleme", "compiling";
    PhWaiting => "bekleme", "waiting";
    PhScene => "sahne", "scene";
    PhLost => "cihaz kaybı", "device lost";
    TabOverview => "Genel", "Overview";
    TabLog => "Kayıt", "Log";
    RecentLines => "Son satırlar", "Recent lines";
    OpenTab => "Aç", "Open";
    Jobs => "İşler", "Jobs";
    LastResults => "Son biten işler", "Last finished jobs";
    NoResults => "Henüz biten iş görünmüyor.", "No finished job seen yet.";
    LastGameRun => "Son oyun koşusu", "Last game run";
    Machine => "Makine", "Machine";
    GpuTitle => "Ekran kartı", "Graphics card";
    ChipVram => "VRAM {0} / {1} GB", "VRAM {0} / {1} GB";
    ChipVramUsed => "VRAM {0} GB", "VRAM {0} GB";
    ChipLoad => "Ekran kartı %{0}", "GPU {0}%";
    ChipPower => "{0} W", "{0} W";
    ChipTemp => "{0} °C", "{0} °C";
    ChipNone => "—", "—";
    ChipTip => "Kaynak: {0}", "Source: {0}";
    SrcWin => "Windows sayaçları", "Windows counters";
    SrcNvml => "NVML (NVIDIA)", "NVML (NVIDIA)";
    SrcAdl => "ADL (AMD; bu makinede denenmedi)", "ADL (AMD; untested on this machine)";
    NoSource => "kaynak yok (sayaç ya da sürücü kitaplığı bulunamadı)", "no source (no counter or driver library found)";
    NoPowerAdl => "bu kart/sürücü güç bilgisini vermiyor", "this card/driver does not report power";
    AmdUntested => "AMD güç/sıcaklık okuması bu makinede denenmedi (NVIDIA kart).", "AMD power/temperature reading is untested on this machine (NVIDIA card).";
    VramNear => "VRAM neredeyse dolu (%95 üstü)", "VRAM almost full (over 95%)";
    VramCompare => "NVML: {0}, Windows sayaçları: {1}", "NVML: {0}, Windows counters: {1}";
    Backends => "Yüklenen kaynaklar: {0}", "Loaded sources: {0}";
    StartSettings => "Başlatma ayarları", "Launch settings";
    Frames => "Kareler", "Frames";
    FpsNowAvg => "Şimdi / sahne ortalaması", "Now / scene average";
    FpsPair => "{0} / {1} kare/sn", "{0} / {1} frames/s";
    NoFrameFor => "Son kareden beri", "Since the last frame";
    Compiles => "Oyun içi pipeline oluşturma", "In-game pipeline creation";
    CompilesSplit => "{0} grafik (yavaş olanlar), {1} hesap ({2} dev, {3} ilk kullanımda) oluşturuldu; çoğu önbellekten gelir", "{0} graphics (the slow ones), {1} compute ({2} giants, {3} at first use) created; most come from the caches";
    RealCompiles => "Gerçekten derlenen (yeni)", "Really compiled (new)";
    RealCompilesVal => "{0}, en uzun {1}", "{0}, longest {1}";
    RealCompilesNone => "yok: hepsi önbellekten", "none: all from the caches";
    FromCache => "Önbellekten yüklenen", "Loaded from the caches";
    FromCacheVal => "{0}", "{0}";
    FromCacheValTotal => "{0} / ~{1} (önceki açılış)", "{0} / ~{1} (previous run)";
    FirstUseTag => "ilk kullanım bekleniyor", "awaited at first use";
    RunningCreations => "Sürücüde süren oluşturma", "Creations running in the driver";
    RunningCreationsVal => "{0} çağrı, en uzunu {1}", "{0}, the longest running for {1}";
    HowNew => "yeni derleme", "new compile";
    HowCached => "önbellekten", "from the cache";
    CompileTime => "Oluşturma süresi (toplam)", "Creation time (in all)";
    CompileTimeVal => "grafik {0}, hesap {1}", "graphics {0}, compute {1}";
    Waits => "Bekleyen gönderim / çizim", "Waiting submissions / draws";
    LastCompiled => "Son oluşturulan pipeline'lar", "Last created pipelines";
    Gfx => "grafik", "graphics";
    Compute => "hesap", "compute";
    NoneYet => "henüz yok", "none yet";
    CacheHits => "Önbellek: ana / yan / yana derlenen", "Caches: main / side / compiled into the side";
    SideWrite => "Yan önbellek yazımı", "Side cache write";
    SideWriteVal => "{0}: bu koşuda {1} derlendi, {2} bulundu, {3} ana önbellekte", "{0}: this run {1} compiled, {2} found, {3} in the main cache";
    Preload => "Ön yükleme (PROJECTL6_PIPELINE_PRELOAD)", "Preload (PROJECTL6_PIPELINE_PRELOAD)";
    TitleCompiling => "Başlıkta beklenen shader", "Shaders the title waits for";
    Building => "Gönderim bekliyor", "A submission waits";
    BuildingVal => "{0} hesap pipeline, {1} iş parçacığında", "{0} compute pipelines on {1} threads";
    LastBuildWait => "Son bekleme", "Last wait";
    LastBuildWaitVal => "{0} ms, {1} pipeline; en yavaşı {2} ({3} ms)", "{0} ms, {1} pipelines; slowest {2} ({3} ms)";
    GpuLog => "Ekran kartı (oyunun kendi ölçümü)", "GPU (the game's own sample)";
    GpuBusy => "Meşgul", "Busy";
    PctVal => "%{0}", "{0}%";
    TopCmds => "En çok bekleyen komutlar", "Oldest unfinished commands";
    VulkanVram => "VRAM (oyunun Vulkan görüşü)", "VRAM (the game's Vulkan view)";
    VulkanVramVal => "{0} sayılan, {1} heap, bütçe {2} MiB", "{0} counted, {1} heap, budget {2} MiB";
    OsVram => "VRAM (Windows / sürücü)", "VRAM (Windows / driver)";
    GameShare => "Oyunun payı", "The game's share";
    GameShareVal => "{0} VRAM, %{1} 3D yükü", "{0} VRAM, {1}% 3D load";
    Load => "Ekran kartı yükü", "GPU load";
    Power => "Güç", "Power";
    PowerVal => "{0} W (sınır {1} W)", "{0} W (limit {1} W)";
    Temp => "Sıcaklık", "Temperature";
    TempHot => "{0} °C (sıcak nokta {1} °C)", "{0} °C (hotspot {1} °C)";
    FanClock => "Fan / saat", "Fan / clock";
    FanClockVal => "%{0} / {1} MHz", "{0}% / {1} MHz";
    Peaks => "Bu açılıştaki tepe değerler", "Peaks this run";
    PeaksVal => "VRAM {0} GB (oyun {1} GB), yük %{2}, {3} W, {4} °C", "VRAM {0} GB (game {1} GB), load {2}%, {3} W, {4} °C";
    GraphTip => "son 5 dakika, en yüksek {0}", "last 5 minutes, highest {0}";
    Process => "Süreç", "Process";
    CpuCores => "İşlemci: ~{0} çekirdek ({1} çekirdekten)", "CPU: ~{0} cores (of {1})";
    WorkingSet => "Çalışma kümesi", "Working set";
    LogMem => "kayda göre {0} GiB çalışma kümesi, {1} GiB commit", "per the log {0} GiB working set, {1} GiB commit";
    Audio => "Ses", "Audio";
    AudioOn => "çalışıyor (çözülen kare artıyor)", "running (decoded frames grow)";
    AudioOff => "durmuş (çözülen kare artmıyor)", "stopped (decoded frames do not grow)";
    WaitHold => "Bekleme tutma (PROJECTL6_WAIT_HOLD)", "Wait hold (PROJECTL6_WAIT_HOLD)";
    HoldOn => "tutuyor (#{0})", "holding (#{0})";
    HoldOff => "{0} kez tuttu", "held {0} times";
    MainWaiting => "Ana iş parçacığı bekliyor", "Main thread waiting";
    MainWaitingVal => "%{0} ({1}/{2} örnek)", "{0}% ({1}/{2} samples)";
    Startup => "Açılış", "Startup";
    StartupVal => "ilk kare {0}, ilk aydınlık kare {1}, ilk video {2}", "first frame {0}, first lit frame {1}, first video {2}";
    Timeline => "Aşamalar (oyun saatiyle)", "Phases (by the game clock)";
    Estimate => "(tahmin)", "(estimate)";
    MsVal => "{0} ms", "{0} ms";
    PreSplitGfx => "Grafik + küçük hesap (journal)", "Graphics + small compute (journal)";
    PreSplitCompute => "Büyük hesap (deferred)", "Big compute (deferred)";
    PreInGameInfo => "Son açılışta (#{0}) ilk kez görülen {1} pipeline sürümü oyun içinde derlendi (derleme toplam {2} sn, çizimler toplam {3} sn bekledi); önbelleğe yazıldı, sonraki açılışta derlenmeyecek.", "The last run (#{0}) compiled {1} first-seen pipeline variants in the game ({2} s of compiling, draws waited {3} s in all); they were written to the cache and will not be compiled on the next run.";
    PreInGameTip => "Bu sürümlerin hedef biçimleri ve durumu ancak ilk çizimde belli olur, ön derleme bunları önceden bilemez; sonraki ön derleme turu bunları ana önbelleğe katar. Derleme: 'pipeline creation … compiled into the side cache' satırlarının toplamı (arka planda, birbiriyle örtüşebilir). Bekleme: 'draw waited … for its pipeline variant' satırlarının toplamı (önbellekten gelenler dahil).", "These variants' target formats and state are only known at the first draw, so no precompile could have had them; the next precompile pass folds them into the main cache. Compiling: the sum of the 'pipeline creation … compiled into the side cache' lines (in the background, they may overlap). Waiting: the sum of the 'draw waited … for its pipeline variant' lines (cache hits included).";
    PreInGameLost => "Son açılışta (#{0}) {1} pipeline anahtarsız derlendi, {2} tanesi günlüğe yazılamadı: bunlar sonraki açılışta yeniden derlenecek.", "The last run (#{0}) compiled {1} pipelines without a key and could not journal {2}: they will be compiled again on the next run.";
    PreInGameRepeat => "{0} pipeline iki açılışta üst üste oyun içinde derlendi: önbellek bunları tutmuyor ({1}).", "{0} pipelines were compiled in the game in two runs in a row: the cache does not keep them ({1}).";
    PreInGameHint => "Ön derleme turu çalıştırılırsa bu sürümler ana önbelleğe alınır.", "Running a precompile pass puts these variants into the main cache.";
    PreNoInGame => "Son açılışta (#{0}) oyun içinde pipeline derlenmedi.", "The last run (#{0}) compiled no pipeline in the game.";
    PreSummary => "Sonuç", "Result";
    Log => "Kayıt", "Log";
    Filter => "Süzgeç:", "Filter:";
    FilterHint => "metin", "text";
    ErrorsOnly => "yalnız hatalar", "errors only";
    Hide => "gizle", "hide";
    ShowLog => "Kayıt bölmesini göster", "Show the log pane";
    LogInfo => "{0} — {1} satır gösteriliyor (son {2}), {3} okundu", "{0} — showing {1} lines (of the last {2}), {3} read";
    DurH => "{0} sa {1} dk", "{0} h {1} min";
    DurM => "{0} dk", "{0} min";
    DurM1 => "1 dk {0} sn", "1 min {0} s";
    DurS => "{0} sn", "{0} s";
    Gb => "{0} GB", "{0} GB";
    Mb => "{0} MB", "{0} MB";
    BlkTrRunning => "çeviri zaten çalışıyor", "a translation is already running";
    BlkGame => "oyun çalışıyor", "the game is running";
    BlkPre => "ön derleme çalışıyor", "a precompile is running";
    BlkPreRunning => "ön derleme zaten çalışıyor", "a precompile is already running";
    BlkTr => "çeviri çalışıyor", "a translation is running";
    BlkGameRunning => "oyun zaten çalışıyor", "the game is already running";
    BlkBuild => "derleme çalışıyor ({0})", "a build is running ({0})";
    NTrNotStarted => "Çeviri başlatılmadı: {0}", "Translation not started: {0}";
    NTrStarted => "Çeviri başladı (pid {0}): {1}", "Translation started (pid {0}): {1}";
    NTrStartFail => "Çeviri başlatılamadı: {0}", "Translation could not start: {0}";
    NTrStopped => "Çeviri durduruldu", "Translation stopped";
    NNothingTr => "Durdurulacak çeviri yok", "No translation to stop";
    NPreNotStarted => "Ön derleme başlatılmadı: {0}", "Precompile not started: {0}";
    NPreStarted => "Ön derleme başladı: {0}", "Precompile started: {0}";
    NPreStartFail => "Ön derleme başlatılamadı: {0}", "Precompile could not start: {0}";
    NNoPre => "Çalışan ön derleme yok", "No precompile is running";
    NStopFileWritten => "Durdurma dosyası yazıldı: önbellek kaydedilip çıkılacak (sürmekte olanlar bitince)", "Stop file written: the cache is saved, then it exits (once the running builds end)";
    NPreKilled => "Ön derleme zorla durduruldu (son kayıttan sonraki derlemeler kayboldu)", "Precompile force-stopped (compiles since the last save are lost)";
    NNothingPre => "Durdurulacak ön derleme yok", "No precompile to stop";
    NGameNotStarted => "Oyun başlatılmadı: {0}", "Game not started: {0}";
    NGameStarting => "Oyun başlatılıyor: koşu {0}, {1}", "Game starting: run {0}, {1}";
    NGameStartFail => "Oyun başlatılamadı: {0}", "Game could not start: {0}";
    NGameKilled => "Oyun kapatıldı", "Game closed";
    NNothingGame => "Kapatılacak oyun yok", "No game to close";
    NLogKept => "Kayıt saklandı: {0}", "Log saved: {0}";
    NLogKeepFail => "Kayıt saklanamadı: {0}", "Log not saved: {0}";
    NOpenFail => "Açılamadı: {0}", "Could not open: {0}";
    EUsedMissing => "kullanılanlar listesi yok: {0}", "the used list is missing: {0}";
    EExtraMissing => "ek liste dosyası yok: {0}", "the extra list file is missing: {0}";
    EListMissing => "liste dosyası yok: {0}", "the list file is missing: {0}";
    EExeMissing => "çevirici yok: {0}", "the translator is missing: {0}";
    ERuntimeMissing => "çalışma zamanı kurulu değil: {0} (build.ps1 kurar)", "the runtime is not installed: {0} (build.ps1 installs it)";
    ELogFile => "kayıt dosyası açılamadı: {0}", "cannot open the log file: {0}";
    ESpawn => "süreç başlatılamadı: {0}", "cannot start the process: {0}";
    EUnknownMode => "bilinmeyen kip", "unknown mode";
    EScriptMissing => "betik yok: {0}", "the script is missing: {0}";
    EStopFileOld => "eski durdurma dosyası silinemedi: {0}", "cannot delete the old stop file: {0}";
    EStopFileWrite => "durdurma dosyası yazılamadı: {0}", "cannot write the stop file: {0}";
    EExtraBad => "ek ortam satırı K=V değil: {0}", "an extra environment entry is not K=V: {0}";
    EExists => "zaten var: {0}", "already exists: {0}";
    ECopy => "kopyalanamadı: {0}", "cannot copy: {0}";
    // v3: frame-time breakdown, system box, black box, plan / self-check.
    BreakTitle => "Kare süresi dökümü: 33 ms nereye gidiyor", "Frame time breakdown: where the 33 ms go";
    BreakTip => "Oyunun PROJECTL6_GPU_TIMES (ekran kartı, sınıf ve pipeline başına) ve PROJECTL6_FRAME_TIMES (işlemci, kare başına) satırlarından. Değerler son tamamlanan dönemin (varsayılan 5 sn) kare başına ortalamasıdır. Dikey çizgi 30 fps hedefi (33 ms).", "From the game's PROJECTL6_GPU_TIMES (GPU, per class and per pipeline) and PROJECTL6_FRAME_TIMES (CPU, per frame) lines. Values are per-frame means over the last complete period (5 s by default). The vertical line is the 30 fps target (33 ms).";
    BreakNone => "Henüz zaman satırı yok (PROJECTL6_GPU_TIMES aygıt hatası izleriyle birlikte açılır; PROJECTL6_FRAME_TIMES varsayılan açık).", "No timing lines yet (PROJECTL6_GPU_TIMES turns on with the device-fault crumbs; PROJECTL6_FRAME_TIMES is on by default).";
    BreakOff => "PROJECTL6_GPU_TIMES kapalı: açmak için ek ortama PROJECTL6_GPU_TIMES=1 yazın.", "PROJECTL6_GPU_TIMES is off: add PROJECTL6_GPU_TIMES=1 to the extra environment to turn it on.";
    BarGpu => "Ekran kartının meşgul olduğu süre", "Time the GPU was busy";
    BarCpu => "İşlemci: kare süresi", "CPU: frame time";
    MeanMax => "ortalama {0} · en uzun {1}", "mean {0} · longest {1}";
    GpuBusyShare => "meşgul: kare süresinin %{0} kadarı", "busy {0}% of the frame time";
    CpuEclPt => "ECL (sunum iş parçacığı)", "ECL (presenting thread)";
    CpuOutsidePt => "ECL dışı iş (sunum iş parçacığı)", "work outside ECL (presenting thread)";
    CpuUnmeasured => "Oyunun kendi süresi / bekleme (ölçüm dışı)", "The title's own time / waiting (not measured)";
    UnmeasuredLine => "Gri: oyunun kendi süresi / bekleme (ölçüm dışı) {0} (%{1}). Kare süresinden ölçülen parçalar çıkınca kalan; oyun bu zamanı kendi kodunda ya da kendi hızını tutarken (yüklemede ~30 Hz) geçirir.", "Grey: the title's own time / waiting (not measured) {0} ({1}%). What is left of the frame time after the measured parts; the title spends it in its own code or pacing itself (~30 Hz while loading).";
    VariantWaitL => "Pipeline bekleme", "Pipeline wait";
    VariantWaitVal => "{0} / kare (ECL içinde {1}, dışında {2})", "{0} / frame ({1} inside ECL, {2} outside)";
    CaptureL => "Yakalama", "Capture";
    DumpL => "Döküm", "Dump";
    WriteFaultsL => "Yazma sayfa hataları", "Write page faults";
    WriteFaultsVal => "{0} / kare", "{0} / frame";
    ThreadSumsTitle => "Tüm iş parçacıkları toplamı (kare başına; birbiriyle örtüşür, kare süresini aşabilir, çubuğa eklenmez)", "All threads summed (per frame; they overlap, may pass the frame time, not added to the bar)";
    PerFrame => "{0} / kare", "{0} / frame";
    MsF => "{0} ms", "{0} ms";
    Target => "{0} ms hedef", "{0} ms target";
    OffScale => "{0} »", "{0} »";
    ClsMesh => "mesh", "mesh";
    ClsDraw => "diğer çizimler", "other draws";
    ClsCompute => "hesap", "compute";
    ClsTransfer => "kopyalar", "copies";
    ClsOther => "diğer", "other";
    CpuEcl => "ECL", "ECL";
    CpuHeapCopy => "heap kopyası", "heap copy";
    CpuHeapWait => "heap bekleme", "heap wait";
    CpuPrebuild => "ön hazırlık", "prebuild";
    CpuRecord => "kayıt", "record";
    CpuSubmit => "gönderim", "submit";
    CpuPresent => "present", "present";
    CpuLatency => "gecikme", "latency";
    Wave64Strip => "taklit edilen wave64: {0} / kare (%{1}), {2} çağrı / kare (diğer sınıfların içinde)", "emulated wave64: {0} / frame ({1}%), {2} calls / frame (inside the other classes)";
    Wave64Legend => "taklit edilen wave64 {0} (%{1}, sınıflarla örtüşür)", "emulated wave64 {0} ({1}%, overlaps the classes)";
    GpuPeriodNote => "son {0} sn, {1} kare", "last {0} s, {1} frames";
    NoPresent => "bu dönemde hiç kare yok: değerler kare değil dönem başına", "no frame in this period: values are per period, not per frame";
    CpuPeriodNote => "son {0} sn, {1} kare; ECL {2} çağrı / kare, en uzunu {3}", "last {0} s, {1} frames; ECL {2} calls / frame, the longest {3}";
    CpuOverlap => "(eski sürüm: ölçülen kovalar tüm iş parçacıklarının toplamı, kare süresine oranlanarak çizildi)", "(older runtime: the measured buckets sum all threads, drawn scaled to the frame time)";
    SplitL => "Gönderim bölme", "Submit split";
    SplitVal => "{0} bölme ({1} / kare), yer olmadığı için bölünmeyen {2}", "{0} splits ({1} / frame), {2} not split for want of room";
    BudgetL => "Bekleme bütçesi", "Wait budget";
    BudgetVal => "{0} çizim atlandı (henüz derleniyordu)", "{0} draws skipped (still compiling)";
    TopTitle => "En pahalı {0} pipeline", "The {0} most expensive pipelines";
    ColName => "ad", "name";
    ColMsFrame => "ms / kare", "ms / frame";
    ColCalls => "çağrı / kare", "calls / frame";
    ColMax => "en uzun tek süre", "longest single";
    ColShare => "pay", "share";
    ColWave64 => "taklit mi", "emulated";
    Yes => "evet", "yes";
    No => "hayır", "no";
    FaultKindL => "Çalışma zamanının teşhisi", "Runtime's verdict";
    FaultKindVal => "{0} ({1} veri adresi, {2} komut adresi)", "{0} ({1} data addresses, {2} instruction addresses)";
    FaultKindTip => "PROJECTL6_FAULT_KIND: bir veri adresi adlandırılmışsa adres hatası; veri adresi yok ve çok sayıda komut adresi varsa zaman aşımı (TDR).", "PROJECTL6_FAULT_KIND: a named data address means an address fault; no data address and many instruction-pointer addresses mean a timeout (TDR).";
    FkAddress => "adres hatası", "address fault";
    FkTimeout => "zaman aşımı", "timeout";
    FkProbTimeout => "büyük olasılıkla zaman aşımı", "probably a timeout";
    FkUnknown => "bilinmiyor (adres yok)", "unknown (no addresses)";
    AtLossL => "Kayıp anında", "At the loss";
    LostSpans => "Kayıp anında çalışan komutlar (en uzunlar)", "Commands in flight at the loss (the longest)";
    LostSpanNote => "{0}, {1} çağrı", "{0}, {1} calls";
    SysTitle => "Sistem", "System";
    SysNone => "Henüz sistem satırı yok (PROJECTL6_TDR, PROJECTL6_PREEMPTION, PROJECTL6_MESH_PROPS).", "No system lines yet (PROJECTL6_TDR, PROJECTL6_PREEMPTION, PROJECTL6_MESH_PROPS).";
    SecsVal => "{0} sn", "{0} s";
    DefaultTag => "(varsayılan)", "(default)";
    TdrNote => "TdrDelay Windows'un varsayılanı olan 2 saniye: ekran kartı tek bir komutta 2 saniyeden uzun kalırsa Windows sürücüyü sıfırlar ve oyun 'cihaz kaybı' ile durur. Uzun mesh çizimleri bu sınıra takılabilir. (Panel kayıt defterini değiştirmez.)", "TdrDelay is Windows' default of 2 seconds: when the GPU stays on one command for longer, Windows resets the driver and the game stops with a 'device lost'. Long mesh draws can hit this limit. (The panel does not change the registry.)";
    PreemptGfx => "Kesme (grafik)", "Preemption (graphics)";
    PreemptCompute => "Kesme (hesap)", "Preemption (compute)";
    MeshPreferred => "Mesh tercih edilen iş grubu", "Mesh preferred workgroup";
    BoxTitle => "Kara kutu", "Black box";
    BoxTip => "PROJECTL6_WITNESS: shader'ların bildirdiği, yönlendirilen erişimler (eşlenmemiş sayfa ya da bantların dışı), modüle göre. Bir sayı adresin kaç kez görüldüğüdür (yaklaşık).", "PROJECTL6_WITNESS: redirected accesses the shaders reported (an unbacked page or outside the bands), by module. A count is how often the site was seen (approximate).";
    BoxEmpty => "Tanık kaydı yok.", "No witness records.";
    BoxModule => "{0}: {1} adres, {2} isabet", "{0}: {1} sites, {2} hits";
    Read => "okuma", "read";
    Write => "yazma", "write";
    WhyPage => "sayfa eşlenmemiş", "page not backed";
    WhyOutside => "bantların dışında", "outside the bands";
    HitsVal => "{0} isabet", "{0} hits";
    MoreModules => "... ve {0} modül daha", "... and {0} more modules";
    PageMapL => "Sayfa haritası", "Page map";
    PageMapVal => "{0} sayfa eşli ({1} kuruldu, {2} kaldırıldı); {3} arabellek eşlendi, {4} kaldırıldı", "{0} pages backed ({1} set, {2} cleared); {3} buffers mapped, {4} unmapped";
    IngameL => "Bu oturumda oyun içinde derlenen", "Compiled in-game this run";
    IngameVal => "{0} pipeline (grafik {1}, hesap {2})", "{0} pipelines (graphics {1}, compute {2})";
    PlanL => "Plan", "Plan";
    PlanVal => "{0} pipeline: grafik {1}, hesap {2} (dev {3})", "{0} pipelines: graphics {1}, compute {2} (giants {3})";
    PlanGfxKinds => "ms+ps {0}, ms {1}, vs+ps {2}, rect-list {3}, diğer {4}", "ms+ps {0}, ms {1}, vs+ps {2}, rect-list {3}, other {4}";
    PlanForcedL => "Öne alınan", "Put first";
    PlanForcedVal => "{0} pipeline (son oyunlarda oyun içinde derlenmişti)", "{0} pipelines (compiled in-game by the last runs)";
    PlanLeftL => "Dışarıda bırakılan", "Left out";
    SelfCheckL => "Öz denetim", "Self-check";
    SelfCheckVal => "son oyunlarda oyun içinde derlenen {0} pipeline: {1} kapsandı, {2} daha yeni dosyalardan, {3} kapsanmadı", "{0} pipelines the last runs compiled in-game: {1} covered, {2} from newer files, {3} not covered";
    // v3.1: plain-language rows.
    SlowTitleDraw => "Bir çizim {0} saniyedir bitmiyor", "A draw has not finished for {0} s";
    SlowTitleCompute => "Bir hesap (compute) {0} saniyedir bitmiyor", "A compute dispatch has not finished for {0} s";
    Groups => "{0} iş grubu", "{0} work groups";
    GroupsDims => "{0}×{1}×{2} = {3} iş grubu", "{0}×{1}×{2} = {3} work groups";
    BehindIt => "arkasında {0} komut bekliyor", "{0} commands waiting behind it";
    FrameN => "kare {0}", "frame {0}";
    ArgsUnwritten => "iş grubu sayısını ekran kartı henüz yazmamıştı", "the graphics card had not written its group count yet";
    SecsShort => "{0} sn", "{0} s";
    LossSlowDraw => "O sırada bitmeyen çizim: {0}", "The draw that had not finished: {0}";
    LossSlowCompute => "O sırada bitmeyen hesap: {0}", "The compute dispatch that had not finished: {0}";
    BlackBoxCount => "Kara kutu: {0} kayıt", "Black box: {0} records";
    SceneSecsLine => "Sahneye girdikten {0} sn sonra", "{0} s into the scene";
    CopyDetails => "Ayrıntıları kopyala", "Copy the details";
    Details => "Ayrıntı", "Details";
    VerdictLines => "Arıza raporunun hükümleri", "The fault report's verdicts";
    PlainRead => "okuma", "read";
    PlainWrite => "yazma", "write";
    PlainTimeout => "zaman aşımı (ekran kartı tek bir komutta takıldı)", "timeout (the graphics card got stuck on one command)";
    PlainAddress => "adres hatası", "address fault";
    PlainUnknown => "türü bilinmiyor", "kind not known";
    PlainAddrPlace => "adres hatası: korumasız bir {0} ({1})", "address fault: an unprotected {0} ({1})";
    PlainAddrNoPlace => "adres hatası: geçersiz bir {0}", "address fault: an invalid {0}";
    PlaceUnbacked => "sayfa haritasında bağlı olmayan sayfa, bant içinde", "a page the page map has as not backed, inside a band";
    PlaceBand => "bant içinde", "inside a band";
    PlaceOutside => "bütün geçerli aralıkların dışında", "outside every valid range";
    NoFrameInPeriod => "Bu dönemde kare tamamlanmadı: ekran kartı tek bir karede {0} harcadı", "No frame was finished in this period: the graphics card spent {0} on a single frame";
    LastFramed => "karşılaştırma için kareli son dönem: {0} / kare (aşağıdaki çubuklar)", "for comparison, the last period with frames: {0} / frame (the bars below)";
    NoFramedYet => "Henüz kareli bir dönem yok.", "No period with frames yet.";
    CpuFewFrames => "İşlemci: bu dönemde {0} kare; kare başına değerler dönem başınadır.", "CPU: {0} frames in this period; the per-frame values are per period.";
    W64Emulated => "taklit", "emulated";
    W64LaneProven => "taklitsiz ✓", "lane-local ✓";
    W64LaneAssumed => "taklitsiz (varsayım)", "lane-local (assumed)";
    W64Paired => "eşli", "paired";
    W64Native => "yerel wave64", "native wave64";
    W64Plain => "—", "—";
    W64Tip => "Kurulu index.json'a göre: taklit = wave64 iki wave32 turuyla taklit ediliyor; taklitsiz = her şerit kendi işini yapıyor (kanıtlı ya da varsayılan); — = wave64 programı değil. Veri yoksa çalışma zamanının bayrağı gösterilir.", "From the installed index.json: emulated = wave64 run as two wave32 rounds; lane-local = every lane does its own work (proven or assumed); — = not a wave64 program. Without data the runtime's flag is shown.";
    CensusTitle => "Kurulu programlar (taklitsiz sayımı)", "Installed programs (lane-local census)";
    CensusReading => "index.json dosyaları okunuyor…", "reading the index.json files…";
    CensusPage => "Sayfa testi olan", "With the page test";
    CensusPageVal => "{0} / {1}", "{0} / {1}";
    CensusMesh => "Mesh", "Mesh";
    CensusCompute => "Hesap (compute)", "Compute";
    CensusKinds => "{0}: taklit edilen {1}, taklitsiz {2} kanıtlı + {3} varsayılan, wave64 değil {4}", "{0}: emulated {1}, lane-local {2} proven + {3} assumed, not wave64 {4}";
    CensusForms => "{0}: taklit edilen (iki tur) {1}, taklitsiz {2} kanıtlı + {3} varsayılan, eşli {4}, yerel wave64 {5}, wave64 değil {6}", "{0}: emulated (rounds) {1}, lane-local {2} proven + {3} assumed, paired {4}, native wave64 {5}, not wave64 {6}";
    CensusTip => "{0} dosya, {1} ms'de okundu", "{0} files, read in {1} ms";
    TrRunsTitle => "Çalışan çeviriler ({0})", "Running translations ({0})";
    TrKindInstall => "Kurulum çevirisi", "Install translation";
    TrKindDry => "Deneme çevirisi (kurulum yok)", "Trial translation (no install)";
    TrKindSites => "Yan dosyalar", "Side files";
    TrKindOther => "Çeviri", "Translation";
    TrOnly => "{0} program", "{0} programs";
    TrListFile => "liste: {0}", "list: {0}";
    TrRunTime => "{0} süredir, işlemci {1} sn", "running for {0}, CPU {1} s";
    TrCopy => "donmuş kopya {0}", "frozen copy {0}";
    TrNoProgress => "ilerleme bilgisi yok (panel dışından başlatıldı)", "no progress information (started outside the panel)";
    TrNoProgressFile => "ilerleme dosyası yok (eski çevirici kopyası): bitti / toplam ve kalan süre bilinmiyor", "no progress file (an older translator copy): done / total and time left are unknown";
    TrModeInstall => "kurulum", "install";
    TrModeDry => "deneme (kurulum yok)", "dry run (no install)";
    TrModeSites => "yan dosyalar", "side files";
    TrModeSelect => "yalnızca seçim", "selection only";
    TrModeRevert => "geri alma", "revert";
    TrListCount => "liste {0} ({1} program)", "list {0} ({1} programs)";
    TrOnlyPat => "yalnızca {0}", "only {0}";
    TrJobs => "{0} iş parçacığı", "{0} jobs";
    TrNote => "Not: {0}", "Note: {0}";
    TrProgressLine => "değişen {0}, aynı {1}, geri dönüş {2} · geçen {3} · kalan ~{4} ({5} program/sn)", "changed {0}, unchanged {1}, fallback {2} · elapsed {3} · left ~{4} ({5} programs/s)";
    TrLastDone => "son biten: {0}", "last done: {0}";
}

/// The precompile modes' labels, by mode index.
pub const PRECOMPILE_MODES: [S; 3] = [S::ModeUsed, S::ModeGfx, S::ModeAll];

impl S {
    /// The text in `l` with `{0}`.. filled from `args`.
    pub fn f(self, l: Lang, args: &[&dyn Display]) -> String {
        fill(self.t(l), args)
    }
}

fn fill(t: &str, args: &[&dyn Display]) -> String {
    let mut out = String::with_capacity(t.len() + 16);
    let b = t.as_bytes();
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'{' && i + 2 < b.len() && b[i + 1].is_ascii_digit() && b[i + 2] == b'}' {
            let n = (b[i + 1] - b'0') as usize;
            if let Some(a) = args.get(n) {
                out.push_str(&a.to_string());
            }
            i += 3;
            continue;
        }
        let ch = t[i..].chars().next().expect("char");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// One argument of a message.
#[derive(Clone, Debug)]
pub enum Arg {
    /// Shown as it is (paths, numbers, tool output).
    T(String),
    /// A UI string.
    K(S),
    /// A nested message.
    M(Box<Msg>),
}

/// A message built where the language is not known (the worker thread), rendered by the UI.
#[derive(Clone, Debug)]
pub struct Msg {
    /// The text's id.
    pub key: S,
    /// Its arguments.
    pub args: Vec<Arg>,
}

impl Msg {
    /// A message without arguments.
    pub fn k(key: S) -> Msg {
        Msg { key, args: Vec::new() }
    }

    /// A message with one text argument.
    pub fn t(key: S, a: impl Display) -> Msg {
        Msg { key, args: vec![Arg::T(a.to_string())] }
    }

    /// A message wrapping another.
    pub fn wrap(key: S, inner: Msg) -> Msg {
        Msg { key, args: vec![Arg::M(Box::new(inner))] }
    }

    /// The text in `l`.
    pub fn render(&self, l: Lang) -> String {
        let args: Vec<String> = self
            .args
            .iter()
            .map(|a| match a {
                Arg::T(s) => s.clone(),
                Arg::K(k) => k.t(l).to_string(),
                Arg::M(m) => m.render(l),
            })
            .collect();
        let refs: Vec<&dyn Display> = args.iter().map(|s| s as &dyn Display).collect();
        self.key.f(l, &refs)
    }
}

/// A number with `dec` decimals: decimal comma in Turkish.
pub fn num(l: Lang, x: f64, dec: usize) -> String {
    let s = format!("{x:.dec$}");
    match l {
        Lang::Tr => s.replace('.', ","),
        Lang::En => s,
    }
}

/// "1 sa 05 dk" / "1 h 05 min", "31 dk", "45 sn".
pub fn dur(l: Lang, secs: f64) -> String {
    if !secs.is_finite() || secs < 0.0 {
        return S::Unknown.t(l).into();
    }
    let s = secs.round() as u64;
    if s >= 3600 {
        S::DurH.f(l, &[&(s / 3600), &format!("{:02}", (s % 3600) / 60)])
    } else if s >= 120 {
        S::DurM.f(l, &[&((s + 30) / 60)])
    } else if s >= 60 {
        S::DurM1.f(l, &[&format!("{:02}", s - 60)])
    } else {
        S::DurS.f(l, &[&s])
    }
}

/// "3,93 GB" / "3.93 GB", "512 MB".
pub fn bytes(l: Lang, b: u64) -> String {
    let g = b as f64 / 1e9;
    if g >= 1.0 {
        S::Gb.f(l, &[&num(l, g, 2)])
    } else {
        S::Mb.f(l, &[&num(l, b as f64 / 1e6, 0)])
    }
}

/// "289 ms" under a second, else whole seconds: "102 sn" / "102 s".
pub fn ms_short(l: Lang, ms: f64) -> String {
    if ms < 1000.0 {
        S::MsVal.f(l, &[&format!("{ms:.0}")])
    } else {
        S::DurS.f(l, &[&format!("{:.0}", ms / 1000.0)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn placeholders(t: &str) -> BTreeSet<u8> {
        let b = t.as_bytes();
        (0..b.len().saturating_sub(2))
            .filter(|&i| b[i] == b'{' && b[i + 1].is_ascii_digit() && b[i + 2] == b'}')
            .map(|i| b[i + 1] - b'0')
            .collect()
    }

    #[test]
    fn every_key_has_both_languages_with_the_same_placeholders() {
        for &k in ALL {
            let (tr, en) = (k.t(Lang::Tr), k.t(Lang::En));
            assert!(!tr.trim().is_empty() && !en.trim().is_empty(), "{k:?} has an empty text");
            assert_eq!(placeholders(tr), placeholders(en), "{k:?}: placeholders differ");
            // No placeholder is skipped ({0}..{n-1}).
            let p = placeholders(tr);
            assert!(p.iter().enumerate().all(|(i, &n)| i == n as usize), "{k:?}: placeholders not 0..n");
            // No stray Rust-style placeholders.
            assert!(!tr.contains("{}") && !en.contains("{}"), "{k:?}: uses {{}}");
        }
    }

    #[test]
    fn formatting() {
        assert_eq!(S::Giants.f(Lang::Tr, &[&3, &10]), "devler 3/10");
        assert_eq!(S::Giants.f(Lang::En, &[&3, &10]), "giants 3/10");
        assert_eq!(num(Lang::Tr, 19.75, 1), "19,8");
        assert_eq!(num(Lang::En, 19.75, 1), "19.8");
        assert_eq!(dur(Lang::Tr, 45.0), "45 sn");
        assert_eq!(dur(Lang::En, 31.0 * 60.0), "31 min");
        assert_eq!(dur(Lang::Tr, 3900.0), "1 sa 05 dk");
        assert_eq!(dur(Lang::En, -1.0), "unknown");
        assert_eq!(ms_short(Lang::Tr, 102_000.0), "102 sn");
        assert_eq!(ms_short(Lang::En, 289.0), "289 ms");
        assert_eq!(bytes(Lang::Tr, 3_925_301_233), "3,93 GB");
        assert_eq!(bytes(Lang::En, 512_000_000), "512 MB");
        let m = Msg::wrap(S::NTrNotStarted, Msg::k(S::BlkGame));
        assert_eq!(m.render(Lang::Tr), "Çeviri başlatılmadı: oyun çalışıyor");
        assert_eq!(m.render(Lang::En), "Translation not started: the game is running");
        let m = Msg { key: S::NTrStarted, args: vec![Arg::T("12".into()), Arg::K(S::DryRun)] };
        assert_eq!(m.render(Lang::En), "Translation started (pid 12): Dry run");
    }

    #[test]
    fn detect_does_not_fail() {
        let _ = Lang::detect();
    }
}
