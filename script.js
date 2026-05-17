// ===== Конфиг =====
// Когда бэк будет готов — поменяй URL ниже на свой.
// Ожидаемый ответ:
// {
//   prediction: "Pneumonia" | "Normal",
//   confidence: 97.3,
//   heatmap: "data:image/png;base64,..."   // base64 c data URL префиксом
// }
const API_URL = "http://localhost:8000/api/predict";

// ===== Элементы =====
const fileInput        = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const previewImage     = document.getElementById('previewImage');
const heatmapImage     = document.getElementById('heatmapImage');
const heatmapContainer = document.getElementById('heatmapContainer');
const loadingEl        = document.getElementById('loading');
const resultBox        = document.getElementById('resultBox');
const statusBadge      = document.getElementById('statusBadge');
const confidenceText   = document.getElementById('confidenceText');
const confidenceBar    = document.getElementById('confidenceBar');
const recommendationText = document.getElementById('recommendationText');
const analyzeBtn       = document.getElementById('analyzeBtn');
const probsBlock         = document.getElementById('probsBlock');
const normalProbText     = document.getElementById('normalProbText');
const normalProbBar      = document.getElementById('normalProbBar');
const pneumoniaProbText  = document.getElementById('pneumoniaProbText');
const pneumoniaProbBar   = document.getElementById('pneumoniaProbBar');

// файл, который пользователь загрузил
let selectedFile = null;

// ===== Загрузка файла =====
fileInput.addEventListener('change', (e) => {
    const file = e.target.files[0];
    if (!file) return;

    selectedFile = file;

    const reader = new FileReader();
    reader.onload = function (event) {
        previewImage.src = event.target.result;

        // показываем превью
        previewContainer.classList.remove('hidden');

        // прячем старые результаты (если был анализ до этого)
        heatmapContainer.classList.add('hidden');
        resultBox.classList.add('hidden');
        heatmapImage.src = "";
    };
    reader.readAsDataURL(file);
});

// ===== Drag & Drop =====
const dropZone = document.getElementById('dropZone');
if (dropZone) {
    ['dragenter', 'dragover'].forEach(ev =>
        dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.add('border-blue-400');
        })
    );
    ['dragleave', 'drop'].forEach(ev =>
        dropZone.addEventListener(ev, (e) => {
            e.preventDefault();
            dropZone.classList.remove('border-blue-400');
        })
    );
    dropZone.addEventListener('drop', (e) => {
        const file = e.dataTransfer.files[0];
        if (file) {
            fileInput.files = e.dataTransfer.files;
            fileInput.dispatchEvent(new Event('change'));
        }
    });
}

// ===== Скролл к загрузке =====
function scrollToUpload() {
    document.getElementById('uploadSection')
        .scrollIntoView({ behavior: 'smooth' });
}

// ===== Анализ =====
async function analyzeImage() {
    if (!selectedFile) {
        alert("Сначала загрузите рентгеновский снимок");
        return;
    }

    loadingEl.classList.remove('hidden');
    resultBox.classList.add('hidden');
    heatmapContainer.classList.add('hidden');
    analyzeBtn.disabled = true;

    try {
        const formData = new FormData();
        formData.append("file", selectedFile);

        const response = await fetch(API_URL, {
            method: "POST",
            body: formData
        });

        if (!response.ok) {
            throw new Error("HTTP " + response.status);
        }

        const data = await response.json();

        // --- Heatmap ---
        // бэк присылает base64 (с префиксом data:image/...). Если нет префикса — добавим.
        if (data.heatmap) {
            const src = data.heatmap.startsWith("data:")
                ? data.heatmap
                : "data:image/png;base64," + data.heatmap;
            heatmapImage.src = src;
            heatmapContainer.classList.remove('hidden');
        }

        // --- Confidence ---
        const conf = Number(data.confidence) || 0;
        confidenceText.innerText = conf.toFixed(1) + "%";
        confidenceBar.style.width = conf + "%";

        // --- Probability breakdown ---
        const probs = data.probabilities || { normal: 0, pneumonia: 0 };
        normalProbText.innerText    = probs.normal.toFixed(1) + "%";
        pneumoniaProbText.innerText = probs.pneumonia.toFixed(1) + "%";
        normalProbBar.style.width    = probs.normal + "%";
        pneumoniaProbBar.style.width = probs.pneumonia + "%";
        probsBlock.classList.remove('hidden');

        // --- Diagnosis (4 состояния) ---
        const verdict = String(data.prediction);

        if (verdict === "NotXRay") {
            statusBadge.innerText = "Это не похоже на рентген";
            statusBadge.className =
                "px-6 py-3 rounded-2xl text-xl font-bold bg-yellow-500/20 text-yellow-300";
            recommendationText.innerText =
                "Загруженное изображение не похоже на рентгеновский снимок (RGB-каналы сильно различаются — значит это цветное фото). Загрузите серый рентген грудной клетки.";
            // heatmap для не-рентгена скрываем — она бессмысленна
            heatmapContainer.classList.add('hidden');
        } else if (verdict === "Uncertain") {
            statusBadge.innerText = "Модель не уверена";
            statusBadge.className =
                "px-6 py-3 rounded-2xl text-xl font-bold bg-amber-500/20 text-amber-300";
            recommendationText.innerText =
                `Уверенность ниже порога (${conf.toFixed(1)}%). Норма: ${probs.normal.toFixed(1)}%, Пневмония: ${probs.pneumonia.toFixed(1)}%. Нужна оценка врача.`;
        } else if (verdict === "Pneumonia") {
            statusBadge.innerText = "Выявлена пневмония";
            statusBadge.className =
                "px-6 py-3 rounded-2xl text-xl font-bold bg-red-500/20 text-red-400";
            recommendationText.innerText =
                "Возможна пневмония. Рекомендуется консультация с радиологом для дальнейшей медицинской оценки.";
        } else {
            // Normal
            statusBadge.innerText = "Норма";
            statusBadge.className =
                "px-6 py-3 rounded-2xl text-xl font-bold bg-green-500/20 text-green-400";
            recommendationText.innerText =
                "Признаков пневмонии не обнаружено. При наличии симптомов всё равно обратитесь к врачу.";
        }

        resultBox.classList.remove('hidden');
    } catch (err) {
        console.error("Ошибка анализа:", err);
        alert("Не удалось получить ответ от бэкенда: " + err.message);
    } finally {
        loadingEl.classList.add('hidden');
        analyzeBtn.disabled = false;
    }
}
