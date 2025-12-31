const fileInput = document.getElementById('file-input');
const uploadArea = document.getElementById('upload-area');
const previewSection = document.getElementById('preview-section');
const inputImage = document.getElementById('input-image');
const outputImage = document.getElementById('output-image');
const resultPlaceholder = document.getElementById('result-placeholder');
const controls = document.getElementById('controls');
const resetBtn = document.getElementById('reset-btn');
const downloadBtn = document.getElementById('download-btn');
const spinner = document.getElementById('spinner');

// i18n Data
const translations = {
    en: {
        subtitle: "Bring your old memories back to life with AI.",
        upload_title: "Upload or Drag & Drop",
        upload_desc: "Supports JPG, PNG",
        select_btn: "Select Photo",
        original: "Original",
        restored: "Restored",
        processing: "Processing...",
        download: "Download",
        upload_new: "Upload New"
    },
    tr: {
        subtitle: "Yapay Zeka ile eski anılarınızı canlandırın.",
        upload_title: "Yükle veya Sürükle Bırak",
        upload_desc: "JPG, PNG desteklenir",
        select_btn: "Fotoğraf Seç",
        original: "Orijinal",
        restored: "Onarılmış",
        processing: "İşleniyor...",
        download: "İndir",
        upload_new: "Yeni Yükle"
    }
};

let currentLang = localStorage.getItem('lang') || 'en';

function setLanguage(lang) {
    currentLang = lang;
    localStorage.setItem('lang', lang);

    // Update Text
    document.querySelectorAll('[data-i18n]').forEach(el => {
        const key = el.getAttribute('data-i18n');
        if (translations[lang][key]) {
            el.textContent = translations[lang][key];
        }
    });

    // Update Buttons
    document.getElementById('btn-en').classList.toggle('active', lang === 'en');
    document.getElementById('btn-tr').classList.toggle('active', lang === 'tr');
}

// Init Language
setLanguage(currentLang);

// Events
fileInput.addEventListener('change', handleFileSelect);
resetBtn.addEventListener('click', reset);

// Load Config
fetch('/config')
    .then(response => response.json())
    .then(data => {
        const display = document.getElementById('checkpoint-info');
        if (data.checkpoint) {
            display.textContent = `Model: ${data.checkpoint}`;
            display.classList.remove('hidden');
        }
    })
    .catch(console.error);

// Drag & Drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

function handleFileSelect(e) {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
}

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        alert('Please upload an image file.');
        return;
    }

    // Show preview UI
    uploadArea.classList.add('hidden');
    previewSection.classList.remove('hidden');
    controls.classList.remove('hidden');

    // Display Input Image
    const reader = new FileReader();
    reader.onload = (e) => {
        inputImage.src = e.target.result;
    };
    reader.readAsDataURL(file);

    // Send to Backend
    uploadImage(file);
}

async function uploadImage(file) {
    const formData = new FormData();
    formData.append('file', file);

    // Reset Output
    outputImage.classList.add('hidden');
    resultPlaceholder.classList.remove('hidden');
    downloadBtn.classList.add('hidden');

    try {
        const response = await fetch('/predict', {
            method: 'POST',
            body: formData
        });

        if (!response.ok) {
            throw new Error('Processing failed');
        }

        const blob = await response.blob();
        const imageUrl = URL.createObjectURL(blob);

        // Display Output
        outputImage.src = imageUrl;
        outputImage.onload = () => {
            resultPlaceholder.classList.add('hidden');
            outputImage.classList.remove('hidden');

            // Setup Download
            downloadBtn.href = imageUrl;
            downloadBtn.classList.remove('hidden');
        };

    } catch (error) {
        console.error(error);
        alert('Error restoring image. Please try again.');
        reset();
    }
}

function reset() {
    fileInput.value = '';
    previewSection.classList.add('hidden');
    controls.classList.add('hidden');
    uploadArea.classList.remove('hidden');

    inputImage.src = '';
    outputImage.src = '';
}

// Lightbox & Zoom Logic
const lightbox = document.getElementById('lightbox');
const lightboxImg = document.getElementById('lightbox-img');
const magnifier = document.getElementById('magnifier-lens');
const closeBtn = document.querySelector('.close-btn');

// Open Lightbox
inputImage.addEventListener('click', () => openLightbox(inputImage.src));
outputImage.addEventListener('click', () => openLightbox(outputImage.src));

function openLightbox(src) {
    if (!src || src.endsWith('undefined') || src === window.location.href) return; // Basic validation
    lightbox.classList.remove('hidden');
    lightboxImg.src = src;

    // Set magnifier background to the same image
    magnifier.style.backgroundImage = `url('${src}')`;
}

// Close Lightbox
closeBtn.addEventListener('click', closeLightbox);
lightbox.addEventListener('click', (e) => {
    if (e.target === lightbox) closeLightbox();
});

function closeLightbox() {
    lightbox.classList.add('hidden');
    magnifier.classList.add('hidden'); // Hide magnifier on close
}

// Magnifier Effect
const ZOOM_LEVEL = 3;

lightboxImg.addEventListener('mousemove', moveMagnifier);
magnifier.addEventListener('mousemove', moveMagnifier); // Allow moving while over the lens too
lightboxImg.addEventListener('mouseleave', () => magnifier.classList.add('hidden'));

function moveMagnifier(e) {
    magnifier.classList.remove('hidden');

    // Get image position
    const rect = lightboxImg.getBoundingClientRect();

    // Calculate mouse position relative to image
    let x = e.clientX - rect.left;
    let y = e.clientY - rect.top;

    // Prevent lens from going out of bounds (visual only, logic continues)
    // Actually, allowing it to go slightly out is fine, but let's clamp for the lens element position
    // Center the lens on the cursor
    const lensW = magnifier.offsetWidth;
    const lensH = magnifier.offsetHeight;

    // Set lens position
    magnifier.style.left = (x - lensW / 2) + "px";
    magnifier.style.top = (y - lensH / 2) + "px";

    // Calculate background position for zoom
    // We want the point under cursor (x, y) to be the center of the magnifier
    // Image is scaled by ZOOM_LEVEL
    // The point on the original image is x, y
    // The point on the scaled image is x * ZOOM_LEVEL, y * ZOOM_LEVEL
    // We want to offset the background so that point is at the center of the lens (lensW/2, lensH/2)

    let bgX = - (x * ZOOM_LEVEL - lensW / 2);
    let bgY = - (y * ZOOM_LEVEL - lensH / 2);

    magnifier.style.backgroundSize = (lightboxImg.width * ZOOM_LEVEL) + "px " + (lightboxImg.height * ZOOM_LEVEL) + "px";
    magnifier.style.backgroundPosition = bgX + "px " + bgY + "px";
}

