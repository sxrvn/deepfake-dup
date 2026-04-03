const fileInput = document.getElementById("fileInput");
const imagePreview = document.getElementById("imagePreview");
const videoPreview = document.getElementById("videoPreview");
const previewContainer = document.getElementById("preview-container");
const form = document.getElementById("uploadForm");
const loading = document.getElementById("loading");

// 🎬 Preview with animation
fileInput.addEventListener("change", function () {
    const file = this.files[0];
    if (!file) return;

    const url = URL.createObjectURL(file);

    previewContainer.style.display = "block";
    previewContainer.classList.add("show");

    if (file.type.startsWith("image")) {
        imagePreview.src = url;
        imagePreview.style.display = "block";
        videoPreview.style.display = "none";
    } else {
        videoPreview.src = url;
        videoPreview.style.display = "block";
        imagePreview.style.display = "none";
    }
});

// ⏳ Smooth loading trigger
form.addEventListener("submit", () => {
    loading.style.display = "flex";
});

// 🔄 Reset (homepage)
function resetForm() {
    window.location.href = "/";
}