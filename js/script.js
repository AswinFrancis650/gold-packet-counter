/* ==========================================================
   GOLD PACKET COUNTER
   Upload -> Preview -> Flask -> Bounding Boxes -> Count
   ========================================================== */

// SETTINGS
const ALLOWED_TYPES = ["image/jpeg", "image/png"];
const ALLOWED_EXTENSIONS = ["jpg", "jpeg", "png"];
const MAX_FILE_SIZE = 10 * 1024 * 1024;

const USE_BACKEND = true;
const DEMO_MODE = !USE_BACKEND;

const MESSAGES = {
  noFile: "Please select an image first.",
  badFormat: "Invalid file format. Please upload a JPG, JPEG, or PNG image.",
  tooLarge: "File size exceeds the 10 MB limit. Please select a smaller image.",
  failed: "Unable to process the image. Please try again."
};

const $ = (id) => document.getElementById(id);

const el = {
  workspace: $("workspace"),
  dropzone: $("dropzone"),
  fileInput: $("fileInput"),
  previewCard: $("previewCard"),
  previewImage: $("previewImage"),
  fileName: $("fileName"),
  processBtn: $("processBtn"),
  processBtnLabel: $("processBtnLabel"),
  loadingState: $("loadingState"),
  loadingTitle: $("loadingTitle"),
  loadingSub: $("loadingSub"),
  resultCard: $("resultCard"),
  resultCount: $("resultCount"),
  demoNote: $("demoNote"),
  resetBtn: $("resetBtn"),
  alertArea: $("alertArea"),
  originalResultImage: $("originalResultImage"),
  detectionImage: $("detectionImage"),
  boundingBoxCanvas: $("boundingBoxCanvas")
};

// STATE
let selectedFile = null;
let previewUrl = null;
let isProcessing = false;
let currentDetections = [];

// ALERTS
function showAlert(message) {
  el.alertArea.innerHTML = `
    <div class="alert alert-danger alert-dismissible fade show" role="alert">
      <i class="bi bi-exclamation-triangle-fill me-2"></i>
      ${message}
      <button type="button" class="btn-close"
        data-bs-dismiss="alert" aria-label="Close"></button>
    </div>
  `;
}

function clearAlert() {
  el.alertArea.innerHTML = "";
}

// VALIDATE FILE
function validateFile(file) {
  const extension = file.name.split(".").pop().toLowerCase();

  if (
    !ALLOWED_TYPES.includes(file.type) ||
    !ALLOWED_EXTENSIONS.includes(extension)
  ) {
    return MESSAGES.badFormat;
  }

  if (file.size > MAX_FILE_SIZE) {
    return MESSAGES.tooLarge;
  }

  return null;
}

// SELECT IMAGE
function handleFile(file) {
  if (!file || isProcessing) return;

  clearAlert();

  const error = validateFile(file);

  if (error) {
    showAlert(error);
    el.fileInput.value = "";
    return;
  }

  el.resultCard.classList.add("d-none");

  selectedFile = file;

  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }

  previewUrl = URL.createObjectURL(file);

  el.previewImage.src = previewUrl;
  el.fileName.textContent = file.name;

  el.previewCard.classList.remove("d-none");
  el.workspace.classList.add("has-image");
  el.processBtn.disabled = false;

  currentDetections = [];
  clearCanvas();
}

// SEND IMAGE TO FLASK
async function sendImageToBackend(file) {
  if (USE_BACKEND) {
    const formData = new FormData();
    formData.append("image", file);

    const response = await fetch("/predict", {
      method: "POST",
      body: formData
    });

    let data;

    try {
      data = await response.json();
    } catch (error) {
      throw new Error("The server returned an invalid response.");
    }

    if (!response.ok) {
      throw new Error(data.message || MESSAGES.failed);
    }

    return data;
  }

  // Demo mode only
  await new Promise(resolve => setTimeout(resolve, 1500));

  return {
    success: true,
    count: 24,
    detections: []
  };
}

// CLEAR CANVAS
function clearCanvas() {
  const canvas = el.boundingBoxCanvas;
  if (!canvas) return;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
}

// DRAW GREEN BOUNDING BOXES

function drawBoundingBoxes(detections = []) {
  const image = el.detectionImage;
  const canvas = el.boundingBoxCanvas;

  if (!image || !canvas ||
      !image.naturalWidth || !image.naturalHeight) {
    return;
  }

  const displayWidth = image.clientWidth;
  const displayHeight = image.clientHeight;

  if (!displayWidth || !displayHeight) return;

  canvas.width = displayWidth;
  canvas.height = displayHeight;

  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);

  const scaleX = displayWidth / image.naturalWidth;
  const scaleY = displayHeight / image.naturalHeight;

  detections.forEach((detection) => {
    const x = detection.x1 * scaleX;
    const y = detection.y1 * scaleY;
    const width = (detection.x2 - detection.x1) * scaleX;
    const height = (detection.y2 - detection.y1) * scaleY;

    if (width <= 0 || height <= 0) return;

    // Draw only the green bounding rectangle.
    // No packet number or confidence percentage.
    ctx.strokeStyle = "#39ff14";
    ctx.lineWidth = 2;
    ctx.strokeRect(x, y, width, height);
  });
}

// DISPLAY RESULT
function showResult(count, detections = []) {
  el.resultCount.textContent = count;
  el.demoNote.classList.toggle("d-none", !DEMO_MODE);

  currentDetections = detections;

  // Show both copies of the same original upload.
  el.originalResultImage.src = previewUrl;

  // Set the load handler before setting the image source.
  el.detectionImage.onload = () => {
    requestAnimationFrame(() => {
      drawBoundingBoxes(currentDetections);
    });
  };

  el.detectionImage.src = previewUrl;

  el.resultCard.classList.remove("d-none");

  // Also draw if the image was already loaded from cache.
  if (el.detectionImage.complete && el.detectionImage.naturalWidth > 0) {
    requestAnimationFrame(() => {
      drawBoundingBoxes(currentDetections);
    });
  }

  el.resultCard.scrollIntoView({
    behavior: "smooth",
    block: "center"
  });
}

// PROCESS IMAGE
async function processImage() {
  if (isProcessing) return;

  if (!selectedFile) {
    showAlert(MESSAGES.noFile);
    return;
  }

  clearAlert();
  isProcessing = true;

  el.processBtn.disabled = true;

  el.processBtnLabel.innerHTML = `
    <span class="spinner-border spinner-border-sm me-2"
      aria-hidden="true"></span>
    Processing Image...
  `;

  el.loadingTitle.textContent = "Processing Image...";
  el.loadingSub.textContent = "Preparing image...";
  el.loadingState.classList.remove("d-none");
  el.resultCard.classList.add("d-none");

  const stepTimer = setTimeout(() => {
    el.loadingSub.textContent = "Detecting Gold Packets...";
  }, 800);

  try {
    const data = await sendImageToBackend(selectedFile);

    if (!data || !data.success) {
      throw new Error(data?.message || MESSAGES.failed);
    }

    console.log("Detection response:", data);
    console.log("Total packets:", data.count);
    console.log("Detections:", data.detections);

    showResult(
      data.count,
      Array.isArray(data.detections) ? data.detections : []
    );
  } catch (error) {
    console.error("Processing error:", error);
    showAlert(error.message || MESSAGES.failed);
  } finally {
    clearTimeout(stepTimer);

    isProcessing = false;
    el.loadingState.classList.add("d-none");
    el.processBtnLabel.textContent = "Process Image";
    el.processBtn.disabled = !selectedFile;
  }
}

// RESET
function resetInterface() {
  if (isProcessing) return;

  selectedFile = null;
  currentDetections = [];

  if (previewUrl) {
    URL.revokeObjectURL(previewUrl);
  }

  previewUrl = null;

  el.fileInput.value = "";
  el.previewImage.removeAttribute("src");
  el.originalResultImage.removeAttribute("src");
  el.detectionImage.onload = null;
  el.detectionImage.removeAttribute("src");

  clearCanvas();

  el.fileName.textContent = "";
  el.resultCount.textContent = "0";

  el.previewCard.classList.add("d-none");
  el.resultCard.classList.add("d-none");
  el.loadingState.classList.add("d-none");
  el.workspace.classList.remove("has-image");

  el.processBtn.disabled = true;
  el.processBtnLabel.textContent = "Process Image";

  clearAlert();

  $("counter").scrollIntoView({
    behavior: "smooth",
    block: "start"
  });
}

// EVENT LISTENERS

el.dropzone.addEventListener("click", () => {
  el.fileInput.click();
});

el.dropzone.addEventListener("keydown", event => {
  if (event.key === "Enter" || event.key === " ") {
    event.preventDefault();
    el.fileInput.click();
  }
});

el.fileInput.addEventListener("change", () => {
  handleFile(el.fileInput.files[0]);
});

// Drag and drop
["dragenter", "dragover"].forEach(type => {
  el.dropzone.addEventListener(type, event => {
    event.preventDefault();
    el.dropzone.classList.add("is-dragover");
  });
});

["dragleave", "drop"].forEach(type => {
  el.dropzone.addEventListener(type, event => {
    event.preventDefault();
    el.dropzone.classList.remove("is-dragover");
  });
});

el.dropzone.addEventListener("drop", event => {
  handleFile(event.dataTransfer.files[0]);
});

el.processBtn.addEventListener("click", processImage);
el.resetBtn.addEventListener("click", resetInterface);

// Redraw boxes when the browser window is resized.
window.addEventListener("resize", () => {
  if (
    !el.resultCard.classList.contains("d-none") &&
    el.detectionImage.complete &&
    el.detectionImage.naturalWidth > 0
  ) {
    drawBoundingBoxes(currentDetections);
  }
});