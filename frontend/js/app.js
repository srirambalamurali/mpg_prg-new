const form = document.getElementById("prediction-form");
const loadingState = document.getElementById("loading-state");
const resultCard = document.getElementById("result-card");
const errorBanner = document.getElementById("error-banner");
const resultState = document.getElementById("result-state");
const predictedMpg = document.getElementById("predicted-mpg");
const confidenceLabel = document.getElementById("confidence-label");
const riskLabel = document.getElementById("risk-label");
const interpretation = document.getElementById("interpretation");
const confidenceValue = document.getElementById("confidence-value");
const confidenceFill = document.getElementById("confidence-fill");
const featureProfile = document.getElementById("feature-profile");
const year = document.getElementById("year");
const submitButton = form.querySelector('button[type="submit"]');
const submitLabel = submitButton.querySelector(".button__label");
const submitSpinner = submitButton.querySelector(".button__spinner");

const sampleSets = {
  efficiency: {
    car_name: "honda civic",
    cylinders: 4,
    displacement: 98,
    horsepower: 68,
    weight: 1985,
    acceleration: 16.2,
    model_year: 80,
    origin: 3,
  },
  balanced: {
    car_name: "toyota corolla",
    cylinders: 4,
    displacement: 140,
    horsepower: 88,
    weight: 2700,
    acceleration: 15,
    model_year: 76,
    origin: 2,
  },
  truck: {
    car_name: "ford gran torino",
    cylinders: 8,
    displacement: 350,
    horsepower: 165,
    weight: 4200,
    acceleration: 11,
    model_year: 70,
    origin: 1,
  },
};

year.textContent = new Date().getFullYear();

function setLoading(active) {
  loadingState.classList.toggle("hidden", !active);
  form.classList.toggle("is-loading", active);
  submitButton.disabled = active;
  submitSpinner.style.display = active ? "inline-block" : "none";
  submitLabel.textContent = active ? "Processing" : "Generate prediction";
}

function setError(message) {
  errorBanner.textContent = message;
  errorBanner.classList.remove("hidden");
}

function clearError() {
  errorBanner.textContent = "";
  errorBanner.classList.add("hidden");
}

function resetResult() {
  resultCard.classList.add("hidden");
  resultState.textContent = "Waiting";
  resultState.className = "pill pill--subtle";
}

function getPayload() {
  const data = new FormData(form);
  return {
    car_name: String(data.get("car_name") ?? "").trim(),
    cylinders: Number(data.get("cylinders")),
    displacement: Number(data.get("displacement")),
    horsepower: Number(data.get("horsepower")),
    weight: Number(data.get("weight")),
    acceleration: Number(data.get("acceleration")),
    model_year: Number(data.get("model_year")),
    origin: Number(data.get("origin")),
  };
}

function populateSample(sampleKey) {
  const sample = sampleSets[sampleKey];
  if (!sample) return;

  Object.entries(sample).forEach(([name, value]) => {
    const input = form.elements.namedItem(name);
    if (input) input.value = value;
  });

  clearError();
  resetResult();
}

function renderFeatureProfile(profile) {
  featureProfile.innerHTML = profile
    .map(
      (item) => `
        <div class="profile-row">
          <div>
            <strong>${item.label}</strong>
            <span>${item.status}</span>
          </div>
          <em>${formatProfileValue(item)}</em>
        </div>
      `,
    )
    .join("");
}

function formatProfileValue(item) {
  if (typeof item.value !== "number") {
    return item.value;
  }

  return item.label === "Acceleration" ? Number(item.value).toFixed(1) : String(Math.round(item.value));
}

function renderSuccess(data) {
  const prediction = data.prediction;
  const analysis = data.analysis;

  predictedMpg.textContent = `${prediction.mpg.toFixed(1)}`;
  confidenceLabel.textContent = `${prediction.confidence.toFixed(1)}%`;
  riskLabel.textContent = `${prediction.risk_level} (${prediction.risk.toFixed(1)}%)`;
  confidenceValue.textContent = `${prediction.confidence.toFixed(1)}%`;
  confidenceFill.style.width = `${prediction.confidence}%`;
  interpretation.textContent = `${analysis.interpretation}. Origin: ${analysis.origin_label}.`;

  const levelClass = prediction.risk_level.toLowerCase();
  resultState.textContent = prediction.risk_level;
  resultState.className = `pill pill--subtle pill--${levelClass}`;
  resultCard.classList.remove("hidden");
  resultCard.animate(
    [
      { opacity: 0, transform: "translateY(12px) scale(0.98)" },
      { opacity: 1, transform: "translateY(0) scale(1)" },
    ],
    { duration: 340, easing: "cubic-bezier(0.2, 0.8, 0.2, 1)" },
  );
  renderFeatureProfile(analysis.feature_profile);
}

async function submitPrediction(event) {
  event.preventDefault();
  clearError();

  if (!form.checkValidity()) {
    form.reportValidity();
    return;
  }

  const payload = getPayload();
  setLoading(true);
  resetResult();

  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });

    const data = await response.json();

    if (!response.ok) {
      const message = data?.detail || "The prediction service could not process this request.";
      throw new Error(message);
    }

    renderSuccess(data);
  } catch (error) {
    setError(error.message || "Something went wrong while generating the prediction.");
  } finally {
    setLoading(false);
  }
}

form.addEventListener("submit", submitPrediction);
document.querySelectorAll("[data-sample]").forEach((button) => {
  button.addEventListener("click", () => populateSample(button.dataset.sample));
});

clearError();
resetResult();
