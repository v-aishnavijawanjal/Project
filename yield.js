const yieldForm = document.getElementById("yieldForm");
const yieldError = document.getElementById("yieldError");

yieldForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  yieldError.textContent = "";

  const formData = new FormData(yieldForm);
  const payload = Object.fromEntries(formData.entries());

  const submitBtn = yieldForm.querySelector("button[type=submit]");
  submitBtn.disabled = true;
  submitBtn.textContent = "Predicting...";

  try {
    const res = await fetch("/api/predict-yield", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await res.json();
    if (!res.ok) throw new Error(data.error || "Prediction failed");
    renderYieldResult(data);
  } catch (err) {
    yieldError.textContent = err.message;
  } finally {
    submitBtn.disabled = false;
    submitBtn.textContent = "Predict Yield";
  }
});

function renderYieldResult(data) {
  document.getElementById("yieldResultEmpty").style.display = "none";
  document.getElementById("yieldResultContent").style.display = "block";

  document.getElementById("yieldValue").textContent = data.predicted_yield;
  document.getElementById("totalProduction").textContent =
    data.estimated_total_production.toLocaleString() + " tonnes";
  document.getElementById("yCrop").textContent = data.inputs.crop;
  document.getElementById("yLocation").textContent =
    data.inputs.state + " · " + data.inputs.season;
}
