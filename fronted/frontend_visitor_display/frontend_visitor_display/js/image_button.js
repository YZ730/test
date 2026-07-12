(function () {
  function initImageButtons() {
    document.querySelectorAll(".image-button__image").forEach((image) => {
      const button = image.closest(".image-button");
      if (!button) {
        return;
      }

      const showFallback = () => {
        button.classList.add("is-image-error");
      };

      image.addEventListener("error", showFallback);
      if (image.complete && image.naturalWidth === 0) {
        showFallback();
      }
    });
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", initImageButtons, { once: true });
  } else {
    initImageButtons();
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.ImageButton = { init: initImageButtons };
})();
