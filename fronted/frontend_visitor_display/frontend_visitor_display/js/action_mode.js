(function () {
  function bind(options) {
    document.querySelectorAll("[data-mode]").forEach((button) => {
      button.addEventListener("click", () => {
        document.querySelectorAll("[data-mode]").forEach((item) => item.classList.remove("is-active"));
        button.classList.add("is-active");
        options.setMode(button.dataset.mode);
      });
    });

    document.querySelectorAll("[data-open-ar]").forEach((button) => {
      button.addEventListener("click", () => options.openAr());
    });

  }

  window.BearIP = window.BearIP || {};
  window.BearIP.ActionMode = { bind };
})();
