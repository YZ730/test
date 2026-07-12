(function () {
  function create(elements) {
    function update(action, mode) {
      const active = mode === "ar" || ["heart", "happy", "surprise"].includes(action);
      elements.frame.classList.toggle("is-active", active);
      elements.status.textContent = active ? "森林相框已开启" : "森林相框待机";
    }

    return { update };
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.ArPhotoMode = { create };
})();
