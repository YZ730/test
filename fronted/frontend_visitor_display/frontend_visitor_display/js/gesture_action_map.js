(function () {
  const TIE_BREAK = ["heart", "thumb", "wave"];

  const ACTION_VIDEO_MAP = {
    enthusiastic_you: "assets/animations/bear_enthusiastic_you.mp4",
    enthusiastic_you_all: "assets/animations/bear_enthusiastic_all_you.mp4",
    gentle_you: "assets/animations/bear_gentle_you.mp4",
    gentle_you_all: "assets/animations/bear_gentle_all_you.mp4",
    heart_you: "assets/animations/bear_heart_you.mp4",
    heart_you_all: "assets/animations/bear_heart_all_you.mp4",
    thumb_you: "assets/animations/bear_thumb_you.mp4",
    thumb_you_all: "assets/animations/bear_thumb_all_you.mp4",
  };

  function tieOrder(action) {
    const index = TIE_BREAK.indexOf(action);
    return index >= 0 ? index : TIE_BREAK.length;
  }

  function libraryForAction(action, amplitudeLevel) {
    if (action === "wave") {
      return amplitudeLevel === "high" ? "enthusiastic" : "gentle";
    }
    if (action === "heart") return "heart";
    if (action === "thumb") return "thumb";
    return "";
  }

  function subjectForPeople(people) {
    return Number(people || 0) > 1 ? "you_all" : "you";
  }

  function libraryKeyFor(library, subject) {
    return library && subject ? `${library}_${subject}` : "";
  }

  function videoForLibrary(library) {
    return ACTION_VIDEO_MAP[libraryKeyFor(library, "you")] || "";
  }

  function videoForLibraryKey(libraryKey, library) {
    return ACTION_VIDEO_MAP[libraryKey] || videoForLibrary(library);
  }

  window.BearIP = window.BearIP || {};
  window.BearIP.GestureActionMap = {
    TIE_BREAK,
    ACTION_VIDEO_MAP,
    tieOrder,
    libraryForAction,
    subjectForPeople,
    libraryKeyFor,
    videoForLibrary,
    videoForLibraryKey,
  };
})();
