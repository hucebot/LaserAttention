window.HELP_IMPROVE_VIDEOJS = false;

$(document).ready(function () {
  // Figure carousels: autoplay
  bulmaCarousel.attach('.results-carousel:not(.modules-carousel)', {
    slidesToScroll: 1,
    slidesToShow: 1,
    loop: true,
    infinite: true,
    autoplay: true,
    autoplaySpeed: 6000,
    pauseOnHover: true,
  });

  // Module animations: videos of 7 to 19 s, so the carousel does not advance by itself
  bulmaCarousel.attach('.modules-carousel', {
    slidesToScroll: 1,
    slidesToShow: 1,
    loop: true,
    infinite: true,
    autoplay: false,
  });

  // Play only the animation in view, from its start (the hidden slides and clones stay paused)
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        const video = entry.target;
        if (entry.isIntersecting) {
          const playing = video.play();
          if (playing) playing.catch(function () {});
        } else {
          video.pause();
          video.currentTime = 0;
        }
      });
    }, { threshold: 0.5 });
    document.querySelectorAll('.modules-carousel video').forEach(function (video) {
      observer.observe(video);
    });
  }

  // System prompts: long text, so no autoplay
  bulmaCarousel.attach('.prompts-carousel', {
    slidesToScroll: 1,
    slidesToShow: 1,
    loop: true,
    infinite: true,
    autoplay: false,
  });

  bulmaSlider.attach();
});
