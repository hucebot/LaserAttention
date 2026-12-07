window.HELP_IMPROVE_VIDEOJS = false;

$(document).ready(function () {
  // Figure carousels: autoplay
  bulmaCarousel.attach('.results-carousel', {
    slidesToScroll: 1,
    slidesToShow: 1,
    loop: true,
    infinite: true,
    autoplay: true,
    autoplaySpeed: 6000,
    pauseOnHover: true,
  });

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
