const stage = document.querySelector('.hero-visual');
const motion = matchMedia('(prefers-reduced-motion: no-preference) and (pointer: fine)');
let frame = 0;
stage.addEventListener('pointermove', event => {
  if (!motion.matches) return;
  cancelAnimationFrame(frame);
  frame = requestAnimationFrame(() => {
    const rect = stage.getBoundingClientRect();
    stage.style.setProperty('--yaw', (-12+12*((event.clientX-rect.left)/rect.width-.5))+'deg');
    stage.style.setProperty('--pitch', (8-10*((event.clientY-rect.top)/rect.height-.5))+'deg');
  });
});
stage.addEventListener('pointerleave', () => {
  cancelAnimationFrame(frame);
  stage.style.removeProperty('--yaw');
  stage.style.removeProperty('--pitch');
});
